"""Exposure engine orchestration: simulate -> price every trade on every path -> net -> collateralise
-> reduce to metrics. Also hosts the incremental (pre-deal) path, shocks, SA-CCR comparison, Euler
drivers, limit checks and the CCP margin view. All numbers served to the API and the agent come from here.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field

import numpy as np

from ccr import config
from ccr.domain.models import Book, NettingSet
from ccr.engine.cube_store import CubeStore
from ccr.engine.tracking import RunTracker, Timer, make_run_id
from ccr.exposure.allocation import euler_contributions
from ccr.exposure.collateral import CollateralResult, apply_csa
from ccr.exposure.metrics import ExposureResult, compute_metrics
from ccr.exposure.netting import net
from ccr.marketdata.market import MarketData
from ccr.pricing.registry import price, price_t0
from ccr.pricing.schedules import yf
from ccr.regulatory.sa_ccr import sa_ccr_for_netting_set
from ccr.scenarios.generator import ScenarioSet, simulate
from ccr.scenarios.time_grid import build_time_grid

TENOR_BUCKETS = {"0-1y": (0.0, 1.0), "1-5y": (1.0, 5.0), "5-10y": (5.0, 10.0), "10y+": (10.0, 1e9)}
MEMORY_BUDGET_BYTES = 1.5e9


@dataclass
class NettingSetState:
    ns: NettingSet
    trade_ids: list[str]
    V_all: np.ndarray
    coll: CollateralResult
    result: ExposureResult
    maturity: float


@dataclass
class Engine:
    book: Book
    market: MarketData
    n_paths: int = config.DEFAULT_PATHS
    seed: int = config.DEFAULT_SEED
    runs_dir: object = config.RUNS_DIR
    limits_table: dict = field(default_factory=dict)
    persist_cubes: bool = True
    horizon: float = config.GRID_HORIZON_YEARS

    def __post_init__(self):
        self.tracker = RunTracker(self.runs_dir)
        self.states: dict[str, NettingSetState] = {}
        self.scen: ScenarioSet | None = None
        self.run_id = ""
        self.timer = Timer()
        self.trades = {t.trade_id: t for t in self.book.trades}
        self._ccp_cache: dict = {}
        self.events: list[dict] = []

    # ------------------------------------------------------------------ full run
    def book_hash(self) -> str:
        return hashlib.sha256(self.book.model_dump_json().encode()).hexdigest()[:12]

    def _maturity(self, trade_ids) -> float:
        return max(yf(self.trades[t].maturity, self.market.asof) for t in trade_ids) if trade_ids else 0.0

    def run(self) -> "Engine":
        t_start = time.perf_counter()
        mpors = tuple(sorted({ns.csa.mpor_days for ns in self.book.netting_sets if ns.csa} | {10}))
        max_mat = max([yf(t.maturity, self.market.asof) for t in self.book.trades] + [1.0])
        horizon = max(self.horizon, np.ceil(max_mat * 4) / 4)
        with self.timer("grid+simulate"):
            self.grid = build_time_grid(horizon, mpors)
            self.scen = simulate(self.market, self.grid, self.n_paths, self.seed)
        self.run_id = make_run_id(self.seed, self.scen.params_hash, self.market.data_hash, self.book_hash())
        cube_bytes = self.n_paths * len(self.grid.times) * 4
        cache_all = (not self.persist_cubes) or cube_bytes * len(self.trades) < MEMORY_BUDGET_BYTES
        root = self.runs_dir if (self.persist_cubes and self.runs_dir) else None
        self.cubes = CubeStore(root, self.run_id)
        self._cache_all = cache_all
        with self.timer("pricing"):
            for t in self.book.trades:
                self.cubes.put(t.trade_id, price(t, self.scen), persist=self.persist_cubes)
                if not cache_all:
                    self.cubes._cache.pop(t.trade_id, None)
        with self.timer("netting+collateral+metrics"):
            for ns in self.book.netting_sets:
                ids = [t.trade_id for t in self.book.trades_for(ns.netting_set_id)]
                if ids:
                    self.states[ns.netting_set_id] = self._evaluate(ns, ids)
        self.timer.t["total"] = time.perf_counter() - t_start
        self.tracker.log(self.run_id, {
            "seed": self.seed, "n_paths": self.n_paths, "params_hash": self.scen.params_hash,
            "data_hash": self.market.data_hash, "book_hash": self.book_hash(), "market": self.market.params(),
            "grid": {"n_dates": len(self.grid.times), "n_exposure_dates": len(self.grid.exposure_idx),
                     "horizon": horizon, "mpor_days": list(mpors)},
            "n_trades": len(self.trades), "timings_s": dict(self.timer.t),
            "metrics": {k: s.result.summary() for k, s in self.states.items()}})
        return self

    def _evaluate(self, ns: NettingSet, trade_ids: list[str], V_all: np.ndarray | None = None) -> NettingSetState:
        if V_all is None:
            V_all = net([self.cubes.get(t) for t in trade_ids])
        coll = apply_csa(V_all, self.grid, ns.csa)
        mat = self._maturity(trade_ids)
        res = compute_metrics(ns.netting_set_id, self.grid.exposure_times, coll.E, mat, coll.V,
                              self.scen.numeraire[:, self.grid.exposure_idx])
        res.run_id = self.run_id
        res.mtm = float(sum(price_t0(self.trades[t], self.market) for t in trade_ids))
        res.collateral_t0 = float(coll.C[:, 0].mean())
        return NettingSetState(ns, list(trade_ids), V_all, coll, res, mat)

    # ------------------------------------------------------------------ queries
    def _state(self, netting_set_id: str) -> NettingSetState:
        if netting_set_id not in self.states:
            raise KeyError(f"unknown netting set {netting_set_id}; known: {sorted(self.states)}")
        return self.states[netting_set_id]

    def exposure(self, netting_set_id: str, metric: str = "pfe99") -> dict:
        s = self._state(netting_set_id)
        out = s.result.summary()
        out.update({"counterparty_id": s.ns.counterparty_id, "metric": metric, "n_trades": len(s.trade_ids),
                    "csa": s.ns.csa.model_dump() if s.ns.csa else None,
                    "profile": s.result.profile(metric)})
        return out

    def netting_sets_for(self, counterparty_id: str) -> list[str]:
        return [k for k, s in self.states.items() if s.ns.counterparty_id == counterparty_id]

    # ------------------------------------------------------------------ incremental / pre-deal
    def whatif_trade(self, netting_set_id: str, trade, commit: bool = False) -> dict:
        t0 = time.perf_counter()
        s = self._state(netting_set_id)
        trade = trade.model_copy(update={"netting_set_id": netting_set_id})
        if yf(trade.maturity, self.market.asof) > self.grid.horizon + 1e-9:
            raise ValueError(f"trade maturity beyond grid horizon {self.grid.horizon}y; full rerun needed")
        cube = price(trade, self.scen)
        V_new = s.V_all + cube
        self.trades[trade.trade_id] = trade
        new_state = self._evaluate(s.ns, s.trade_ids + [trade.trade_id], V_new)
        elapsed = time.perf_counter() - t0
        before, after = s.result, new_state.result
        out = {"netting_set_id": netting_set_id, "run_id": self.run_id, "trade": trade.model_dump(mode="json"),
               "trade_mtm": price_t0(trade, self.market),
               "before": before.summary(), "after": after.summary(),
               "incremental": {"eepe": after.eepe - before.eepe, "ead": after.ead - before.ead,
                               "peak_pfe99": after.peak_pfe99 - before.peak_pfe99, "epe": after.epe - before.epe},
               "pfe99_profile_before": before.profile("pfe99"), "pfe99_profile_after": after.profile("pfe99"),
               "elapsed_ms": elapsed * 1000.0}
        if commit:
            self.cubes.put(trade.trade_id, cube, persist=self.persist_cubes)
            self.states[netting_set_id] = new_state
            self.book.trades.append(trade)
            self._ccp_cache.clear()
        else:
            self.trades.pop(trade.trade_id, None)
        return out

    # ------------------------------------------------------------------ shocks
    def shock(self, netting_set_id: str, rates_bp: float = 0.0, fx_pct: float = 0.0) -> dict:
        s = self._state(netting_set_id)
        mkt = self.market.shocked(rates_bp, fx_pct)
        scen = simulate(mkt, self.grid, self.n_paths, self.seed)          # common random numbers
        trades = [self.trades[t] for t in s.trade_ids]
        V_all = net([price(t, scen) for t in trades])
        coll = apply_csa(V_all, self.grid, s.ns.csa)
        res = compute_metrics(netting_set_id, self.grid.exposure_times, coll.E, s.maturity, coll.V)
        mtm = float(sum(price_t0(t, mkt) for t in trades))
        base = s.result.summary()
        shocked = res.summary()
        shocked.update({"mtm": mtm, "run_id": self.run_id})
        return {"netting_set_id": netting_set_id, "run_id": self.run_id,
                "shock": {"rates_bp": rates_bp, "fx_pct": fx_pct}, "base": base, "shocked": shocked,
                "change": {k: shocked[k] - base[k] for k in ("mtm", "epe", "eepe", "ead", "peak_pfe99")}}

    # ------------------------------------------------------------------ regulatory comparison
    def sa_ccr(self, netting_set_id: str) -> dict:
        s = self._state(netting_set_id)
        return sa_ccr_for_netting_set([self.trades[t] for t in s.trade_ids], s.ns.csa, self.market)

    def compare_sa_ccr(self, netting_set_id: str) -> dict:
        s = self._state(netting_set_id)
        sa = self.sa_ccr(netting_set_id)
        imm = s.result.ead
        return {"netting_set_id": netting_set_id, "run_id": self.run_id,
                "csa": s.ns.csa.model_dump() if s.ns.csa else None,
                "imm_ead": imm, "imm_eepe": s.result.eepe, "sa_ccr_ead": sa["EAD"],
                "ratio_sa_ccr_to_imm": sa["EAD"] / imm if imm > 0 else None,
                "sa_ccr": {k: sa[k] for k in ("V", "C", "RC", "addon", "multiplier", "PFE", "EAD", "margined")},
                "sa_ccr_addon_ir": sa["addon_ir"]["addon"], "sa_ccr_addon_fx": sa["addon_fx"]["addon"],
                "cap_applied": sa.get("cap_applied", False)}

    # ------------------------------------------------------------------ drivers
    def drivers(self, netting_set_id: str, top: int = 5) -> dict:
        s = self._state(netting_set_id)
        cubes = {t: self.cubes.get(t) for t in s.trade_ids}
        res = euler_contributions(cubes, self.grid, s.ns.csa, s.coll.E, s.coll.V_lag, s.maturity)
        if not self._cache_all:
            for t in s.trade_ids:
                self.cubes._cache.pop(t, None)
        items = list(res["contributions"].items())
        topn = []
        for tid, c in items[:top]:
            t = self.trades[tid]
            desc = (f"{'payer' if t.pay_fixed else 'receiver'} swap {t.notional/1e6:.0f}mm to {t.maturity}"
                    if t.trade_type == "IRSwap" else
                    f"{'buy' if t.buy_base else 'sell'} EUR {t.notional/1e6:.0f}mm fwd {t.maturity}")
            topn.append({"trade_id": tid, "contribution_epe": c, "trade_type": t.trade_type, "notional": t.notional,
                         "maturity": str(t.maturity),
                         "share_pct": 100 * c / res["epe"] if res["epe"] else None, "description": desc})
        return {"netting_set_id": netting_set_id, "run_id": self.run_id, "epe": res["epe"], "top_n": len(topn),
                "basis": res["basis"], "top": topn, "csa_residual": res["csa_residual"],
                "n_trades": len(items), "sum_contributions": float(sum(c for _, c in items))}

    # ------------------------------------------------------------------ limits
    def check_limits(self, counterparty_id: str) -> dict:
        ns_ids = self.netting_sets_for(counterparty_id)
        if not ns_ids:
            raise KeyError(f"no netting sets for {counterparty_id}")
        times = self.grid.exposure_times
        pfe = sum(self.states[n].result.pfe99 for n in ns_ids)       # conservative: no cross-set netting
        lim = self.limits_table.get(counterparty_id, {})
        rows, breaches = [], []
        for b, (lo, hi) in TENOR_BUCKETS.items():
            m = (times > lo - 1e-9) & (times <= hi + 1e-9) if lo == 0 else (times > lo + 1e-9) & (times <= hi + 1e-9)
            if not m.any():
                continue
            peak = float(pfe[m].max())
            limit = lim.get(b)
            util = peak / limit * 100 if limit else None
            row = {"bucket": b, "peak_pfe99": peak, "limit": limit, "utilisation_pct": util,
                   "breach": bool(limit is not None and peak > limit)}
            rows.append(row)
            if row["breach"]:
                breaches.append(row)
        return {"counterparty_id": counterparty_id, "run_id": self.run_id, "netting_sets": ns_ids,
                "buckets": rows, "breaches": breaches, "n_breaches": len(breaches)}

    # ------------------------------------------------------------------ CCP margin view
    def members(self) -> dict[str, list]:
        out: dict[str, list] = {}
        for _k, s in self.states.items():
            out.setdefault(s.ns.counterparty_id, []).extend(self.trades[t] for t in s.trade_ids)
        return out

    def ccp_model(self, counterparty_id: str):
        from ccr.margin.ccp import CCPMarginModel
        from ccr.marketdata.fred_loader import load_history
        if counterparty_id not in self._ccp_cache:
            trades = self.members().get(counterparty_id)
            if not trades:
                raise KeyError(f"unknown counterparty {counterparty_id}")
            hist, _, _ = load_history()
            self._ccp_cache[counterparty_id] = CCPMarginModel(trades, self.market, hist)
        return self._ccp_cache[counterparty_id]

    def ccp_margin(self, counterparty_id: str, model: str = "HS") -> dict:
        cm = self.ccp_model(counterparty_id)
        bt = cm.backtest(model)
        bt.pop("series")
        return {"counterparty_id": counterparty_id, "run_id": self.run_id, "im": cm.current_im(),
                "backtest": {k: v for k, v in bt.items() if k != "breaches"},
                "breaches": bt["breaches"]}

    def ccp_stress(self) -> dict:
        from ccr.margin.ccp import stress_test
        from ccr.marketdata.fred_loader import load_history
        hist, _, _ = load_history()
        members = self.members()
        ims = {m: self.ccp_model(m).current_im()["APC_IM"] for m in members}
        out = stress_test(members, self.market, hist, ims)
        out["run_id"] = self.run_id
        return out
