"""RiskService: the single entry point used by both the REST API and the agent tools.

It resolves counterparty / netting-set identifiers, converts tool trade specs into domain trades,
and returns JSON-ready dicts. It never computes numbers itself; it only calls the engine.
"""
from __future__ import annotations

import itertools
import re
from datetime import date

import numpy as np
from dateutil.relativedelta import relativedelta

from ccr.domain.models import FXForward, IRSwap
from ccr.engine.run import Engine
from ccr.pricing.fx_forward import fx_forward_rate
from ccr.pricing.irs import par_rate
from ccr.pricing.schedules import SwapSchedule, yf
from ccr.service.schemas import FXForwardSpec, SwapSpec

_ids = itertools.count(1)


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, date):
        return o.isoformat()
    return o


class RiskService:
    def __init__(self, engine: Engine):
        self.engine = engine

    # ------------------------------------------------------------ identifier resolution
    def counterparties(self) -> list[dict]:
        return [{"counterparty_id": c.counterparty_id, "name": c.name,
                 "netting_sets": self.engine.netting_sets_for(c.counterparty_id)}
                for c in self.engine.book.counterparties]

    def resolve_counterparty(self, ref: str) -> str:
        r = re.sub(r"[^a-z0-9]", "", ref.lower())
        for c in self.engine.book.counterparties:
            cid = c.counterparty_id
            keys = {re.sub(r"[^a-z0-9]", "", cid.lower()), re.sub(r"[^a-z0-9]", "", c.name.lower()),
                    "counterparty" + cid[-1].lower(), "cpty" + cid[-1].lower(), c.name.split()[0].lower()}
            if r in keys:
                return cid
        raise KeyError(f"unknown counterparty '{ref}'")

    def resolve_netting_set(self, netting_set_id: str | None, counterparty_id: str | None) -> str:
        if netting_set_id:
            ns = netting_set_id.upper()
            if ns in self.engine.states:
                return ns
            raise KeyError(f"unknown netting set '{netting_set_id}'")
        if counterparty_id:
            cid = self.resolve_counterparty(counterparty_id)
            ns = self.engine.netting_sets_for(cid)
            if not ns:
                raise KeyError(f"no netting sets for {cid}")
            return sorted(ns)[0]          # primary netting set = first by id
        raise ValueError("netting_set_id or counterparty_id required")

    # ------------------------------------------------------------ trade specs
    def spec_to_trade(self, spec, netting_set_id: str):
        mkt = self.engine.market
        asof = mkt.asof
        tid = f"HYP-{next(_ids):05d}"
        if isinstance(spec, SwapSpec):
            start = asof + relativedelta(months=int(round(spec.forward_start_years * 12)))
            maturity = start + relativedelta(months=int(round(spec.tenor_years * 12)))
            probe = IRSwap(trade_id=tid, netting_set_id=netting_set_id, notional=spec.notional, start=start,
                           maturity=maturity, fixed_rate=0.0, pay_fixed=spec.direction == "payer")
            k = spec.fixed_rate if spec.fixed_rate is not None else par_rate(SwapSchedule.from_trade(probe, asof), mkt)
            return probe.model_copy(update={"fixed_rate": float(round(k, 6))})
        if isinstance(spec, FXForwardSpec):
            maturity = asof + relativedelta(months=int(round(spec.tenor_years * 12)))
            k = spec.strike if spec.strike is not None else fx_forward_rate(yf(maturity, asof), mkt)
            return FXForward(trade_id=tid, netting_set_id=netting_set_id, notional=spec.notional_eur, start=asof,
                             maturity=maturity, strike=float(round(k, 6)), buy_base=spec.direction == "buy_eur")
        raise TypeError(type(spec))

    # ------------------------------------------------------------ tools
    def get_exposure(self, netting_set_id=None, counterparty_id=None, metric="pfe99") -> dict:
        if netting_set_id or not counterparty_id:
            return _clean(self.engine.exposure(self.resolve_netting_set(netting_set_id, None), metric))
        cid = self.resolve_counterparty(counterparty_id)
        sets = [self.engine.exposure(ns, metric) for ns in sorted(self.engine.netting_sets_for(cid))]
        return _clean({"counterparty_id": cid, "run_id": self.engine.run_id, "metric": metric,
                       "netting_sets": sets, "total_ead": sum(s["ead"] for s in sets)})

    def add_hypothetical_trade(self, trade, netting_set_id=None, counterparty_id=None) -> dict:
        ns = self.resolve_netting_set(netting_set_id, counterparty_id)
        return _clean(self.engine.whatif_trade(ns, self.spec_to_trade(trade, ns)))

    def book_trade(self, trade, netting_set_id=None, counterparty_id=None) -> dict:
        ns = self.resolve_netting_set(netting_set_id, counterparty_id)
        return _clean(self.engine.whatif_trade(ns, self.spec_to_trade(trade, ns), commit=True))

    def apply_shock(self, netting_set_id=None, counterparty_id=None, rates_bp=0.0, fx_pct=0.0) -> dict:
        ns = self.resolve_netting_set(netting_set_id, counterparty_id)
        return _clean(self.engine.shock(ns, rates_bp, fx_pct))

    def compare_sa_ccr(self, netting_set_id=None, counterparty_id=None) -> dict:
        return _clean(self.engine.compare_sa_ccr(self.resolve_netting_set(netting_set_id, counterparty_id)))

    def explain_drivers(self, netting_set_id=None, counterparty_id=None, top=5) -> dict:
        return _clean(self.engine.drivers(self.resolve_netting_set(netting_set_id, counterparty_id), top))

    def check_limits(self, counterparty_id: str) -> dict:
        return _clean(self.engine.check_limits(self.resolve_counterparty(counterparty_id)))

    def get_ccp_margin(self, counterparty_id: str, model: str = "HS") -> dict:
        return _clean(self.engine.ccp_margin(self.resolve_counterparty(counterparty_id), model))

    def run_ccp_stress(self) -> dict:
        out = self.engine.ccp_stress()
        out.pop("scenarios", None)
        return _clean(out)
