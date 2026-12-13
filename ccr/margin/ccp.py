"""CCP initial-margin models, IM adequacy backtesting, margin-breach analytics and stress testing.

Perspective: a CCP clearing a member's portfolio. If the member defaults, the CCP is exposed to the
member's portfolio *loss* over the margin period of risk (unpaid variation margin), so
    loss = -(V(t + MPoR) - V(t))   (member view of V)
and IM must cover that loss at the target confidence. MPoR = 1 week (5 business days, the usual
OTC IRS CCP horizon), matching the weekly FRED history.

IM models (all full revaluation through ccr.margin.fast_reval):
  HS     historical simulation VaR over a rolling lookback of weekly risk-factor changes
  FHS    filtered HS: each historical change rescaled by EWMA vol today / EWMA vol then (per factor)
  APC    anti-procyclicality: IM = IM_HS + 25% * max(IM_stress - IM_HS, 0), IM_stress = HS VaR on a
         stressed window (EMIR-style stressed weighting, simplified)
  MC     Monte Carlo: 1-week P&L quantile from the Hull-White/FX scenario engine

Adequacy (backtest, "hypothetical portfolio" style): the current portfolio is held constant and,
for every week w in the backtest window, IM_w is computed from the lookback window ending at w and
compared with the realised loss from the change in week w+1. Breach statistics: Kupiec POF,
Christoffersen independence, Basel-style traffic light, shortfall magnitudes, and the driver of each
breach. Stress: hypothetical and historical multi-week scenarios -> uncovered loss per member,
Cover-1 / Cover-2 default-fund style aggregation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import binom, chi2

from ccr.margin.fast_reval import COLS, PortfolioRevaluer, bootstrap_batch
from ccr.marketdata.market import QUOTE_COLS, MarketData

FACTORS = COLS + ["lnFX"]

STRESS_WINDOW = ("2020-02-21", "2020-06-26")     # COVID dash-for-cash / zero-bound move
STRESS_WINDOW_2 = ("2022-03-04", "2022-11-11")   # 2022 hiking cycle


@dataclass
class IMConfig:
    confidence: float = 0.99
    lookback_weeks: int = 156          # 3 years of weekly changes
    ewma_lambda: float = 0.94          # weekly EWMA decay for FHS
    apc_weight: float = 0.25
    min_obs: int = 52


def factor_changes(history: pd.DataFrame, horizon_weeks: int = 1) -> pd.DataFrame:
    """Weekly (non-overlapping step = 1 week) changes: absolute in decimal for rates, log for FX."""
    h = history.ffill()
    out = pd.DataFrame(index=h.index)
    for c in COLS:
        out[c] = (h[c] / 100.0).diff(horizon_weeks)
    out["lnFX"] = np.log(h["DEXUSEU"]).diff(horizon_weeks)
    return out.dropna()


class ScenarioPnL:
    """Revalues a fixed portfolio under arbitrary factor-change vectors applied to today's market."""

    def __init__(self, trades, mkt: MarketData):
        self.rv = PortfolioRevaluer(trades, mkt.asof, mkt.eur)
        self.q0 = np.array([mkt.quotes[c] for c in QUOTE_COLS])
        self.fx0 = mkt.fx_spot
        self.v0 = float(self.rv.values(bootstrap_batch(self.q0[None, :]), np.array([self.fx0]),
                                       np.array([self.q0[0]]))[0])

    def pnl(self, dX: np.ndarray) -> np.ndarray:
        """dX: [n, 7] changes (6 quotes + lnFX). Returns member P&L [n]."""
        dX = np.atleast_2d(dX)
        Q = self.q0[None, :] + dX[:, :6]
        L = bootstrap_batch(Q)
        v = self.rv.values(L, self.fx0 * np.exp(dX[:, 6]), Q[:, 0])
        return v - self.v0


def var_loss(pnl: np.ndarray, q: float) -> float:
    """VaR of the loss = -pnl at confidence q (non-negative)."""
    if len(pnl) == 0:
        return 0.0
    return max(float(np.quantile(-pnl, q, method="higher")), 0.0)


def es_loss(pnl: np.ndarray, q: float) -> float:
    losses = -pnl
    thr = np.quantile(losses, q, method="higher")
    tail = losses[losses >= thr]
    return max(float(tail.mean()), 0.0) if len(tail) else 0.0


def ewma_vol(changes: np.ndarray, lam: float) -> np.ndarray:
    """EWMA volatility path [n, k] (vol known at the end of each week, including that week)."""
    n, k = changes.shape
    var = np.empty((n, k))
    v = np.var(changes[: min(26, n)], axis=0) + 1e-18
    for i in range(n):
        v = lam * v + (1 - lam) * changes[i] ** 2
        var[i] = v
    return np.sqrt(var)


class CCPMarginModel:
    def __init__(self, trades, mkt: MarketData, history: pd.DataFrame, cfg: IMConfig | None = None):
        self.cfg = cfg or IMConfig()
        self.mkt = mkt
        self.engine = ScenarioPnL(trades, mkt)
        ch = factor_changes(history.loc[: pd.Timestamp(mkt.asof)])
        self.dates = ch.index
        self.X = ch[FACTORS].to_numpy()
        self.pnl_all = self.engine.pnl(self.X)            # one full revaluation per historical week
        self.vol = ewma_vol(self.X, self.cfg.ewma_lambda)

    # ---------------------------------------------------------------- IM models at a date index
    def _window(self, i: int) -> slice:
        return slice(max(0, i - self.cfg.lookback_weeks + 1), i + 1)

    def im_hs(self, i: int) -> float:
        return var_loss(self.pnl_all[self._window(i)], self.cfg.confidence)

    def im_fhs(self, i: int) -> float:
        w = self._window(i)
        scale = self.vol[i] / np.maximum(self.vol[w], 1e-12)
        return var_loss(self.engine.pnl(self.X[w] * scale), self.cfg.confidence)

    def im_stress(self, window=STRESS_WINDOW) -> float:
        m = (self.dates >= pd.Timestamp(window[0])) & (self.dates <= pd.Timestamp(window[1]))
        return var_loss(self.pnl_all[m], self.cfg.confidence) if m.any() else 0.0

    def im_apc(self, i: int) -> float:
        hs = self.im_hs(i)
        stress = max(self.im_stress(STRESS_WINDOW), self.im_stress(STRESS_WINDOW_2))
        return hs + self.cfg.apc_weight * max(stress - hs, 0.0)

    def im(self, model: str, i: int | None = None) -> float:
        i = len(self.dates) - 1 if i is None else i
        return {"HS": self.im_hs, "FHS": self.im_fhs, "APC": self.im_apc}[model](i)

    def current_im(self) -> dict:
        i = len(self.dates) - 1
        w = self._window(i)
        return {"asof": str(self.mkt.asof), "portfolio_value": self.engine.v0,
                "HS_VaR99": self.im_hs(i), "FHS_VaR99": self.im_fhs(i), "APC_IM": self.im_apc(i),
                "HS_ES99": es_loss(self.pnl_all[w], self.cfg.confidence),
                "stress_VaR_covid": self.im_stress(STRESS_WINDOW),
                "stress_VaR_2022": self.im_stress(STRESS_WINDOW_2),
                "lookback_weeks": self.cfg.lookback_weeks, "horizon": "1 week (5 business days)",
                "horizon_weeks": 1, "horizon_business_days": 5,
                "confidence": self.cfg.confidence}

    # ---------------------------------------------------------------- adequacy backtest
    def backtest(self, model: str = "HS", start: str = "2021-01-01", end: str | None = None) -> dict:
        idx = np.where((self.dates >= pd.Timestamp(start)) &
                       (self.dates <= pd.Timestamp(end or self.dates[-1])))[0]
        idx = idx[(idx >= self.cfg.min_obs) & (idx < len(self.dates) - 1)]
        rows = []
        for i in idx:
            im = self.im(model, i)
            loss = -self.pnl_all[i + 1]
            rows.append((self.dates[i + 1], im, loss))
        df = pd.DataFrame(rows, columns=["date", "im", "loss"]).set_index("date")
        df["breach"] = df["loss"] > df["im"]
        df["shortfall"] = (df["loss"] - df["im"]).clip(lower=0)
        stats = breach_statistics(df["breach"].to_numpy(), 1 - self.cfg.confidence)
        b = df[df["breach"]]
        breaches = []
        for d, r in b.iterrows():
            j = self.dates.get_loc(d)
            z = self.X[j] / np.maximum(self.vol[j - 1], 1e-12)
            driver = FACTORS[int(np.argmax(np.abs(z)))]
            breaches.append({"date": str(d.date()), "loss": float(r["loss"]), "im": float(r["im"]),
                             "shortfall": float(r["shortfall"]),
                             "shortfall_pct_of_im": float(r["shortfall"] / r["im"] * 100) if r["im"] > 0 else None,
                             "driver": driver, "driver_move": float(self.X[j][FACTORS.index(driver)])})
        im = df["im"].to_numpy()
        peak_to_trough = float(im.max() / max(im.min(), 1e-9)) if len(im) else 0.0
        jumps = np.diff(im) / np.maximum(im[:-1], 1e-9) if len(im) > 1 else np.zeros(1)
        return {"model": model, **stats,
                "avg_im": float(im.mean()), "avg_abs_loss": float(df["loss"].abs().mean()),
                "coverage_ratio": float((df["im"] >= df["loss"]).mean()),
                "max_shortfall": float(df["shortfall"].max()),
                "avg_shortfall_given_breach": float(b["shortfall"].mean()) if len(b) else 0.0,
                "im_peak_to_trough": peak_to_trough, "max_weekly_im_increase_pct": float(jumps.max() * 100),
                "breaches": breaches, "series": df}

    # ---------------------------------------------------------------- Monte Carlo IM (model-based)
    @staticmethod
    def im_monte_carlo(trades, mkt: MarketData, n_paths: int = 20000, seed: int = 7,
                       confidence: float = 0.99) -> float:
        from ccr.pricing.registry import price
        from ccr.scenarios.generator import simulate
        from ccr.scenarios.time_grid import TimeGrid
        grid = TimeGrid(np.array([0.0, 7.0 / 365.0]), np.array([0, 1]), {}, 7.0 / 365.0)
        scen = simulate(mkt, grid, n_paths, seed)
        v = sum(price(t, scen).astype(np.float64) for t in trades)
        return var_loss(v[:, 1] - v[:, 0], confidence)


def breach_statistics(breach: np.ndarray, p: float) -> dict:
    n, x = len(breach), int(breach.sum())
    phat = x / n if n else 0.0
    # Kupiec proportion-of-failures
    def ll(prob, k, m):
        prob = min(max(prob, 1e-12), 1 - 1e-12)
        return k * np.log(prob) + (m - k) * np.log(1 - prob)
    lr_pof = -2 * (ll(p, x, n) - ll(phat, x, n)) if n else 0.0
    # Christoffersen independence
    b = breach.astype(int)
    n00 = n01 = n10 = n11 = 0
    for a, c in zip(b[:-1], b[1:]):
        n00 += (a == 0) & (c == 0); n01 += (a == 0) & (c == 1)
        n10 += (a == 1) & (c == 0); n11 += (a == 1) & (c == 1)
    pi0 = n01 / max(n00 + n01, 1); pi1 = n11 / max(n10 + n11, 1); pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    lr_ind = -2 * ((n00 + n10) * np.log(max(1 - pi, 1e-12)) + (n01 + n11) * np.log(max(pi, 1e-12))
                   - n00 * np.log(max(1 - pi0, 1e-12)) - n01 * np.log(max(pi0, 1e-12))
                   - n10 * np.log(max(1 - pi1, 1e-12)) - n11 * np.log(max(pi1, 1e-12))) if x else 0.0
    cdf = binom.cdf(x, n, p) if n else 0.0
    zone = "green" if cdf < 0.95 else ("yellow" if cdf < 0.9999 else "red")
    return {"n_obs": n, "n_breaches": x, "expected_breaches": n * p, "breach_rate": phat,
            "kupiec_lr": float(lr_pof), "kupiec_pvalue": float(1 - chi2.cdf(lr_pof, 1)),
            "christoffersen_lr": float(lr_ind), "christoffersen_pvalue": float(1 - chi2.cdf(lr_ind, 1)),
            "traffic_light": zone}


# ---------------------------------------------------------------- stress testing
def stress_scenarios(history: pd.DataFrame) -> dict[str, np.ndarray]:
    """Factor-change vectors [6 quotes (decimal), lnFX]."""
    bp = 1e-4
    hyp = {
        "parallel_up_200bp": [200] * 6 + [0],
        "parallel_down_200bp": [-200] * 6 + [0],
        "bear_steepener": [25, 25, 50, 100, 150, 175, 0],
        "bull_flattener": [-150, -150, -125, -75, -50, -25, 0],
        "usd_rally_eur_down_15pct": [0] * 6 + [np.log(0.85) / bp],
        "eur_up_15pct": [0] * 6 + [np.log(1.15) / bp],
        "stagflation_combo": [150, 150, 175, 150, 125, 100, np.log(0.90) / bp],
    }
    out = {k: np.array(v[:6]) * bp for k, v in hyp.items()}
    out = {k: np.concatenate([v, [hyp[k][6] * bp]]) for k, v in out.items()}
    h = history.ffill()

    def hist(a, b):
        ra, rb = h.loc[:pd.Timestamp(a)].iloc[-1], h.loc[:pd.Timestamp(b)].iloc[-1]
        d = [(rb[c] - ra[c]) / 100.0 for c in COLS] + [float(np.log(rb["DEXUSEU"] / ra["DEXUSEU"]))]
        return np.array(d)
    out["hist_covid_mar2020_4w"] = hist("2020-02-21", "2020-03-20")
    out["hist_2022_sep_selloff_4w"] = hist("2022-09-02", "2022-09-30")
    out["hist_svb_mar2023_2w"] = hist("2023-03-03", "2023-03-17")
    return out


def stress_test(members: dict[str, list], mkt: MarketData, history: pd.DataFrame,
                im_by_member: dict[str, float]) -> dict:
    scen = stress_scenarios(history)
    names = list(scen)
    X = np.array([scen[k] for k in names])
    table = {}
    for mid, trades in members.items():
        losses = -ScenarioPnL(trades, mkt).pnl(X)
        im = im_by_member.get(mid, 0.0)
        worst = int(np.argmax(losses))
        table[mid] = {"im": im, "losses": dict(zip(names, map(float, losses))),
                      "worst_scenario": names[worst], "worst_loss": float(losses[worst]),
                      "uncovered": float(max(losses[worst] - im, 0.0))}
    unc = sorted((v["uncovered"] for v in table.values()), reverse=True)
    return {"scenarios": {k: [float(x) for x in v] for k, v in scen.items()}, "members": table,
            "cover_1": float(unc[0]) if unc else 0.0, "cover_2": float(sum(unc[:2])),
            "factor_order": FACTORS}
