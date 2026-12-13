"""EURUSD forward pricer: V(t) = N_eur * [S(t) P_eur(t,T) - K P_usd(t,T)] (sign +1 = buy EUR)."""
from __future__ import annotations

import numpy as np

from ccr.marketdata.market import MarketData
from ccr.pricing.schedules import FXSchedule
from ccr.scenarios.generator import ScenarioSet

EPS = 1e-9


def price_fx_paths(f: FXSchedule, scen: ScenarioSet, out_dtype=np.float32) -> np.ndarray:
    hw, eur = scen.market.hw, scen.market.eur
    times = scen.times
    out = np.zeros((scen.n_paths, len(times)), dtype=out_dtype)
    live = np.where(times < f.maturity - EPS)[0]
    for k in live:
        t = times[k]
        p_eur = eur.df(f.maturity) / eur.df(t)
        p_usd = hw.zcb(t, f.maturity, scen.x[:, k])
        out[:, k] = f.sign * f.notional * (scen.fx[:, k] * p_eur - f.strike * p_usd)
    return out


def price_fx_t0(f: FXSchedule, mkt: MarketData) -> float:
    if f.maturity <= EPS:
        return 0.0
    return f.sign * f.notional * float(mkt.fx_spot * mkt.eur.df(f.maturity) - f.strike * mkt.usd.df(f.maturity))


def fx_forward_rate(maturity: float, mkt: MarketData) -> float:
    return float(mkt.fx_spot * mkt.eur.df(maturity) / mkt.usd.df(maturity))
