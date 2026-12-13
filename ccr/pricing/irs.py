"""USD SOFR OIS swap pricer, on paths and at t=0.

Floating leg of a compounded-in-arrears overnight swap at time t inside period [T_last, T_next]:
    float(t) = N * [ A(T_last, t) - P(t, T_end) ],   A(T_last, t) = N_bank(t) / N_bank(T_last)
because the current coupon pays A(T_last, T_next) - 1 and the remaining periods telescope. The
accrued compounding factor A is read off the same path (bank-account ratio), so the "rate already
set at the last reset" in the project plan becomes the realised compounded SOFR for this product.
Seasoned trades (T_last < 0) use the SOFR fixing for the part of the period before the valuation date.
"""
from __future__ import annotations

import numpy as np

from ccr.marketdata.market import MarketData
from ccr.pricing.schedules import SwapSchedule
from ccr.scenarios.generator import ScenarioSet

EPS = 1e-9


def _lnN_reset(scen: ScenarioSet, T_last: float, fixing: float) -> np.ndarray:
    if T_last < 0:
        return np.full(scen.n_paths, T_last * fixing)
    return scen.lnN_at(T_last)


def price_swap_paths(s: SwapSchedule, scen: ScenarioSet, out_dtype=np.float32) -> np.ndarray:
    hw = scen.market.hw
    times = scen.times
    P = scen.n_paths
    out = np.zeros((P, len(times)), dtype=out_dtype)
    lnN = scen.log_numeraire
    reset_cache: dict[float, np.ndarray] = {}
    for k, t in enumerate(times):
        if t >= s.end - EPS:
            break
        x = scen.x[:, k]
        m = s.fixed_pay > t + EPS
        Pf = hw.zcb(t, s.fixed_pay[m], x)                       # [P, n]
        fixed = s.fixed_rate * (Pf @ s.fixed_acc[m])
        P_end = Pf[:, -1] if np.isclose(s.fixed_pay[m][-1], s.end) else hw.zcb(t, s.end, x)
        if t < s.start - EPS:
            flt = hw.zcb(t, s.start, x) - P_end
        else:
            T_last = float(s.float_reset[s.float_reset <= t + EPS].max())
            if T_last not in reset_cache:
                reset_cache[T_last] = _lnN_reset(scen, T_last, scen.market.sofr_fixing)
            flt = np.exp(lnN[:, k] - reset_cache[T_last]) - P_end
        out[:, k] = s.sign * s.notional * (flt - fixed)
    return out


def price_swap_t0(s: SwapSchedule, mkt: MarketData) -> float:
    if s.end <= EPS:
        return 0.0
    c = mkt.usd
    m = s.fixed_pay > EPS
    fixed = s.fixed_rate * float(np.sum(s.fixed_acc[m] * c.df(s.fixed_pay[m])))
    if s.start > EPS:
        flt = float(c.df(s.start) - c.df(s.end))
    else:
        T_last = float(s.float_reset[s.float_reset <= EPS].max())
        flt = float(np.exp(-T_last * mkt.sofr_fixing) - c.df(s.end))
    return s.sign * s.notional * (flt - fixed)


def par_rate(s: SwapSchedule, mkt: MarketData) -> float:
    c = mkt.usd
    m = s.fixed_pay > EPS
    ann = float(np.sum(s.fixed_acc[m] * c.df(s.fixed_pay[m])))
    if s.start > EPS:
        flt = float(c.df(s.start) - c.df(s.end))
    else:
        T_last = float(s.float_reset[s.float_reset <= EPS].max())
        flt = float(np.exp(-T_last * mkt.sofr_fixing) - c.df(s.end))
    return flt / ann
