"""European swaption pricer (Jamshidian under Hull-White) - the analytic benchmark for test 4.

Discounted EE of an uncollateralised payer swap at a reset date T_k equals the price of a payer
swaption expiring at T_k on the remaining swap: E[max(V(T_k),0)/N(T_k)] = Swaption(T_k).
"""
from __future__ import annotations

import numpy as np

from ccr.marketdata.market import MarketData
from ccr.pricing.schedules import SwapSchedule


def swaption_on_remaining_swap(s: SwapSchedule, expiry: float, mkt: MarketData) -> float:
    """Price of the option, exercisable at `expiry` (a reset date), to enter the remaining swap."""
    m = s.fixed_pay > expiry + 1e-9
    if not m.any():
        return 0.0
    return mkt.hw.jamshidian_swaption(expiry, s.fixed_pay[m], s.fixed_acc[m], s.fixed_rate,
                                      payer=s.sign > 0, notional=s.notional)


def swaption_strip(s: SwapSchedule, expiries, mkt: MarketData) -> np.ndarray:
    return np.array([swaption_on_remaining_swap(s, float(T), mkt) for T in expiries])
