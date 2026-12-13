"""Date -> year-fraction schedules (ACT/365F from the valuation date)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
from dateutil.relativedelta import relativedelta

from ccr.domain.models import FXForward, IRSwap


def yf(d: date, asof: date) -> float:
    return (d - asof).days / 365.0


def _dates_backward(start: date, end: date, months: int) -> list[date]:
    out = [end]
    k = 1
    while True:
        d = end - relativedelta(months=months * k)
        if d <= start + relativedelta(days=7):   # absorb a tiny front stub into the first period
            break
        out.append(d)
        k += 1
    return sorted(out)


@dataclass(frozen=True)
class SwapSchedule:
    start: float
    end: float
    fixed_pay: np.ndarray
    fixed_acc: np.ndarray
    float_reset: np.ndarray      # period start times (compounding starts)
    float_pay: np.ndarray
    fixed_rate: float
    notional: float
    sign: float                  # +1 payer (pay fixed, receive float), -1 receiver

    @staticmethod
    def from_trade(t: IRSwap, asof: date) -> "SwapSchedule":
        fpay = _dates_backward(t.start, t.maturity, 12 // t.fixed_freq)
        fl = _dates_backward(t.start, t.maturity, 12 // t.float_freq)
        fixed_pay = np.array([yf(d, asof) for d in fpay])
        fixed_prev = np.array([yf(t.start, asof)] + [yf(d, asof) for d in fpay[:-1]])
        float_pay = np.array([yf(d, asof) for d in fl])
        float_reset = np.array([yf(t.start, asof)] + [yf(d, asof) for d in fl[:-1]])
        return SwapSchedule(yf(t.start, asof), yf(t.maturity, asof), fixed_pay, fixed_pay - fixed_prev,
                            float_reset, float_pay, t.fixed_rate, t.notional, 1.0 if t.pay_fixed else -1.0)

    @staticmethod
    def regular(start: float, end: float, fixed_rate: float, notional: float = 1.0, payer: bool = True,
                fixed_freq: int = 1, float_freq: int = 4) -> "SwapSchedule":
        """Schedule in exact year fractions (used by validation tests)."""
        nf = int(round((end - start) * fixed_freq))
        fixed_pay = start + np.arange(1, nf + 1) / fixed_freq
        nfl = int(round((end - start) * float_freq))
        float_pay = start + np.arange(1, nfl + 1) / float_freq
        float_reset = np.concatenate([[start], float_pay[:-1]])
        return SwapSchedule(start, end, fixed_pay, np.full(nf, 1.0 / fixed_freq), float_reset, float_pay,
                            fixed_rate, notional, 1.0 if payer else -1.0)


@dataclass(frozen=True)
class FXSchedule:
    maturity: float
    strike: float
    notional: float          # EUR amount
    sign: float              # +1 buy EUR

    @staticmethod
    def from_trade(t: FXForward, asof: date) -> "FXSchedule":
        return FXSchedule(yf(t.maturity, asof), t.strike, t.notional, 1.0 if t.buy_base else -1.0)
