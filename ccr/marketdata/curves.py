"""Discount curves with log-linear discount-factor interpolation and an OIS bootstrap.

Log-linear interpolation of DFs = piecewise-constant instantaneous forwards, which keeps the
Hull-White fit phi(t) well defined and makes P(0,t) cheap to evaluate on large arrays.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class DiscountCurve:
    times: np.ndarray            # pillar times (years), strictly increasing, first > 0
    log_dfs: np.ndarray          # log discount factors at pillars
    name: str = "curve"

    @staticmethod
    def from_zero_rates(times, zeros, name="curve") -> "DiscountCurve":
        t = np.asarray(times, float)
        z = np.asarray(zeros, float)
        return DiscountCurve(t, -z * t, name)

    def _lndf(self, t):
        t = np.asarray(t, float)
        tp = np.concatenate([[0.0], self.times])
        lp = np.concatenate([[0.0], self.log_dfs])
        out = np.interp(t, tp, lp)
        # flat-forward extrapolation beyond the last pillar
        last_fwd = -(lp[-1] - lp[-2]) / (tp[-1] - tp[-2])
        beyond = t > tp[-1]
        if np.any(beyond):
            out = np.where(beyond, lp[-1] - last_fwd * (t - tp[-1]), out)
        return out

    def df(self, t):
        return np.exp(self._lndf(t))

    def zero(self, t):
        t = np.maximum(np.asarray(t, float), 1e-8)
        return -self._lndf(t) / t

    def inst_forward(self, t, h: float = 1e-5):
        t = np.asarray(t, float)
        return -(self._lndf(t + h) - self._lndf(np.maximum(t - h, 0.0))) / (t + h - np.maximum(t - h, 0.0))

    def fwd_rate(self, t1, t2):
        """Simple-compounded forward rate between t1 and t2."""
        return (self.df(t1) / self.df(t2) - 1.0) / (np.asarray(t2) - np.asarray(t1))

    def shifted(self, bp: float) -> "DiscountCurve":
        """Parallel shift of continuously-compounded zero rates."""
        return DiscountCurve(self.times, self.log_dfs - bp * 1e-4 * self.times, self.name + f"{bp:+.0f}bp")

    def annuity(self, times, accruals):
        return float(np.sum(np.asarray(accruals) * self.df(times)))

    def par_rate(self, start: float, end: float, freq: int = 1) -> float:
        times, acc = annual_schedule(start, end, freq)
        return float((self.df(start) - self.df(end)) / self.annuity(times, acc))


def annual_schedule(start: float, end: float, freq: int = 1):
    """Regular schedule generated backward from `end` (front stub if needed). Returns pay times, accruals."""
    step = 1.0 / freq
    n = max(1, int(round((end - start) / step)))
    pay = end - step * np.arange(n)[::-1]
    pay = pay[pay > start + 1e-9]
    prev = np.concatenate([[start], pay[:-1]])
    return pay, pay - prev


# ---------------------------------------------------------------- bootstrap
@dataclass
class Instrument:
    kind: str                     # "deposit" (simple zero coupon) or "ois" (annual fixed vs compounded ON)
    tenor: float                  # years
    rate: float                   # decimal
    freq: int = 1

    def implied_value(self, curve: DiscountCurve) -> float:
        """Model par rate of the instrument on `curve` (used to verify repricing)."""
        if self.kind == "deposit":
            return float((1.0 / curve.df(self.tenor) - 1.0) / self.tenor)
        return curve.par_rate(0.0, self.tenor, self.freq)


@dataclass
class BootstrapResult:
    curve: DiscountCurve
    instruments: list[Instrument]
    errors_bp: np.ndarray = field(default_factory=lambda: np.zeros(0))


def bootstrap_ois(instruments: list[Instrument], name: str = "USD-SOFR") -> BootstrapResult:
    """Sequential bootstrap: one new pillar per instrument, solved exactly with Brent."""
    insts = sorted(instruments, key=lambda i: i.tenor)
    times: list[float] = []
    lndfs: list[float] = []
    for inst in insts:
        T = inst.tenor
        if inst.kind == "deposit":
            times.append(T)
            lndfs.append(-np.log1p(inst.rate * T))
            continue

        def objective(lndf_T, inst=inst, T=T):
            c = DiscountCurve(np.array(times + [T]), np.array(lndfs + [lndf_T]), name)
            pay, acc = annual_schedule(0.0, T, inst.freq)
            return inst.rate * np.sum(acc * c.df(pay)) + c.df(T) - 1.0

        lo, hi = -T * 0.5, T * 0.5
        root = brentq(objective, lo, hi, xtol=1e-15, rtol=1e-15, maxiter=200)
        times.append(T)
        lndfs.append(root)
    curve = DiscountCurve(np.array(times), np.array(lndfs), name)
    errs = np.array([(i.implied_value(curve) - i.rate) * 1e4 for i in insts])
    return BootstrapResult(curve, insts, errs)
