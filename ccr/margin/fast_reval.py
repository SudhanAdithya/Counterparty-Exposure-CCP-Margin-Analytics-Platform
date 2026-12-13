"""Vectorised full revaluation for CCP initial-margin scenarios.

`bootstrap_batch` solves the same OIS bootstrap as ccr.marketdata.curves.bootstrap_ois, but for
thousands of quote vectors at once (Newton on each new pillar, vectorised over scenarios). Pillar times
and log-linear interpolation are identical, so a single row reproduces the scalar curve to ~1e-14
(checked in tests/unit/test_fast_reval.py). Portfolio values are then exact closed-form t=0 prices.
"""
from __future__ import annotations

import numpy as np

from ccr.domain.models import FXForward, IRSwap
from ccr.marketdata.curves import DiscountCurve, annual_schedule
from ccr.marketdata.market import QUOTE_COLS
from ccr.pricing.schedules import FXSchedule, SwapSchedule

PILLARS = np.array(list(QUOTE_COLS.values()))           # SOFR(ON), 3M, 2Y, 5Y, 10Y, 30Y
COLS = list(QUOTE_COLS.keys())


def _interp_weights(t: np.ndarray, pillars: np.ndarray):
    """Indices/weights for linear interpolation of lnDF on [0, pillars], with flat-forward extrapolation."""
    tp = np.concatenate([[0.0], pillars])
    t = np.asarray(t, float)
    j = np.clip(np.searchsorted(tp, t, side="right") - 1, 0, len(tp) - 2)
    w = (t - tp[j]) / (tp[j + 1] - tp[j])           # > 1 beyond the last pillar => linear extrapolation
    return j, w


def lndf_batch(L: np.ndarray, t) -> np.ndarray:
    """L: [n, k] pillar log-DFs (k = len(PILLARS)). Returns lnDF [n, len(t)]."""
    Lp = np.concatenate([np.zeros((L.shape[0], 1)), L], axis=1)
    j, w = _interp_weights(np.atleast_1d(t), PILLARS[: L.shape[1]])
    return (1 - w) * Lp[:, j] + w * Lp[:, j + 1]


def bootstrap_batch(Q: np.ndarray, iters: int = 30) -> np.ndarray:
    """Q: [n, 6] decimal quotes in QUOTE_COLS order. Returns pillar log-DFs [n, 6]."""
    Q = np.atleast_2d(Q)
    n = Q.shape[0]
    L = np.zeros((n, len(PILLARS)))
    for k, (_col, T) in enumerate(QUOTE_COLS.items()):
        if T < 1.0:                                   # deposits
            L[:, k] = -np.log1p(Q[:, k] * T)
            continue
        pay, acc = annual_schedule(0.0, T, 1)
        t_prev = PILLARS[k - 1]
        j, w = _interp_weights(pay, PILLARS[: k + 1])
        y = -Q[:, k] * T                               # initial guess
        S = Q[:, k][:, None]
        for _ in range(iters):
            L[:, k] = y
            Lp = np.concatenate([np.zeros((n, 1)), L[:, : k + 1]], axis=1)
            ln = (1 - w) * Lp[:, j] + w * Lp[:, j + 1]
            df = np.exp(ln)
            dln_dy = np.where(pay > t_prev, w, 0.0)    # only points interpolated against the new pillar
            f = (S * acc * df).sum(1) + df[:, -1] - 1.0
            fp = (S * acc * df * dln_dy).sum(1) + df[:, -1] * dln_dy[-1]
            step = f / fp
            y = y - step
            if np.max(np.abs(step)) < 1e-15:
                break
        L[:, k] = y
    return L


class PortfolioRevaluer:
    """Closed-form t=0 value of a fixed portfolio under many (curve, FX, fixing) scenarios."""

    def __init__(self, trades, asof, eur: DiscountCurve):
        self.swaps = [SwapSchedule.from_trade(t, asof) for t in trades if isinstance(t, IRSwap)]
        self.fxs = [FXSchedule.from_trade(t, asof) for t in trades if isinstance(t, FXForward)]
        self.eur = eur
        self.trade_ids = [t.trade_id for t in trades]

    def values(self, L: np.ndarray, fx_spot: np.ndarray, fixing: np.ndarray) -> np.ndarray:
        n = L.shape[0]
        v = np.zeros(n)
        for s in self.swaps:
            if s.end <= 1e-9:
                continue
            m = s.fixed_pay > 1e-9
            df_fix = np.exp(lndf_batch(L, s.fixed_pay[m]))
            fixed = s.fixed_rate * (df_fix @ s.fixed_acc[m])
            df_end = df_fix[:, -1]
            if s.start > 1e-9:
                flt = np.exp(lndf_batch(L, [s.start])[:, 0]) - df_end
            else:
                T_last = float(s.float_reset[s.float_reset <= 1e-9].max())
                flt = np.exp(-T_last * fixing) - df_end
            v += s.sign * s.notional * (flt - fixed)
        for f in self.fxs:
            if f.maturity <= 1e-9:
                continue
            p_usd = np.exp(lndf_batch(L, [f.maturity])[:, 0])
            v += f.sign * f.notional * (fx_spot * float(self.eur.df(f.maturity)) - f.strike * p_usd)
        return v
