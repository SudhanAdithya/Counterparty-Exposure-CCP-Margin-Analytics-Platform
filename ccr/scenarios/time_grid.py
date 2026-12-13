"""Exposure time grid with margin-period-of-risk lookback dates.

Exposure dates: weekly to 3M, monthly to 2Y, quarterly to the horizon. For every exposure date t
and every MPoR delta in use, the lookback date t - delta is added to the simulation grid so that
the collateral model reads the portfolio value it would actually have called on.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from ccr.config import mpor_years


def _r(x):
    return np.round(np.asarray(x, float), 8)


@dataclass(frozen=True)
class TimeGrid:
    times: np.ndarray                 # all simulation dates (sorted, unique, starts at 0)
    exposure_idx: np.ndarray          # indices of exposure dates in `times`
    lookback_idx: dict                # mpor_days -> indices (aligned with exposure_idx) of t - delta
    horizon: float

    @property
    def exposure_times(self) -> np.ndarray:
        return self.times[self.exposure_idx]

    def lookback(self, mpor_days: int) -> np.ndarray:
        if mpor_days not in self.lookback_idx:
            raise KeyError(f"grid was not built with MPoR {mpor_days} days")
        return self.lookback_idx[mpor_days]

    def hash(self) -> str:
        return hashlib.sha256(self.times.tobytes()).hexdigest()[:12]


def exposure_dates(horizon: float) -> np.ndarray:
    weekly = np.arange(1, 14) * 7.0 / 365.0
    monthly = np.arange(3, 25) / 12.0
    quarterly = np.arange(9, int(np.ceil(horizon * 4)) + 1) / 4.0
    t = np.concatenate([[0.0], weekly, monthly, quarterly])
    return np.unique(_r(t[t <= horizon + 1e-9]))


def build_time_grid(horizon: float, mpor_days: tuple[int, ...] = (10,),
                    extra_times=()) -> TimeGrid:
    te = np.unique(np.concatenate([exposure_dates(horizon), _r(np.asarray(extra_times, float))]))
    te = te[te <= horizon + 1e-9]
    lookbacks = {m: _r(np.maximum(te - mpor_years(m), 0.0)) for m in set(mpor_days)}
    all_t = np.unique(np.concatenate([te] + list(lookbacks.values())))
    pos = {float(v): i for i, v in enumerate(all_t)}
    e_idx = np.array([pos[float(v)] for v in te], dtype=np.int64)
    lb_idx = {m: np.array([pos[float(v)] for v in lb], dtype=np.int64) for m, lb in lookbacks.items()}
    return TimeGrid(all_t, e_idx, lb_idx, float(horizon))
