"""Euler allocation of exposure to trades.

Uncollateralised: EE(t) = E[max(V,0)] is homogeneous of degree one in trade scalings, so
    c_i(t) = E[V_i(t) 1{V(t) > 0}]   and   sum_i c_i(t) = EE(t)   exactly.

Collateralised: E = max(V(t) - C(t), 0) with C a function of V(t - delta). The gradient w.r.t. a scaling
of trade i is
    c_i(t) = E[(V_i(t) - dC/dlambda_i) 1{E > 0}],  dC/dlambda_i = V_i(t-delta) (1{V_lag > TH_c} + 1{V_lag < -TH_b})
Thresholds, MTA and IA are not homogeneous, so the contributions do not sum to EE exactly; the
remainder is reported as a separate 'CSA terms' line rather than spread across trades.
Contributions are reported on the Effective-EPE basis (time-average over the first year).
"""
from __future__ import annotations

import numpy as np

from ccr.domain.models import CSA
from ccr.exposure.metrics import time_average
from ccr.scenarios.time_grid import TimeGrid


def euler_contributions(trade_cubes: dict[str, np.ndarray], grid: TimeGrid, csa: CSA | None,
                        E: np.ndarray, V_lag: np.ndarray | None, maturity: float) -> dict:
    te = grid.exposure_times
    horizon = min(1.0, max(maturity, te[1]))
    pos = E > 0
    contrib = {}
    if csa is not None:
        lb = grid.lookback(csa.mpor_days)
        in_call = (V_lag > csa.threshold_cpty) | (V_lag < -csa.threshold_bank)
    for tid, cube in trade_cubes.items():
        vi = cube[:, grid.exposure_idx].astype(np.float64)
        if csa is None:
            c_t = np.where(pos, vi, 0.0).mean(axis=0)
        else:
            vi_lag = cube[:, lb].astype(np.float64)
            c_t = np.where(pos, vi - vi_lag * in_call, 0.0).mean(axis=0)
        contrib[tid] = time_average(te, c_t, horizon)
    total_epe = time_average(te, E.mean(axis=0), horizon)
    residual = total_epe - sum(contrib.values())
    ranked = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))
    return {"epe": total_epe, "contributions": dict(ranked), "csa_residual": residual,
            "basis": "EPE (time-averaged EE over the first year)"}
