"""CSA collateral model with threshold, minimum transfer amount, independent amount and MPoR lag.

Variation-margin target at exposure date t_k uses the portfolio value at the lookback date
t_k - delta (the last value the bank successfully called on before the counterparty stopped posting):

    target_k = max(V(t_k - delta) - TH_cpty, 0) - max(-V(t_k - delta) - TH_bank, 0)

MTA: the VM balance only moves when |target_k - C_{k-1}| >= MTA (path-dependent, evaluated on the
exposure grid). Independent amount IA is held throughout. Exposure E = max(V(t) - C(t), 0).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ccr.domain.models import CSA
from ccr.scenarios.time_grid import TimeGrid


@dataclass
class CollateralResult:
    V: np.ndarray            # [P, Te] netting-set value on exposure dates
    C: np.ndarray            # [P, Te] collateral held (VM + IA); 0 if no CSA
    E: np.ndarray            # [P, Te] positive exposure
    V_lag: np.ndarray | None # [P, Te] value at lookback dates


def vm_target(v_lag: np.ndarray, csa: CSA) -> np.ndarray:
    return np.maximum(v_lag - csa.threshold_cpty, 0.0) - np.maximum(-v_lag - csa.threshold_bank, 0.0)


def apply_csa(V_all: np.ndarray, grid: TimeGrid, csa: CSA | None) -> CollateralResult:
    V = V_all[:, grid.exposure_idx].astype(np.float64)
    if csa is None:
        return CollateralResult(V, np.zeros_like(V), np.maximum(V, 0.0), None)
    V_lag = V_all[:, grid.lookback(csa.mpor_days)].astype(np.float64)
    target = vm_target(V_lag, csa)
    if csa.mta > 0:
        vm = np.empty_like(target)
        vm[:, 0] = target[:, 0]
        for k in range(1, target.shape[1]):
            move = np.abs(target[:, k] - vm[:, k - 1]) >= csa.mta
            vm[:, k] = np.where(move, target[:, k], vm[:, k - 1])
    else:
        vm = target
    C = vm + csa.independent_amount
    return CollateralResult(V, C, np.maximum(V - C, 0.0), V_lag)
