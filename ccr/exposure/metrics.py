"""Exposure metrics: EE, PFE95/99, EEE, EPE, Effective EPE, EAD (IMM-style)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from ccr.config import ALPHA


@dataclass
class ExposureResult:
    netting_set_id: str
    times: np.ndarray
    ee: np.ndarray
    pfe95: np.ndarray
    pfe99: np.ndarray
    eee: np.ndarray
    epe: float
    eepe: float
    ead: float
    peak_pfe99: float
    peak_pfe99_time: float
    run_id: str = ""
    mtm: float = 0.0
    collateral_t0: float = 0.0
    ene: np.ndarray = field(default=None)          # expected negative exposure (for reference)
    discounted_ee: np.ndarray = field(default=None)

    def summary(self) -> dict:
        return {"netting_set_id": self.netting_set_id, "run_id": self.run_id, "mtm": self.mtm,
                "epe": self.epe, "eepe": self.eepe, "ead": self.ead,
                "peak_pfe99": self.peak_pfe99, "peak_pfe99_time": self.peak_pfe99_time}

    def profile(self, metric: str = "pfe99", tenors=(0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30)) -> list[dict]:
        arr = {"ee": self.ee, "pfe95": self.pfe95, "pfe99": self.pfe99, "eee": self.eee}[metric]
        out = []
        for T in tenors:
            if T <= self.times[-1] + 1e-9:
                out.append({"tenor_years": float(T), metric: float(np.interp(T, self.times, arr))})
        return out


def effective_ee(ee: np.ndarray) -> np.ndarray:
    return np.maximum.accumulate(ee)


def time_average(times: np.ndarray, values: np.ndarray, horizon: float) -> float:
    """sum_k values_k * dt_k over (0, min(horizon, last date)], dt_k = t_k - t_{k-1} (Basel CRE53)."""
    t = times
    dt = np.diff(t)
    v = values[1:]
    m = t[1:] <= horizon + 1e-9
    span = t[1:][m][-1] if m.any() else 0.0
    return float(np.sum(v[m] * dt[m]) / span) if span > 0 else float(values[0])


def compute_metrics(netting_set_id: str, times: np.ndarray, E: np.ndarray, maturity: float,
                    V: np.ndarray | None = None, numeraire: np.ndarray | None = None) -> ExposureResult:
    ee = E.mean(axis=0)
    pfe95 = np.quantile(E, 0.95, axis=0)
    pfe99 = np.quantile(E, 0.99, axis=0)
    eee = effective_ee(ee)
    horizon = min(1.0, max(maturity, times[1]))
    epe = time_average(times, ee, horizon)
    eepe = time_average(times, eee, horizon)
    k = int(np.argmax(pfe99))
    ene = np.minimum(V, 0).mean(axis=0) if V is not None else None
    dee = (E / numeraire).mean(axis=0) if numeraire is not None else None
    return ExposureResult(netting_set_id, times, ee, pfe95, pfe99, eee, epe, eepe, ALPHA * eepe,
                          float(pfe99[k]), float(times[k]), ene=ene, discounted_ee=dee)


def to_dict(r: ExposureResult) -> dict:
    d = asdict(r)
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
