"""Historical estimation of the rates/FX correlation and vols from weekly FRED changes."""
from __future__ import annotations

import numpy as np
import pandas as pd


def weekly_changes(hist: pd.DataFrame, asof, window: int) -> pd.DataFrame:
    h = hist.loc[:pd.Timestamp(asof)].ffill()
    out = pd.DataFrame({
        "d5y": h["DGS5"].diff() / 100.0,             # absolute change in decimal
        "d10y": h["DGS10"].diff() / 100.0,
        "dlnfx": np.log(h["DEXUSEU"]).diff(),
    }).dropna()
    return out.iloc[-window:]


def realised_normal_vol(hist: pd.DataFrame, asof, window: int, col: str = "d10y") -> float:
    """Annualised normal (bp-type) vol of weekly yield changes, in decimal."""
    ch = weekly_changes(hist, asof, window)
    return float(ch[col].std(ddof=1) * np.sqrt(52.0))


def realised_fx_vol(hist: pd.DataFrame, asof, window: int) -> float:
    ch = weekly_changes(hist, asof, window)
    return float(ch["dlnfx"].std(ddof=1) * np.sqrt(52.0))


def rates_fx_correlation(hist: pd.DataFrame, asof, window: int) -> float:
    ch = weekly_changes(hist, asof, window)
    rho = float(np.corrcoef(ch["d5y"], ch["dlnfx"])[0, 1])
    return float(np.clip(rho, -0.95, 0.95))


def cholesky_2x2(rho: float) -> np.ndarray:
    """Cholesky factor of [[1, rho], [rho, 1]] (used for documentation / tests)."""
    return np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))


def nearest_psd(c: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    w, v = np.linalg.eigh((c + c.T) / 2)
    w = np.clip(w, eps, None)
    out = v @ np.diag(w) @ v.T
    d = np.sqrt(np.diag(out))
    return out / np.outer(d, d)
