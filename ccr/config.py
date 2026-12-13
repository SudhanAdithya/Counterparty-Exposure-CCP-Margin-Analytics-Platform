"""Central configuration. Every value here is logged with each run (see engine.tracking)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RUNS_DIR = ROOT / "runs"
REPORTS_DIR = ROOT / "reports"

# Regulatory constants
ALPHA = 1.4                      # Basel alpha for EAD = alpha * EEPE and SA-CCR
SACCR_SF_IR = 0.005              # supervisory factor, interest rates
SACCR_SF_FX = 0.04               # supervisory factor, FX
SACCR_FLOOR = 0.05               # multiplier floor
BUSINESS_DAYS_PER_YEAR = 250     # SA-CCR "1 year" for margined maturity factor

# Model defaults (documented assumptions, see docs/model_documentation.md)
HW_MEAN_REVERSION = 0.03         # fixed a; sigma calibrated to a 1Yx10Y ATM normal vol proxy
CALIB_EXPIRY = 1.0
CALIB_TENOR = 10
VOL_WINDOW_WEEKS = 52            # realised-vol window for normal vol / FX vol
CORR_WINDOW_WEEKS = 156          # window for rates/FX correlation
DEFAULT_PATHS = 10_000
DEFAULT_SEED = 20261213
GRID_HORIZON_YEARS = 31.0        # fixed so that incremental runs reuse the same scenario set
DEFAULT_MPOR_DAYS = 10


def mpor_years(mpor_business_days: int) -> float:
    """Business days -> ACT/365 year fraction (5 business days = 7 calendar days)."""
    return mpor_business_days * 7.0 / 5.0 / 365.0
