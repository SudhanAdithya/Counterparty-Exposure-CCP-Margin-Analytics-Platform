"""FRED loader: parses the raw FRED extracts, writes Parquet, and hashes the data.

The raw weekly file is one line per calendar year of Friday observations; the parser rebuilds the
Friday calendar and refuses to load if any year has the wrong number of observations, so a
transcription slip cannot silently shift a series by a week.
"""
from __future__ import annotations

import hashlib
import re
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ccr.config import DATA_DIR, RAW_DIR

WEEKLY_RAW = RAW_DIR / "fred_weekly.txt"
EUR_RAW = RAW_DIR / "fred_monthly_eur.csv"
WEEKLY_PARQUET = DATA_DIR / "fred_weekly.parquet"
EUR_PARQUET = DATA_DIR / "fred_monthly_eur.parquet"
LAST_DATE = date(2026, 12, 11)


def _fridays(year: int, last: date = LAST_DATE) -> list[date]:
    d = date(year, 1, 1)
    while d.weekday() != 4:
        d += timedelta(days=1)
    out = []
    while d.year == year and d <= last:
        out.append(d)
        d += timedelta(days=7)
    return out


def parse_weekly(path: Path = WEEKLY_RAW) -> pd.DataFrame:
    series: dict[str, dict[date, float]] = {}
    current = None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.fullmatch(r"\[(\w+)\]", line)
        if m:
            current = m.group(1)
            series[current] = {}
            continue
        year_s, values_s = line.split(":", 1)
        year = int(year_s)
        tokens = [t for t in values_s.replace("|", " ").split() if t]
        fridays = _fridays(year)
        if len(tokens) != len(fridays):
            raise ValueError(f"{current} {year}: {len(tokens)} values for {len(fridays)} Fridays")
        for d, tok in zip(fridays, tokens):
            series[current][d] = np.nan if tok == "." else float(tok)
    df = pd.DataFrame(series)
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    return df.sort_index()


def parse_eur(path: Path = EUR_RAW) -> pd.DataFrame:
    df = pd.read_csv(path, comment="#", parse_dates=["date"]).set_index("date")
    return df.sort_index()


def data_hash(df: pd.DataFrame) -> str:
    """Stable content hash (independent of Parquet library versions)."""
    canon = df.to_csv(float_format="%.10g", na_rep="NA").encode()
    return hashlib.sha256(canon).hexdigest()[:16]


def load_history(refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Return (weekly history, monthly EUR rates, combined data hash). Builds Parquet on first use."""
    if refresh or not WEEKLY_PARQUET.exists() or not EUR_PARQUET.exists():
        WEEKLY_PARQUET.parent.mkdir(parents=True, exist_ok=True)
        parse_weekly().to_parquet(WEEKLY_PARQUET)
        parse_eur().to_parquet(EUR_PARQUET)
    weekly = pd.read_parquet(WEEKLY_PARQUET)
    eur = pd.read_parquet(EUR_PARQUET)
    h = hashlib.sha256((data_hash(weekly) + data_hash(eur)).encode()).hexdigest()[:16]
    return weekly, eur, h
