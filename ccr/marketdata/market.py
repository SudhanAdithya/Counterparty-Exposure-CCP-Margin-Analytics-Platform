"""MarketData snapshot: curves, FX spot, calibrated model parameters, and the data hash.

Curve construction (documented simplifications, see docs/model_documentation.md):
  * USD SOFR discount/projection curve (single curve) bootstrapped from
      SOFR overnight (deposit), 3M T-bill (deposit), and 2Y/5Y/10Y/30Y Treasury CMT yields used as
      annual-pay SOFR OIS par rates (Treasury proxy for SOFR swaps; FRED has no OIS swap rates).
  * EUR discount curve: deterministic, zero rates from ESTR (short end) and the euro-area 10Y yield.
  * Hull-White: a fixed at 0.03; sigma calibrated so the 1Yx10Y ATM payer swaption matches a normal
    vol equal to the 52-week realised normal vol of the 10Y yield (proxy for implied vol).
  * FX vol: 52-week realised vol of weekly EURUSD log returns.
  * Rates/FX correlation: 156-week correlation of weekly 5Y yield changes and EURUSD log returns.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date

import pandas as pd

from ccr import config
from ccr.marketdata.curves import DiscountCurve, Instrument, bootstrap_ois
from ccr.marketdata.fred_loader import load_history
from ccr.models.correlation import rates_fx_correlation, realised_fx_vol, realised_normal_vol
from ccr.models.hull_white import HullWhite, calibrate_sigma

SNAPSHOTS = {
    "2021-06-25": "Low-rate regime: SOFR ~5bp, steep curve, quiet FX",
    "2023-07-07": "Inverted curve at the peak of the hiking cycle, high rate vol",
    "2026-12-11": "Latest FRED data: upward-sloping curve, rates selling off",
}

QUOTE_COLS = {"SOFR": 1.0 / 365.0, "DGS3MO": 0.25, "DGS2": 2.0, "DGS5": 5.0, "DGS10": 10.0, "DGS30": 30.0}


def instruments_from_quotes(quotes: dict[str, float]) -> list[Instrument]:
    out = []
    for col, tenor in QUOTE_COLS.items():
        kind = "deposit" if tenor < 1.0 else "ois"
        out.append(Instrument(kind, tenor, quotes[col]))
    return out


def eur_curve(estr: float, ea10y: float) -> DiscountCurve:
    return DiscountCurve.from_zero_rates([0.25, 1.0, 10.0, 30.0], [estr, estr, ea10y, ea10y], "EUR-ESTR")


@dataclass(frozen=True)
class MarketData:
    asof: date
    label: str
    quotes: dict                 # decimal par quotes used for the USD bootstrap
    usd: DiscountCurve
    eur: DiscountCurve
    fx_spot: float
    hw: HullWhite
    fx_vol: float
    rho: float
    sofr_fixing: float
    normal_vol: float
    data_hash: str
    eur_inputs: tuple = (0.0, 0.0)
    bootstrap_errors_bp: tuple = field(default=())

    @property
    def instruments(self) -> list[Instrument]:
        return instruments_from_quotes(self.quotes)

    def params(self) -> dict:
        return {"asof": str(self.asof), "a": self.hw.a, "sigma": round(self.hw.sigma, 10),
                "fx_vol": round(self.fx_vol, 10), "rho": round(self.rho, 10), "fx_spot": self.fx_spot,
                "normal_vol": round(self.normal_vol, 10), "quotes": self.quotes, "eur": self.eur_inputs}

    def shocked(self, rates_bp: float = 0.0, fx_pct: float = 0.0) -> "MarketData":
        """Parallel shift of USD zero rates and a relative EURUSD spot move. Vol parameters unchanged."""
        usd = self.usd.shifted(rates_bp) if rates_bp else self.usd
        return replace(self, usd=usd, hw=HullWhite(self.hw.a, self.hw.sigma, usd),
                       fx_spot=self.fx_spot * (1.0 + fx_pct / 100.0),
                       sofr_fixing=self.sofr_fixing + rates_bp * 1e-4,
                       label=f"{self.label} [shock {rates_bp:+.0f}bp, FX {fx_pct:+.1f}%]")

    def with_quotes(self, quotes: dict, fx_spot: float | None = None) -> "MarketData":
        """Rebuild curves from new par quotes (used for historical full revaluation)."""
        res = bootstrap_ois(instruments_from_quotes(quotes))
        return replace(self, quotes=dict(quotes), usd=res.curve,
                       hw=HullWhite(self.hw.a, self.hw.sigma, res.curve),
                       fx_spot=self.fx_spot if fx_spot is None else fx_spot,
                       sofr_fixing=quotes["SOFR"])


def _row_asof(df: pd.DataFrame, asof) -> pd.Series:
    return df.loc[:pd.Timestamp(asof)].ffill().iloc[-1]


def build_market(asof: str | date = "2026-12-11", label: str | None = None,
                 normal_vol: float | None = None, fx_vol: float | None = None,
                 rho: float | None = None, a: float = config.HW_MEAN_REVERSION) -> MarketData:
    weekly, eur, dhash = load_history()
    asof = pd.Timestamp(asof).date()
    row = _row_asof(weekly, asof)
    quotes = {c: float(row[c]) / 100.0 for c in QUOTE_COLS}
    boot = bootstrap_ois(instruments_from_quotes(quotes))
    erow = _row_asof(eur, asof)
    estr, ea10 = float(erow["ESTR"]) / 100.0, float(erow["EA10Y"]) / 100.0
    nv = normal_vol if normal_vol is not None else realised_normal_vol(weekly, asof, config.VOL_WINDOW_WEEKS)
    fxv = fx_vol if fx_vol is not None else realised_fx_vol(weekly, asof, config.VOL_WINDOW_WEEKS)
    rh = rho if rho is not None else rates_fx_correlation(weekly, asof, config.CORR_WINDOW_WEEKS)
    sigma = calibrate_sigma(boot.curve, a, nv, config.CALIB_EXPIRY, config.CALIB_TENOR)
    return MarketData(
        asof=asof, label=label or SNAPSHOTS.get(str(asof), str(asof)), quotes=quotes,
        usd=boot.curve, eur=eur_curve(estr, ea10), fx_spot=float(row["DEXUSEU"]),
        hw=HullWhite(a, sigma, boot.curve), fx_vol=fxv, rho=rh, sofr_fixing=quotes["SOFR"],
        normal_vol=nv, data_hash=dhash, eur_inputs=(estr, ea10),
        bootstrap_errors_bp=tuple(float(e) for e in boot.errors_bp))
