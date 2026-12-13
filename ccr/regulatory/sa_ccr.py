"""SA-CCR (BCBS 279 / Basel Framework CRE52) for interest-rate and FX derivatives.

A pure function of trades and CSA terms; no simulation.

    EAD = alpha * (RC + multiplier * AddOn_aggregate)
    RC_unmargined = max(V - C, 0)
    RC_margined   = max(V - C, TH + MTA - NICA, 0)
    multiplier    = min(1, floor + (1 - floor) * exp((V - C) / (2 (1 - floor) AddOn)))
IR:  adjusted notional d = N * SD,  SD = (exp(-0.05 S) - exp(-0.05 E)) / 0.05, buckets by E (<1y, 1-5y, >5y),
     EffNot = sqrt(D1^2 + D2^2 + D3^2 + 1.4 D1 D2 + 1.4 D2 D3 + 0.6 D1 D3), AddOn = 0.5% * EffNot per currency.
FX:  one hedging set per currency pair, d = foreign-leg notional in USD, AddOn = 4% * |sum delta d MF|.
MF:  unmargined sqrt(min(M, 1y)/1y) (M floored at 10 business days); margined 1.5 sqrt(MPoR / 250 days).
The EAD of a margined netting set is capped at the EAD of the same set computed as unmargined (CRE52.2).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ccr import config
from ccr.domain.models import CSA, FXForward, IRSwap
from ccr.marketdata.market import MarketData
from ccr.pricing.registry import price_t0
from ccr.pricing.schedules import yf

MIN_M = 10.0 / config.BUSINESS_DAYS_PER_YEAR


@dataclass
class SACCRTrade:
    trade_id: str
    asset_class: str          # "IR" | "FX"
    hedging_set: str          # currency (IR) or pair (FX)
    notional: float           # IR: trade notional; FX: foreign leg converted to domestic currency
    start: float              # S (years), IR only
    end: float                # E (years)
    maturity: float           # M (years)
    delta: float
    mtm: float = 0.0


def supervisory_duration(S: float, E: float) -> float:
    S, E = max(S, 0.0), max(E, MIN_M)
    return (np.exp(-0.05 * S) - np.exp(-0.05 * E)) / 0.05


def maturity_factor(M: float, margined: bool, mpor_days: int = 10) -> float:
    if margined:
        return 1.5 * np.sqrt(mpor_days / config.BUSINESS_DAYS_PER_YEAR)
    return float(np.sqrt(min(max(M, MIN_M), 1.0)))


def ir_bucket(E: float) -> int:
    return 1 if E < 1.0 else (2 if E <= 5.0 else 3)


def adjusted_notional(t: SACCRTrade) -> float:
    if t.asset_class == "IR":
        return t.notional * supervisory_duration(t.start, t.end)
    return t.notional


def addon_ir(trades: list[SACCRTrade], margined: bool, mpor_days: int) -> dict:
    by_ccy: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(3))
    for t in trades:
        mf = maturity_factor(t.maturity, margined, mpor_days)
        by_ccy[t.hedging_set][ir_bucket(t.end) - 1] += t.delta * adjusted_notional(t) * mf
    detail, total = {}, 0.0
    for ccy, (d1, d2, d3) in by_ccy.items():
        eff = np.sqrt(max(d1 * d1 + d2 * d2 + d3 * d3 + 1.4 * d1 * d2 + 1.4 * d2 * d3 + 0.6 * d1 * d3, 0.0))
        addon = config.SACCR_SF_IR * eff
        detail[ccy] = {"D1": float(d1), "D2": float(d2), "D3": float(d3),
                       "effective_notional": float(eff), "addon": float(addon)}
        total += addon
    return {"addon": float(total), "hedging_sets": detail}


def addon_fx(trades: list[SACCRTrade], margined: bool, mpor_days: int) -> dict:
    by_pair: dict[str, float] = defaultdict(float)
    for t in trades:
        by_pair[t.hedging_set] += t.delta * adjusted_notional(t) * maturity_factor(t.maturity, margined, mpor_days)
    detail = {p: {"effective_notional": float(abs(v)), "addon": float(config.SACCR_SF_FX * abs(v))}
              for p, v in by_pair.items()}
    return {"addon": float(sum(d["addon"] for d in detail.values())), "hedging_sets": detail}


def multiplier(v_minus_c: float, addon: float) -> float:
    if addon <= 0:
        return 1.0
    f = config.SACCR_FLOOR
    return float(min(1.0, f + (1 - f) * np.exp(min(v_minus_c / (2 * (1 - f) * addon), 50.0))))


def sa_ccr_ead(trades: list[SACCRTrade], collateral: float = 0.0, csa: CSA | None = None,
               alpha: float = config.ALPHA, cap_margined: bool = True) -> dict:
    """Full SA-CCR calculation. `collateral` = C (net VM + independent collateral held, haircut)."""
    V = float(sum(t.mtm for t in trades))
    C = float(collateral)

    def _ead(margined: bool):
        mpor = csa.mpor_days if (csa is not None and margined) else 10
        ir = addon_ir([t for t in trades if t.asset_class == "IR"], margined, mpor)
        fx = addon_fx([t for t in trades if t.asset_class == "FX"], margined, mpor)
        addon = ir["addon"] + fx["addon"]
        if margined:
            rc = max(V - C, csa.threshold_cpty + csa.mta - csa.independent_amount, 0.0)
        else:
            rc = max(V - C, 0.0)
        mult = multiplier(V - C, addon)
        pfe = mult * addon
        return {"V": V, "C": C, "RC": rc, "addon_ir": ir, "addon_fx": fx, "addon": addon,
                "multiplier": mult, "PFE": pfe, "EAD": alpha * (rc + pfe), "margined": margined}

    if csa is None:
        return _ead(False)
    m, u = _ead(True), _ead(False)
    out = dict(m)
    out["EAD_unmargined"] = u["EAD"]
    out["EAD_uncapped"] = m["EAD"]
    if cap_margined and u["EAD"] < m["EAD"]:
        out["EAD"] = u["EAD"]
        out["cap_applied"] = True
    else:
        out["cap_applied"] = False
    return out


def to_saccr_trades(trades, mkt: MarketData) -> list[SACCRTrade]:
    out = []
    for t in trades:
        mtm = price_t0(t, mkt)
        E = yf(t.maturity, mkt.asof)
        if isinstance(t, IRSwap):
            out.append(SACCRTrade(t.trade_id, "IR", t.currency, t.notional, max(yf(t.start, mkt.asof), 0.0),
                                  E, E, 1.0 if t.pay_fixed else -1.0, mtm))
        elif isinstance(t, FXForward):
            out.append(SACCRTrade(t.trade_id, "FX", t.pair, t.notional * mkt.fx_spot, 0.0, E, E,
                                  1.0 if t.buy_base else -1.0, mtm))
        else:
            raise NotImplementedError(type(t))
    return out


def collateral_held_t0(V: float, csa: CSA | None) -> float:
    """VM fully called on today's MTM (no lag at t0) plus the independent amount."""
    if csa is None:
        return 0.0
    vm = max(V - csa.threshold_cpty, 0.0) - max(-V - csa.threshold_bank, 0.0)
    if abs(vm) < csa.mta:
        vm = 0.0
    return vm + csa.independent_amount


def sa_ccr_for_netting_set(trades, csa: CSA | None, mkt: MarketData) -> dict:
    st = to_saccr_trades(trades, mkt)
    V = sum(t.mtm for t in st)
    return sa_ccr_ead(st, collateral_held_t0(V, csa), csa)
