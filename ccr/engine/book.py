"""Seeded synthetic trade book generator (5 counterparties, mixed CSA terms).

The book is fully determined by (seed, n_trades, market asof) so every dataset is reproducible.
Fixed rates and FX strikes are drawn around current par levels so the book has realistic
in/out-of-the-money dispersion rather than all-at-the-money trades.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
from dateutil.relativedelta import relativedelta

from ccr.domain.models import CSA, Book, Counterparty, FXForward, IRSwap, NettingSet
from ccr.marketdata.market import MarketData
from ccr.pricing.fx_forward import fx_forward_rate
from ccr.pricing.irs import par_rate
from ccr.pricing.schedules import SwapSchedule, yf

MM = 1_000_000.0

COUNTERPARTIES = [
    Counterparty(counterparty_id="CPTY_A", name="Atlas Capital Partners", rating="BBB"),
    Counterparty(counterparty_id="CPTY_B", name="Borealis Pension Fund", rating="AA"),
    Counterparty(counterparty_id="CPTY_C", name="Cobalt Industries Treasury", rating="BBB"),
    Counterparty(counterparty_id="CPTY_D", name="Delphi Asset Management", rating="A"),
    Counterparty(counterparty_id="CPTY_E", name="Equinox Bank", rating="A"),
]

NETTING_SETS = [
    NettingSet(netting_set_id="NS_A1", counterparty_id="CPTY_A",
               csa=CSA(threshold_cpty=0, threshold_bank=0, mta=0.5 * MM, independent_amount=0, mpor_days=10)),
    NettingSet(netting_set_id="NS_A2", counterparty_id="CPTY_A", csa=None),          # legacy, uncollateralised
    NettingSet(netting_set_id="NS_B", counterparty_id="CPTY_B", csa=None),           # pension fund, no CSA
    NettingSet(netting_set_id="NS_C", counterparty_id="CPTY_C",
               csa=CSA(threshold_cpty=25 * MM, threshold_bank=25 * MM, mta=1 * MM, mpor_days=10)),
    NettingSet(netting_set_id="NS_D", counterparty_id="CPTY_D",
               csa=CSA(threshold_cpty=0, threshold_bank=0, mta=0.25 * MM, independent_amount=10 * MM, mpor_days=10)),
    NettingSet(netting_set_id="NS_E", counterparty_id="CPTY_E",
               csa=CSA(threshold_cpty=0, threshold_bank=0, mta=0.5 * MM, mpor_days=20)),
]

# share of trades, probability of paying fixed, probability of buying EUR, FX share
PROFILE = {
    "NS_A1": (0.24, 0.5, 0.5, 0.30),
    "NS_A2": (0.08, 0.5, 0.5, 0.20),
    "NS_B": (0.20, 0.15, 0.15, 0.35),   # pension: receives fixed (duration hedge), sells EUR (hedges EUR assets)
    "NS_C": (0.16, 0.85, 0.7, 0.40),    # corporate: pays fixed (debt hedge), buys EUR (costs)
    "NS_D": (0.14, 0.5, 0.5, 0.30),
    "NS_E": (0.18, 0.5, 0.5, 0.25),
}

# PFE99 limits by tenor bucket, USD (credit appetite by counterparty)
LIMITS = {
    "CPTY_A": {"0-1y": 40 * MM, "1-5y": 60 * MM, "5-10y": 60 * MM, "10y+": 50 * MM},
    "CPTY_B": {"0-1y": 80 * MM, "1-5y": 150 * MM, "5-10y": 200 * MM, "10y+": 200 * MM},
    "CPTY_C": {"0-1y": 40 * MM, "1-5y": 50 * MM, "5-10y": 50 * MM, "10y+": 40 * MM},
    "CPTY_D": {"0-1y": 25 * MM, "1-5y": 30 * MM, "5-10y": 30 * MM, "10y+": 25 * MM},
    "CPTY_E": {"0-1y": 60 * MM, "1-5y": 60 * MM, "5-10y": 60 * MM, "10y+": 60 * MM},
}

TENORS = np.array([2, 3, 5, 7, 10, 15, 20, 30])
TENOR_P = np.array([0.12, 0.12, 0.2, 0.14, 0.2, 0.08, 0.07, 0.07])
SWAP_NOTIONALS = np.array([10, 25, 50, 75, 100, 150, 250]) * MM
FX_NOTIONALS = np.array([5, 10, 25, 50, 100]) * MM
FX_TENORS_M = np.array([3, 6, 9, 12, 18, 24, 36])


def _swap(rng, i, ns, asof: date, mkt: MarketData, p_pay: float, max_years: float, tag: str) -> IRSwap:
    tenor = int(rng.choice(TENORS, p=TENOR_P))
    tenor = min(tenor, int(max_years))
    u = rng.random()
    if u < 0.2:   # seasoned
        start = asof - timedelta(days=int(rng.integers(30, 3 * 365)))
        maturity = start + relativedelta(years=tenor)
        if maturity <= asof + timedelta(days=60):
            maturity = asof + relativedelta(years=1)
            start = maturity - relativedelta(years=max(1, tenor // 2))
    elif u < 0.3:  # forward starting
        start = asof + relativedelta(months=int(rng.choice([3, 6, 12])))
        maturity = start + relativedelta(years=tenor)
    else:
        start = asof
        maturity = asof + relativedelta(years=tenor)
    probe = IRSwap(trade_id="probe", netting_set_id=ns, notional=1.0, start=start, maturity=maturity,
                   fixed_rate=0.0, pay_fixed=True)
    par = par_rate(SwapSchedule.from_trade(probe, asof), mkt)
    k = round(float(par + rng.normal(0, 0.005)), 5)
    return IRSwap(trade_id=f"{tag}-{i:04d}", netting_set_id=ns, notional=float(rng.choice(SWAP_NOTIONALS)),
                  start=start, maturity=maturity, fixed_rate=k, pay_fixed=bool(rng.random() < p_pay))


def _fxfwd(rng, i, ns, asof: date, mkt: MarketData, p_buy: float, tag: str) -> FXForward:
    months = int(rng.choice(FX_TENORS_M))
    maturity = asof + relativedelta(months=months)
    fwd = fx_forward_rate(yf(maturity, asof), mkt)
    strike = round(float(fwd * (1 + rng.normal(0, 0.03))), 4)
    return FXForward(trade_id=f"{tag}-{i:04d}", netting_set_id=ns, notional=float(rng.choice(FX_NOTIONALS)),
                     start=asof, maturity=maturity, strike=strike, buy_base=bool(rng.random() < p_buy))


def generate_book(mkt: MarketData, n_trades: int = 60, seed: int = 11, max_years: float = 30.0,
                  tag: str | None = None, profile: dict | None = None) -> Book:
    rng = np.random.default_rng(seed)
    tag = tag or f"T{seed}"
    profile = profile or PROFILE
    ns_ids = list(profile)
    shares = np.array([profile[n][0] for n in ns_ids])
    shares = shares / shares.sum()
    trades = []
    for i in range(n_trades):
        ns = ns_ids[int(rng.choice(len(ns_ids), p=shares))]
        _, p_pay, p_buy, fx_share = profile[ns]
        if rng.random() < fx_share:
            trades.append(_fxfwd(rng, i, ns, mkt.asof, mkt, p_buy, tag))
        else:
            trades.append(_swap(rng, i, ns, mkt.asof, mkt, p_pay, max_years, tag))
    # every netting set gets at least one trade
    present = {t.netting_set_id for t in trades}
    for j, ns in enumerate(n for n in ns_ids if n not in present):
        trades.append(_swap(rng, n_trades + j, ns, mkt.asof, mkt, profile[ns][1], max_years, tag))
    return Book(counterparties=COUNTERPARTIES, netting_sets=NETTING_SETS, trades=trades)


DIRECTIONAL_PROFILE = {   # stress dataset: one-way books, so collateral and netting matter much more
    "NS_A1": (0.2, 1.0, 1.0, 0.3), "NS_A2": (0.1, 1.0, 1.0, 0.3), "NS_B": (0.2, 0.0, 0.0, 0.3),
    "NS_C": (0.2, 1.0, 1.0, 0.3), "NS_D": (0.15, 0.0, 1.0, 0.3), "NS_E": (0.15, 1.0, 0.0, 0.3),
}
