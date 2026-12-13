"""Pricer registry: one pricer per trade type. Adding a product = one trade class + one pricer here."""
from __future__ import annotations

from typing import Protocol

import numpy as np

from ccr.marketdata.market import MarketData
from ccr.pricing.fx_forward import price_fx_paths, price_fx_t0
from ccr.pricing.irs import price_swap_paths, price_swap_t0
from ccr.pricing.schedules import FXSchedule, SwapSchedule
from ccr.scenarios.generator import ScenarioSet


class Pricer(Protocol):
    def price(self, trade, scen: ScenarioSet) -> np.ndarray: ...      # [P, T] float32
    def price_t0(self, trade, mkt: MarketData) -> float: ...


class SwapPricer:
    def price(self, trade, scen):
        return price_swap_paths(SwapSchedule.from_trade(trade, scen.market.asof), scen)

    def price_t0(self, trade, mkt):
        return price_swap_t0(SwapSchedule.from_trade(trade, mkt.asof), mkt)


class FXForwardPricer:
    def price(self, trade, scen):
        return price_fx_paths(FXSchedule.from_trade(trade, scen.market.asof), scen)

    def price_t0(self, trade, mkt):
        return price_fx_t0(FXSchedule.from_trade(trade, mkt.asof), mkt)


PRICERS: dict[str, Pricer] = {"IRSwap": SwapPricer(), "FXForward": FXForwardPricer()}


def register(trade_type: str, pricer: Pricer) -> None:
    PRICERS[trade_type] = pricer


def pricer_for(trade) -> Pricer:
    try:
        return PRICERS[trade.trade_type]
    except KeyError as e:
        raise NotImplementedError(f"no pricer registered for {trade.trade_type}") from e


def price(trade, scen: ScenarioSet) -> np.ndarray:
    return pricer_for(trade).price(trade, scen)


def price_t0(trade, mkt: MarketData) -> float:
    return pricer_for(trade).price_t0(trade, mkt)
