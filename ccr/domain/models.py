"""Typed domain model: Counterparty -> NettingSet (one ISDA) -> CSA (optional) -> Trades.

Pydantic validation rejects malformed trades before any compute happens; the same schemas
double as the agent's tool-argument schemas.
"""
from __future__ import annotations

from datetime import date
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, field_validator, model_validator


class CSA(BaseModel):
    """Credit Support Annex terms, from the bank's point of view.

    threshold_cpty: exposure the counterparty may run before posting VM to the bank.
    threshold_bank: exposure the bank may run before posting VM to the counterparty.
    independent_amount: net independent collateral held by the bank (positive = received).
    """
    threshold_cpty: float = Field(0.0, ge=0)
    threshold_bank: float = Field(0.0, ge=0)
    mta: float = Field(0.0, ge=0)
    independent_amount: float = 0.0
    mpor_days: int = Field(10, ge=0, le=60)


class Counterparty(BaseModel):
    counterparty_id: str
    name: str
    rating: str = "A"


class NettingSet(BaseModel):
    netting_set_id: str
    counterparty_id: str
    csa: CSA | None = None


class Trade(BaseModel):
    trade_id: str
    netting_set_id: str
    version: int = 1
    notional: float = Field(gt=0)
    start: date
    maturity: date

    @model_validator(mode="after")
    def _check_dates(self):
        if self.maturity <= self.start:
            raise ValueError("maturity must be after start")
        return self


class IRSwap(Trade):
    """USD SOFR OIS swap. pay_fixed=True is a payer swap (long rates)."""
    trade_type: Literal["IRSwap"] = "IRSwap"
    currency: Literal["USD"] = "USD"
    fixed_rate: float = Field(ge=-0.05, le=0.25)
    pay_fixed: bool
    fixed_freq: int = Field(1, ge=1, le=12)
    float_freq: int = Field(4, ge=1, le=12)


class FXForward(Trade):
    """EURUSD forward: notional is the EUR amount; strike in USD per EUR. buy_base=True buys EUR."""
    trade_type: Literal["FXForward"] = "FXForward"
    pair: Literal["EURUSD"] = "EURUSD"
    strike: float = Field(gt=0)
    buy_base: bool

    @field_validator("strike")
    @classmethod
    def _sane_strike(cls, v):
        if not 0.3 < v < 3.0:
            raise ValueError("EURUSD strike outside sane range (0.3, 3.0)")
        return v


AnyTrade = Annotated[Union[IRSwap, FXForward], Field(discriminator="trade_type")]


class Book(BaseModel):
    counterparties: list[Counterparty]
    netting_sets: list[NettingSet]
    trades: list[AnyTrade]

    def trades_for(self, netting_set_id: str) -> list:
        return [t for t in self.trades if t.netting_set_id == netting_set_id]

    def netting_set(self, netting_set_id: str) -> NettingSet:
        for ns in self.netting_sets:
            if ns.netting_set_id == netting_set_id:
                return ns
        raise KeyError(netting_set_id)

    def netting_sets_for(self, counterparty_id: str) -> list[NettingSet]:
        return [ns for ns in self.netting_sets if ns.counterparty_id == counterparty_id]

    def counterparty(self, counterparty_id: str) -> Counterparty:
        for c in self.counterparties:
            if c.counterparty_id == counterparty_id:
                return c
        raise KeyError(counterparty_id)
