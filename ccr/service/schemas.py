"""Request schemas shared by the REST API and the agent tools (one schema per tool/endpoint)."""
from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field


class SwapSpec(BaseModel):
    """A hypothetical USD SOFR swap. fixed_rate defaults to the current par rate."""
    trade_type: Literal["IRSwap"] = "IRSwap"
    tenor_years: float = Field(gt=0, le=30, description="Swap tenor in years")
    notional: float = Field(gt=0, le=5e9, description="USD notional")
    direction: Literal["payer", "receiver"] = Field(description="payer = bank pays fixed")
    fixed_rate: float | None = Field(None, ge=-0.05, le=0.25, description="decimal; default = par")
    forward_start_years: float = Field(0.0, ge=0, le=10)


class FXForwardSpec(BaseModel):
    """A hypothetical EURUSD forward. strike defaults to the current forward rate."""
    trade_type: Literal["FXForward"] = "FXForward"
    tenor_years: float = Field(gt=0, le=10)
    notional_eur: float = Field(gt=0, le=5e9)
    direction: Literal["buy_eur", "sell_eur"]
    strike: float | None = Field(None, gt=0.3, lt=3.0)


TradeSpec = Annotated[Union[SwapSpec, FXForwardSpec], Field(discriminator="trade_type")]


class GetExposureIn(BaseModel):
    netting_set_id: str | None = None
    counterparty_id: str | None = None
    metric: Literal["ee", "pfe95", "pfe99", "eee"] = "pfe99"


class AddTradeIn(BaseModel):
    netting_set_id: str | None = None
    counterparty_id: str | None = None
    trade: TradeSpec


class ShockIn(BaseModel):
    netting_set_id: str | None = None
    counterparty_id: str | None = None
    rates_bp: float = Field(0.0, ge=-500, le=500)
    fx_pct: float = Field(0.0, ge=-50, le=50)


class NettingSetIn(BaseModel):
    netting_set_id: str | None = None
    counterparty_id: str | None = None


class DriversIn(NettingSetIn):
    top: int = Field(5, ge=1, le=20)


class CounterpartyIn(BaseModel):
    counterparty_id: str


class CCPMarginIn(BaseModel):
    counterparty_id: str
    model: Literal["HS", "FHS", "APC"] = "HS"


class CCPStressIn(BaseModel):
    pass


class RunIn(BaseModel):
    asof: str = "2026-12-11"
    n_trades: int = Field(60, ge=1, le=1000)
    book_seed: int = 11
    n_paths: int = Field(10_000, ge=500, le=100_000)
    seed: int = 20261213


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
