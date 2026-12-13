"""Agent tools: each is a Pydantic input schema wrapping one RiskService method (= one REST endpoint)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel

from ccr.service.schemas import (
    AddTradeIn,
    CCPMarginIn,
    CCPStressIn,
    CounterpartyIn,
    DriversIn,
    GetExposureIn,
    NettingSetIn,
    ShockIn,
)

DEFINITIONS = {"pfe_quantiles_pct": [95, 99], "ead_alpha": 1.4, "im_confidence_pct": 99,
               "eepe_horizon_years": 1}


@dataclass
class Tool:
    name: str
    schema: type[BaseModel]
    description: str
    fn: Callable


def _get_exposure(svc, a: GetExposureIn):
    return svc.get_exposure(a.netting_set_id, a.counterparty_id, a.metric)


def _add_trade(svc, a: AddTradeIn):
    return svc.add_hypothetical_trade(a.trade, a.netting_set_id, a.counterparty_id)


def _shock(svc, a: ShockIn):
    return svc.apply_shock(a.netting_set_id, a.counterparty_id, a.rates_bp, a.fx_pct)


def _saccr(svc, a: NettingSetIn):
    return svc.compare_sa_ccr(a.netting_set_id, a.counterparty_id)


def _drivers(svc, a: DriversIn):
    return svc.explain_drivers(a.netting_set_id, a.counterparty_id, a.top)


def _limits(svc, a: CounterpartyIn):
    return svc.check_limits(a.counterparty_id)


def _ccp(svc, a: CCPMarginIn):
    return svc.get_ccp_margin(a.counterparty_id, a.model)


def _stress(svc, a: CCPStressIn):
    return svc.run_ccp_stress()


TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("get_exposure", GetExposureIn,
         "EE/PFE profile, EPE, Effective EPE and EAD for a netting set (or all netting sets of a counterparty).",
         _get_exposure),
    Tool("add_hypothetical_trade", AddTradeIn,
         "Pre-deal check: before/after exposure metrics and incremental EAD for a hypothetical swap or FX forward.",
         _add_trade),
    Tool("apply_shock", ShockIn, "Re-run exposure for a netting set under a parallel rates shock (bp) and/or EURUSD move (%).",
         _shock),
    Tool("compare_sa_ccr", NettingSetIn, "IMM-style EAD versus SA-CCR EAD with SA-CCR components.", _saccr),
    Tool("explain_drivers", DriversIn, "Per-trade Euler contributions to EPE, top N trades.", _drivers),
    Tool("check_limits", CounterpartyIn, "Counterparty PFE99 versus limits by tenor bucket, with breaches.", _limits),
    Tool("get_ccp_margin", CCPMarginIn,
         "CCP initial margin (HS / FHS / APC, 99%, 1-week MPoR) and IM adequacy backtest with margin breaches.", _ccp),
    Tool("run_ccp_stress", CCPStressIn, "CCP stress test across all members: stress losses, uncovered losses, Cover-1/Cover-2.",
         _stress),
]}


def call_tool(svc, name: str, args: dict) -> dict:
    tool = TOOLS[name]
    parsed = tool.schema.model_validate(args)          # validation happens before any compute
    out = tool.fn(svc, parsed)
    out["definitions"] = DEFINITIONS
    return out


def anthropic_tool_specs() -> list[dict]:
    return [{"name": t.name, "description": t.description, "input_schema": t.schema.model_json_schema()}
            for t in TOOLS.values()]
