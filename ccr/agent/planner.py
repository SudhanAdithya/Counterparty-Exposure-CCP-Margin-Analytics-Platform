"""Planners turn a question into tool calls. They never produce numbers.

RuleBasedPlanner  - deterministic, offline, the default (and what CI evaluates).
LLMPlanner        - optional: any Anthropic model via tool use (provider set in config/env). Its tool
                    arguments go through the same Pydantic validation, and its final answer goes through
                    the same grounding post-check; if the check fails the template composer is used.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    name: str
    args: dict


@dataclass
class Plan:
    calls: list[ToolCall] = field(default_factory=list)
    refusal: str | None = None
    notes: list[str] = field(default_factory=list)


NAMES = {"atlas": "A", "borealis": "B", "cobalt": "C", "delphi": "D", "equinox": "E"}
OUT_OF_SCOPE = ("weather", "stock price", "poem", "recipe", "joke", "bitcoin", "football", "election",
                "capital of", "translate", "who won", "song", "movie")
NUM = r"(\d+(?:\.\d+)?)"


def _cpty(q: str) -> str | None:
    ql = q.lower()
    for name, letter in NAMES.items():
        if name in ql:
            return f"CPTY_{letter}"
    m = (re.search(r"\b(?:counterparty|cpty|member|client)[\s_]*([a-e])\b", ql)
         or re.search(r"\bcpty_([a-e])\b", ql))
    if m:
        return f"CPTY_{m.group(1).upper()}"
    return None


def _netting_set(q: str) -> str | None:
    m = re.search(r"\bns[_\s]?([a-e]\d?)\b", q.lower()) or re.search(r"netting set\s+([a-e]\d?)\b", q.lower())
    return f"NS_{m.group(1).upper()}" if m else None


def _amount(text: str) -> float | None:
    m = re.search(r"(?:\$|usd\s*|eur\s*|€)?" + NUM + r"\s*(bn|billion|mm|mn|million|m|k|thousand)\b", text.lower())
    if not m:
        return None
    mult = {"bn": 1e9, "billion": 1e9, "mm": 1e6, "mn": 1e6, "million": 1e6, "m": 1e6, "k": 1e3, "thousand": 1e3}
    return float(m.group(1)) * mult[m.group(2)]


def _tenor_years(text: str) -> float | None:
    t = text.lower()
    m = re.search(NUM + r"\s*-?\s*(?:y|yr|yrs|year|years)\b", t)
    if m:
        return float(m.group(1))
    m = re.search(NUM + r"\s*-?\s*(?:m|mo|month|months)\b(?!m)", t)
    if m and not re.search(NUM + r"\s*(?:mm|m)\s*(?:eur|usd|notional)", t):
        return float(m.group(1)) / 12.0
    return None


def _months_tenor(text: str) -> float | None:
    m = re.search(NUM + r"\s*-?\s*(?:mo|month|months)\b", text.lower())
    return float(m.group(1)) / 12.0 if m else None


def _rate_shock(q: str) -> float:
    ql = q.lower()
    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*(?:bp|bps|basis points?)", ql)
    if not m:
        m2 = re.search(r"rates?\s+(?:up|down|higher|lower|rise|fall|drop)\s+(?:by\s+)?" + NUM + r"\s*%", ql)
        if not m2:
            return 0.0
        v = float(m2.group(1)) * 100
        return -v if re.search(r"rates?\s+(?:down|lower|fall|drop)", ql) else v
    v = float(m.group(1))
    if m.group(1).startswith(("+", "-")):
        return v
    window = ql[max(0, m.start() - 40): m.end() + 25]
    if re.search(r"\b(down|lower|fall|falls|drop|drops|decrease|cut|rally)\b", window):
        return -abs(v)
    return abs(v)


def _fx_shock(q: str) -> float:
    ql = q.lower()
    pat_ccy = r"(?:eur(?:usd)?|euro)"
    m = re.search(pat_ccy + r"\s+(?:\w+\s+){0,2}?(up|down|rises?|falls?|weakens?|strengthens?|appreciates?|depreciates?|drops?|rallies)\s+(?:by\s+)?" + r"([+-]?\d+(?:\.\d+)?)\s*%", ql)
    if m:
        v = abs(float(m.group(2)))
        return -v if re.match(r"(down|falls?|weakens?|depreciates?|drops?)", m.group(1)) else v
    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*%\s*(?:move\s+in\s+|shock\s+to\s+|change\s+in\s+)?" + pat_ccy +
                  r"\s*(depreciation|appreciation|fall|drop|move|shock|rise)?", ql)
    if m:
        v = float(m.group(1))
        if m.group(2) in ("depreciation", "fall", "drop"):
            return -abs(v)
        return v
    return 0.0


def _trade_spec(q: str) -> dict | None:
    ql = q.lower()
    is_fx = bool(re.search(r"\b(fx|eurusd|eur/usd|euro)\b.*\bforward\b|\bforward\b.*\b(eur|euro)\b|\b(buy|sell|buying|selling)\s+(eur|euro)", ql))
    is_swap = bool(re.search(r"\bswap\b|\bpayer\b|\breceiver\b|pay(ing)?\s+fixed|receiv(e|ing)\s+fixed|\birs\b", ql))
    if is_fx:
        tenor = _months_tenor(ql) or _tenor_years(ql) or 1.0
        notional = _amount(ql) or 10e6
        direction = "sell_eur" if re.search(r"\b(sell|selling|short)\s+(eur|euro)", ql) else "buy_eur"
        spec = {"trade_type": "FXForward", "tenor_years": round(tenor, 6), "notional_eur": notional,
                "direction": direction}
        m = re.search(r"strike\s+(?:of\s+)?" + NUM, ql)
        if m:
            spec["strike"] = float(m.group(1))
        return spec
    if is_swap:
        tenor = _tenor_years(ql) or 10.0
        notional = _amount(ql) or 10e6
        direction = "receiver" if re.search(r"receiver|receiv(e|ing)\s+fixed", ql) else "payer"
        spec = {"trade_type": "IRSwap", "tenor_years": tenor, "notional": notional, "direction": direction}
        m = re.search(r"(?:fixed\s+rate\s+(?:of\s+)?|\bat\s+)" + NUM + r"\s*%", ql)
        if m:
            spec["fixed_rate"] = float(m.group(1)) / 100.0
        return spec
    return None


def _metric(q: str) -> str:
    ql = q.lower()
    if re.search(r"\b95\s*%|pfe\s*95|95th", ql):
        return "pfe95"
    if re.search(r"effective ee\b|\beee\b", ql):
        return "eee"
    if re.search(r"\bexpected exposure\b|\bee\b(?! ?pe)", ql) and "pfe" not in ql:
        return "ee"
    return "pfe99"


class RuleBasedPlanner:
    name = "rule_based"

    def plan(self, question: str) -> Plan:
        q = question.strip()
        ql = q.lower()
        if any(w in ql for w in OUT_OF_SCOPE):
            return Plan(refusal="out_of_scope")
        cp, ns = _cpty(q), _netting_set(q)
        target = {"netting_set_id": ns} if ns else ({"counterparty_id": cp} if cp else {})
        calls: list[ToolCall] = []

        ccp_stress = re.search(r"cover[- ]?[12]\b|default fund|ccp stress|stress test (?:the |all )?(?:ccp|members)|all (?:clearing )?members", ql)
        ccp = re.search(r"\bccp\b|initial margin|\bim\b|clearing|margin adequacy|backtest|margin breach|haircut", ql)
        trade = _trade_spec(q) if re.search(r"\b(add|adding|new|book|booking|hypothetical|what if|what happens|pre-?deal|incremental|trade|execute|do a)\b", ql) else None
        r_bp, fx_pct = _rate_shock(q), _fx_shock(q)
        shock = (r_bp != 0 or fx_pct != 0) and re.search(r"shock|stress|scenario|move|rates?\s+(?:up|down|rise|fall)|parallel|bp|%|weakens|strengthens|depreciat|appreciat|rally|sell-?off", ql)

        if ccp_stress:
            calls.append(ToolCall("run_ccp_stress", {}))
            return Plan(calls)
        if ccp and not trade:
            if not cp:
                return Plan(refusal="need_counterparty")
            model = "FHS" if re.search(r"filtered|\bfhs\b", ql) else ("APC" if re.search(r"\bapc\b|anti-?procyclic", ql) else "HS")
            calls.append(ToolCall("get_ccp_margin", {"counterparty_id": cp, "model": model}))
            return Plan(calls)
        if not target:
            return Plan(refusal="need_counterparty" if re.search(r"exposure|pfe|ead|limit|sa-?ccr|driver|swap|forward|shock", ql)
                        else "out_of_scope")
        if trade:
            calls.append(ToolCall("add_hypothetical_trade", {**target, "trade": trade}))
            if re.search(r"limit", ql) and cp:
                calls.append(ToolCall("check_limits", {"counterparty_id": cp}))
            return Plan(calls, notes=["follow_up_limits_if_pfe_rises"])
        if shock:
            calls.append(ToolCall("apply_shock", {**target, "rates_bp": r_bp, "fx_pct": fx_pct}))
            return Plan(calls)
        if re.search(r"sa-?ccr|standardi[sz]ed approach|regulatory ead|regulatory exposure|\bimm\b", ql):
            calls.append(ToolCall("compare_sa_ccr", target))
        if re.search(r"driver|drives|driving|contribut|which trades|biggest trades|top \d+ trades|euler|largest trades|explain", ql):
            m = re.search(r"top\s+(\d+)", ql)
            calls.append(ToolCall("explain_drivers", {**target, "top": int(m.group(1)) if m else 5}))
        if re.search(r"\blimits?\b|utili[sz]ation|headroom", ql):
            if not cp:
                return Plan(refusal="need_counterparty")
            calls.append(ToolCall("check_limits", {"counterparty_id": cp}))
        if not calls and re.search(r"exposure|pfe|\bee\b|eepe|\bepe\b|\bead\b|potential future|mtm|profile|risk", ql):
            calls.append(ToolCall("get_exposure", {**target, "metric": _metric(q)}))
        if not calls:
            return Plan(refusal="out_of_scope")
        return Plan(calls)


SYSTEM_PROMPT = """You are a counterparty credit risk analyst assistant. You answer ONLY by calling the
provided tools, which run a validated exposure engine. Rules:
1. Never compute, estimate or recall a number yourself. Every number in your answer must appear in a tool result.
2. Quote the run_id from the tool result.
3. If a question cannot be answered with the tools (out of scope), say so and do not guess.
4. Counterparty ids look like CPTY_A..CPTY_E; netting sets NS_A1, NS_A2, NS_B..NS_E."""


class LLMPlanner:
    """Optional LLM planner via the Anthropic Messages API tool use. Requires `anthropic` and an API key."""
    name = "llm"

    def __init__(self, model: str | None = None, client=None):
        self.model = model or os.environ.get("CCR_AGENT_MODEL", "claude-sonnet-4-5")
        if client is None:
            import anthropic  # optional dependency
            client = anthropic.Anthropic()
        self.client = client

    def plan(self, question: str) -> Plan:
        from ccr.agent.tools import anthropic_tool_specs
        msg = self.client.messages.create(model=self.model, max_tokens=1024, system=SYSTEM_PROMPT,
                                          tools=anthropic_tool_specs(),
                                          messages=[{"role": "user", "content": question}])
        calls = [ToolCall(b.name, dict(b.input)) for b in msg.content if getattr(b, "type", "") == "tool_use"]
        if not calls:
            return Plan(refusal="out_of_scope")
        return Plan(calls)

    def compose(self, question: str, results: list[dict]) -> str:
        content = (f"Question: {question}\n\nTool results (JSON):\n{json.dumps(results, default=str)[:60000]}\n\n"
                   "Write a concise answer for a credit officer. Use only numbers present in the tool results, "
                   "formatted like $12.34mm, and cite the run_id.")
        msg = self.client.messages.create(model=self.model, max_tokens=800, system=SYSTEM_PROMPT,
                                          messages=[{"role": "user", "content": content}])
        return "".join(getattr(b, "text", "") for b in msg.content)


def make_planner(provider: str | None = None):
    provider = provider or os.environ.get("CCR_AGENT_PROVIDER", "rule_based")
    if provider == "anthropic":
        return LLMPlanner()
    return RuleBasedPlanner()
