"""Grounded agent as a LangGraph state machine.

    plan -> validate -> execute -> follow_up -> compose -> verify --ok--> END
                                                   ^          |
                                                   +-- fail --+ (regenerate with the strict template composer)

The LLM (if configured) only chooses tool calls and phrases the answer; it never produces a number.
A post-check parses every number in the answer and verifies it against the tool outputs; ungrounded
answers are regenerated from the deterministic template composer. Every answer carries the run_id.
"""
from __future__ import annotations

import time
from typing import Any, TypedDict

from pydantic import ValidationError

from ccr.agent import composer
from ccr.agent.grounding import extract_numbers, verify
from ccr.agent.planner import Plan, make_planner
from ccr.agent.tools import TOOLS, call_tool

try:
    from langgraph.graph import END, StateGraph
    HAVE_LANGGRAPH = True
except ImportError:  # pragma: no cover
    HAVE_LANGGRAPH = False


class AgentState(TypedDict, total=False):
    question: str
    plan: Any
    calls: list
    results: list
    errors: list
    answer: str
    grounded: bool
    ungrounded: list
    attempts: int
    composer_used: str
    trace: list


class ExposureAgent:
    def __init__(self, service, planner=None, provider: str | None = None):
        self.svc = service
        self.planner = planner or make_planner(provider)
        self.graph = self._build() if HAVE_LANGGRAPH else None

    # ------------------------------------------------------------ nodes
    def _plan(self, s: AgentState) -> AgentState:
        p: Plan = self.planner.plan(s["question"])
        return {"plan": p, "calls": list(p.calls), "trace": s.get("trace", []) + [("plan", [c.name for c in p.calls], p.refusal)]}

    def _validate(self, s: AgentState) -> AgentState:
        errors = []
        for c in s["calls"]:
            if c.name not in TOOLS:
                errors.append(f"unknown tool {c.name}")
                continue
            try:
                TOOLS[c.name].schema.model_validate(c.args)
            except ValidationError as e:
                errors.append(f"{c.name}: {e.errors()[0]['msg']} at {e.errors()[0]['loc']}")
        return {"errors": errors}

    def _execute(self, s: AgentState) -> AgentState:
        results, errors = [], list(s.get("errors", []))
        for c in s["calls"]:
            try:
                results.append((c.name, c.args, call_tool(self.svc, c.name, c.args)))
            except (KeyError, ValueError) as e:
                errors.append(f"{c.name}: {str(e).strip(chr(39))}")
        return {"results": results, "errors": errors}

    def _follow_up(self, s: AgentState) -> AgentState:
        """If a hypothetical trade raises PFE, check the counterparty's limits (plan: add -> check_limits)."""
        results = list(s["results"])
        names = [r[0] for r in results]
        for name, _args, out in s["results"]:
            if name == "add_hypothetical_trade" and out["incremental"]["peak_pfe99"] > 0 and "check_limits" not in names:
                cid = self.svc.engine.states[out["netting_set_id"]].ns.counterparty_id
                a = {"counterparty_id": cid}
                results.append(("check_limits", a, call_tool(self.svc, "check_limits", a)))
        return {"results": results}

    def _compose(self, s: AgentState) -> AgentState:
        attempts = s.get("attempts", 0) + 1
        if s.get("errors") and not s.get("results"):
            return {"answer": "I could not run the request: " + "; ".join(s["errors"]), "attempts": attempts,
                    "composer_used": "error"}
        use_llm = hasattr(self.planner, "compose") and attempts == 1
        if use_llm:
            try:
                return {"answer": self.planner.compose(s["question"], [r[2] for r in s["results"]]),
                        "attempts": attempts, "composer_used": "llm"}
            except Exception:
                pass
        return {"answer": composer.compose(s["results"]), "attempts": attempts, "composer_used": "template"}

    def _verify(self, s: AgentState) -> AgentState:
        outs = [r[2] for r in s.get("results", [])] + [{"args": r[1]} for r in s.get("results", [])]
        # validator / engine error messages are system text, so their numbers are grounded too
        err_vals = [v for e in s.get("errors", []) for v, _, _, _ in extract_numbers(e)]
        rep = verify(s["answer"], outs, s["question"], extra=err_vals)
        return {"grounded": rep.ok, "ungrounded": rep.ungrounded}

    def _refuse(self, s: AgentState) -> AgentState:
        return {"answer": composer.REFUSALS[s["plan"].refusal], "grounded": True, "ungrounded": [],
                "results": [], "composer_used": "refusal"}

    # ------------------------------------------------------------ wiring
    def _build(self):
        g = StateGraph(AgentState)
        for name, fn in [("plan", self._plan), ("validate", self._validate), ("execute", self._execute),
                         ("follow_up", self._follow_up), ("compose", self._compose), ("verify", self._verify),
                         ("refuse", self._refuse)]:
            g.add_node(name, fn)
        g.set_entry_point("plan")
        g.add_conditional_edges("plan", lambda s: "refuse" if s["plan"].refusal else "validate",
                                {"refuse": "refuse", "validate": "validate"})
        g.add_conditional_edges("validate", lambda s: "compose" if s["errors"] else "execute",
                                {"compose": "compose", "execute": "execute"})
        g.add_edge("execute", "follow_up")
        g.add_edge("follow_up", "compose")
        g.add_edge("compose", "verify")
        g.add_conditional_edges("verify", lambda s: "end" if s["grounded"] or s["attempts"] >= 2 else "compose",
                                {"end": END, "compose": "compose"})
        g.add_edge("refuse", END)
        return g.compile()

    def _run_sequential(self, s: AgentState) -> AgentState:  # fallback without langgraph
        s.update(self._plan(s))
        if s["plan"].refusal:
            s.update(self._refuse(s))
            return s
        s.update(self._validate(s))
        if not s["errors"]:
            s.update(self._execute(s))
            s.update(self._follow_up(s))
        while True:
            s.update(self._compose(s))
            s.update(self._verify(s))
            if s["grounded"] or s["attempts"] >= 2:
                return s

    # ------------------------------------------------------------ public
    def ask(self, question: str) -> dict:
        t0 = time.perf_counter()
        init: AgentState = {"question": question, "attempts": 0, "trace": []}
        s = self.graph.invoke(init) if self.graph is not None else self._run_sequential(dict(init))
        results = s.get("results", [])
        run_ids = sorted({r[2].get("run_id") for r in results if isinstance(r[2], dict) and r[2].get("run_id")})
        return {"question": question, "answer": s["answer"], "grounded": s.get("grounded", False),
                "ungrounded_numbers": s.get("ungrounded", []), "refusal": s["plan"].refusal if s.get("plan") else None,
                "tool_calls": [{"name": n, "args": a} for n, a, _ in results],
                "errors": s.get("errors", []), "run_ids": run_ids, "composer": s.get("composer_used"),
                "planner": getattr(self.planner, "name", "custom"), "latency_ms": (time.perf_counter() - t0) * 1000,
                "tool_outputs": [o for _, _, o in results]}
