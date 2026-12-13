"""Grounding post-check: hallucinated numbers are caught and the answer is regenerated from templates."""
from types import SimpleNamespace

from ccr.agent.graph import ExposureAgent
from ccr.agent.grounding import extract_numbers, fmt_money, verify
from ccr.agent.planner import Plan, ToolCall


def test_number_parsing_units_and_precision():
    nums = extract_numbers("EAD $12.35mm, ratio 1.87x, util 45.2%, shock +100bp, run-abc123def0, NS_A1, 2036-12-11")
    vals = [(round(v, 6), u) for v, _, u, _ in nums]
    assert (12.35e6, "mm") in vals and (1.87, "x") in vals and (45.2, "%") in vals and (100.0, "bp") in vals
    assert len(nums) == 4                     # ids and dates are masked


def test_verify_accepts_tool_numbers_and_rejects_invented():
    out = {"ead": 12_345_678.9, "ratio": 1.8712, "util_pct": 45.24}
    ok = verify(f"EAD {fmt_money(out['ead'])}, ratio 1.87x, utilisation 45.2%", [out])
    assert ok.ok
    bad = verify("EAD $12.35mm but PFE $99.99mm", [out])
    assert not bad.ok and bad.ungrounded == ["$99.99mm"]


class FakeLLMPlanner:
    """Stands in for an LLM: picks a tool, then 'hallucinates' a number in its prose."""
    name = "fake_llm"

    def plan(self, q):
        return Plan([ToolCall("get_exposure", {"netting_set_id": "NS_B"})])

    def compose(self, q, results):
        return f"NS_B EAD is {fmt_money(results[0]['ead'])} and peak PFE is $123456.78mm."


def test_hallucination_is_regenerated(service):
    agent = ExposureAgent(service, planner=FakeLLMPlanner())
    r = agent.ask("exposure for NS_B")
    assert r["grounded"]
    assert r["composer"] == "template"              # LLM answer rejected, template used on retry
    assert "123456" not in r["answer"]
    assert r["run_ids"] == [service.engine.run_id]


def test_llm_planner_tool_calls_still_validated(service):
    class BadArgsPlanner(FakeLLMPlanner):
        def plan(self, q):
            return Plan([ToolCall("apply_shock", {"netting_set_id": "NS_B", "rates_bp": 10_000})])
    r = ExposureAgent(service, planner=BadArgsPlanner()).ask("shock")
    assert r["errors"] and not r["tool_calls"]


def test_llm_planner_with_fake_anthropic_client(service):
    from ccr.agent.planner import LLMPlanner
    block = SimpleNamespace(type="tool_use", name="compare_sa_ccr", input={"counterparty_id": "CPTY_C"})
    text = SimpleNamespace(type="text", text="See tool output.")
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: SimpleNamespace(
        content=[block] if "tools" in kw else [text])))
    agent = ExposureAgent(service, planner=LLMPlanner(model="test", client=client))
    r = agent.ask("How does SA-CCR compare for Cobalt?")
    assert [c["name"] for c in r["tool_calls"]] == ["compare_sa_ccr"]
    assert r["grounded"]
