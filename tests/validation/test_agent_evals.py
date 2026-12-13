"""Test 10: agent eval suite - 100% numeric match, >= 90% correct tool choice, every answer grounded."""
import pytest

from ccr.agent.evals.run_evals import run_evals

pytestmark = pytest.mark.validation


def test_agent_eval_suite(service):
    res = run_evals(service)
    s = res["summary"]
    failures = [c["id"] for c in res["cases"] if not (c["tool_ok"] and c["numbers_ok"] and c["grounded"])]
    assert s["n_cases"] >= 30
    assert s["numeric_match_rate"] == 1.0, failures
    assert s["tool_choice_accuracy"] >= 0.9, failures
    assert s["grounding_rate"] == 1.0, failures
    assert s["refusal_accuracy"] == 1.0
