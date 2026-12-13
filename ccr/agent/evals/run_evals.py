"""Agent evaluation harness (validation test 10).

Metrics: tool-choice accuracy, argument accuracy, numeric match rate (every expected number must
appear in the answer at its displayed precision, ground truth = direct tool call on the same run),
grounding rate (post-check), refusal accuracy.

    python -m ccr.agent.evals.run_evals --paths 2000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from ccr.agent.graph import ExposureAgent
from ccr.agent.grounding import extract_numbers
from ccr.agent.tools import call_tool

CASES = Path(__file__).with_name("cases.yaml")


def _get(obj, path: str):
    for part in path.split("."):
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


def _args_match(expected: dict, actual: dict) -> bool:
    for k, v in expected.items():
        if k not in actual:
            return False
        a = actual[k]
        if isinstance(v, dict):
            if not isinstance(a, dict) or not _args_match(v, a):
                return False
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            if not isinstance(a, (int, float)) or abs(float(a) - float(v)) > 1e-9 * max(1.0, abs(v)):
                return False
        elif str(a).upper() != str(v).upper():
            return False
    return True


def number_in_answer(value: float, answer: str) -> bool:
    for val, half, unit, _ in extract_numbers(answer):
        tol = half * (1 + 1e-9) + 1e-9
        cands = [value, abs(value)] + ([value * 100] if unit == "%" else [])
        if any(abs(c - val) <= tol for c in cands):
            return True
    return False


def run_evals(service, cases_path: Path = CASES, agent: ExposureAgent | None = None) -> dict:
    cases = yaml.safe_load(cases_path.read_text())
    agent = agent or ExposureAgent(service)
    rows = []
    n_num = n_num_ok = 0
    for c in cases:
        r = agent.ask(c["question"])
        actual = r["tool_calls"]
        names = [a["name"] for a in actual]
        exp_names = [e["name"] for e in c["tools"]]
        optional = set(c.get("optional_tools", []))
        if c.get("refusal"):
            tool_ok = r["refusal"] == c["refusal"] and not actual
            args_ok = tool_ok
        elif c.get("expect_validation_error"):
            tool_ok = not actual and bool(r["errors"])
            args_ok = tool_ok
        else:
            tool_ok = sorted(n for n in names if n not in optional or n in exp_names) == sorted(exp_names)
            args_ok = tool_ok and all(any(a["name"] == e["name"] and _args_match(e["args"], a["args"]) for a in actual)
                                      for e in c["tools"])
        num_checks = []
        for tool_name, paths in (c.get("numbers") or {}).items():
            exp_call = next(e for e in c["tools"] if e["name"] == tool_name)
            truth = call_tool(service, tool_name, exp_call["args"])
            for p in paths:
                v = float(_get(truth, p))
                ok = number_in_answer(v, r["answer"])
                num_checks.append({"path": f"{tool_name}.{p}", "expected": v, "ok": ok})
        n_num += len(num_checks)
        n_num_ok += sum(x["ok"] for x in num_checks)
        rows.append({"id": c["id"], "question": c["question"], "tool_ok": tool_ok, "args_ok": args_ok,
                     "grounded": r["grounded"], "numbers_ok": all(x["ok"] for x in num_checks),
                     "num_checks": num_checks, "tool_calls": actual, "refusal": r["refusal"],
                     "errors": r["errors"], "answer": r["answer"], "latency_ms": r["latency_ms"]})
    n = len(rows)
    refusal_rows = [x for x, c in zip(rows, cases) if c.get("refusal")]
    summary = {
        "n_cases": n,
        "tool_choice_accuracy": sum(x["tool_ok"] for x in rows) / n,
        "argument_accuracy": sum(x["args_ok"] for x in rows) / n,
        "numeric_match_rate": n_num_ok / n_num if n_num else 1.0,
        "n_numeric_checks": n_num,
        "grounding_rate": sum(x["grounded"] for x in rows) / n,
        "refusal_accuracy": (sum(x["tool_ok"] for x in refusal_rows) / len(refusal_rows)) if refusal_rows else 1.0,
        "mean_latency_ms": sum(x["latency_ms"] for x in rows) / n,
        "planner": getattr(agent.planner, "name", "custom"),
    }
    return {"summary": summary, "cases": rows}


def main():  # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", type=int, default=2000)
    ap.add_argument("--asof", default="2026-12-11")
    ap.add_argument("--out", default="reports/agent_evals.json")
    a = ap.parse_args()
    from ccr.engine.book import LIMITS, generate_book
    from ccr.engine.run import Engine
    from ccr.marketdata.market import build_market
    from ccr.service.facade import RiskService
    mkt = build_market(a.asof)
    eng = Engine(generate_book(mkt, 60, 11), mkt, n_paths=a.paths, seed=1, runs_dir=None, limits_table=LIMITS,
                 persist_cubes=False).run()
    res = run_evals(RiskService(eng))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res["summary"], indent=2))
    for x in res["cases"]:
        if not (x["tool_ok"] and x["args_ok"] and x["numbers_ok"] and x["grounded"]):
            print("FAIL", x["id"], x["tool_calls"], x["refusal"], x["errors"], [c for c in x["num_checks"] if not c["ok"]])


if __name__ == "__main__":
    main()
