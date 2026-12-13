"""End-to-end demo: build market from FRED, generate a book, run the engine, ask the agent.

    python scripts/demo.py                          # default: 2026-12-11, 60 trades, 10k paths
    python scripts/demo.py --asof 2023-07-07 --paths 5000 --trades 120
    python scripts/demo.py --ask "Which trades drive exposure for Borealis?"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ccr.agent.graph import ExposureAgent  # noqa: E402
from ccr.engine.book import LIMITS, generate_book  # noqa: E402
from ccr.engine.run import Engine  # noqa: E402
from ccr.marketdata.market import build_market  # noqa: E402
from ccr.service.facade import RiskService  # noqa: E402

DEFAULT_QUESTIONS = [
    "What happens to CounterpartyA's 99% PFE if we add a 10y $50mm payer swap?",
    "How does SA-CCR compare with the model EAD for Cobalt?",
    "Which trades drive exposure for counterparty B?",
    "Shock rates up 100bp for NS_C",
    "What is the CCP initial margin for member B and how did the backtest do?",
    "Run the CCP stress test and give me Cover-2",
    "What is the weather in London?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default="2026-12-11")
    ap.add_argument("--trades", type=int, default=60)
    ap.add_argument("--book-seed", type=int, default=11)
    ap.add_argument("--paths", type=int, default=10_000)
    ap.add_argument("--ask", action="append")
    a = ap.parse_args()
    mkt = build_market(a.asof)
    print(f"Market {mkt.asof}: {mkt.label}\n  HW a={mkt.hw.a} sigma={mkt.hw.sigma:.5f}  FX vol={mkt.fx_vol:.3f}  rho={mkt.rho:+.2f}  "
          f"data hash {mkt.data_hash}")
    eng = Engine(generate_book(mkt, a.trades, a.book_seed), mkt, n_paths=a.paths, limits_table=LIMITS).run()
    print(f"Run {eng.run_id}: {len(eng.trades)} trades, {a.paths} paths, {eng.timer.t['total']:.1f}s\n")
    print(f"{'Netting set':12s} {'CSA':5s} {'MTM':>10s} {'EEPE':>10s} {'EAD':>10s} {'PeakPFE99':>11s} {'SA-CCR EAD':>11s}")
    for ns, s in eng.states.items():
        r = s.result
        sa = eng.sa_ccr(ns)["EAD"]
        print(f"{ns:12s} {'yes' if s.ns.csa else 'no':5s} {r.mtm/1e6:10.2f} {r.eepe/1e6:10.2f} {r.ead/1e6:10.2f} "
              f"{r.peak_pfe99/1e6:11.2f} {sa/1e6:11.2f}   (USD mm)")
    agent = ExposureAgent(RiskService(eng))
    for q in a.ask or DEFAULT_QUESTIONS:
        r = agent.ask(q)
        print(f"\nQ: {q}\n   tools: {[c['name'] for c in r['tool_calls']]}  grounded={r['grounded']}  {r['latency_ms']:.0f} ms")
        print("A: " + r["answer"].replace("\n", "\n   "))


if __name__ == "__main__":
    main()
