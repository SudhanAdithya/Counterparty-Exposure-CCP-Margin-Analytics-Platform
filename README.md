# Counterparty Exposure & CCP Margin Analytics Platform

A Monte Carlo counterparty-credit-risk engine for collateralised derivatives portfolios. It simulates
correlated USD rates (Hull-White G1++) and EURUSD (lognormal), prices SOFR swaps and FX forwards on every
path, and applies ISDA netting and CSA collateral (threshold, MTA, independent amount, MPoR). From the
exposure cube it computes **EE, EPE, Effective EPE, PFE 95/99 and EAD**. It benchmarks the result against
**SA-CCR**, runs a **CCP initial-margin module** (HS / filtered HS / anti-procyclical / Monte Carlo IM,
adequacy backtests, margin-breach analytics, stress tests, Cover-2), and serves pre-deal and what-if analytics
through **FastAPI** and a **grounded LangGraph agent** that never produces a number itself.

Market data is real: FRED weekly SOFR, Treasury curve and EURUSD history, 2019 to 2026-12-11, hashed and
versioned. All ten planned validation tests pass (`docs/model_validation.md`).

```
78 tests passed (43 unit + 35 validation) | SA-CCR reproduces BCBS Example 1 exactly (EAD 569,629)
Discounted EE = Jamshidian swaption price at every expiry (max |z| 1.08) | pre-deal what-if 390-530 ms at 10k paths
Agent: 41-case eval suite at 100% numeric match / 100% tool choice; untuned hold-out 80% routing, 100% grounded
```

## Architecture

```
DATA       FRED loader -> Parquet (data hash)      SQLite trade store (versioned)      Zarr cube store (float32)
COMPUTE    Scenario generator (HW G1++ + FX GBM, exact joint simulation, seeded)
             -> Pricer registry (SOFR OIS swap, EURUSD forward, Jamshidian swaption)  -> paths x dates cubes
             -> Exposure engine (netting, CSA collateral with MPoR lag, EE/PFE/EEPE/EAD, Euler allocation)
           SA-CCR module (CRE52, no simulation)      CCP margin module (IM models, backtest, stress, Cover-2)
SERVICE    RiskService facade -> FastAPI (one endpoint per tool)   Event worker (incremental rerun)   Limit monitor
CONSUMERS  LangGraph agent: plan -> validate -> execute -> follow-up -> compose -> verify (grounding) -> answer + run_id
GOVERNANCE every run logs seed, params hash, data hash, book hash, git SHA, timings, metrics (runs/<run_id>/run.json)
```

One rule holds the design together: **numbers are only computed in the compute layer.** The API and the
agent only read them, and that is what makes the agent auditable.

## Quickstart

```bash
pip install -e ".[dev,jax]"          # Python >= 3.11
make demo                             # FRED market -> 60-trade book -> 10k-path run -> agent Q&A
make test                             # 78 tests: unit (incl. tests 1-3, 8) + validation (tests 4-7, 9, 10)
make serve                            # http://localhost:8000/docs   (or: make docker)
make datasets                         # 3 market regimes x 3 books -> reports/dataset_results.md + charts
make validation-report                # regenerates docs/model_validation.md with measured values
```

```bash
curl -X POST localhost:8000/tools/add_hypothetical_trade -H 'content-type: application/json' \
  -d '{"counterparty_id":"CPTY_A","trade":{"trade_type":"IRSwap","tenor_years":10,"notional":5e7,"direction":"payer"}}'
curl -X POST localhost:8000/agent/ask -H 'content-type: application/json' \
  -d '{"question":"What happens to CounterpartyA'"'"'s 99% PFE if we add a 10y $50mm payer swap?"}'
```

| Endpoint (= agent tool) | Returns |
|---|---|
| `POST /tools/get_exposure`, `GET /exposure/{ns}` | EE/PFE profile, EPE, EEPE, EAD, run_id |
| `POST /tools/add_hypothetical_trade` | before/after metrics, incremental EAD (incremental: only the new trade is priced) |
| `POST /tools/apply_shock` | rates (bp) / EURUSD (%) shocked metrics vs base, common random numbers |
| `POST /tools/compare_sa_ccr` | model EAD vs SA-CCR EAD with RC, add-ons, multiplier |
| `POST /tools/explain_drivers` | per-trade Euler contributions to EPE, top N |
| `GET /tools/check_limits/{cpty}` | PFE99 vs limit by tenor bucket, breaches |
| `POST /tools/get_ccp_margin` | HS / FHS / APC IM, ES, backtest stats, breach list with drivers |
| `POST /tools/run_ccp_stress` | stress losses per member, uncovered loss, Cover-1 / Cover-2 |
| `POST /trades` | books a trade through the event worker: incremental rerun + limit check + alerts |
| `POST /runs` | rebuild for another as-of date, book, path count or seed |

## Results

**Same portfolio, three CSAs.** A zero-threshold CSA cuts the directional book's peak PFE99 from $310mm to $51mm:

![PFE by CSA](reports/figures/pfe_by_csa.png)

**SA-CCR vs simulation** (`docs/sa_ccr_comparison.md`). SA-CCR comes out 1.4x-4.0x the model in this regime.
The gap is largest for the 25mm threshold, because SA-CCR floors replacement cost at TH + MTA regardless of MTM.
Across regimes, SA-CCR ranges from 5.6x the model (2021, 49bp vol) to 1.4x (2023, 109bp vol), since the
supervisory factor does not respond to volatility.

![SA-CCR vs model](reports/figures/saccr_vs_model.png)

**CCP IM adequacy.** Historical-simulation IM backtested weekly over 2021-2026 on today's portfolio: 3 breaches in
310 weeks against 3.1 expected (Kupiec p = 0.95, green). Filtered HS with a weekly λ = 0.94 is too reactive: it
lands in yellow for three of five members.

![CCP backtest](reports/figures/ccp_backtest.png)

**End-to-end validation.** The discounted EE of a 10y swap matches the analytic swaption strip:

![Jamshidian](reports/figures/validation_jamshidian.png)

| # | Validation test | Threshold | Measured |
|---|---|---|---|
| 1 | Curve reprices inputs | < 0.1bp | ≤ 4.3e-10bp (3 regimes) |
| 2 | Discounted ZCB martingale | \|z\| < 3 | max \|z\| 2.10 (72 checks) |
| 3 | t=0 path price = analytic | < 0.01% notional | 5.6e-7% |
| 4 | Discounted EE = Jamshidian | \|z\| < 3 | max \|z\| 1.08 (3 regimes) |
| 5 | PFE convergence 20k vs 50k | < 1% | 0.37% avg, 0.81% peak |
| 6 | Zero TH + zero MPoR | EE < 0.5% of uncollateralised | 0.000% |
| 7 | SA-CCR vs BCBS examples | exact | 569,629 / 346,878 / 59,269,963 |
| 8 | Reproducibility | bitwise | bitwise equal |
| 9 | Incremental vs full rerun | float32 tol, < 1 s | identical, 390 ms |
| 10 | Agent evals | 100% numeric, ≥ 90% tools | 100% / 100% (41 cases) |

**Datasets** (`reports/dataset_results.md`): three FRED regimes (2021 zero-bound, 2023 inverted/high-vol,
2026-12-11 latest) × three books (60 mixed, 200 mixed, 40 one-way). That is 9 full runs at 10k paths, 9-62s
each, with what-ifs at 431-529 ms.

**Performance** (`reports/benchmark.md`, 2 CPU cores): simulating 10k paths × 435 dates takes 0.44s. Pricing
is over 90% of a run. The optional JAX backend (parity 1e-12 with NumPy) prices swaps 2.4-4.3x faster on CPU.

## Agent

```
Q: What happens to CounterpartyA's 99% PFE if we add a 10y $50mm payer swap?
A: Adding a payer SOFR swap, notional $50.00mm, fixed 4.931%, maturing 2036-12-11 to NS_A1 (trade MTM -$22): peak
   99% PFE falls from $23.64mm to $22.10mm (-$1.54mm); Effective EPE $4.65mm -> $4.44mm; incremental EAD -$287.9k
   (EAD $6.51mm -> $6.22mm). Computed incrementally in 449 ms.  [run_id run-b5269dd9ae]
```

* Tool arguments are Pydantic-validated before any compute (a 40y swap is rejected, not priced).
* A post-check parses every number in the answer (unit and precision aware) and requires it to match a tool
  output; otherwise the answer is regenerated from deterministic templates. A unit test feeds a "hallucinating"
  LLM and checks that the invented number never reaches the user.
* Planner: rule-based by default (offline, deterministic). `CCR_AGENT_PROVIDER=anthropic` switches to LLM tool
  use with the same validation and grounding gates. On 15 untuned hold-out questions, the rule-based planner
  routes 80% correctly; every miss is a wrong tool or a refusal, and none contains a wrong number.

## Repository

```
ccr/domain        typed trades, CSA, netting sets (Pydantic)      ccr/regulatory   SA-CCR (CRE52)
ccr/marketdata    FRED loader, curve bootstrap, MarketData        ccr/margin       CCP IM, backtest, stress, fast reval
ccr/models        Hull-White G1++, correlation/vols                ccr/engine       run orchestration, book, store, cubes, tracking
ccr/scenarios     time grid with MPoR lookbacks, exact simulator  ccr/service      FastAPI, facade, worker, limits
ccr/pricing       registry, SOFR swap, FX forward, swaption       ccr/agent        tools, planner, grounding, LangGraph, evals
ccr/exposure      netting, collateral, metrics, Euler allocation  ccr/accel        optional JAX backend
data/raw          FRED extracts (weekly 2019-2026, monthly EUR)   docs/            model documentation, validation, SA-CCR analysis
tests/unit        tests 1-3, 8 + API, CCP, grounding, store       tests/validation tests 4-7, 9, 10, dataset invariants
scripts/          demo, run_datasets, validation_report, benchmark
```

## Assumptions and limitations

Risk-neutral measure only; single-factor rates; deterministic EUR rates and constant FX vol; Treasury CMT yields
proxy SOFR OIS par rates (FRED has no swap rates); HW σ is calibrated to realised, not implied, normal vol; no
wrong-way risk; cash flows inside the MPoR are ignored. The CCP backtest holds today's portfolio constant. The R
reimplementation of SA-CCR is not included, because there was no R runtime in the build environment. Redis Streams
and Postgres are replaced by an in-process queue and SQLite, behind the same interfaces. The full table, and every
deviation from the project plan with its reason, is in `docs/model_documentation.md`.
