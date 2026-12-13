# Model documentation: Counterparty Exposure & CCP Margin Analytics Platform

| Item | Value |
|---|---|
| Model name | CCR-EXP v1.0 (Monte Carlo counterparty exposure engine) with SA-CCR and CCP IM modules |
| Model owner / developer | Sudhan (prototype) |
| Intended use | Exposure measurement (EE, EPE, Effective EPE, PFE95/99, EAD) for collateralised netting sets of USD SOFR swaps and EURUSD forwards; pre-deal incremental exposure; SA-CCR benchmarking; CCP initial-margin adequacy analytics |
| Not intended for | Regulatory capital submission, CVA pricing, products other than SOFR OIS swaps and EURUSD forwards, real-world-measure limit setting |
| Validation evidence | `docs/model_validation.md` (generated), `tests/` (CI-enforced) |
| Data | FRED weekly history 2019-01-04 to 2026-12-11 (see §3) |

## 1. Purpose and scope

The model simulates the future value of derivative netting sets under correlated interest-rate and FX
scenarios, applies ISDA netting and CSA collateral mechanics with a margin period of risk, and reduces the
resulting exposure cube to the standard counterparty credit risk metrics. The same compute layer serves:
(i) a regulatory comparison against SA-CCR, (ii) incremental pre-deal and what-if analytics, (iii) a CCP
initial-margin module (IM models, adequacy backtests, margin-breach analytics, stress tests), and (iv) a
tool-calling agent that explains results but never produces numbers.

Scope of version 1 (per the project plan): two asset classes (USD SOFR OIS swaps, EURUSD forwards), one
currency pair, single machine. Swaptions are supported analytically (Jamshidian) as a validation benchmark.

## 2. Architecture

Four layers with one rule: **numbers are only computed in the compute layer; everything above reads them.**

```
DATA       FRED loader -> Parquet (hashed)   SQLite trade store (versioned)   Zarr cube store (float32, chunked by paths)
COMPUTE    Scenario generator (HW G1++ + FX GBM, exact)  ->  Pricer registry  ->  Exposure engine (netting, CSA, metrics)
           SA-CCR module (no simulation)   CCP margin module (HS/FHS/APC/MC IM, backtest, stress)
SERVICE    RiskService facade -> FastAPI (one endpoint per tool)   Event worker (incremental rerun)   Limit monitor
CONSUMERS  LangGraph agent (tool calls only, grounding post-check)   Scripts / reports / charts
GOVERNANCE Run tracker: seed, params hash, data hash, book hash, git SHA, timings, metrics (MLflow optional)
```

Contracts that keep layers swappable: typed trades (`ccr/domain/models.py`), `ScenarioSet`
(`ccr/scenarios/generator.py`), the `Pricer` protocol (`ccr/pricing/registry.py`) and `ExposureResult`
(`ccr/exposure/metrics.py`). A new product is one trade class plus one registered pricer.

## 3. Data

| Series (FRED id) | Use | Transformation |
|---|---|---|
| SOFR | overnight pillar; fixing for seasoned swaps; CCP scenarios | percent -> decimal |
| DGS3MO | 3M money-market pillar | simple-rate deposit |
| DGS2, DGS5, DGS10, DGS30 | par-rate pillars of the USD curve | treated as annual-pay SOFR OIS par rates |
| DEXUSEU | EURUSD spot; FX vol; correlation; CCP scenarios | log returns |
| ECBESTRVOLWGTTRMDMNRT (monthly) | EUR short rate | zero rate at 3M/1Y pillars |
| IRLTLT01EZM156N (monthly) | EUR 10Y | zero rate at 10Y/30Y pillars |

* Weekly observations (Friday, end of period), 415 weeks. The parser rebuilds the Friday calendar and
  refuses to load a year with the wrong observation count.
* Data hash: SHA-256 over a canonical CSV rendering of both tables (stable across Parquet versions); logged
  with every run and embedded in the scenario params hash.
* Market regimes used for testing: 2021-06-25 (zero-bound, steep), 2023-07-07 (inverted, high vol),
  2026-12-11 (latest).
* Known data limitations: FRED has no SOFR swap rates, so Treasury CMT yields proxy SOFR OIS par rates
  (ignores swap spreads, semi-annual bond convention). The euro-area 10Y series ends 2026-01; later dates
  use the last value (forward-filled). EURUSD for 2026-12-11 is the 2026-12-04 observation.

## 4. Methodology

### 4.1 Discount curve
Sequential bootstrap (Brent, tolerance 1e-15) of deposits and annual-pay OIS par swaps; log-linear
interpolation of discount factors (piecewise-flat instantaneous forwards), flat-forward extrapolation.
Single curve for projection and discounting (SOFR). A vectorised Newton bootstrap
(`ccr/margin/fast_reval.py`) reproduces the scalar curve to 1e-15 and revalues thousands of scenarios at once.

### 4.2 Interest rates: Hull-White one factor (G1++)
dx = -a x dt + sigma dW, r = x + phi(t), phi fitted to the initial curve. ZCBs in closed form:
P(t,T) = P(0,T)/P(0,t) exp(½[V(t,T) - V(0,T) + V(0,t)] - B(t,T) x(t)).

*Calibration.* a = 0.03 (fixed). sigma solves HW(Jamshidian) price = Bachelier price of the 1Y x 10Y ATM payer
swaption at a normal vol equal to the 52-week realised normal vol of the 10Y Treasury yield (documented proxy
for implied vol; swaption vols are not freely available).

### 4.3 FX
EURUSD lognormal under the USD risk-neutral measure: drift r_USD(t) - f_EUR(0,t), with r_USD the simulated
short rate and deterministic EUR rates:
S(t) = S0 · N_USD(t) · P_EUR(0,t) · exp(-½σ²t + σW(t)).
σ = 52-week realised vol of weekly log returns; ρ(rates, FX) = 156-week correlation of weekly 5Y yield changes
with EURUSD log returns.

### 4.4 Simulation (exact)
(x, I = ∫x, W_FX) over any step is jointly Gaussian with known covariance; each step is sampled exactly with
a 3x3 Cholesky factor (series expansions avoid cancellation for tiny steps). Consequences: no discretisation
error; the bank-account numeraire N(t) = exp(∫φ + I) is exact, so discounted ZCBs are martingales by
construction (validation test 2); ρ is honoured exactly at every step size.
*Deviation from plan:* the plan specified trapezoid integration of r for the numeraire; exact joint simulation
was chosen because it removes the numeraire bias that the trapezoid rule introduces on quarterly steps.

### 4.5 Time grid
Weekly to 3M, monthly to 2Y, quarterly to the horizon (31Y, fixed so incremental runs reuse the scenario
set). For every exposure date t and every MPoR δ in use, t - δ is added to the simulation grid (clamped at 0).
MPoR in business days converts as δ = days × 7/5 / 365.

### 4.6 Pricing on paths (float64 compute, float32 cubes)
*SOFR OIS swap (payer sign +1).* Fixed leg K Σ τ_i P(t,T_i) over remaining dates. Floating leg, compounded in
arrears: float(t) = A(T_last, t) - P(t, T_end), with A = N(t)/N(T_last) the realised compounded SOFR since the
last reset, read off the same path (log-numeraire interpolated linearly when T_last falls between grid
dates); forward-starting: P(t, T_start) - P(t, T_end); seasoned periods use the SOFR fixing before t = 0.
*Deviation from plan:* the plan's LIBOR-style formula P(t,T_next)(1 + τL_fixed) was replaced by the
compounded-in-arrears identity, which is the correct one for SOFR.
*EURUSD forward.* V = N_EUR [S(t) P_EUR(t,T) - K P_USD(t,T)].
Cash flows on an exposure date are treated as paid.

### 4.7 Netting and collateral
Netting-set value = Σ trade cubes (float64 accumulation). VM target on exposure date t_k uses the value at
t_k - δ: target = max(V_lag - TH_c, 0) - max(-V_lag - TH_b, 0). MTA: the VM balance moves only when
|target - C_prev| ≥ MTA (path-dependent on the exposure grid). Independent amount IA is held throughout.
E = max(V - C, 0).

### 4.8 Metrics
EE = mean E; PFE_α = α-quantile of E (95%, 99%); EEE = running max of EE; EPE / Effective EPE = time-weighted
averages of EE / EEE over (0, min(1y, maturity)] with Δt_k = t_k - t_{k-1}; EAD = 1.4 × EEPE.

### 4.9 Euler allocation
Uncollateralised: c_i(t) = E[V_i 1{V>0}], summing exactly to EE. Collateralised: gradient of
E[max(V - C(V_lag), 0)] with respect to a trade scaling, c_i = E[(V_i - V_i,lag · 1{in call}) 1{E>0}];
thresholds/MTA/IA are not homogeneous, so the remainder is reported as a separate "CSA terms" line rather
than spread across trades. Reported on the EPE basis.

### 4.10 SA-CCR (CRE52)
Pure function of trades and CSA terms. IR: supervisory duration-adjusted notionals, buckets by end date
(<1y, 1-5y, >5y), aggregation with 1.4/0.6 correlations, SF 0.5%. FX: one hedging set per pair, adjusted
notional = foreign leg in USD, SF 4%. MF unmargined √(min(M,1)) with a 10-business-day floor; margined
1.5 √(MPoR/250). RC unmargined max(V - C, 0); margined max(V - C, TH + MTA - NICA, 0). Multiplier floor 5%.
α = 1.4. Margined EAD capped at the unmargined EAD (CRE52.2). C at t = 0 is the VM fully called on today's
MTM (subject to threshold and MTA) plus IA.

### 4.11 CCP initial margin and adequacy
Perspective: a CCP clearing each counterparty's portfolio; the CCP's loss on member default is the member's
portfolio loss over a 1-week MPoR. Factors: 6 USD curve quotes (absolute changes) and EURUSD (log change);
EUR curve held fixed in CCP scenarios. All models use full revaluation.

| Model | Definition |
|---|---|
| HS | 99% VaR of losses from the last 156 weekly historical changes applied to today's market |
| FHS | as HS, each change rescaled by EWMA vol today / EWMA vol then (λ = 0.94, per factor) |
| APC | HS + 25% × max(stressed HS - HS, 0), stressed windows: COVID (Feb-Jun 2020), 2022 hiking cycle |
| MC | 99% quantile of the 1-week P&L from the Hull-White/FX scenario engine |

Adequacy is assessed with a hypothetical-portfolio backtest (today's portfolio held constant, 2021-2026):
IM computed from the window ending at week w versus the realised loss in week w+1. Statistics: breach count
vs expected, Kupiec POF, Christoffersen independence, Basel-style traffic light (binomial CDF < 95% green,
< 99.99% yellow), coverage ratio, maximum and average shortfall, IM peak-to-trough and largest weekly IM
increase (procyclicality), and the largest-z-score factor as the driver of each breach. Stress testing applies
hypothetical (±200bp, steepener, flattener, EUR ±15%, stagflation combination) and historical multi-week
scenarios (COVID March 2020, September 2022 sell-off, SVB March 2023); uncovered loss = stress loss - APC IM;
Cover-1 / Cover-2 = largest / sum of two largest uncovered losses.

### 4.12 Agent
LangGraph state machine: plan → validate (Pydantic) → execute (tools wrap the REST endpoints) → follow-up
(check limits if a hypothetical trade raises PFE) → compose → verify. The verifier parses every number in the
answer (with unit and displayed precision), masks identifiers, and requires each to match a tool output (or
the user's question); otherwise the answer is regenerated from deterministic templates. Every answer cites the
run_id. Default planner is rule-based (offline, deterministic); an Anthropic tool-use planner is configurable.

## 5. Assumptions and limitations

| Assumption | Limitation it creates | Mitigation / disclosure |
|---|---|---|
| Risk-neutral measure for all paths | PFE for limits is often run under real-world drift | Disclosed; real-world drift is an extension |
| Single-factor rates | Curve twists and steepeners are not captured in exposure | CCP stress includes steepener/flattener; two-factor model is an extension |
| Deterministic EUR rates and constant FX vol | FX exposure understates vol-of-vol risk; no EUR rate risk | FX vol sensitivity via `apply_shock`-style reruns; disclosed |
| Single SOFR curve for projection and discounting | Ignores basis | Acceptable for SOFR OIS |
| Treasury CMT yields as SOFR OIS par rates | Ignores swap spreads and day-count/compounding conventions | Disclosed; swap-rate feed is a drop-in replacement in `QUOTE_COLS` |
| sigma from realised (not implied) normal vol, a fixed at 0.03 | Exposure depends on an unverified sigma | Calibrated per regime; EEPE sensitivity to sigma is reproducible via `build_market(normal_vol=...)` |
| Collateral posted on time, in cash; MTA applied on the exposure grid | No settlement/dispute risk; MTA path effects coarser than daily | MPoR partly covers this; disclosed |
| Cash flows during the MPoR ignored | Can over/understate exposure just after payment dates | Standard simplification; disclosed |
| Compounded SOFR between grid dates by log-numeraire interpolation | Small error in the accrued floating coupon | Exact on grid dates; error second order in grid spacing |
| No wrong-way risk | Exposure and default independent | Extension |
| CCP backtest holds today's portfolio constant | Not a dynamic-portfolio backtest | Standard hypothetical-portfolio approach; disclosed |
| Weekly history (1-week MPoR) | Daily VaR dynamics not observed | Matches 5-day OTC IRS CCP horizon |

## 6. Deviations from the project plan (and why)

| Plan item | Delivered | Reason |
|---|---|---|
| Trapezoid numeraire | Exact joint simulation of ∫x | Removes numeraire bias; martingale test passes by construction |
| LIBOR-style floating leg | SOFR compounded-in-arrears identity | Correct for SOFR products |
| R reimplementation of SA-CCR | Not included | No R runtime in the build environment; Python SA-CCR is validated against the published BCBS figures instead |
| MLflow | File-based run tracker (runs/<run_id>/run.json, index.jsonl); MLflow logging behind `CCR_MLFLOW=1` | Keeps the core dependency-light |
| Redis Streams, Postgres | In-process queue, SQLite | v1 single-machine scope; interfaces are transport-agnostic |
| CCP margin module (planned as M7) | Delivered: HS/FHS/APC/MC IM, adequacy backtest, breach analytics, stress, Cover-2 | Covers the JD's CCP margin adequacy line |

## 7. Reproducibility

`run_id = hash(seed, params_hash, data_hash, book_hash)`. `params_hash` covers market parameters, curve quotes,
grid and path count. Each run logs seed, hashes, git SHA, grid, timings and metrics to `runs/<run_id>/run.json`.
Same inputs reproduce bitwise-identical cubes and metrics (validation test 8).

## 8. Validation summary

See `docs/model_validation.md` for measured values of the ten planned tests (all pass) and the agent's
development versus hold-out evaluation; `reports/dataset_results.md` for results across three market regimes and
three books; `docs/sa_ccr_comparison.md` for the SA-CCR versus simulation analysis.
