# SA-CCR versus the simulation across CSA settings

The same two portfolios are evaluated under four CSA settings: the trades of netting set NS_A1 (19 mixed swaps and
FX forwards, "balanced", MTM -$4.1mm) and of NS_B (18 trades dominated by long-dated receiver swaps,
"directional", MTM +$8.4mm). The model's EAD is 1.4 × Effective EPE from 10,000 paths. SA-CCR is computed from
the same trades and CSA terms, with no simulation. Amounts are USD mm. Run: `scripts/run_datasets.py`, seed 20261213.
The full table for all three market regimes is in `reports/csa_comparison_table.md`.

![SA-CCR vs model](../reports/figures/saccr_vs_model.png)

## 2026-12-11 (latest FRED data, HW sigma 82bp, 10Y normal vol 74bp)

| Portfolio | CSA setting | Model EEPE | Model EAD | SA-CCR RC | SA-CCR add-on | Multiplier | SA-CCR EAD | SA-CCR / model |
|---|---|---|---|---|---|---|---|---|
| Balanced | No CSA | 12.44 | 17.41 | 0.00 | 36.97 | 0.946 | 48.96 | 2.81x |
| Balanced | Zero threshold, MPoR 10d | 4.65 | 6.51 | 0.50 | 11.28 | 1.000 | 16.50 | 2.53x |
| Balanced | Zero threshold, MPoR 20d | 5.89 | 8.24 | 0.50 | 15.96 | 1.000 | 23.04 | 2.80x |
| Balanced | Large threshold (25mm) | 8.81 | 12.33 | 26.00 | 11.28 | 0.834 | 48.96 (capped) | 3.97x |
| Directional | No CSA | 36.53 | 51.14 | 8.41 | 60.58 | 1.000 | 96.58 | 1.89x |
| Directional | Zero threshold, MPoR 10d | 13.47 | 18.85 | 0.50 | 18.82 | 1.000 | 27.05 | 1.43x |
| Directional | Zero threshold, MPoR 20d | 15.21 | 21.30 | 0.50 | 26.61 | 1.000 | 37.96 | 1.78x |
| Directional | Large threshold (25mm) | 21.17 | 29.64 | 26.00 | 18.82 | 1.000 | 62.75 | 2.12x |

## Why each gap exists

**No CSA (1.9x to 2.8x).** SA-CCR's add-on is a supervisory factor (0.5% for rates, 4% for FX) times
duration-adjusted notional. Offsetting is only partial: within a maturity bucket, or across buckets through the
1.4/0.6 cross terms. The simulation nets every trade path by path, with the volatility actually calibrated to the
market. The balanced book shows the larger ratio. Its trades offset heavily in the simulation, but SA-CCR gives
negative MTM almost no credit: RC is 0 and the multiplier only falls to 0.946, because the 5% floor and the
exponential form are deliberately conservative.

**Zero threshold, MPoR 10 days (1.4x to 2.5x).** Both measures are now about the move over the margin period
of risk. SA-CCR scales the unmargined add-on by the margined maturity factor 1.5·√(10/250) = 0.30 and floors RC
at the MTA. The simulation measures the actual two-week move of the netted portfolio. The 1.5 multiplier in the
maturity factor and the bucket-level aggregation keep SA-CCR above the model. This is the setting where the two
agree most closely.

**Zero threshold, MPoR 20 days (ratio rises).** The SA-CCR add-on scales exactly with √MPoR: 15.96 / 11.28 =
1.415. The model's EEPE rises less: +27% balanced, +13% directional. In the simulation, part of the exposure comes
from the MTA and from the path between calls rather than from the pure √time increment. The step from 10 to 20 days
moves the model more than any threshold below the MTA would. This is the practical sense in which **MPoR matters
more than the threshold for a well-collateralised set.**

**Large threshold, 25mm (2.1x to 4.0x, the largest gap).** SA-CCR sets the replacement-cost floor to
TH + MTA − NICA = 26mm, whatever today's MTM. It assumes the exposure can sit just below the threshold without
triggering a call, and then adds the margined add-on on top. For the balanced book, that margined EAD
(1.4 × (26 + 0.834 × 11.28) = 49.6) exceeds the unmargined EAD (48.96), so the CRE52.2 cap applies. The simulation
only "sees" the threshold on paths where exposure exceeds it. The balanced book rarely reaches $25mm in the first
year, so its model EEPE (8.81) sits between the zero-threshold (4.65) and no-CSA (12.44) cases. **This is why SA-CCR
and IMM disagree most for large thresholds:** SA-CCR charges the threshold as if it were always fully used; the
model charges it only where the paths use it.

## Regime sensitivity

| Regime | 10Y normal vol | HW sigma | SA-CCR / model, no CSA (balanced / directional) | Zero threshold MPoR 10d |
|---|---|---|---|---|
| 2021-06-25 low rates | 49bp | 57bp | 5.62x / 2.96x | 4.04x / 3.22x |
| 2023-07-07 inverted, high vol | 109bp | 122bp | 1.77x / 1.44x | 1.71x / 1.77x |
| 2026-12-11 latest | 74bp | 82bp | 2.81x / 1.89x | 2.53x / 1.43x |

SA-CCR's supervisory factor does not respond to the market regime, while the simulation scales with calibrated
volatility. In the quiet 2021 market SA-CCR is up to 5.6x the model; in the 2023 high-vol market the gap narrows
to about 1.4-1.8x. A model EAD that looks low against SA-CCR in calm markets is therefore expected, and the gap
should not be read as model under-estimation without checking the volatility regime.
