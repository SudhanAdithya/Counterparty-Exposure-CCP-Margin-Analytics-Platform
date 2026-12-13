# Benchmark (2 CPU cores, no GPU)

JAX 0.12.1 on CPU, float64; NumPy is the reference implementation. Times are best of 3 (seconds), JAX after compilation.

| Kernel | NumPy (s) | JAX CPU (s) | Speed-up |
|---|---|---|---|
| Simulate 10k paths x 435 dates | 0.439 | 0.673 | 0.7x |
| Price 10y swap on all paths/dates | 0.624 | 0.257 | 2.4x |
| Price 30y swap on all paths/dates | 2.161 | 0.501 | 4.3x |

| End-to-end run (10k paths) | Total (s) | Simulate (s) | Pricing (s) | Net+CSA+metrics (s) |
|---|---|---|---|---|
| 60 trades | 11.2 | 0.34 | 10.2 | 0.65 |
| 200 trades | 42.0 | 0.41 | 40.5 | 1.05 |
