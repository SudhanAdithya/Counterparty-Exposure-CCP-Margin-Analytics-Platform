"""NumPy vs JAX (CPU) benchmark of the hot loops, plus end-to-end engine timings. Writes reports/benchmark.md."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ccr.engine.book import LIMITS, generate_book  # noqa: E402
from ccr.engine.run import Engine  # noqa: E402
from ccr.marketdata.market import build_market  # noqa: E402
from ccr.pricing.irs import price_swap_paths  # noqa: E402
from ccr.pricing.schedules import SwapSchedule  # noqa: E402
from ccr.scenarios.generator import simulate  # noqa: E402
from ccr.scenarios.time_grid import build_time_grid  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def best(fn, n=3):
    out, ts = None, []
    for _ in range(n):
        t0 = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t0)
    return min(ts), out


def main():
    m = build_market("2026-12-11")
    g = build_time_grid(31.0, (10, 20))
    P = 10_000
    rows = []
    t_np, sc = best(lambda: simulate(m, g, P, 1))
    rows.append(("Simulate 10k paths x %d dates" % len(g.times), t_np, None))
    s10 = SwapSchedule.regular(0.0, 10.0, 0.045, 1e8, True)
    s30 = SwapSchedule.regular(0.0, 30.0, 0.045, 1e8, True)
    t10, _ = best(lambda: price_swap_paths(s10, sc))
    t30, _ = best(lambda: price_swap_paths(s30, sc))
    try:
        import jax

        from ccr.accel.jax_backend import price_swap_jax, simulate_jax
        x, lnN, _ = simulate_jax(m, g, P, 1)
        jax.block_until_ready(x)
        tj, _ = best(lambda: jax.block_until_ready(simulate_jax(m, g, P, 1)[0]))
        price_swap_jax(s10, m, g.times, x, lnN).block_until_ready()
        price_swap_jax(s30, m, g.times, x, lnN).block_until_ready()
        tj10, _ = best(lambda: price_swap_jax(s10, m, g.times, x, lnN).block_until_ready())
        tj30, _ = best(lambda: price_swap_jax(s30, m, g.times, x, lnN).block_until_ready())
        rows[0] = (rows[0][0], t_np, tj)
        rows += [("Price 10y swap on all paths/dates", t10, tj10), ("Price 30y swap on all paths/dates", t30, tj30)]
        jax_ver = jax.__version__
    except ImportError:
        rows += [("Price 10y swap on all paths/dates", t10, None), ("Price 30y swap on all paths/dates", t30, None)]
        jax_ver = "not installed"
    e2e = []
    for n in (60, 200):
        t0 = time.perf_counter()
        eng = Engine(generate_book(m, n, 11 if n == 60 else 22), m, n_paths=P, seed=1, runs_dir=None, limits_table=LIMITS,
                     persist_cubes=False).run()
        e2e.append((n, time.perf_counter() - t0, eng.timer.t))
        del eng
    L = ["# Benchmark (2 CPU cores, no GPU)", "",
         f"JAX {jax_ver} on CPU, float64; NumPy is the reference implementation. Times are best of 3 (seconds), "
         "JAX after compilation.", "", "| Kernel | NumPy (s) | JAX CPU (s) | Speed-up |", "|---|---|---|---|"]
    for name, a, b in rows:
        L.append(f"| {name} | {a:.3f} | {b:.3f} | {a / b:.1f}x |" if b else f"| {name} | {a:.3f} | n/a | n/a |")
    L += ["", "| End-to-end run (10k paths) | Total (s) | Simulate (s) | Pricing (s) | Net+CSA+metrics (s) |", "|---|---|---|---|---|"]
    for n, tot, t in e2e:
        L.append(f"| {n} trades | {tot:.1f} | {t['grid+simulate']:.2f} | {t['pricing']:.1f} | {t['netting+collateral+metrics']:.2f} |")
    (ROOT / "reports" / "benchmark.md").write_text("\n".join(L) + "\n")
    (ROOT / "reports" / "benchmark.json").write_text(json.dumps({"kernels": rows, "e2e": [(n, t) for n, t, _ in e2e]}))
    print("\n".join(L))


if __name__ == "__main__":
    main()
