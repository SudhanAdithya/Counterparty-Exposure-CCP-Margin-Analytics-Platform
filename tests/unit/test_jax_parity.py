"""The optional JAX backend reproduces the NumPy reference given the same normal draws."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from ccr.accel.jax_backend import normals_numpy, price_swap_jax, simulate_jax  # noqa: E402
from ccr.pricing.irs import price_swap_paths  # noqa: E402
from ccr.pricing.schedules import SwapSchedule  # noqa: E402
from ccr.scenarios.generator import simulate  # noqa: E402
from ccr.scenarios.time_grid import build_time_grid  # noqa: E402


def test_jax_matches_numpy(mkt):
    g = build_time_grid(12.0, (10,))
    P, seed = 500, 11
    ref = simulate(mkt, g, P, seed)
    x, lnN, fx = simulate_jax(mkt, g, P, seed, Z=normals_numpy(P, len(g.times) - 1, seed))
    assert np.allclose(np.asarray(x), ref.x, rtol=0, atol=1e-12)
    assert np.allclose(np.asarray(fx), ref.fx, rtol=1e-10)
    s = SwapSchedule.regular(0.0, 10.0, 0.045, 1e8, True)
    cube_np = price_swap_paths(s, ref, out_dtype=np.float64)
    cube_jx = np.asarray(price_swap_jax(s, mkt, g.times, x, lnN))
    assert np.max(np.abs(cube_np - cube_jx)) < 1e-6 * 1e8
