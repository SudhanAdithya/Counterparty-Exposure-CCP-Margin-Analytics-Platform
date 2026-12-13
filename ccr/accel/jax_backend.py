"""Optional JAX port of the two hot loops: the exact joint simulation and on-path swap pricing.

NumPy stays the reference implementation. Given the same normal draws, the JAX path reproduces the
NumPy cubes to ~1e-12 relative (tests/unit/test_jax_parity.py); with jax.random draws it is a
statistically equivalent engine. Run scripts/benchmark.py for the timing table.
"""
from __future__ import annotations

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    HAVE_JAX = True
except ImportError:  # pragma: no cover
    HAVE_JAX = False

from ccr.marketdata.market import MarketData
from ccr.pricing.schedules import SwapSchedule
from ccr.scenarios.time_grid import TimeGrid

EPS = 1e-9


def step_factors(mkt: MarketData, times: np.ndarray):
    dts = np.diff(times)
    L = np.stack([np.linalg.cholesky(mkt.hw.step_cov(dt, mkt.rho)) for dt in dts])
    e = np.exp(-mkt.hw.a * dts)
    return L, e, (1 - e) / mkt.hw.a


def normals_numpy(n_paths: int, n_steps: int, seed: int) -> np.ndarray:
    """Exactly the draws ccr.scenarios.generator.simulate makes (same order), shape [steps, P, 3]."""
    rng = np.random.default_rng(seed)
    return np.stack([rng.standard_normal((n_paths, 3)) for _ in range(n_steps)])


if HAVE_JAX:
    @jax.jit
    def _sim_core(Z, L, e, b):
        P = Z.shape[1]

        def step(carry, inp):
            x, I, W = carry
            z, Lk, ek, bk = inp
            n = z @ Lk.T
            x2 = x * ek + n[:, 0]
            I2 = I + x * bk + n[:, 1]
            W2 = W + n[:, 2]
            return (x2, I2, W2), (x2, I2, W2)

        z0 = jnp.zeros(P)
        _, (xs, Is, Ws) = jax.lax.scan(step, (z0, z0, z0), (Z, L, e, b))
        pad = lambda a: jnp.concatenate([jnp.zeros((1, P)), a], axis=0).T
        return pad(xs), pad(Is), pad(Ws)


def simulate_jax(mkt: MarketData, grid: TimeGrid, n_paths: int, seed: int, Z: np.ndarray | None = None):
    times = grid.times
    L, e, b = step_factors(mkt, times)
    if Z is None:
        Z = jax.random.normal(jax.random.PRNGKey(seed), (len(times) - 1, n_paths, 3), dtype=jnp.float64)
    x, I, W = _sim_core(jnp.asarray(Z), jnp.asarray(L), jnp.asarray(e), jnp.asarray(b))
    lnN = jnp.asarray(mkt.hw.phi_integral(times))[None, :] + I
    s = mkt.fx_vol
    fx = mkt.fx_spot * jnp.exp(lnN) * jnp.asarray(mkt.eur.df(times))[None, :] * \
        jnp.exp(-0.5 * s * s * jnp.asarray(times)[None, :] + s * W)
    return x, lnN, fx


def swap_tables(s: SwapSchedule, mkt: MarketData, times: np.ndarray):
    """Deterministic per-date tables so the jitted kernel is branch-free."""
    hw = mkt.hw
    T, n = len(times), len(s.fixed_pay)
    A = np.zeros((T, n)); B = np.zeros((T, n)); M = np.zeros((T, n))
    Aend = np.zeros(T); Bend = np.zeros(T); Ast = np.zeros(T); Bst = np.zeros(T)
    fwd = np.zeros(T); live = np.zeros(T)
    j0 = np.zeros(T, int); j1 = np.zeros(T, int); w = np.zeros(T); const = np.zeros(T); is_const = np.zeros(T)
    for k, t in enumerate(times):
        if t >= s.end - EPS:
            continue
        live[k] = 1
        m = s.fixed_pay > t + EPS
        A[k, m] = hw.zcb_A(t, s.fixed_pay[m]); B[k, m] = hw.B(t, s.fixed_pay[m]); M[k, m] = 1
        Aend[k] = hw.zcb_A(t, s.end); Bend[k] = hw.B(t, s.end)
        if t < s.start - EPS:
            fwd[k] = 1; Ast[k] = hw.zcb_A(t, s.start); Bst[k] = hw.B(t, s.start)
        else:
            tl = float(s.float_reset[s.float_reset <= t + EPS].max())
            if tl < 0:
                is_const[k], const[k] = 1, tl * mkt.sofr_fixing
            else:
                jj = int(np.searchsorted(times, tl))
                if jj < len(times) and abs(times[jj] - tl) < 1e-10:
                    j0[k] = j1[k] = jj
                else:
                    j0[k], j1[k] = jj - 1, jj
                    w[k] = (tl - times[jj - 1]) / (times[jj] - times[jj - 1])
    return tuple(jnp.asarray(a) for a in (A, B, M, Aend, Bend, Ast, Bst, fwd, live, j0, j1, w, const, is_const))


if HAVE_JAX:
    @jax.jit
    def _swap_kernel(x, lnN, acc, K, scale, A, B, M, Aend, Bend, Ast, Bst, fwd, live, j0, j1, w, const, is_const):
        def at(k):
            xk = x[:, k]
            Pf = A[k][None, :] * jnp.exp(-B[k][None, :] * xk[:, None]) * M[k][None, :]
            fixed = K * (Pf @ acc)
            P_end = Aend[k] * jnp.exp(-Bend[k] * xk)
            ln_reset = jnp.where(is_const[k] > 0, const[k], (1 - w[k]) * lnN[:, j0[k]] + w[k] * lnN[:, j1[k]])
            flt_spot = jnp.exp(lnN[:, k] - ln_reset) - P_end
            flt_fwd = Ast[k] * jnp.exp(-Bst[k] * xk) - P_end
            flt = jnp.where(fwd[k] > 0, flt_fwd, flt_spot)
            return live[k] * scale * (flt - fixed)
        return jax.lax.map(at, jnp.arange(x.shape[1])).T


def price_swap_jax(s: SwapSchedule, mkt: MarketData, times: np.ndarray, x, lnN):
    tabs = swap_tables(s, mkt, times)
    return _swap_kernel(x, lnN, jnp.asarray(s.fixed_acc), s.fixed_rate, s.sign * s.notional, *tabs)
