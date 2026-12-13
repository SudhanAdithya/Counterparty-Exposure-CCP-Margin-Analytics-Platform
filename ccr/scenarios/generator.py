"""Scenario generator: exact joint simulation of (x, int x, W_fx) under the USD risk-neutral measure.

The Hull-White factor x is an Ornstein-Uhlenbeck process, so (x, I = int x, W_fx) over a step is
jointly Gaussian with known covariance (HullWhite.step_cov). Sampling it exactly with a per-step
3x3 Cholesky factor means:
  * no Euler discretisation error on any grid spacing;
  * the bank-account numeraire N(t) = exp(int r) is exact (no trapezoid bias), so discounted ZCBs
    are martingales by construction (validation test 2);
  * the instantaneous rates/FX correlation rho is honoured exactly on every step size.

EURUSD: S(t) = S0 * N_usd(t) * P_eur(0,t) * exp(-sigma_fx^2 t / 2 + sigma_fx W(t)), i.e. lognormal with
drift r_usd(t) - f_eur(0,t) where r_usd is the simulated short rate and EUR rates are deterministic.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from ccr.marketdata.market import MarketData
from ccr.scenarios.time_grid import TimeGrid


@dataclass(frozen=True)
class ScenarioSet:
    times: np.ndarray         # [T]
    x: np.ndarray             # [P, T] Hull-White factor
    I: np.ndarray             # [P, T] int_0^t x(u) du
    fx: np.ndarray            # [P, T] EURUSD spot
    numeraire: np.ndarray     # [P, T] bank account
    seed: int
    params_hash: str
    data_hash: str
    grid: TimeGrid
    market: MarketData

    @property
    def n_paths(self) -> int:
        return self.x.shape[0]

    @property
    def log_numeraire(self) -> np.ndarray:
        return np.log(self.numeraire)

    def lnN_at(self, t: float) -> np.ndarray:
        """ln N(t) on each path at an arbitrary time by linear interpolation between grid dates.

        Exact on grid dates; between dates it interpolates the integrated short rate, which is the
        standard approximation for compounded-in-arrears fixings that fall between exposure dates.
        """
        times = self.times
        if t <= 0:
            return np.zeros(self.n_paths)
        j = int(np.searchsorted(times, t))
        if j < len(times) and abs(times[j] - t) < 1e-10:
            return self.log_numeraire[:, j]
        if j >= len(times):
            return self.log_numeraire[:, -1]
        w = (t - times[j - 1]) / (times[j] - times[j - 1])
        ln = self.log_numeraire
        return (1 - w) * ln[:, j - 1] + w * ln[:, j]


def params_hash(market: MarketData, grid: TimeGrid, n_paths: int, antithetic: bool) -> str:
    payload = json.dumps({"market": market.params(), "grid": grid.hash(), "paths": n_paths,
                          "antithetic": antithetic}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def simulate(market: MarketData, grid: TimeGrid, n_paths: int, seed: int,
             antithetic: bool = False) -> ScenarioSet:
    hw = market.hw
    times = grid.times
    T = len(times)
    rng = np.random.default_rng(seed)
    x = np.zeros((n_paths, T))
    I = np.zeros((n_paths, T))
    W = np.zeros((n_paths, T))
    half = n_paths // 2 if antithetic else n_paths
    for k in range(1, T):
        dt = times[k] - times[k - 1]
        L = np.linalg.cholesky(hw.step_cov(dt, market.rho))
        z = rng.standard_normal((half, 3))
        if antithetic:
            z = np.vstack([z, -z])[:n_paths]
        n = z @ L.T
        e = np.exp(-hw.a * dt)
        x[:, k] = x[:, k - 1] * e + n[:, 0]
        I[:, k] = I[:, k - 1] + x[:, k - 1] * (1 - e) / hw.a + n[:, 1]
        W[:, k] = W[:, k - 1] + n[:, 2]
    lnN = hw.phi_integral(times)[None, :] + I
    numeraire = np.exp(lnN)
    s = market.fx_vol
    fx = market.fx_spot * numeraire * market.eur.df(times)[None, :] * np.exp(-0.5 * s * s * times[None, :] + s * W)
    return ScenarioSet(times, x, I, fx, numeraire, seed,
                       params_hash(market, grid, n_paths, antithetic), market.data_hash, grid, market)
