"""Test 5 (PFE convergence) and test 6 (collateral wiring + CSA monotonicity)."""
import numpy as np
import pytest

from ccr.domain.models import CSA
from ccr.exposure.collateral import apply_csa
from ccr.pricing.fx_forward import price_fx_paths
from ccr.pricing.irs import par_rate, price_swap_paths
from ccr.pricing.schedules import FXSchedule, SwapSchedule
from ccr.scenarios.generator import simulate
from ccr.scenarios.time_grid import build_time_grid


def _portfolio_value(m, grid, n, seed):
    sc = simulate(m, grid, n, seed)
    k = par_rate(SwapSchedule.regular(0, 10, 0, 1, True), m)
    v = price_swap_paths(SwapSchedule.regular(0.0, 10.0, k, 1e8, True), sc).astype(np.float64)
    v += price_fx_paths(FXSchedule(2.0, m.fx_spot, 5e7, 1.0), sc)
    return v, sc


@pytest.mark.validation
def test_pfe_converges(mkt):
    grid = build_time_grid(10.0, (10,))
    t = grid.exposure_times
    res = {}
    for n in (1_000, 5_000, 20_000, 50_000):
        v, _ = _portfolio_value(mkt, grid, n, 42)
        pfe = np.quantile(np.maximum(v[:, grid.exposure_idx], 0), 0.99, axis=0)
        res[n] = (np.trapezoid(pfe, t) / t[-1], pfe.max())
    avg_change = abs(res[20_000][0] - res[50_000][0]) / res[50_000][0]
    peak_change = abs(res[20_000][1] - res[50_000][1]) / res[50_000][1]
    assert avg_change < 0.01, avg_change
    assert peak_change < 0.01, peak_change
    # Monte Carlo dispersion across seeds shrinks with the path count (~1/sqrt(n))
    def spread(n):
        vals = []
        for seed in (101, 102, 103, 104, 105):
            v, _ = _portfolio_value(mkt, grid, n, seed)
            pfe = np.quantile(np.maximum(v[:, grid.exposure_idx], 0), 0.99, axis=0)
            vals.append(np.trapezoid(pfe, t) / t[-1])
        return np.std(vals, ddof=1)
    assert spread(1_000) > spread(10_000)


@pytest.mark.validation
def test_zero_threshold_zero_mpor_gives_near_zero_exposure(mkt):
    grid = build_time_grid(10.0, (0, 10))
    v, _ = _portfolio_value(mkt, grid, 5_000, 7)
    unc = apply_csa(v, grid, None).E.mean(0)
    col = apply_csa(v, grid, CSA(threshold_cpty=0, threshold_bank=0, mta=0, mpor_days=0)).E.mean(0)
    assert col.max() <= 0.005 * unc.max()


@pytest.mark.validation
def test_csa_monotonicity(mkt):
    grid = build_time_grid(10.0, (5, 10, 20))
    v, _ = _portfolio_value(mkt, grid, 5_000, 8)

    def eepe(csa):
        e = apply_csa(v, grid, csa).E.mean(0)
        return np.maximum.accumulate(e)[grid.exposure_times <= 1.0].mean()

    base = CSA(mpor_days=10)
    assert eepe(CSA(mpor_days=5)) < eepe(base) < eepe(CSA(mpor_days=20))            # MPoR increases exposure
    assert eepe(base) < eepe(CSA(threshold_cpty=5e6, threshold_bank=5e6)) < eepe(None)  # threshold in between
    assert eepe(CSA(mta=1e6)) >= eepe(base) - 1e-6                                    # MTA never reduces exposure
    assert eepe(CSA(independent_amount=2e6)) < eepe(base)                             # IA reduces exposure
