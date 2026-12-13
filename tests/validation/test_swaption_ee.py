"""Test 4: discounted EE of an uncollateralised swap equals the Jamshidian swaption price at each reset
date, within 3 standard errors (end-to-end check of scenarios + pricer + exposure)."""
import numpy as np
import pytest

from ccr.pricing.irs import par_rate, price_swap_paths
from ccr.pricing.schedules import SwapSchedule
from ccr.pricing.swaption import swaption_strip
from ccr.scenarios.generator import simulate
from ccr.scenarios.time_grid import build_time_grid

N = 20_000


@pytest.mark.validation
@pytest.mark.parametrize("asof", ["2021-06-25", "2023-07-07", "2026-12-11"])
@pytest.mark.parametrize("payer,moneyness_bp", [(True, 0), (False, 0), (True, 75), (False, -75)])
def test_discounted_ee_equals_swaption(markets, asof, payer, moneyness_bp):
    m = markets[asof]
    k = par_rate(SwapSchedule.regular(0.0, 10.0, 0.0, 1.0, True), m) + moneyness_bp * 1e-4
    s = SwapSchedule.regular(0.0, 10.0, k, 1e8, payer)
    expiries = np.arange(1, 10).astype(float)
    g = build_time_grid(10.0, (10,), extra_times=expiries)
    sc = simulate(m, g, N, seed=2024)
    cube = price_swap_paths(s, sc)
    idx = [int(np.flatnonzero(np.isclose(sc.times, T))[0]) for T in expiries]
    disc = np.maximum(cube[:, idx].astype(np.float64), 0.0) / sc.numeraire[:, idx]
    mc, se = disc.mean(0), disc.std(0, ddof=1) / np.sqrt(N)
    analytic = swaption_strip(s, expiries, m)
    z = (mc - analytic) / se
    assert np.all(np.abs(z) < 3.0), dict(zip(expiries, np.round(z, 2)))
