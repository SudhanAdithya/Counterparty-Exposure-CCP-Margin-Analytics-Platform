"""Test 2: discounted ZCBs (USD) and EUR ZCBs converted to USD are martingales on the simulated paths."""
import numpy as np
import pytest

from ccr.marketdata.market import SNAPSHOTS
from ccr.scenarios.generator import simulate
from ccr.scenarios.time_grid import build_time_grid

N = 20_000


@pytest.mark.parametrize("asof", list(SNAPSHOTS))
def test_discounted_zcb_martingale(markets, asof):
    m = markets[asof]
    g = build_time_grid(20.0, (10,))
    sc = simulate(m, g, N, seed=123 + list(SNAPSHOTS).index(asof))
    for k in np.linspace(5, len(g.times) - 2, 8).astype(int):
        t = sc.times[k]
        for tau in (1.0, 5.0, 10.0):
            d = m.hw.zcb(t, t + tau, sc.x[:, k]) / sc.numeraire[:, k]
            z = (d.mean() - m.usd.df(t + tau)) / (d.std(ddof=1) / np.sqrt(N))
            assert abs(z) < 3.0, (t, tau, z)
            f = sc.fx[:, k] * m.eur.df(t + tau) / m.eur.df(t) / sc.numeraire[:, k]
            zf = (f.mean() - m.fx_spot * m.eur.df(t + tau)) / (f.std(ddof=1) / np.sqrt(N))
            assert abs(zf) < 3.0, (t, tau, zf)


def test_numeraire_martingale_identity(mkt):
    """E[1/N(t)] = P(0,t): the numeraire itself prices ZCBs."""
    g = build_time_grid(30.0, (10,))
    sc = simulate(mkt, g, N, seed=9)
    for k in (20, 80, len(g.times) - 1):
        d = 1.0 / sc.numeraire[:, k]
        z = (d.mean() - mkt.usd.df(sc.times[k])) / (d.std(ddof=1) / np.sqrt(N))
        assert abs(z) < 3.0


def test_correlation_honoured(mkt):
    """Instantaneous rates/FX correlation over a short step matches the calibrated rho."""
    g = build_time_grid(1.0, (10,))
    sc = simulate(mkt, g, 50_000, seed=5)
    k = 1
    dt = sc.times[k]
    dx = sc.x[:, k]
    dlnfx = np.log(sc.fx[:, k] / mkt.fx_spot)
    rho_hat = np.corrcoef(dx, dlnfx)[0, 1]
    assert dt < 0.03
    assert abs(rho_hat - mkt.rho) < 0.03
