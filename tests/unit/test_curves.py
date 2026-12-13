"""Test 1: the bootstrapped curve reprices its input instruments (error < 0.1bp), for every snapshot."""
import numpy as np
import pytest

from ccr.margin.fast_reval import bootstrap_batch, lndf_batch
from ccr.marketdata.curves import DiscountCurve, Instrument, bootstrap_ois
from ccr.marketdata.market import QUOTE_COLS, SNAPSHOTS


@pytest.mark.parametrize("asof", list(SNAPSHOTS))
def test_curve_reprices_inputs(markets, asof):
    m = markets[asof]
    errs = [(i.implied_value(m.usd) - i.rate) * 1e4 for i in m.instruments]
    assert max(abs(e) for e in errs) < 0.1


def test_bootstrap_synthetic_inverted_and_negative():
    insts = [Instrument("deposit", 1 / 365, -0.005), Instrument("deposit", 0.25, -0.004),
             Instrument("ois", 2, 0.06), Instrument("ois", 5, 0.045), Instrument("ois", 10, 0.035),
             Instrument("ois", 30, 0.03)]
    res = bootstrap_ois(insts)
    assert np.max(np.abs(res.errors_bp)) < 0.1


def test_log_linear_interpolation_gives_flat_forwards():
    c = DiscountCurve(np.array([1.0, 2.0]), np.array([-0.03, -0.07]))
    f1 = c.inst_forward(np.array([1.2, 1.5, 1.8]))
    assert np.allclose(f1, 0.04, atol=1e-6)
    assert c.df(0.0) == pytest.approx(1.0)


@pytest.mark.parametrize("asof", list(SNAPSHOTS))
def test_vectorised_bootstrap_matches_scalar(markets, asof):
    m = markets[asof]
    q = np.array([m.quotes[c] for c in QUOTE_COLS])
    L = bootstrap_batch(q[None, :])
    assert np.max(np.abs(L[0] - m.usd.log_dfs)) < 1e-12
    t = np.array([0.01, 0.4, 1.3, 4.4, 8.0, 17.0, 29.0, 35.0])
    assert np.max(np.abs(np.exp(lndf_batch(L, t))[0] - m.usd.df(t))) < 1e-12
