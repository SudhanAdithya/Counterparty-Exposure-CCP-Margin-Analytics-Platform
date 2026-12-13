"""Test 3: time-0 prices on the paths equal analytic curve prices (error < 0.01% of notional)."""
from datetime import timedelta

import numpy as np
import pytest
from dateutil.relativedelta import relativedelta

from ccr.domain.models import FXForward, IRSwap
from ccr.marketdata.market import SNAPSHOTS
from ccr.pricing.irs import par_rate
from ccr.pricing.registry import price, price_t0
from ccr.pricing.schedules import SwapSchedule
from ccr.scenarios.generator import simulate
from ccr.scenarios.time_grid import build_time_grid


def _trades(m):
    a = m.asof
    return [
        IRSwap(trade_id="spot", netting_set_id="X", notional=1e8, start=a, maturity=a + relativedelta(years=10),
               fixed_rate=0.04, pay_fixed=True),
        IRSwap(trade_id="fwd", netting_set_id="X", notional=5e7, start=a + relativedelta(months=6),
               maturity=a + relativedelta(years=5, months=6), fixed_rate=0.035, pay_fixed=False, float_freq=12),
        IRSwap(trade_id="seasoned", netting_set_id="X", notional=2.5e7, start=a - timedelta(days=400),
               maturity=a - timedelta(days=400) + relativedelta(years=7), fixed_rate=0.03, pay_fixed=True),
        FXForward(trade_id="fx1", netting_set_id="X", notional=4e7, start=a, maturity=a + relativedelta(months=18),
                  strike=1.12, buy_base=True),
        FXForward(trade_id="fx2", netting_set_id="X", notional=1e7, start=a, maturity=a + relativedelta(months=3),
                  strike=1.05, buy_base=False),
    ]


@pytest.mark.parametrize("asof", list(SNAPSHOTS))
def test_t0_path_price_matches_analytic(markets, asof):
    m = markets[asof]
    sc = simulate(m, build_time_grid(8.0, (10,)), 64, seed=1)
    for t in _trades(m):
        on_path = price(t, sc)[:, 0].astype(np.float64)
        assert np.allclose(on_path, on_path[0])                # deterministic at t=0
        err = abs(on_path[0] - price_t0(t, m)) / t.notional
        assert err < 1e-4, (t.trade_id, err)


@pytest.mark.parametrize("asof", list(SNAPSHOTS))
def test_par_swap_has_zero_value(markets, asof):
    m = markets[asof]
    s = SwapSchedule.regular(0.0, 7.0, 0.0, 1e8, True)
    k = par_rate(s, m)
    s2 = SwapSchedule.regular(0.0, 7.0, k, 1e8, True)
    from ccr.pricing.irs import price_swap_t0
    assert abs(price_swap_t0(s2, m)) < 1e-6 * 1e8


def test_fx_forward_at_forward_strike_is_zero(mkt):
    from ccr.pricing.fx_forward import fx_forward_rate
    T = mkt.asof + relativedelta(years=2)
    k = fx_forward_rate((T - mkt.asof).days / 365.0, mkt)
    f = FXForward(trade_id="f", netting_set_id="X", notional=1e8, start=mkt.asof, maturity=T, strike=k, buy_base=True)
    assert abs(price_t0(f, mkt)) < 1e-6 * 1e8


def test_matured_trades_have_zero_value_after_maturity(mkt):
    sc = simulate(mkt, build_time_grid(5.0, (10,)), 32, seed=2)
    t = _trades(mkt)[4]
    cube = price(t, sc)
    after = sc.times >= 0.25 + 1e-6
    assert np.all(cube[:, after] == 0)
