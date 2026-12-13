"""CCP margin module: revaluation exactness, IM model sanity, backtest statistics, stress aggregation."""
import numpy as np
import pytest

from ccr.margin.ccp import CCPMarginModel, ScenarioPnL, breach_statistics, stress_test, var_loss
from ccr.marketdata.fred_loader import load_history
from ccr.pricing.registry import price_t0


@pytest.fixture(scope="module")
def hist():
    return load_history()[0]


def test_scenario_pnl_zero_shift_and_full_reval(mkt, book):
    trades = book.trades[:20]
    sp = ScenarioPnL(trades, mkt)
    assert sp.v0 == pytest.approx(sum(price_t0(t, mkt) for t in trades), rel=1e-10, abs=1e-4)
    assert np.allclose(sp.pnl(np.zeros((1, 7))), 0.0, atol=1e-4)
    # a +50bp parallel shift of quotes, revalued with the scalar engine, matches the vectorised engine
    dq = np.array([[0.005] * 6 + [0.0]])
    shocked = mkt.with_quotes({k: v + 0.005 for k, v in mkt.quotes.items()})
    exact = sum(price_t0(t, shocked) for t in trades) - sp.v0
    assert sp.pnl(dq)[0] == pytest.approx(exact, rel=1e-9, abs=1e-3)


def test_var_loss_quantile():
    pnl = -np.arange(1, 101, dtype=float)       # losses 1..100
    assert var_loss(pnl, 0.99) == 100.0 or var_loss(pnl, 0.99) == 99.0


def test_kupiec_and_traffic_light():
    rng = np.random.default_rng(0)
    good = rng.random(250) < 0.01
    s = breach_statistics(good, 0.01)
    assert s["n_obs"] == 250 and s["traffic_light"] in ("green", "yellow")
    bad = np.zeros(250, bool); bad[:15] = True
    s2 = breach_statistics(bad, 0.01)
    assert s2["traffic_light"] == "red" and s2["kupiec_pvalue"] < 0.01
    assert s2["christoffersen_pvalue"] < 0.05              # clustered breaches


def test_im_models_consistent(mkt, book, hist):
    trades = [t for t in book.trades if t.netting_set_id == "NS_B"]
    cm = CCPMarginModel(trades, mkt, hist)
    cur = cm.current_im()
    assert cur["HS_VaR99"] > 0 and cur["APC_IM"] >= cur["HS_VaR99"] and cur["HS_ES99"] >= cur["HS_VaR99"]
    mc = CCPMarginModel.im_monte_carlo(trades, mkt, 20000)
    assert 0.5 < mc / cur["HS_VaR99"] < 2.0              # model IM and historical IM in the same range
    bt = cm.backtest("HS")
    assert bt["n_obs"] > 250 and bt["traffic_light"] in ("green", "yellow")
    for b in bt["breaches"]:
        assert b["loss"] > b["im"] and b["driver"] in ("SOFR", "DGS3MO", "DGS2", "DGS5", "DGS10", "DGS30", "lnFX")


def test_stress_cover2(mkt, book, hist):
    members = {}
    for ns in book.netting_sets:
        members.setdefault(ns.counterparty_id, []).extend(book.trades_for(ns.netting_set_id))
    out = stress_test(members, mkt, hist, {m: 0.0 for m in members})
    unc = sorted((v["uncovered"] for v in out["members"].values()), reverse=True)
    assert out["cover_1"] == pytest.approx(unc[0]) and out["cover_2"] == pytest.approx(unc[0] + unc[1])
    assert "hist_covid_mar2020_4w" in out["scenarios"]
