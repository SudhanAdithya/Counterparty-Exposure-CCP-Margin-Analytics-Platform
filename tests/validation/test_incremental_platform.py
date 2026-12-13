"""Test 9 (incremental == full rerun, < 1 s pre-deal on 10k paths), Zarr cube store, event worker."""
import gc
import time

import numpy as np
import pytest
from dateutil.relativedelta import relativedelta

from ccr.domain.models import FXForward, IRSwap
from ccr.engine.book import LIMITS, generate_book
from ccr.engine.run import Engine
from ccr.service.facade import RiskService
from ccr.service.schemas import SwapSpec
from ccr.service.worker import EventWorker

pytestmark = pytest.mark.validation


@pytest.fixture(scope="module")
def big_engine(mkt, tmp_path_factory):
    book = generate_book(mkt, 40, 5)
    return Engine(book, mkt, n_paths=10_000, seed=77, runs_dir=tmp_path_factory.mktemp("runs"),
                  limits_table=LIMITS).run()


def _new_trades(mkt):
    a = mkt.asof
    return [IRSwap(trade_id="NEW-SWP", netting_set_id="NS_A1", notional=5e7, start=a, maturity=a + relativedelta(years=10),
                   fixed_rate=0.045, pay_fixed=True),
            FXForward(trade_id="NEW-FX", netting_set_id="NS_C", notional=3e7, start=a, maturity=a + relativedelta(months=18),
                      strike=1.09, buy_base=False)]


def test_incremental_equals_full_rerun(mkt, big_engine):
    for trade in _new_trades(mkt):
        ns = trade.netting_set_id
        inc = big_engine.whatif_trade(ns, trade)
        book2 = big_engine.book.model_copy(deep=True)
        book2.trades.append(trade)
        full = Engine(book2, mkt, n_paths=10_000, seed=77, runs_dir=None, limits_table=LIMITS, persist_cubes=False).run()
        r_full = full.states[ns].result
        assert inc["after"]["eepe"] == pytest.approx(r_full.eepe, rel=1e-5)
        assert inc["after"]["peak_pfe99"] == pytest.approx(r_full.peak_pfe99, rel=1e-5)
        assert inc["after"]["ead"] == pytest.approx(r_full.ead, rel=1e-5)
        del full
        gc.collect()


def test_predeal_latency_under_one_second(mkt, big_engine):
    trade = _new_trades(mkt)[0]
    big_engine.whatif_trade("NS_A1", trade)          # warm-up
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        big_engine.whatif_trade("NS_A1", trade)
        times.append(time.perf_counter() - t0)
    assert min(times) < 1.0, times


def test_zarr_cube_store_round_trip(big_engine):
    tid = big_engine.book.trades[0].trade_id
    cube = big_engine.cubes.get(tid)
    big_engine.cubes._cache.pop(tid)
    again = big_engine.cubes.get(tid)                # read back from Zarr
    assert again.dtype == np.float32 and np.array_equal(cube, again)


def test_event_worker_books_trade_and_checks_limits(mkt):
    eng = Engine(generate_book(mkt, 20, 9), mkt, n_paths=2000, seed=3, runs_dir=None, limits_table=LIMITS,
                 persist_cubes=False).run()
    svc = RiskService(eng)
    w = EventWorker(svc)
    before = eng.states["NS_A1"].result.ead
    n_before = len(eng.states["NS_A1"].trade_ids)
    w.submit({"type": "TradeBooked", "counterparty_id": "CPTY_A",
              "trade": SwapSpec(tenor_years=10, notional=5e8, direction="receiver")})
    out = w.drain()
    assert out[0]["status"] == "processed"
    assert len(eng.states["NS_A1"].trade_ids) == n_before + 1
    assert eng.states["NS_A1"].result.ead != before
    assert "limit_breaches" in out[0]
