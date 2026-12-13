import os

import pytest

os.environ.setdefault("CCR_RUNS_DIR", "/tmp/ccr-test-runs")

from ccr.engine.book import LIMITS, generate_book  # noqa: E402
from ccr.engine.run import Engine  # noqa: E402
from ccr.marketdata.market import SNAPSHOTS, build_market  # noqa: E402
from ccr.service.facade import RiskService  # noqa: E402


@pytest.fixture(scope="session")
def markets():
    return {d: build_market(d) for d in SNAPSHOTS}


@pytest.fixture(scope="session")
def mkt(markets):
    return markets["2026-12-11"]


@pytest.fixture(scope="session")
def book(mkt):
    return generate_book(mkt, 60, 11)


@pytest.fixture(scope="session")
def small_engine(mkt, book):
    return Engine(book.model_copy(deep=True), mkt, n_paths=2000, seed=1, runs_dir=None,
                  limits_table=LIMITS, persist_cubes=False).run()


@pytest.fixture(scope="session")
def service(small_engine):
    return RiskService(small_engine)
