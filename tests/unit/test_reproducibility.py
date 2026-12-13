"""Test 8: identical seed + inputs reproduce bitwise-identical cubes, metrics and run ids."""
import numpy as np

from ccr.engine.book import LIMITS, generate_book
from ccr.engine.run import Engine


def _run(mkt, seed):
    book = generate_book(mkt, 25, 7)
    return Engine(book, mkt, n_paths=1000, seed=seed, runs_dir=None, limits_table=LIMITS, persist_cubes=False).run()


def test_same_seed_bitwise_equal(mkt):
    a, b = _run(mkt, 99), _run(mkt, 99)
    assert a.run_id == b.run_id
    assert a.scen.params_hash == b.scen.params_hash
    for tid in a.trades:
        assert np.array_equal(a.cubes.get(tid), b.cubes.get(tid))
    for ns in a.states:
        ra, rb = a.states[ns].result, b.states[ns].result
        assert np.array_equal(ra.pfe99, rb.pfe99) and ra.eepe == rb.eepe and ra.ead == rb.ead


def test_different_seed_differs(mkt):
    a, b = _run(mkt, 1), _run(mkt, 2)
    assert a.run_id != b.run_id
    ns = next(iter(a.states))
    assert not np.array_equal(a.states[ns].result.ee, b.states[ns].result.ee)


def test_book_generator_is_seeded(mkt):
    assert generate_book(mkt, 40, 3).model_dump_json() == generate_book(mkt, 40, 3).model_dump_json()
    assert generate_book(mkt, 40, 3).model_dump_json() != generate_book(mkt, 40, 4).model_dump_json()


def test_data_hash_is_stable():
    from ccr.marketdata.fred_loader import load_history
    assert load_history()[2] == load_history()[2]
