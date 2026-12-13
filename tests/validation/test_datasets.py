"""Engine invariants across every market regime and several book datasets."""
import numpy as np
import pytest

from ccr.engine.book import DIRECTIONAL_PROFILE, LIMITS, generate_book
from ccr.engine.run import Engine
from ccr.marketdata.market import SNAPSHOTS

pytestmark = pytest.mark.validation

BOOKS = [("mixed60", 60, 11, None), ("directional40", 40, 23, DIRECTIONAL_PROFILE)]


@pytest.mark.parametrize("asof", list(SNAPSHOTS))
@pytest.mark.parametrize("name,n,seed,profile", BOOKS)
def test_exposure_invariants(markets, asof, name, n, seed, profile):
    m = markets[asof]
    eng = Engine(generate_book(m, n, seed, profile=profile), m, n_paths=2000, seed=5, runs_dir=None,
                 limits_table=LIMITS, persist_cubes=False).run()
    for ns, s in eng.states.items():
        r = s.result
        assert np.all(r.ee >= 0) and np.all(r.pfe95 >= 0)
        assert np.all(r.pfe99 >= r.pfe95 - 1e-6)
        assert np.all(np.diff(r.eee) >= -1e-9) and np.all(r.eee >= r.ee - 1e-9)
        assert r.eepe >= r.epe - 1e-9 and r.ead == pytest.approx(1.4 * r.eepe)
        # collateral can only reduce exposure relative to the same set without a CSA (IA >= 0 here)
        if s.ns.csa is not None:
            from ccr.exposure.collateral import apply_csa
            unc = apply_csa(s.V_all, eng.grid, None)
            assert r.eepe <= np.maximum.accumulate(unc.E.mean(0))[eng.grid.exposure_times <= 1].max() + 1e-6
        sa = eng.sa_ccr(ns)
        assert sa["EAD"] >= 0 and sa["addon"] >= 0
