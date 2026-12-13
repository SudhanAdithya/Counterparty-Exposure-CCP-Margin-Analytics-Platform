"""Test 7: SA-CCR reproduces the published BCBS worked examples exactly.

Sources: BCBS 279 Annex 4a / CRE99 Example 1 (interest-rate netting set, EAD 569,629) and the
CRE99.98-99.115 margin-agreement replacement-cost examples (amounts in EUR millions).
"""
import numpy as np
import pytest

from ccr.domain.models import CSA
from ccr.regulatory.sa_ccr import SACCRTrade, maturity_factor, sa_ccr_ead, supervisory_duration

pytestmark = pytest.mark.validation


def example1():
    return [SACCRTrade("1", "IR", "USD", 10_000_000, 0, 10, 10, 1.0, 30_000),
            SACCRTrade("2", "IR", "USD", 10_000_000, 0, 4, 4, -1.0, -20_000),
            SACCRTrade("3", "IR", "EUR", 5_000_000, 1, 11, 1, -0.27, 50_000)]


def test_bcbs_example_1_exact():
    r = sa_ccr_ead(example1())
    assert round(10_000_000 * supervisory_duration(0, 10)) == 78_693_868
    assert round(10_000_000 * supervisory_duration(0, 4)) == 36_253_849
    assert round(5_000_000 * supervisory_duration(1, 11)) == 37_427_961
    assert round(r["addon_ir"]["hedging_sets"]["USD"]["effective_notional"]) == 59_269_963
    assert round(r["addon_ir"]["hedging_sets"]["EUR"]["effective_notional"]) == 10_105_550
    assert round(r["addon"]) == 346_878
    assert r["RC"] == 60_000 and r["multiplier"] == 1.0
    assert round(r["EAD"]) == 569_629


@pytest.mark.parametrize("V,C,TH,MTA,NICA,rc", [
    (80, 90, 0, 1, 10, 0.0),      # CRE99 example 1
    (80, 79.5, 0, 1, 0, 1.0),     # example 2
    (-50, -50, 0, 0, 0, 0.0),     # example 3 (bankruptcy-remote IM)
    (-50, -60, 0, 0, -10, 10.0),  # example 4 (IM not bankruptcy remote)
    (50, 80, 0, 0, 20, 0.0),      # example 5 (maintenance margin)
])
def test_cre99_margined_replacement_cost(V, C, TH, MTA, NICA, rc):
    t = [SACCRTrade("x", "IR", "USD", 1.0, 0, 5, 5, 1.0, V)]
    csa = CSA(threshold_cpty=TH, mta=MTA, independent_amount=NICA)
    r = sa_ccr_ead(t, collateral=C, csa=csa, cap_margined=False)
    assert r["RC"] == pytest.approx(rc)


def test_margined_maturity_factor_and_floor():
    assert maturity_factor(5, True, 10) == pytest.approx(1.5 * np.sqrt(10 / 250))   # 0.3
    assert maturity_factor(0.25, False) == pytest.approx(0.5)
    assert maturity_factor(0.001, False) == pytest.approx(np.sqrt(10 / 250))        # 10 business-day floor
    # deep over-collateralisation: multiplier floored at 5%
    r = sa_ccr_ead(example1(), collateral=1e9)
    assert r["multiplier"] == pytest.approx(0.05, abs=1e-6)


def test_fx_hedging_set_hand_computed():
    # long EUR 10mm 6M (MF sqrt(0.5)), short EUR 4mm 2Y (MF 1), spot 1.10: EffNot = |11e6*0.70711 - 4.4e6|
    t = [SACCRTrade("a", "FX", "EURUSD", 11e6, 0, 0.5, 0.5, 1.0, 0), SACCRTrade("b", "FX", "EURUSD", 4.4e6, 0, 2, 2, -1.0, 0)]
    r = sa_ccr_ead(t)
    eff = abs(11e6 * np.sqrt(0.5) - 4.4e6)
    assert r["addon_fx"]["addon"] == pytest.approx(0.04 * eff)
    assert r["EAD"] == pytest.approx(1.4 * 0.04 * eff)


def test_margined_cap_at_unmargined():
    t = [SACCRTrade("x", "IR", "USD", 1e6, 0, 1, 1, 1.0, 0.0)]
    csa = CSA(threshold_cpty=50e6, mta=1e6)                   # huge threshold -> margined RC floor dominates
    r = sa_ccr_ead(t, collateral=0.0, csa=csa)
    assert r["cap_applied"] and r["EAD"] == pytest.approx(r["EAD_unmargined"]) and r["EAD_uncapped"] > r["EAD"]
