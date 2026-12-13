"""REST API: every agent tool is reachable over HTTP and returns engine numbers with the run_id."""
import pytest
from fastapi.testclient import TestClient

from ccr.service.api import AppState, create_app
from ccr.service.facade import RiskService
from ccr.service.worker import EventWorker


@pytest.fixture(scope="module")
def client(small_engine):
    st = AppState()
    st.service = RiskService(small_engine)
    st.worker = EventWorker(st.service)
    return TestClient(create_app(st))


def test_health_and_counterparties(client):
    assert client.get("/health").json()["engine_ready"]
    cps = client.get("/counterparties").json()
    assert {c["counterparty_id"] for c in cps} == {"CPTY_A", "CPTY_B", "CPTY_C", "CPTY_D", "CPTY_E"}


def test_tool_endpoints(client, small_engine):
    rid = small_engine.run_id
    r = client.get("/exposure/NS_B").json()
    assert r["run_id"] == rid and r["ead"] == pytest.approx(small_engine.states["NS_B"].result.ead)
    r = client.post("/tools/add_hypothetical_trade", json={"counterparty_id": "CPTY_A", "trade": {
        "trade_type": "IRSwap", "tenor_years": 10, "notional": 5e7, "direction": "payer"}}).json()
    assert "incremental" in r and r["elapsed_ms"] < 2000
    assert client.post("/tools/apply_shock", json={"netting_set_id": "NS_C", "rates_bp": 50}).json()["shock"]["rates_bp"] == 50
    assert client.post("/tools/compare_sa_ccr", json={"netting_set_id": "NS_B"}).json()["sa_ccr_ead"] > 0
    assert len(client.post("/tools/explain_drivers", json={"netting_set_id": "NS_B", "top": 3}).json()["top"]) == 3
    assert client.get("/tools/check_limits/CPTY_E").json()["counterparty_id"] == "CPTY_E"
    assert client.post("/tools/get_ccp_margin", json={"counterparty_id": "CPTY_D"}).json()["im"]["HS_VaR99"] >= 0
    assert "cover_2" in client.post("/tools/run_ccp_stress").json()


def test_errors_are_http_errors(client):
    assert client.get("/exposure/NS_ZZ").status_code == 404
    bad = client.post("/tools/add_hypothetical_trade", json={"counterparty_id": "CPTY_A", "trade": {
        "trade_type": "IRSwap", "tenor_years": 99, "notional": 5e7, "direction": "payer"}})
    assert bad.status_code == 422


def test_agent_endpoint(client):
    r = client.post("/agent/ask", json={"question": "What is the EAD for NS_C?"}).json()
    assert r["grounded"] and r["tool_calls"][0]["name"] == "get_exposure" and r["run_ids"]
