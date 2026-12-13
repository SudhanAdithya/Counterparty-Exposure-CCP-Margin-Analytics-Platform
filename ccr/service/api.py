"""FastAPI service: one endpoint per agent tool, plus run management, trade events and the agent.

Run locally:  uvicorn ccr.service.api:app --port 8000
The default engine (latest FRED snapshot, 60-trade seeded book, 10k paths) is built on first use;
POST /runs rebuilds it for another snapshot / book / path count.
"""
from __future__ import annotations

import os
import threading

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from ccr.engine.book import LIMITS, generate_book
from ccr.engine.run import Engine
from ccr.marketdata.market import build_market
from ccr.service.facade import RiskService
from ccr.service.schemas import AddTradeIn, AskIn, CCPMarginIn, DriversIn, GetExposureIn, NettingSetIn, RunIn, ShockIn
from ccr.service.worker import EventWorker


class AppState:
    def __init__(self):
        self.service: RiskService | None = None
        self.worker: EventWorker | None = None
        self.agent = None
        self.lock = threading.Lock()

    def build(self, req: RunIn, runs_dir=None) -> RiskService:
        mkt = build_market(req.asof)
        book = generate_book(mkt, req.n_trades, req.book_seed)
        eng = Engine(book, mkt, n_paths=req.n_paths, seed=req.seed, limits_table=LIMITS,
                     runs_dir=runs_dir if runs_dir is not None else os.environ.get("CCR_RUNS_DIR", "runs")).run()
        self.service = RiskService(eng)
        self.worker = EventWorker(self.service)
        self.agent = None
        return self.service

    def svc(self) -> RiskService:
        with self.lock:
            if self.service is None:
                self.build(RunIn(n_paths=int(os.environ.get("CCR_PATHS", "10000"))))
            return self.service


def create_app(state: AppState | None = None) -> FastAPI:
    st = state or AppState()
    app = FastAPI(title="Counterparty Exposure & CCP Margin Analytics", version="1.0.0")
    app.state.ccr = st

    def guard(fn, *a, **k):
        try:
            return fn(*a, **k)
        except KeyError as e:
            raise HTTPException(404, str(e).strip("'\"")) from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/health")
    def health():
        s = st.service
        return {"status": "ok", "engine_ready": s is not None, "run_id": s.engine.run_id if s else None}

    @app.post("/runs")
    def new_run(req: RunIn):
        with st.lock:
            svc = st.build(req)
        e = svc.engine
        return {"run_id": e.run_id, "asof": str(e.market.asof), "n_trades": len(e.trades), "n_paths": e.n_paths,
                "timings_s": e.timer.t, "netting_sets": {k: s.result.summary() for k, s in e.states.items()}}

    @app.get("/counterparties")
    def counterparties():
        return st.svc().counterparties()

    @app.post("/tools/get_exposure")
    def get_exposure(req: GetExposureIn):
        return guard(st.svc().get_exposure, req.netting_set_id, req.counterparty_id, req.metric)

    @app.get("/exposure/{netting_set_id}")
    def exposure(netting_set_id: str, metric: str = "pfe99"):
        return guard(st.svc().get_exposure, netting_set_id, None, metric)

    @app.post("/tools/add_hypothetical_trade")
    def add_trade(req: AddTradeIn):
        return guard(st.svc().add_hypothetical_trade, req.trade, req.netting_set_id, req.counterparty_id)

    @app.post("/tools/apply_shock")
    def shock(req: ShockIn):
        return guard(st.svc().apply_shock, req.netting_set_id, req.counterparty_id, req.rates_bp, req.fx_pct)

    @app.post("/tools/compare_sa_ccr")
    def saccr(req: NettingSetIn):
        return guard(st.svc().compare_sa_ccr, req.netting_set_id, req.counterparty_id)

    @app.post("/tools/explain_drivers")
    def drivers(req: DriversIn):
        return guard(st.svc().explain_drivers, req.netting_set_id, req.counterparty_id, req.top)

    @app.get("/tools/check_limits/{counterparty_id}")
    def limits(counterparty_id: str):
        return guard(st.svc().check_limits, counterparty_id)

    @app.post("/tools/get_ccp_margin")
    def ccp_margin(req: CCPMarginIn):
        return guard(st.svc().get_ccp_margin, req.counterparty_id, req.model)

    @app.post("/tools/run_ccp_stress")
    def ccp_stress():
        return guard(st.svc().run_ccp_stress)

    @app.post("/trades")
    def book_trade(req: AddTradeIn):
        st.svc()
        eid = st.worker.submit({"type": "TradeBooked", "trade": req.trade, "netting_set_id": req.netting_set_id,
                                "counterparty_id": req.counterparty_id})
        processed = st.worker.drain()          # synchronous in v1; worker.start() makes it asynchronous
        return {"event_id": eid, "processed": processed}

    @app.get("/alerts")
    def alerts():
        st.svc()
        return st.worker.monitor.alerts

    @app.post("/agent/ask")
    def ask(req: AskIn):
        from ccr.agent.graph import ExposureAgent
        svc = st.svc()
        if st.agent is None:
            st.agent = ExposureAgent(svc)
        return JSONResponse(st.agent.ask(req.question))

    return app


app = create_app()
