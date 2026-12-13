"""Event worker: trade booked/amended events trigger an incremental rerun and a limit check.

In-process queue (v1). The handler is transport-agnostic, so swapping the queue for Redis Streams
only changes `submit`/`_loop`.
"""
from __future__ import annotations

import queue
import threading
import time
import uuid

from ccr.service.limits import LimitMonitor


class EventWorker:
    def __init__(self, service, monitor: LimitMonitor | None = None):
        self.service = service
        self.monitor = monitor or LimitMonitor(service)
        self.q: queue.Queue = queue.Queue()
        self.processed: list[dict] = []
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.lock = threading.Lock()

    def submit(self, event: dict) -> str:
        event = {"event_id": str(uuid.uuid4())[:8], "submitted_at": time.time(), **event}
        self.q.put(event)
        return event["event_id"]

    def handle(self, event: dict) -> dict:
        t0 = time.perf_counter()
        with self.lock:
            if event["type"] in ("TradeBooked", "TradeAmended"):
                res = self.service.book_trade(event["trade"], event.get("netting_set_id"), event.get("counterparty_id"))
                cid = self.service.engine.states[res["netting_set_id"]].ns.counterparty_id
                lim = self.monitor.check(cid, reason=f"{event['type']} {res['trade']['trade_id']}")
                out = {"event_id": event["event_id"], "type": event["type"], "status": "processed",
                       "netting_set_id": res["netting_set_id"], "trade_id": res["trade"]["trade_id"],
                       "incremental": res["incremental"], "limit_breaches": lim["breaches"]}
            else:
                out = {"event_id": event["event_id"], "type": event["type"], "status": "ignored"}
        out["latency_ms"] = (time.perf_counter() - t0) * 1000
        self.processed.append(out)
        return out

    def drain(self) -> list[dict]:
        out = []
        while not self.q.empty():
            out.append(self.handle(self.q.get()))
        return out

    def _loop(self):
        while not self._stop.is_set():
            try:
                ev = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self.handle(ev)
            except Exception as e:  # keep the worker alive; record the failure
                self.processed.append({"event_id": ev.get("event_id"), "status": "error", "error": str(e)})

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()
