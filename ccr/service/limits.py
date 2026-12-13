"""Limit monitor: PFE99 versus limit by tenor bucket, with an alert log."""
from __future__ import annotations

from datetime import datetime, timezone


class LimitMonitor:
    def __init__(self, service):
        self.service = service
        self.alerts: list[dict] = []

    def check(self, counterparty_id: str, reason: str = "") -> dict:
        res = self.service.check_limits(counterparty_id)
        for b in res["breaches"]:
            self.alerts.append({"at": datetime.now(timezone.utc).isoformat(), "counterparty_id": res["counterparty_id"],
                                "bucket": b["bucket"], "peak_pfe99": b["peak_pfe99"], "limit": b["limit"],
                                "utilisation_pct": b["utilisation_pct"], "reason": reason, "run_id": res["run_id"]})
        return res

    def check_all(self) -> list[dict]:
        return [self.check(c["counterparty_id"], "scheduled") for c in self.service.counterparties()]
