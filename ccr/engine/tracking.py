"""Run tracking: every run logs seed, parameters, data hash, params hash, git SHA, timings and metrics.

Writes runs/<run_id>/run.json and appends to runs/index.jsonl. If MLflow is installed and
CCR_MLFLOW=1, the same record is also logged to MLflow.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from ccr.config import ROOT, RUNS_DIR


def git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, timeout=5)
        sha = out.stdout.strip() or "uncommitted"
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True,
                               timeout=5).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def make_run_id(seed: int, params_hash: str, data_hash: str, book_hash: str) -> str:
    h = hashlib.sha256(f"{seed}|{params_hash}|{data_hash}|{book_hash}".encode()).hexdigest()[:10]
    return f"run-{h}"


class RunTracker:
    def __init__(self, runs_dir: Path | None = RUNS_DIR):
        self.runs_dir = Path(runs_dir) if runs_dir else None
        self.records: dict[str, dict] = {}

    def log(self, run_id: str, record: dict) -> dict:
        rec = {"run_id": run_id, "logged_at": datetime.now(timezone.utc).isoformat(), "git_sha": git_sha(), **record}
        self.records[run_id] = rec
        if self.runs_dir is not None:
            d = self.runs_dir / run_id
            d.mkdir(parents=True, exist_ok=True)
            (d / "run.json").write_text(json.dumps(rec, indent=2, default=str))
            with open(self.runs_dir / "index.jsonl", "a") as f:
                f.write(json.dumps({k: rec[k] for k in ("run_id", "logged_at", "git_sha", "seed",
                                                         "data_hash", "params_hash") if k in rec}) + "\n")
        if os.environ.get("CCR_MLFLOW") == "1":
            self._mlflow(rec)
        return rec

    @staticmethod
    def _mlflow(rec: dict) -> None:  # pragma: no cover - optional dependency
        try:
            import mlflow
        except ImportError:
            return
        with mlflow.start_run(run_name=rec["run_id"]):
            mlflow.log_params({k: str(v)[:250] for k, v in rec.items() if not isinstance(v, (dict, list))})
            for ns, m in rec.get("metrics", {}).items():
                for k, v in m.items():
                    if isinstance(v, (int, float)):
                        mlflow.log_metric(f"{ns}.{k}", float(v))


class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, name):
        timer = self

        class _Ctx:
            def __enter__(self):
                self.s = time.perf_counter()

            def __exit__(self, *a):
                timer.t[name] = timer.t.get(name, 0.0) + time.perf_counter() - self.s
        return _Ctx()
