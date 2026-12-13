"""SQLite trade store with versioned trades (Postgres-ready schema)."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from pydantic import TypeAdapter

from ccr.domain.models import CSA, AnyTrade, Book, Counterparty, NettingSet

_TRADE = TypeAdapter(AnyTrade)

SCHEMA = """
CREATE TABLE IF NOT EXISTS counterparties (counterparty_id TEXT PRIMARY KEY, name TEXT, rating TEXT);
CREATE TABLE IF NOT EXISTS netting_sets (netting_set_id TEXT PRIMARY KEY, counterparty_id TEXT, csa_json TEXT);
CREATE TABLE IF NOT EXISTS trades (
    trade_id TEXT, version INTEGER, netting_set_id TEXT, trade_type TEXT, payload TEXT,
    status TEXT CHECK (status IN ('active','amended','cancelled')), booked_at TEXT,
    PRIMARY KEY (trade_id, version));
CREATE TABLE IF NOT EXISTS limits (counterparty_id TEXT, bucket TEXT, pfe99_limit REAL,
    PRIMARY KEY (counterparty_id, bucket));
"""


class TradeStore:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        self.con = sqlite3.connect(self.path, check_same_thread=False)
        self.con.executescript(SCHEMA)

    def save_book(self, book: Book, limits: dict | None = None) -> None:
        cur = self.con.cursor()
        for c in book.counterparties:
            cur.execute("INSERT OR REPLACE INTO counterparties VALUES (?,?,?)", (c.counterparty_id, c.name, c.rating))
        for ns in book.netting_sets:
            cur.execute("INSERT OR REPLACE INTO netting_sets VALUES (?,?,?)",
                        (ns.netting_set_id, ns.counterparty_id, ns.csa.model_dump_json() if ns.csa else None))
        for t in book.trades:
            self._insert(cur, t)
        for cp, buckets in (limits or {}).items():
            for b, v in buckets.items():
                cur.execute("INSERT OR REPLACE INTO limits VALUES (?,?,?)", (cp, b, v))
        self.con.commit()

    def _insert(self, cur, t) -> int:
        row = cur.execute("SELECT MAX(version) FROM trades WHERE trade_id=?", (t.trade_id,)).fetchone()
        version = (row[0] or 0) + 1
        cur.execute("UPDATE trades SET status='amended' WHERE trade_id=? AND status='active'", (t.trade_id,))
        t = t.model_copy(update={"version": version})
        cur.execute("INSERT INTO trades VALUES (?,?,?,?,?,?,?)",
                    (t.trade_id, version, t.netting_set_id, t.trade_type, t.model_dump_json(), "active",
                     datetime.now(timezone.utc).isoformat()))
        return version

    def book_trade(self, trade) -> int:
        cur = self.con.cursor()
        v = self._insert(cur, trade)
        self.con.commit()
        return v

    def cancel_trade(self, trade_id: str) -> None:
        self.con.execute("UPDATE trades SET status='cancelled' WHERE trade_id=? AND status='active'", (trade_id,))
        self.con.commit()

    def load_book(self) -> Book:
        cps = [Counterparty(counterparty_id=a, name=b, rating=c)
               for a, b, c in self.con.execute("SELECT * FROM counterparties ORDER BY counterparty_id")]
        nss = [NettingSet(netting_set_id=a, counterparty_id=b, csa=CSA.model_validate_json(c) if c else None)
               for a, b, c in self.con.execute("SELECT * FROM netting_sets ORDER BY netting_set_id")]
        trades = [_TRADE.validate_python(json.loads(p)) for (p,) in
                  self.con.execute("SELECT payload FROM trades WHERE status='active' ORDER BY trade_id")]
        return Book(counterparties=cps, netting_sets=nss, trades=trades)

    def limits(self, counterparty_id: str) -> dict:
        return {b: v for b, v in self.con.execute(
            "SELECT bucket, pfe99_limit FROM limits WHERE counterparty_id=?", (counterparty_id,))}

    def history(self, trade_id: str) -> list[dict]:
        return [{"version": v, "status": s, "booked_at": b} for v, s, b in self.con.execute(
            "SELECT version, status, booked_at FROM trades WHERE trade_id=? ORDER BY version", (trade_id,))]
