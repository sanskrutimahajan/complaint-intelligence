"""Append-only audit log of every routing decision and every human review (SQLite)."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    model TEXT NOT NULL,
    product TEXT NOT NULL,
    confidence REAL NOT NULL,
    risk_flags TEXT NOT NULL,
    action TEXT NOT NULL,
    reasons TEXT NOT NULL,
    due_date TEXT,
    status TEXT NOT NULL            -- routed | pending_review | reviewed
);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_id INTEGER NOT NULL REFERENCES decisions(id),
    reviewed_at TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    final_product TEXT NOT NULL,
    note TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AuditLog:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def record(self, complaint_id: str, model: str, decision) -> int:
        status = "pending_review" if decision.action == "human_review" else "routed"
        cur = self.conn.execute(
            "INSERT INTO decisions (complaint_id, created_at, model, product, confidence, risk_flags, action, reasons, due_date, status)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (complaint_id, _now(), model, decision.product, decision.confidence, json.dumps(decision.risk_flags),
             decision.action, json.dumps(decision.reasons), decision.due_date, status),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def queue(self) -> list[dict]:
        """Pending reviews, risk-flagged first, then earliest due date."""
        rows = self.conn.execute(
            "SELECT * FROM decisions WHERE status='pending_review' "
            "ORDER BY (risk_flags != '[]') DESC, due_date ASC, id ASC"
        ).fetchall()
        return [self._row(r) for r in rows]

    def review(self, decision_id: int, reviewer: str, final_product: str, note: str | None = None) -> dict:
        row = self.conn.execute("SELECT * FROM decisions WHERE id=?", (decision_id,)).fetchone()
        if row is None:
            raise KeyError(decision_id)
        if row["status"] != "pending_review":
            raise ValueError(f"decision {decision_id} is not pending review")
        self.conn.execute(
            "INSERT INTO reviews (decision_id, reviewed_at, reviewer, final_product, note) VALUES (?,?,?,?,?)",
            (decision_id, _now(), reviewer, final_product, note),
        )
        self.conn.execute("UPDATE decisions SET status='reviewed' WHERE id=?", (decision_id,))
        self.conn.commit()
        return self.get(decision_id)

    def get(self, decision_id: int) -> dict:
        row = self.conn.execute("SELECT * FROM decisions WHERE id=?", (decision_id,)).fetchone()
        if row is None:
            raise KeyError(decision_id)
        out = self._row(row)
        out["reviews"] = [dict(r) for r in self.conn.execute(
            "SELECT reviewed_at, reviewer, final_product, note FROM reviews WHERE decision_id=? ORDER BY id", (decision_id,))]
        return out

    def recent(self, limit: int = 50) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM decisions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [self._row(r) for r in rows]

    @staticmethod
    def _row(r: sqlite3.Row) -> dict:
        d = dict(r)
        d["risk_flags"] = json.loads(d["risk_flags"])
        d["reasons"] = json.loads(d["reasons"])
        return d
