"""Append-only audit log of every routing decision and every human review (SQLite).

The ``complaints`` table keeps the complaint text so reviewers can read it. A bank would store a reference to
its own complaint record here instead of the text; keeping the text is acceptable in this project only because
CFPB narratives are public and already redacted.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timezone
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
CREATE TABLE IF NOT EXISTS complaints (
    complaint_id TEXT PRIMARY KEY,
    text TEXT NOT NULL,            -- a bank would store a reference to its complaint record instead
    date_received TEXT,
    stored_at TEXT NOT NULL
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


def days_left(due_date: str | None, today: date | None = None) -> int | None:
    """Days until the response is due; negative means overdue by that many days."""
    if not due_date:
        return None
    return (date.fromisoformat(due_date) - (today or date.today())).days


# Latest review per decision (a decision is reviewed at most once today, but the log allows more).
_LATEST_REVIEW = """
    LEFT JOIN (SELECT r.* FROM reviews r
               JOIN (SELECT decision_id, MAX(id) AS id FROM reviews GROUP BY decision_id) last ON last.id = r.id) rv
      ON rv.decision_id = d.id
"""
_DECISION_COLS = """d.*, c.text, c.date_received, rv.reviewer, rv.final_product, rv.reviewed_at, rv.note AS review_note"""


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

    # -- complaints ---------------------------------------------------------------
    def store_complaint(self, complaint_id: str, text: str, date_received: str | None) -> bool:
        """Store the complaint once. Returns False if it was already stored with the same text.

        Raises ValueError if the ID was already used for a different complaint text.
        """
        row = self.conn.execute("SELECT text FROM complaints WHERE complaint_id=?", (complaint_id,)).fetchone()
        if row is not None:
            if row["text"] != text:
                raise ValueError(f"complaint {complaint_id} was already routed with different text")
            return False
        self.conn.execute("INSERT INTO complaints (complaint_id, text, date_received, stored_at) VALUES (?,?,?,?)",
                          (complaint_id, text, date_received, _now()))
        self.conn.commit()
        return True

    def latest_decision_for(self, complaint_id: str) -> dict | None:
        row = self.conn.execute("SELECT id FROM decisions WHERE complaint_id=? ORDER BY id DESC LIMIT 1",
                                (complaint_id,)).fetchone()
        return self.get(row["id"]) if row else None

    def _select(self, where: str = "", order: str = "d.id DESC", limit: int | None = None, params=()) -> list:
        sql = (f"SELECT {_DECISION_COLS} FROM decisions d LEFT JOIN complaints c ON c.complaint_id = d.complaint_id"
               f" {_LATEST_REVIEW} {where} ORDER BY {order}" + (" LIMIT ?" if limit else ""))
        return self.conn.execute(sql, (*params, limit) if limit else params).fetchall()

    # -- reading ------------------------------------------------------------------
    def queue(self, today: date | None = None) -> list[dict]:
        """Pending reviews, risk-flagged first, then earliest due date."""
        rows = self._select("WHERE d.status='pending_review'", "(d.risk_flags != '[]') DESC, d.due_date ASC, d.id ASC")
        return [self._row(r, today) for r in rows]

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

    def get(self, decision_id: int, today: date | None = None) -> dict:
        rows = self._select("WHERE d.id=?", params=(decision_id,))
        if not rows:
            raise KeyError(decision_id)
        out = self._row(rows[0], today)
        out["reviews"] = [dict(r) for r in self.conn.execute(
            "SELECT reviewed_at, reviewer, final_product, note FROM reviews WHERE decision_id=? ORDER BY id", (decision_id,))]
        return out

    def recent(self, limit: int = 50, today: date | None = None) -> list[dict]:
        return [self._row(r, today) for r in self._select(limit=limit)]

    def stats(self, today: date | None = None) -> dict:
        """Totals for the desk. Overdue = still pending review and past its due date."""
        today_s = (today or date.today()).isoformat()
        counts = dict(self.conn.execute("SELECT status, COUNT(*) FROM decisions GROUP BY status").fetchall())
        overdue = self.conn.execute("SELECT COUNT(*) FROM decisions WHERE status='pending_review' AND due_date < ?",
                                    (today_s,)).fetchone()[0]
        total = sum(counts.values())
        corrections = [dict(r) for r in self.conn.execute(
            f"SELECT d.product AS product, COUNT(*) AS reviewed, SUM(rv.final_product != d.product) AS corrected "
            f"FROM decisions d {_LATEST_REVIEW} WHERE d.status='reviewed' GROUP BY d.product ORDER BY reviewed DESC")]
        for c in corrections:
            c["correction_rate"] = c["corrected"] / c["reviewed"] if c["reviewed"] else 0.0
        return {
            "total": total,
            "auto_routed": counts.get("routed", 0),
            "pending_review": counts.get("pending_review", 0),
            "reviewed": counts.get("reviewed", 0),
            "overdue": overdue,
            "auto_route_share": counts.get("routed", 0) / total if total else 0.0,
            "corrections_by_product": corrections,
        }

    @staticmethod
    def _row(r: sqlite3.Row, today: date | None = None) -> dict:
        d = dict(r)
        d["risk_flags"] = json.loads(d["risk_flags"])
        d["reasons"] = json.loads(d["reasons"])
        d["days_left"] = days_left(d.get("due_date"), today)
        if "final_product" in d:
            d["corrected"] = None if d["final_product"] is None else d["final_product"] != d["product"]
        return d
