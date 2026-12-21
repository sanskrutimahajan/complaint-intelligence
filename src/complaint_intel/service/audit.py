"""Append-only audit log of every routing decision and every human review (SQLite).

Decisions are never edited: a review is a new row that points at its decision. The only field that changes on
a decision is its ``status`` (pending_review -> reviewed), which is derivable from the reviews table and kept
for fast queue queries.

The ``complaints`` table keeps the complaint text so reviewers can read it: redacted before it gets here
(ADR 011, part 1) and encrypted field by field with the keys in ``TEXT_ENCRYPTION_KEYS`` (part 2). Reviewer
notes are encrypted the same way. A bank might store a reference to its own complaint record instead.
"""
from __future__ import annotations

import csv
import io
import json
import functools
import sqlite3
import threading
from datetime import date, datetime, timezone
from pathlib import Path

from complaint_intel.privacy.crypto import TOKEN_PREFIX, TextCipher, cipher_from_env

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
    text TEXT,                     -- encrypted; NULL once deleted under the retention policy (ADR 011)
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

# Columns added after the first schema. Added in place on older databases, so existing logs keep working.
_ADDED_COLUMNS = {
    "decisions": {
        "model_version": "TEXT",
        "runner_up": "TEXT",                  # second-best product
        "runner_up_confidence": "REAL",
        "risk_scores": "TEXT",                # JSON {flag: {"score": s, "threshold": t}}
    },
    "reviews": {"reviewer_username": "TEXT"},  # the signed-in account (ADR 010); reviewer is its display name
    "complaints": {
        "channel": "TEXT",
        "text_deleted_at": "TEXT",            # retention (ADR 011): when the text was deleted ...
        "text_deleted_reason": "TEXT",        # ... and why, e.g. "Text deleted under retention policy (365 days)."
    },
}

OUTCOMES = ("routed", "waiting", "confirmed", "corrected")
CSV_COLUMNS = ["decision_id", "created_at", "complaint_id", "channel", "model", "model_version", "product", "confidence",
               "runner_up", "runner_up_confidence", "risk_flags", "action", "reasons", "due_date", "status",
               "outcome", "reviewer", "final_product", "reviewed_at", "review_note", "text_deleted_at",
               "text_deleted_reason"]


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
_FROM = f"FROM decisions d LEFT JOIN complaints c ON c.complaint_id = d.complaint_id {_LATEST_REVIEW}"
_COLS = ("d.*, c.text, c.date_received, c.channel, c.text_deleted_at, c.text_deleted_reason, rv.reviewer, "
         "rv.final_product, rv.reviewed_at, rv.note AS review_note")
# Outcome of a decision, as SQL: what an auditor filters on.
_OUTCOME_SQL = """CASE WHEN d.status = 'routed' THEN 'routed'
                       WHEN d.status = 'pending_review' THEN 'waiting'
                       WHEN rv.final_product = d.product THEN 'confirmed'
                       ELSE 'corrected' END"""


def _serialized(method):
    """Run one public method at a time. FastAPI runs sync endpoints on a thread pool and all of
    them share this one connection; without the lock, the dashboard's parallel /queue and /stats
    calls interleave on it and fail ("bad parameter or other API misuse") or return wrong counts.
    Holding the lock for the whole method also makes multi-query results (stats, a page and its
    total) one consistent snapshot."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


class PlaintextFound(RuntimeError):
    pass


class AuditLog:
    def __init__(self, path: Path, cipher: TextCipher | None = None):
        # No key, no service: text is never written in the clear (raises MissingKey).
        self.cipher = cipher or cipher_from_env()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        # Overwrite deleted and replaced data with zeros, so old text doesn't linger in free pages.
        self.conn.execute("PRAGMA secure_delete = ON")
        self.conn.executescript(SCHEMA)
        for table, cols in _ADDED_COLUMNS.items():
            have = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            for name, kind in cols.items():
                if name not in have:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")
        self.conn.commit()
        self._allow_deleted_text()
        self._refuse_plaintext()

    def _allow_deleted_text(self) -> None:
        """Databases made before retention declared complaints.text NOT NULL. SQLite can't drop a constraint,
        so rebuild the table once, keeping every column and row."""
        info = self.conn.execute("PRAGMA table_info(complaints)").fetchall()
        if not any(c["name"] == "text" and c["notnull"] for c in info):
            return
        cols = [c["name"] for c in info]
        defs = ", ".join(
            f"{c['name']} {c['type']}" + (" PRIMARY KEY" if c["pk"] else "")
            + (" NOT NULL" if c["notnull"] and c["name"] != "text" and not c["pk"] else "") for c in info)
        names = ", ".join(cols)
        with self.conn:
            self.conn.execute(f"CREATE TABLE complaints_new ({defs})")
            self.conn.execute(f"INSERT INTO complaints_new ({names}) SELECT {names} FROM complaints")
            self.conn.execute("DROP TABLE complaints")
            self.conn.execute("ALTER TABLE complaints_new RENAME TO complaints")

    def _refuse_plaintext(self) -> None:
        """A database written before encryption still holds clear text: say how to fix it, don't serve it."""
        n = self.conn.execute(
            "SELECT (SELECT COUNT(*) FROM complaints WHERE text IS NOT NULL AND substr(text, 1, 6) != ?)"
            " + (SELECT COUNT(*) FROM reviews WHERE note IS NOT NULL AND substr(note, 1, 6) != ?)",
            (TOKEN_PREFIX, TOKEN_PREFIX)).fetchone()[0]
        if n:
            raise PlaintextFound(f"{n} stored texts are not encrypted. Run `make rotate-key` once to encrypt them.")

    # -- writing ------------------------------------------------------------------
    @_serialized
    def record(self, complaint_id: str, model: str, decision, model_version: str | None = None,
               runner_up: str | None = None, runner_up_confidence: float | None = None,
               risk_scores: dict | None = None) -> int:
        status = "pending_review" if decision.action == "human_review" else "routed"
        cur = self.conn.execute(
            "INSERT INTO decisions (complaint_id, created_at, model, model_version, product, confidence, runner_up,"
            " runner_up_confidence, risk_flags, risk_scores, action, reasons, due_date, status)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (complaint_id, _now(), model, model_version, decision.product, decision.confidence, runner_up,
             runner_up_confidence, json.dumps(decision.risk_flags), json.dumps(risk_scores or {}),
             decision.action, json.dumps(decision.reasons), decision.due_date, status),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    @_serialized
    def store_complaint(self, complaint_id: str, text: str, date_received: str | None,
                        channel: str | None = None) -> bool:
        """Store the complaint once. Returns False if it was already stored with the same text.

        Raises ValueError if the ID was already used for a different complaint text.
        """
        row = self.conn.execute("SELECT text FROM complaints WHERE complaint_id=?", (complaint_id,)).fetchone()
        if row is not None:
            # Ciphertexts differ every time (random IV), so compare the decrypted text.
            if row["text"] is not None and self.cipher.decrypt(row["text"]) != text:
                raise ValueError(f"complaint {complaint_id} was already routed with different text")
            return False
        self.conn.execute(
            "INSERT INTO complaints (complaint_id, text, date_received, channel, stored_at) VALUES (?,?,?,?,?)",
            (complaint_id, self.cipher.encrypt(text), date_received, channel, _now()))
        self.conn.commit()
        return True

    @_serialized
    def review(self, decision_id: int, reviewer: str, final_product: str, note: str | None = None,
               reviewer_username: str | None = None) -> dict:
        row = self.conn.execute("SELECT status FROM decisions WHERE id=?", (decision_id,)).fetchone()
        if row is None:
            raise KeyError(decision_id)
        if row["status"] != "pending_review":
            raise ValueError(f"decision {decision_id} is not waiting for review")
        self.conn.execute(
            "INSERT INTO reviews (decision_id, reviewed_at, reviewer, final_product, note, reviewer_username) "
            "VALUES (?,?,?,?,?,?)",
            (decision_id, _now(), reviewer, final_product, self.cipher.encrypt(note), reviewer_username),
        )
        self.conn.execute("UPDATE decisions SET status='reviewed' WHERE id=?", (decision_id,))
        self.conn.commit()
        return self.get(decision_id)

    # -- reading ------------------------------------------------------------------
    def _select(self, where: str = "", params: tuple = (), order: str = "d.id DESC",
                limit: int | None = None, offset: int = 0) -> list[sqlite3.Row]:
        sql = f"SELECT {_COLS}, {_OUTCOME_SQL} AS outcome {_FROM} {where} ORDER BY {order}"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params = (*params, limit, offset)
        return self.conn.execute(sql, params).fetchall()

    @_serialized
    def delete_old_text(self, cutoff: str, reason: str, at: str | None = None, dry_run: bool = False) -> dict:
        """Retention: delete the text of complaints stored before ``cutoff`` (ISO time), and their reviewers'
        notes. Decisions and reviews stay. Complaints still waiting for review are skipped: their text is
        needed until someone has decided. Returns the complaint IDs deleted and the number skipped."""
        old = "c.text IS NOT NULL AND c.stored_at < ?"
        waiting = ("EXISTS (SELECT 1 FROM decisions d WHERE d.complaint_id = c.complaint_id "
                   "AND d.status = 'pending_review')")
        ids = [r[0] for r in self.conn.execute(
            f"SELECT c.complaint_id FROM complaints c WHERE {old} AND NOT {waiting} ORDER BY c.stored_at", (cutoff,))]
        skipped = self.conn.execute(f"SELECT COUNT(*) FROM complaints c WHERE {old} AND {waiting}", (cutoff,)).fetchone()[0]
        if ids and not dry_run:
            marks = ",".join("?" * len(ids))
            with self.conn:  # secure_delete is on, so the old ciphertext is overwritten, not left in free pages
                self.conn.execute(
                    f"UPDATE complaints SET text = NULL, text_deleted_at = ?, text_deleted_reason = ? "
                    f"WHERE complaint_id IN ({marks})", (at or _now(), reason, *ids))
                self.conn.execute(
                    f"UPDATE reviews SET note = NULL WHERE note IS NOT NULL AND decision_id IN "
                    f"(SELECT id FROM decisions WHERE complaint_id IN ({marks}))", ids)
        return {"deleted": ids, "skipped_waiting": skipped}

    @_serialized
    def complaint_id_for(self, decision_id: int) -> str | None:
        row = self.conn.execute("SELECT complaint_id FROM decisions WHERE id=?", (decision_id,)).fetchone()
        return row["complaint_id"] if row else None

    @_serialized
    def latest_decision_for(self, complaint_id: str) -> dict | None:
        row = self.conn.execute("SELECT id FROM decisions WHERE complaint_id=? ORDER BY id DESC LIMIT 1",
                                (complaint_id,)).fetchone()
        return self.get(row["id"]) if row else None

    @_serialized
    def queue(self, today: date | None = None) -> list[dict]:
        """Complaints waiting for a reviewer: risk-flagged first, then earliest due date."""
        rows = self._select("WHERE d.status='pending_review'", order="(d.risk_flags != '[]') DESC, d.due_date ASC, d.id ASC")
        return [self._row(r, today) for r in rows]

    @_serialized
    def get(self, decision_id: int, today: date | None = None) -> dict:
        rows = self._select("WHERE d.id=?", (decision_id,))
        if not rows:
            raise KeyError(decision_id)
        out = self._row(rows[0], today)
        out["reviews"] = [{**dict(r), "note": self.cipher.decrypt(r["note"])} for r in self.conn.execute(
            "SELECT reviewed_at, reviewer, reviewer_username, final_product, note FROM reviews WHERE decision_id=? ORDER BY id", (decision_id,))]
        return out

    @staticmethod
    def _filters(action: str | None, outcome: str | None, product: str | None,
                 channel: str | None = None) -> tuple[str, tuple]:
        clauses, params = [], []
        if action:
            clauses.append("d.action = ?")
            params.append(action)
        if outcome:
            clauses.append(f"({_OUTCOME_SQL}) = ?")
            params.append(outcome)
        if product:
            clauses.append("d.product = ?")
            params.append(product)
        if channel:
            clauses.append("c.channel = ?")
            params.append(channel)
        return ("WHERE " + " AND ".join(clauses) if clauses else ""), tuple(params)

    @_serialized
    def search(self, action: str | None = None, outcome: str | None = None, product: str | None = None,
               limit: int = 50, offset: int = 0, today: date | None = None, channel: str | None = None) -> dict:
        """One page of the log, newest first, with the total that matches the filters."""
        where, params = self._filters(action, outcome, product, channel)
        total = self.conn.execute(f"SELECT COUNT(*) {_FROM} {where}", params).fetchone()[0]
        items = [self._row(r, today) for r in self._select(where, params, limit=limit, offset=offset)]
        return {"items": items, "total": total, "limit": limit, "offset": offset}

    @_serialized
    def recent(self, limit: int = 50, today: date | None = None) -> list[dict]:
        return self.search(limit=limit, today=today)["items"]

    @_serialized
    def to_csv(self, action: str | None = None, outcome: str | None = None, product: str | None = None,
               channel: str | None = None) -> str:
        """Every matching decision (no paging), one row each, for auditors."""
        where, params = self._filters(action, outcome, product, channel)
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in self._select(where, params):
            d = self._row(r)
            d["decision_id"] = d["id"]
            d["risk_flags"] = ";".join(d["risk_flags"])
            d["reasons"] = ";".join(d["reasons"])
            w.writerow(d)
        return buf.getvalue()

    @_serialized
    def corrections(self) -> list[dict]:
        """Per predicted product: how many reviews, how many changed the product. Highest rate first."""
        rows = [dict(r) for r in self.conn.execute(
            f"SELECT d.product AS product, COUNT(*) AS reviewed, SUM(rv.final_product != d.product) AS corrected "
            f"FROM decisions d {_LATEST_REVIEW} WHERE d.status='reviewed' GROUP BY d.product")]
        for r in rows:
            r["correction_rate"] = r["corrected"] / r["reviewed"] if r["reviewed"] else 0.0
        return sorted(rows, key=lambda r: (-r["correction_rate"], -r["reviewed"], r["product"]))

    @_serialized
    def stats(self, today: date | None = None) -> dict:
        """Totals for the desk. Overdue = still waiting and past its due date.

        "Today" for the routed-without-review share is the UTC date the decision was logged.
        """
        logged_day = (today or datetime.now(timezone.utc).date()).isoformat()
        today = today or date.today()
        counts = dict(self.conn.execute("SELECT status, COUNT(*) FROM decisions GROUP BY status").fetchall())
        overdue = self.conn.execute("SELECT COUNT(*) FROM decisions WHERE status='pending_review' AND due_date < ?",
                                    (today.isoformat(),)).fetchone()[0]
        t_total, t_auto = self.conn.execute(
            "SELECT COUNT(*), SUM(action='auto_route') FROM decisions WHERE substr(created_at, 1, 10) = ?",
            (logged_day,)).fetchone()
        return {
            "waiting": counts.get("pending_review", 0),
            "overdue": overdue,
            "reviewed": counts.get("reviewed", 0),
            "auto_routed": counts.get("routed", 0),
            "total": sum(counts.values()),
            "today_total": t_total,
            "today_auto_route_share": (t_auto or 0) / t_total if t_total else None,
        }

    def _row(self, r: sqlite3.Row, today: date | None = None) -> dict:
        d = dict(r)
        d["text"] = self.cipher.decrypt(d.get("text"))
        d["review_note"] = self.cipher.decrypt(d.get("review_note"))
        d["risk_flags"] = json.loads(d["risk_flags"])
        d["reasons"] = json.loads(d["reasons"])
        d["risk_scores"] = json.loads(d["risk_scores"]) if d.get("risk_scores") else {}
        d["days_left"] = days_left(d.get("due_date"), today)
        d["corrected"] = None if d.get("final_product") is None else d["final_product"] != d["product"]
        return d
