"""Retention (ADR 011, part 3): old text goes, decisions and reviews stay, and the deletion is on record."""
import sqlite3
from datetime import datetime, timezone

import pytest
from cryptography.fernet import Fernet

from complaint_intel.config import AuthConfig
from complaint_intel.privacy.crypto import TextCipher
from complaint_intel.retention import run
from complaint_intel.service.audit import AuditLog
from complaint_intel.service.auth import AuthStore
from complaint_intel.service.decision import decide

NOW = datetime(2027, 12, 22, 3, 0, tzinfo=timezone.utc)
OLD, RECENT = "2026-11-01T10:00:00+00:00", "2027-12-01T10:00:00+00:00"


@pytest.fixture()
def stores(tmp_path):
    db = tmp_path / "a.sqlite"
    audit = AuditLog(db, TextCipher([Fernet.generate_key().decode()]))
    auth = AuthStore(db, AuthConfig(secret="s" * 40))

    def add(cid, stored_at, confidence, review_note=None):
        audit.store_complaint(cid, f"Complaint {cid}: my servicer misapplied the payment again.", "2026-11-01")
        d_id = audit.record(cid, "tfidf", decide("Mortgage", confidence, [], None, 0.95))
        if review_note is not None:
            audit.review(d_id, "J. Rivera", "Mortgage", review_note, reviewer_username="supervisor")
        with audit.conn:
            audit.conn.execute("UPDATE complaints SET stored_at=? WHERE complaint_id=?", (stored_at, cid))
        return d_id

    ids = {
        "old_reviewed": add("OLD-R", OLD, 0.5, "Checked the payment history."),
        "old_auto": add("OLD-A", OLD, 0.99),
        "old_waiting": add("OLD-W", OLD, 0.5),
        "recent": add("NEW-R", RECENT, 0.5, "Recent note."),
    }
    return db, audit, auth, ids


def _count(db, table):
    return sqlite3.connect(db).execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_deletes_old_text_and_keeps_decisions_and_reviews(stores):
    db, audit, auth, ids = stores
    decisions, reviews = _count(db, "decisions"), _count(db, "reviews")
    before = audit.get(ids["old_reviewed"])
    r = run(days=365, now=NOW, audit=audit, auth=auth)
    assert sorted(r["deleted"]) == ["OLD-A", "OLD-R"]
    assert r["skipped_waiting"] == 1  # still waiting for a reviewer: kept
    assert _count(db, "decisions") == decisions and _count(db, "reviews") == reviews

    gone = audit.get(ids["old_reviewed"])
    assert gone["text"] is None and gone["review_note"] is None
    assert gone["text_deleted_reason"] == "Text deleted under retention policy (365 days)."
    assert gone["text_deleted_at"].startswith("2027-12-22")
    # everything else about the decision and its review is untouched
    for k in ("product", "confidence", "action", "reasons", "status", "reviewer", "final_product", "reviewed_at"):
        assert gone[k] == before[k], k
    assert gone["reviews"][0]["reviewer_username"] == "supervisor" and gone["reviews"][0]["note"] is None

    assert audit.get(ids["old_waiting"])["text"] is not None
    assert audit.get(ids["recent"])["text"] is not None
    assert audit.get(ids["recent"])["review_note"] == "Recent note."


def test_dry_run_changes_nothing_and_a_second_run_finds_nothing(stores):
    db, audit, auth, ids = stores
    preview = run(days=365, now=NOW, dry_run=True, audit=audit, auth=auth)
    assert sorted(preview["deleted"]) == ["OLD-A", "OLD-R"]
    assert audit.get(ids["old_reviewed"])["text"] is not None
    run(days=365, now=NOW, audit=audit, auth=auth)
    assert run(days=365, now=NOW, audit=audit, auth=auth)["deleted"] == []


def test_each_deletion_is_in_the_access_log(stores):
    db, audit, auth, _ = stores
    run(days=365, now=NOW, audit=audit, auth=auth)
    rows = auth.access_log(event="retention")["items"]
    assert sorted(r["complaint_id"] for r in rows) == ["OLD-A", "OLD-R"]
    assert all(r["role"] == "system" and r["allowed"] and "365 days" in r["detail"] for r in rows)


def test_deleted_text_is_gone_from_the_file(stores):
    db, audit, auth, _ = stores
    token, = sqlite3.connect(db).execute("SELECT text FROM complaints WHERE complaint_id='OLD-R'").fetchone()
    run(days=365, now=NOW, audit=audit, auth=auth)
    assert token.encode() not in db.read_bytes()  # overwritten (secure_delete), not left in a free page


def test_a_shorter_policy_reaches_further(stores):
    _, audit, auth, _ = stores
    assert sorted(run(days=7, now=NOW, audit=audit, auth=auth)["deleted"]) == ["NEW-R", "OLD-A", "OLD-R"]
    with pytest.raises(ValueError):
        run(days=0, now=NOW, audit=audit, auth=auth)


def test_resending_a_deleted_complaint_does_not_bring_the_text_back(stores):
    _, audit, auth, ids = stores
    run(days=365, now=NOW, audit=audit, auth=auth)
    assert audit.store_complaint("OLD-R", "Complaint OLD-R: my servicer misapplied the payment again.", None) is False
    assert audit.get(ids["old_reviewed"])["text"] is None


def test_old_databases_are_migrated_to_allow_deleted_text(tmp_path):
    db = tmp_path / "old.sqlite"
    key = Fernet.generate_key().decode()
    cipher = TextCipher([key])
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE complaints (complaint_id TEXT PRIMARY KEY, text TEXT NOT NULL, date_received TEXT,
                                 stored_at TEXT NOT NULL, channel TEXT);""")
    conn.execute("INSERT INTO complaints VALUES ('C-1', ?, NULL, ?, 'Web')", (cipher.encrypt("old text"), OLD))
    conn.commit()
    conn.close()
    audit = AuditLog(db, cipher)
    info = {r["name"]: r for r in audit.conn.execute("PRAGMA table_info(complaints)")}
    assert info["text"]["notnull"] == 0 and "text_deleted_at" in info and info["stored_at"]["notnull"] == 1
    assert audit.conn.execute("SELECT channel FROM complaints").fetchone()[0] == "Web"


def test_api_and_csv_show_the_deletion(desk):
    from complaint_intel import retention
    from complaint_intel.service.app import get_services

    c = desk("supervisor")
    d_id = c.post("/route", json={"complaint_id": "RET-1", "text": "My credit card company charged a late fee "
                                  "although I paid on time. I am 81 years old."}).json()["decision_id"]
    s = get_services()
    with s.audit.conn:
        s.audit.conn.execute("UPDATE complaints SET stored_at=? WHERE complaint_id='RET-1'", (OLD,))
        s.audit.conn.execute("UPDATE decisions SET status='routed' WHERE complaint_id='RET-1'")
    assert "RET-1" in retention.run(days=365, now=NOW, audit=s.audit, auth=s.auth)["deleted"]
    one = c.get(f"/audit/{d_id}").json()
    assert one["text"] is None and one["text_deleted_reason"].startswith("Text deleted under retention policy")
    listed = [d for d in c.get("/audit", params={"limit": 500}).json()["items"] if d["complaint_id"] == "RET-1"]
    assert listed and listed[0]["text_deleted_at"]
    csv = c.get("/audit", params={"format": "csv"}).text
    assert "text_deleted_reason" in csv.splitlines()[0] and "Text deleted under retention policy" in csv
    log = desk("auditor").get("/access-log", params={"event": "retention", "complaint_id": "RET-1"}).json()["items"]
    assert len(log) == 1
