"""Encryption at rest (ADR 011, part 2), key rotation, and the access log for single complaints."""
import importlib.util
import sqlite3

import pytest
from cryptography.fernet import Fernet

from complaint_intel.config import ROOT
from complaint_intel.privacy.crypto import MissingKey, TextCipher, UnreadableText, cipher_from_env, is_encrypted
from complaint_intel.service.audit import AuditLog, PlaintextFound
from complaint_intel.service.decision import decide

TEXT = "My mortgage servicer charged me twice for escrow and will not refund the second payment."
KEY_A, KEY_B = Fernet.generate_key().decode(), Fernet.generate_key().decode()


def _rotate_module():
    spec = importlib.util.spec_from_file_location("rotate_text_key", ROOT / "scripts" / "rotate_text_key.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _log_with(tmp_path, *keys, name="a.sqlite") -> AuditLog:
    return AuditLog(tmp_path / name, TextCipher(list(keys)))


def _store(log: AuditLog, cid="C-1", text=TEXT, note="Checked the escrow statement.") -> int:
    log.store_complaint(cid, text, "2026-12-01")
    decision_id = log.record(cid, "tfidf", decide("Mortgage", 0.5, [], None, 0.95))
    log.review(decision_id, "J. Rivera", "Mortgage", note)
    return decision_id


def test_round_trip_and_fresh_ciphertext_each_time():
    c = TextCipher([KEY_A])
    a, b = c.encrypt(TEXT), c.encrypt(TEXT)
    assert a != b and is_encrypted(a) and TEXT not in a
    assert c.decrypt(a) == c.decrypt(b) == TEXT
    assert c.encrypt(None) is None and c.decrypt(None) is None


def test_stored_text_is_unreadable_without_the_key(tmp_path):
    decision_id = _store(_log_with(tmp_path, KEY_A))
    conn = sqlite3.connect(tmp_path / "a.sqlite")
    text, = conn.execute("SELECT text FROM complaints").fetchone()
    note, = conn.execute("SELECT note FROM reviews").fetchone()
    assert is_encrypted(text) and is_encrypted(note)
    raw = (tmp_path / "a.sqlite").read_bytes()
    assert b"escrow" not in raw and b"refund" not in raw  # no plain words anywhere in the file
    with pytest.raises(UnreadableText):
        TextCipher([KEY_B]).decrypt(text)
    # with the key, everything reads back as it was
    d = _log_with(tmp_path, KEY_A).get(decision_id)
    assert d["text"] == TEXT and d["review_note"] == "Checked the escrow statement."
    assert d["reviews"][0]["note"] == "Checked the escrow statement."


def test_tampering_is_detected(tmp_path):
    _store(_log_with(tmp_path, KEY_A))
    conn = sqlite3.connect(tmp_path / "a.sqlite")
    token, = conn.execute("SELECT text FROM complaints").fetchone()
    forged = token[:40] + ("A" if token[40] != "A" else "B") + token[41:]
    with conn:
        conn.execute("UPDATE complaints SET text=?", (forged,))
    with pytest.raises(UnreadableText):
        _log_with(tmp_path, KEY_A).get(1)


def test_no_key_no_service(tmp_path, monkeypatch):
    with pytest.raises(MissingKey, match="TEXT_ENCRYPTION_KEYS"):
        cipher_from_env({})
    monkeypatch.delenv("TEXT_ENCRYPTION_KEYS")
    with pytest.raises(MissingKey):
        AuditLog(tmp_path / "a.sqlite")


def test_same_complaint_again_is_a_duplicate_and_different_text_is_refused(tmp_path):
    log = _log_with(tmp_path, KEY_A)
    assert log.store_complaint("C-9", TEXT, None) is True
    assert log.store_complaint("C-9", TEXT, None) is False  # ciphertexts differ; the text matches
    with pytest.raises(ValueError, match="different text"):
        log.store_complaint("C-9", TEXT + " And more.", None)


def test_key_rotation(tmp_path):
    decision_id = _store(_log_with(tmp_path, KEY_A))
    # new key first, old one kept: everything still reads, new writes use the new key
    counts = _rotate_module().rotate(tmp_path / "a.sqlite", TextCipher([KEY_B, KEY_A]))
    assert counts == {"encrypted": 0, "re_encrypted": 2}
    # after rotation the old key can be dropped ...
    assert _log_with(tmp_path, KEY_B).get(decision_id)["text"] == TEXT
    # ... and the old key alone can no longer read anything
    with pytest.raises(UnreadableText):
        _log_with(tmp_path, KEY_A).get(decision_id)


def test_clear_text_from_before_encryption_is_refused_until_encrypted(tmp_path):
    db = tmp_path / "old.sqlite"
    log = _log_with(tmp_path, KEY_A, name="old.sqlite")
    decision_id = _store(log)
    with log.conn:  # simulate a database written before encryption existed
        log.conn.execute("UPDATE complaints SET text=?", (TEXT,))
        log.conn.execute("UPDATE reviews SET note='plain note'")
    with pytest.raises(PlaintextFound, match="make rotate-key"):
        _log_with(tmp_path, KEY_A, name="old.sqlite")
    log.conn.close()
    assert _rotate_module().rotate(db, TextCipher([KEY_A])) == {"encrypted": 2, "re_encrypted": 0}
    assert b"escrow" not in db.read_bytes() and b"plain note" not in db.read_bytes()  # no leftovers in free pages
    assert _log_with(tmp_path, KEY_A, name="old.sqlite").get(decision_id)["text"] == TEXT


# --- through the API ---------------------------------------------------------------------------------

def test_api_stores_ciphertext_and_serves_plain_redacted_text(desk):
    from complaint_intel.config import PATHS

    c = desk("supervisor")
    r = c.post("/route", json={"complaint_id": "ENC-1", "text": TEXT + " ENC-marker-words"})
    stored, = sqlite3.connect(PATHS.audit_db).execute(
        "SELECT text FROM complaints WHERE complaint_id='ENC-1'").fetchone()
    assert is_encrypted(stored) and "ENC-marker-words" not in stored
    assert "ENC-marker-words" in c.get(f"/audit/{r.json()['decision_id']}").json()["text"]


def test_access_log_names_the_complaint_for_views_and_refusals(desk):
    sup, analyst, auditor = desk("supervisor"), desk("analyst"), desk("auditor")
    decision_id = sup.post("/route", json={"complaint_id": "LOG-1", "text": TEXT + " LOG-1"}).json()["decision_id"]
    assert auditor.get(f"/audit/{decision_id}").status_code == 200
    assert analyst.get(f"/audit/{decision_id}").status_code == 403
    assert auditor.post(f"/review/{decision_id}", json={"final_product": "Mortgage"}).status_code == 403
    rows = auditor.get("/access-log", params={"complaint_id": "LOG-1", "limit": 100}).json()["items"]
    seen = {(r["event"], r["username"], r["allowed"], r["endpoint"]) for r in rows}
    assert ("view_text", "auditor", True, f"GET /audit/{decision_id}") in seen
    assert ("request", "analyst", False, f"GET /audit/{decision_id}") in seen
    assert ("request", "auditor", False, f"POST /review/{decision_id}") in seen
    assert not any(r["event"] == "view_text" and r["username"] == "analyst" for r in rows)
