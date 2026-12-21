"""Redaction (ADR 011): the recall gate, placeholders, and the service never keeping or sending raw text."""
import socket
import sqlite3

import pytest

from complaint_intel.privacy.evaluate import SETS, score
from complaint_intel.privacy.redact import (TYPED_PLACEHOLDER, TYPES, Redactor, aba_ok, get_redactor, luhn_ok,
                                            model_input, ssn_shape_ok)
from complaint_intel.privacy.synthetic import make_examples

MODEL = "en_core_web_sm"  # CI's model; production uses en_core_web_lg (make redaction-report covers both)


@pytest.fixture(scope="module")
def redactor() -> Redactor:
    return get_redactor(MODEL)


# --- the CI gate ------------------------------------------------------------------------------------

@pytest.mark.parametrize("set_name", list(SETS))
@pytest.mark.parametrize("use_names", [True, False], ids=["with_names", "patterns_only"])
def test_card_and_ssn_recall_is_100_percent(set_name, use_names):
    """The gate: every planted card number and SSN is removed. It also holds with the language model's name
    finder switched off, so it doesn't depend on which spaCy model is installed."""
    result = score(make_examples(seed=SETS[set_name]), get_redactor(MODEL, use_names=use_names))
    for kind in ("CARD_NUMBER", "SSN"):
        row = result["per_type"][kind]
        assert row["planted"] >= 40, kind  # enough cases for the gate to mean something
        assert row["recall"] == 1.0, (kind, row["missed"])


def test_other_types_and_precision_stay_high(redactor):
    """Not a hard gate, but a drop here means a recognizer broke."""
    result = score(make_examples(seed=SETS["held_out"]), redactor)
    for kind in ("ROUTING_NUMBER", "ACCOUNT_NUMBER", "EMAIL", "PHONE", "ADDRESS"):
        assert result["per_type"][kind]["recall"] >= 0.95, (kind, result["per_type"][kind]["missed"])
    assert result["per_type"]["NAME"]["recall"] >= 0.85
    assert result["precision"] >= 0.95, result["false_alarms"][:5]


# --- placeholders -----------------------------------------------------------------------------------

def test_typed_placeholders_and_what_stays(redactor):
    text = ("My name is Maria Gonzalez, I live at 4821 Oak Ridge Drive, Columbus, OH 43215. Card 4111 1111 1111 "
            "1111, SSN 900-12-3456, checking account number 00123456789, routing number 011000015, call (202) "
            "555-0143 or maria.g@example.com. Wells Fargo charged $1,250.00 on 03/15/2024; case #4417823; "
            "card ending in 4821; XXXX told me to wait; balance {$2000.00}.")
    out = redactor.redact(text)
    for t in ["NAME", "ADDRESS", "CARD_NUMBER", "SSN", "ACCOUNT_NUMBER", "ROUTING_NUMBER", "PHONE", "EMAIL"]:
        assert f"[{t}]" in out, t
    for kept in ["Wells Fargo", "$1,250.00", "03/15/2024", "#4417823", "ending in 4821", "XXXX", "{$2000.00}"]:
        assert kept in out, kept


def test_existing_redactions_are_left_alone(redactor):
    text = "XXXX XXXX at the bank said my [REDACTED] payment was late."
    assert redactor.redact(text) == text


def test_model_input_never_has_a_typed_placeholder(redactor):
    """Train/serve match: models only ever see [REDACTED], like the CFPB-redacted training text."""
    for e in make_examples(seed=SETS["held_out"]):
        shown = redactor.redact(e.text)
        assert TYPED_PLACEHOLDER.search(shown)
        seen = model_input(shown)
        assert not TYPED_PLACEHOLDER.search(seen)
        assert all(f"[{t}]" not in seen for t in TYPES)


@pytest.mark.parametrize("value,ok", [("4111 1111 1111 1111", True), ("4111 1111 1111 1112", False),
                                      ("378282246310005", True), ("1234", False)])
def test_luhn(value, ok):
    assert luhn_ok(value) is ok


def test_aba_and_ssn_checks():
    assert aba_ok("011000015") and not aba_ok("011000016")
    assert ssn_shape_ok("900-12-3456") and not ssn_shape_ok("000-12-3456")
    assert not ssn_shape_ok("666-12-3456") and not ssn_shape_ok("123-00-4567") and not ssn_shape_ok("123-45-0000")


def test_a_missing_spacy_model_is_an_error_not_a_download():
    with pytest.raises(OSError, match="not installed"):
        Redactor("en_core_web_doesnotexist")


# --- the live service -------------------------------------------------------------------------------

PII = {"name": "Maria Gonzalez", "card": "4111 1111 1111 1111", "ssn": "900-12-3456",
       "account": "00123456789", "phone": "(202) 555-0143", "email": "maria.g@example.com",
       "address": "4821 Oak Ridge Drive"}
RAW = (f"My name is {PII['name']} and my mortgage servicer keeps losing my payments. I live at "
       f"{PII['address']}. They charged card {PII['card']} and printed my SSN {PII['ssn']} on a letter. "
       f"My checking account number {PII['account']} was debited twice. Call {PII['phone']} or email "
       f"{PII['email']}.")


def _db_dump(path) -> str:
    conn = sqlite3.connect(path)
    rows = []
    for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'"):
        rows += [repr(r) for r in conn.execute(f"SELECT * FROM {table}")]
    return "\n".join(rows)


def test_original_text_is_never_stored(desk):
    """Only the redacted version is written: no planted detail appears anywhere in the database file."""
    from complaint_intel.config import PATHS

    c = desk("supervisor")
    r = c.post("/route", json={"complaint_id": "PII-1", "text": RAW})
    assert r.status_code == 200
    assert r.json()["redacted"] == {"NAME": 1, "ADDRESS": 1, "CARD_NUMBER": 1, "SSN": 1, "ACCOUNT_NUMBER": 1,
                                    "PHONE": 1, "EMAIL": 1}
    stored = c.get(f"/audit/{r.json()['decision_id']}").json()["text"]
    assert "[CARD_NUMBER]" in stored and "[SSN]" in stored and "[NAME]" in stored
    dump = _db_dump(PATHS.audit_db)
    # the database file and any SQLite side files (write-ahead log, rollback journal)
    raw_bytes = b"".join(p.read_bytes() for p in PATHS.audit_db.parent.glob(PATHS.audit_db.name + "*"))
    for value in PII.values():
        assert value not in stored and value not in dump, value
        assert value.encode() not in raw_bytes, value
    # sending the same complaint again matches the stored (redacted) text: a duplicate, not a conflict
    again = c.post("/route", json={"complaint_id": "PII-1", "text": RAW})
    assert again.status_code == 200 and again.json()["duplicate"] is True


def test_redacted_before_any_model_or_outside_call(desk, monkeypatch):
    """Every model the service calls (local now; a hosted one if the production router ever changes) gets
    only redacted text, with placeholders collapsed, and the request makes no network connection at all."""
    from complaint_intel.service.app import get_services

    s = get_services()
    seen: list[str] = []
    events: list[str] = []

    real_proba, real_score, real_store = s.router.predict_proba, s.flagger.score, s.audit.store_complaint

    def spy_proba(texts):
        events.append("model"); seen.extend(texts)
        return real_proba(texts)

    def spy_score(texts):
        seen.extend(texts)
        return real_score(texts)

    def spy_store(cid, text, *a, **k):
        events.append("store"); seen.append(text)
        return real_store(cid, text, *a, **k)

    def no_network(*a, **k):
        raise AssertionError("the live path tried to open a network connection")

    monkeypatch.setattr(s.router, "predict_proba", spy_proba)
    monkeypatch.setattr(s.flagger, "score", spy_score)
    monkeypatch.setattr(s.audit, "store_complaint", spy_store)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)

    c = desk("supervisor")
    assert c.post("/route", json={"complaint_id": "PII-2", "text": RAW}).status_code == 200
    assert c.post("/route/preview", json={"text": RAW}).status_code == 200
    assert events[:2] == ["store", "model"]
    assert len(seen) >= 5
    for text in seen:
        for value in PII.values():
            assert value not in text, value
    model_texts = [t for t in seen if "[REDACTED]" in t and not TYPED_PLACEHOLDER.search(t)]
    assert len(model_texts) >= 4  # router + flagger, for /route and /route/preview


def test_preview_shows_the_redacted_text_and_stores_nothing(desk):
    c = desk("analyst")
    body = c.post("/route/preview", json={"text": RAW}).json()
    assert body["stored"] is False
    assert "[SSN]" in body["redacted_text"] and PII["ssn"] not in body["redacted_text"]
    assert body["redacted"]["CARD_NUMBER"] == 1


def test_review_notes_are_redacted(desk):
    c = desk("supervisor")
    for i in range(5):
        c.post("/route", json={"complaint_id": f"PII-N{i}", "text": f"I am 72 years old and on a fixed income. {RAW} {i}"})
    item = c.get("/queue").json()[0]
    r = c.post(f"/review/{item['id']}", json={"final_product": item["product"],
                                               "note": f"Customer said SSN {PII['ssn']}, call {PII['phone']}."})
    assert r.status_code == 200, r.text
    note = r.json()["review_note"]
    assert "[SSN]" in note and "[PHONE]" in note and PII["ssn"] not in note
