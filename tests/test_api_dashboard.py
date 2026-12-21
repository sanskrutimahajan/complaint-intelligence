"""Endpoints the dashboard uses: queue fields, stats, products, model, stored text, idempotent /route."""
from datetime import date

import pytest
from fastapi.testclient import TestClient

from complaint_intel.service.audit import AuditLog, days_left
from complaint_intel.service.decision import decide

SENIOR = "I am a retired senior on a fixed income. The bank froze my checking account and nobody helped me."


@pytest.fixture()
def client(trained):
    from complaint_intel.service.app import app

    return TestClient(app)


def test_route_stores_complaint_text_and_queue_has_review_fields(client):
    body = client.post("/route", json={"complaint_id": "D-1", "text": SENIOR, "date_received": "2026-01-05"}).json()
    got = client.get(f"/audit/{body['decision_id']}").json()
    assert got["text"] == SENIOR and got["date_received"] == "2026-01-05"
    if body["action"] == "human_review":
        [row] = [q for q in client.get("/queue").json() if q["id"] == body["decision_id"]]
        for field in ("text", "date_received", "due_date", "days_left", "confidence", "risk_flags", "reasons"):
            assert field in row, field
        assert row["days_left"] == (date(2026, 1, 20) - date.today()).days


def test_route_is_idempotent_per_complaint_id(client):
    first = client.post("/route", json={"complaint_id": "D-2", "text": SENIOR}).json()
    total = client.get("/stats").json()["total"]
    again = client.post("/route", json={"complaint_id": "D-2", "text": SENIOR}).json()
    assert again["duplicate"] and again["decision_id"] == first["decision_id"] and not first["duplicate"]
    assert client.get("/stats").json()["total"] == total  # nothing new logged
    clash = client.post("/route", json={"complaint_id": "D-2", "text": SENIOR + " Also my card was charged twice."})
    assert clash.status_code == 409


def test_products_and_model(client):
    products = client.get("/products").json()
    assert products == sorted(products) and len(products) >= 2
    m = client.get("/model").json()
    assert m["name"] and len(m["version"]) == 12
    assert 0 < m["test_macro_f1"] <= 1
    assert m["routing_rules"] == {"min_confidence": 0.6, "target_recall": {"older_american": 0.8, "servicemember": 0.6},
                                  "response_days": 15}


def test_stats_counts_change_with_review(client):
    before = client.get("/stats").json()
    body = client.post("/route", json={"complaint_id": "D-3", "text": SENIOR + " Please help.",
                                       "date_received": "2020-01-01"}).json()
    after = client.get("/stats").json()
    assert after["total"] == before["total"] + 1
    if body["action"] == "human_review":
        assert after["pending_review"] == before["pending_review"] + 1
        assert after["overdue"] == before["overdue"] + 1  # due 2020-01-16, long past
        products = client.get("/products").json()
        other = next(p for p in products if p != body["product"])
        client.post(f"/review/{body['decision_id']}", json={"reviewer": "ana", "final_product": other})
        done = client.get("/stats").json()
        assert done["reviewed"] == after["reviewed"] + 1 and done["overdue"] == before["overdue"]
        row = next(r for r in client.get("/audit?limit=500").json() if r["id"] == body["decision_id"])
        assert row["reviewer"] == "ana" and row["final_product"] == other and row["corrected"] is True


def test_stats_overdue_and_corrections(tmp_path):
    log = AuditLog(tmp_path / "a.sqlite")
    today = date(2026, 3, 1)
    late = log.record("1", "m", decide("Mortgage", 0.3, [], date(2026, 1, 1)))
    log.record("2", "m", decide("Mortgage", 0.3, [], date(2026, 2, 25)))
    log.record("3", "m", decide("Credit card", 0.95, [], date(2026, 2, 25)))
    s = log.stats(today)
    assert (s["total"], s["auto_routed"], s["pending_review"], s["overdue"]) == (3, 1, 2, 1)
    assert s["auto_route_share"] == pytest.approx(1 / 3)
    log.review(late, "ana", "Credit card")
    s = log.stats(today)
    assert s["overdue"] == 0 and s["reviewed"] == 1
    assert s["corrections_by_product"] == [{"product": "Mortgage", "reviewed": 1, "corrected": 1, "correction_rate": 1.0}]


def test_days_left():
    assert days_left("2026-03-04", date(2026, 3, 1)) == 3
    assert days_left("2026-02-27", date(2026, 3, 1)) == -2
    assert days_left(None) is None
