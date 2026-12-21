"""Endpoints the complaints desk uses: queue fields, stats, products, model, audit filters/paging/CSV,
corrections, stored text, runner-up and risk scores, idempotent /route, CORS."""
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


def test_route_stores_text_runner_up_and_risk_scores(client):
    body = client.post("/route", json={"complaint_id": "D-1", "text": SENIOR, "date_received": "2026-01-05",
                                       "channel": "Web"}).json()
    assert body["runner_up"] and body["runner_up"] != body["product"]
    assert 0 <= body["runner_up_confidence"] <= body["confidence"]
    for flag, s in body["risk_scores"].items():
        assert set(s) == {"score", "threshold"} and (flag in body["risk_flags"]) == (s["score"] >= s["threshold"])
    got = client.get(f"/audit/{body['decision_id']}").json()
    assert got["text"] == SENIOR and got["date_received"] == "2026-01-05" and got["channel"] == "Web"
    assert got["runner_up"] == body["runner_up"] and got["model_version"] == "0.1"


def test_queue_has_review_fields(client):
    body = client.post("/route", json={"complaint_id": "D-1b", "text": SENIOR + " Still nothing.",
                                       "date_received": "2026-01-05"}).json()
    if body["action"] == "human_review":
        [row] = [q for q in client.get("/queue").json() if q["id"] == body["decision_id"]]
        for field in ("text", "date_received", "due_date", "days_left", "product", "confidence", "runner_up",
                      "runner_up_confidence", "risk_flags", "risk_scores", "reasons"):
            assert field in row, field
        assert row["days_left"] == (date(2026, 1, 20) - date.today()).days


def test_route_is_idempotent_per_complaint_id(client):
    first = client.post("/route", json={"complaint_id": "D-2", "text": SENIOR}).json()
    total = client.get("/stats").json()["total"]
    again = client.post("/route", json={"complaint_id": "D-2", "text": SENIOR}).json()
    assert again["duplicate"] and again["decision_id"] == first["decision_id"] and not first["duplicate"]
    assert again["runner_up"] == first["runner_up"]
    assert client.get("/stats").json()["total"] == total  # nothing new logged
    clash = client.post("/route", json={"complaint_id": "D-2", "text": SENIOR + " Also my card was charged twice."})
    assert clash.status_code == 409


def test_products_and_model(client):
    products = client.get("/products").json()
    assert products == sorted(products) and len(products) >= 2
    m = client.get("/model").json()
    assert m["name"] and m["display_name"] == "TF-IDF model" and m["version"] == "0.1" and len(m["fingerprint"]) == 12
    assert 0 < m["test_macro_f1"] <= 1
    # No routing policy in the test artifacts: v0.1, uncalibrated, at 0.60.
    assert {k: m["routing_rules"][k] for k in ("min_confidence", "target_recall", "response_days")} == {
        "min_confidence": 0.6, "target_recall": {"older_american": 0.8, "servicemember": 0.6}, "response_days": 15}
    assert m["calibration"] is None


def test_stats_and_audit_follow_a_review(client):
    before = client.get("/stats").json()
    body = client.post("/route", json={"complaint_id": "D-3", "text": SENIOR + " Please help.",
                                       "date_received": "2020-01-01"}).json()
    after = client.get("/stats").json()
    assert after["total"] == before["total"] + 1 and after["today_total"] == before["today_total"] + 1
    assert 0 <= after["today_auto_route_share"] <= 1
    if body["action"] != "human_review":
        return
    assert after["waiting"] == before["waiting"] + 1 and after["overdue"] == before["overdue"] + 1
    other = next(p for p in client.get("/products").json() if p != body["product"])
    client.post(f"/review/{body['decision_id']}", json={"reviewer": "ana", "final_product": other})
    done = client.get("/stats").json()
    assert done["reviewed"] == after["reviewed"] + 1 and done["overdue"] == before["overdue"]

    page = client.get("/audit", params={"outcome": "corrected", "limit": 500}).json()
    row = next(r for r in page["items"] if r["id"] == body["decision_id"])
    assert row["reviewer"] == "ana" and row["final_product"] == other and row["outcome"] == "corrected"
    assert all(r["outcome"] == "corrected" for r in page["items"])
    assert any(c["product"] == body["product"] and c["corrected"] >= 1 for c in client.get("/audit/corrections").json())


def test_audit_filters_paging_and_csv(client):
    for i in range(3):
        client.post("/route", json={"complaint_id": f"D-4-{i}", "text": f"{SENIOR} Case number {i}."})
    first = client.get("/audit", params={"limit": 2}).json()
    second = client.get("/audit", params={"limit": 2, "offset": 2}).json()
    assert len(first["items"]) == 2 and first["total"] >= 3
    assert {r["id"] for r in first["items"]}.isdisjoint(r["id"] for r in second["items"])
    assert first["items"][0]["id"] > first["items"][1]["id"]  # newest first

    waiting = client.get("/audit", params={"action": "human_review", "outcome": "waiting", "limit": 500}).json()
    assert all(r["action"] == "human_review" and r["status"] == "pending_review" for r in waiting["items"])
    product = first["items"][0]["product"]
    assert all(r["product"] == product for r in client.get("/audit", params={"product": product}).json()["items"])
    assert client.get("/audit", params={"outcome": "nonsense"}).status_code == 422

    csv = client.get("/audit", params={"format": "csv", "action": "human_review"})
    assert csv.headers["content-type"].startswith("text/csv")
    lines = csv.text.strip().splitlines()
    assert lines[0].startswith("decision_id,created_at,complaint_id") and len(lines) - 1 == client.get(
        "/audit", params={"action": "human_review"}).json()["total"]


def test_cors_allows_only_the_dashboard(client):
    ok = client.options("/queue", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
    bad = client.get("/queue", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in bad.headers


def test_stats_overdue_and_corrections(tmp_path):
    log = AuditLog(tmp_path / "a.sqlite")
    today = date(2026, 3, 1)
    late = log.record("1", "m", decide("Mortgage", 0.3, [], date(2026, 1, 1)))
    log.record("2", "m", decide("Mortgage", 0.3, [], date(2026, 2, 25)))
    log.record("3", "m", decide("Credit card", 0.95, [], date(2026, 2, 25)))
    ok = log.record("4", "m", decide("Credit card", 0.3, [], date(2026, 2, 25)))
    s = log.stats(today)
    assert (s["total"], s["auto_routed"], s["waiting"], s["overdue"]) == (4, 1, 3, 1)
    log.review(late, "ana", "Credit card")
    log.review(ok, "ana", "Credit card")
    s = log.stats(today)
    assert s["overdue"] == 0 and s["reviewed"] == 2
    assert log.corrections() == [  # highest correction rate first
        {"product": "Mortgage", "reviewed": 1, "corrected": 1, "correction_rate": 1.0},
        {"product": "Credit card", "reviewed": 1, "corrected": 0, "correction_rate": 0.0},
    ]


def test_old_database_gains_new_columns(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite"
    con = sqlite3.connect(path)
    con.executescript("""CREATE TABLE decisions (id INTEGER PRIMARY KEY AUTOINCREMENT, complaint_id TEXT NOT NULL,
        created_at TEXT NOT NULL, model TEXT NOT NULL, product TEXT NOT NULL, confidence REAL NOT NULL,
        risk_flags TEXT NOT NULL, action TEXT NOT NULL, reasons TEXT NOT NULL, due_date TEXT, status TEXT NOT NULL);
        INSERT INTO decisions VALUES (1,'x','2026-01-01T00:00:00+00:00','m','Mortgage',0.9,'[]','auto_route','[]',NULL,'routed');""")
    con.close()
    log = AuditLog(path)
    d = log.get(1)
    assert d["runner_up"] is None and d["risk_scores"] == {} and d["outcome"] == "routed"


def test_days_left():
    assert days_left("2026-03-04", date(2026, 3, 1)) == 3
    assert days_left("2026-02-27", date(2026, 3, 1)) == -2
    assert days_left(None) is None


def test_audit_log_is_safe_under_parallel_requests(tmp_path):
    """The API serves sync endpoints from a thread pool over one connection; the dashboard
    asks for /queue and /stats at the same moment. Every answer must still be whole."""
    from concurrent.futures import ThreadPoolExecutor

    log = AuditLog(tmp_path / "a.sqlite")
    for i in range(60):
        log.record(str(i), "m", decide("Mortgage", 0.3 if i % 3 else 0.95, [], date(2026, 2, 1)))
    want_queue, want_stats = len(log.queue()), log.stats()

    def work(i):
        return len(log.queue()) if i % 2 else log.stats()

    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(work, range(400)))
    assert all(r == (want_queue if i % 2 else want_stats) for i, r in enumerate(results))


def test_channel_is_stored_returned_and_filterable(client):
    text = "The bank charged me an overdraft fee twice for the same transaction and will not reverse it."
    phone = client.post("/route", json={"complaint_id": "CH-1", "text": text, "channel": "Phone"}).json()
    client.post("/route", json={"complaint_id": "CH-2", "text": text + " Again.", "channel": "Postal mail"})
    none = client.post("/route", json={"complaint_id": "CH-3", "text": text + " Third time."}).json()
    assert client.get(f"/audit/{phone['decision_id']}").json()["channel"] == "Phone"
    assert client.get(f"/audit/{none['decision_id']}").json()["channel"] is None
    if phone["action"] == "human_review":
        assert [q["channel"] for q in client.get("/queue").json() if q["id"] == phone["decision_id"]] == ["Phone"]

    page = client.get("/audit", params={"channel": "Phone", "limit": 500}).json()
    assert page["total"] >= 1 and {r["channel"] for r in page["items"]} == {"Phone"}
    csv_text = client.get("/audit", params={"channel": "Postal mail", "format": "csv"}).text
    header, *rows = csv_text.strip().splitlines()
    assert "channel" in header.split(",") and rows and all("Postal mail" in r for r in rows)

    assert client.post("/route", json={"complaint_id": "CH-4", "text": text, "channel": "Carrier pigeon"}).status_code == 422
    assert client.get("/audit", params={"channel": "Carrier pigeon"}).status_code == 422
    assert client.get("/channels").json() == ["Web", "Phone", "Email", "Postal mail", "Referral", "Fax"]
