from fastapi.testclient import TestClient


def test_route_queue_review_flow(trained):
    from complaint_intel.service.app import app

    client = TestClient(app)
    assert client.get("/healthz").json()["status"] == "ok"

    r = client.post("/route", json={
        "complaint_id": "T-1",
        "text": "I am a retired senior on a fixed income. The bank froze my checking account and nobody helped me.",
        "date_received": "2026-01-05",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["product"] and 0 <= body["confidence"] <= 1 and body["due_date"] == "2026-01-20"

    if body["action"] == "human_review":
        assert any(q["id"] == body["decision_id"] for q in client.get("/queue").json())
        rv = client.post(f"/review/{body['decision_id']}", json={"reviewer": "a1", "final_product": body["product"]})
        assert rv.status_code == 200 and rv.json()["status"] == "reviewed"

    assert client.get(f"/audit/{body['decision_id']}").status_code == 200
    assert client.post("/route", json={"complaint_id": "T-2", "text": "short"}).status_code == 422
    assert client.post("/review/999999", json={"reviewer": "a", "final_product": body["product"]}).status_code == 404
