"""Dashboard: the HTTP client (mocked transport) and every page (Streamlit AppTest with a fake client)."""
import sys
from pathlib import Path

import httpx
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))  # pages import api_client and ui from app/, as `streamlit run` arranges
import api_client  # noqa: E402

PRODUCTS = ["Checking or savings account", "Credit card", "Mortgage"]
PENDING = {
    "id": 7, "complaint_id": "C-7", "created_at": "2026-12-20T10:00:00+00:00", "model": "tfidf_logreg",
    "product": "Credit card", "confidence": 0.42, "risk_flags": ["older_american"], "action": "human_review",
    "reasons": ["low confidence (0.42 < 0.60)", "risk flags: older_american"], "due_date": "2026-12-24",
    "status": "pending_review", "text": "I am retired and my card was charged twice for the same purchase.",
    "date_received": "2026-12-09", "days_left": 3, "reviewer": None, "final_product": None, "reviewed_at": None,
    "review_note": None, "corrected": None, "reviews": [],
}
ROUTED = {**PENDING, "id": 8, "complaint_id": "C-8", "confidence": 0.95, "risk_flags": [], "action": "auto_route",
          "reasons": [], "status": "routed", "product": "Mortgage"}
REVIEWED = {**PENDING, "id": 9, "complaint_id": "C-9", "status": "reviewed", "reviewer": "Ana",
            "final_product": "Mortgage", "corrected": True, "reviewed_at": "2026-12-21T09:00:00+00:00",
            "reviews": [{"reviewed_at": "2026-12-21T09:00:00+00:00", "reviewer": "Ana", "final_product": "Mortgage",
                         "note": "Mortgage servicer, not the card"}]}
STATS = {"total": 3, "auto_routed": 1, "pending_review": 1, "reviewed": 1, "overdue": 0, "auto_route_share": 1 / 3,
         "corrections_by_product": [{"product": "Credit card", "reviewed": 1, "corrected": 1, "correction_rate": 1.0}]}
MODEL = {"name": "tfidf_logreg", "version": "abc123def456", "trained_at": "2026-12-01T00:00:00+00:00",
         "test_macro_f1": 0.673, "test_accuracy": 0.813,
         "routing_rules": {"min_confidence": 0.6, "target_recall": {"older_american": 0.8, "servicemember": 0.6},
                           "response_days": 15},
         "comparison": None}


class FakeClient:
    base_url = "http://fake"

    def __init__(self, queue=None, down=False):
        self._queue = [PENDING] if queue is None else queue
        self.down, self.reviews, self.routed = down, [], []

    def _check(self):
        if self.down:
            raise api_client.ApiError("Can't reach the routing service at http://fake. Start it with `make serve`.")

    def stats(self):
        self._check()
        return STATS

    def queue(self):
        self._check()
        return self._queue

    def products(self):
        return PRODUCTS

    def model(self):
        self._check()
        return MODEL

    def decision(self, decision_id):
        self._check()
        return {7: PENDING, 8: ROUTED, 9: REVIEWED}[decision_id]

    def audit(self, limit=500):
        self._check()
        return [PENDING, ROUTED, REVIEWED]

    def review(self, decision_id, reviewer, final_product, note=None):
        self.reviews.append((decision_id, reviewer, final_product, note))
        return {**PENDING, "status": "reviewed"}

    def route(self, complaint_id, text, date_received=None):
        self.routed.append((complaint_id, text, date_received))
        return {**PENDING, "decision_id": 7, "duplicate": False}


@pytest.fixture()
def fake(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(api_client, "get_client", lambda: client)
    return client


def app(page: str | None = None, **state) -> AppTest:
    at = AppTest.from_file(str(APP / "dashboard.py"), default_timeout=30)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    if page:
        at.switch_page(page).run()
    assert not at.exception, at.exception
    return at


def texts(at) -> str:
    return " ".join(str(e.value) for kind in ("markdown", "caption", "info", "success", "error", "warning", "title")
                    for e in getattr(at, kind))


# -- api_client -----------------------------------------------------------------------

def _client(handler, **kw):
    return api_client.ApiClient("http://api.test", transport=httpx.MockTransport(handler), **kw)


def test_client_reads_api_url_from_env(monkeypatch):
    monkeypatch.setenv("API_URL", "http://api:8000/")
    assert api_client.ApiClient().base_url == "http://api:8000"
    monkeypatch.delenv("API_URL")
    assert api_client.ApiClient().base_url == "http://localhost:8000"


def test_client_calls_endpoints():
    seen = []

    def handler(req: httpx.Request):
        seen.append((req.method, req.url.path, req.content))
        return httpx.Response(200, json={"ok": True})

    c = _client(handler)
    c.queue(), c.stats(), c.products(), c.model(), c.decision(3), c.audit(10)
    c.review(3, "Ana", "Mortgage", "")
    assert [s[:2] for s in seen] == [("GET", "/queue"), ("GET", "/stats"), ("GET", "/products"), ("GET", "/model"),
                                     ("GET", "/audit/3"), ("GET", "/audit"), ("POST", "/review/3")]
    assert b'"note":null' in seen[-1][2].replace(b" ", b"")  # empty note is sent as null


def test_client_api_down_says_how_to_fix():
    def handler(req):
        raise httpx.ConnectError("refused", request=req)

    with pytest.raises(api_client.ApiError, match=r"Can't reach the routing service at http://api.test\. Start it with `make serve`"):
        _client(handler).queue()


def test_client_timeout():
    def handler(req):
        raise httpx.ReadTimeout("slow", request=req)

    with pytest.raises(api_client.ApiError, match="didn't answer within 5 seconds"):
        _client(handler).stats()


def test_client_surfaces_api_error_detail():
    def handler(req):
        return httpx.Response(409, json={"detail": "decision 3 is not pending review"})

    with pytest.raises(api_client.ApiError) as e:
        _client(handler).review(3, "Ana", "Mortgage")
    assert e.value.status == 409 and "not pending review" in str(e.value)


# -- pages --------------------------------------------------------------------------------

def test_queue_page(fake):
    at = app()
    assert at.title[0].value == "Review queue"
    t = texts(at)
    assert "1 complaint waiting for review" in t and "none overdue" in t and "33% of all complaints auto-routed" in t
    df = at.dataframe[0].value
    assert list(df.columns) == ["Complaint", "Due", "Risk flags", "Predicted product", "Confidence", "Why it's here"]
    row = df.iloc[0]
    assert row["Due"].startswith("Due in 3 days") and row["Risk flags"] == "Older American"
    assert row["Why it's here"] == "Low confidence (0.42); risk flag: Older American"


def test_queue_page_empty(monkeypatch):
    monkeypatch.setattr(api_client, "get_client", lambda: FakeClient(queue=[]))
    assert "No complaints waiting for review" in texts(app())


def test_queue_filters(fake):
    at = app()
    at.selectbox[0].select("Servicemember").run()
    assert "No complaints match these filters" in texts(at)


def test_api_down_shows_fix(monkeypatch):
    monkeypatch.setattr(api_client, "get_client", lambda: FakeClient(down=True))
    at = app()
    assert "Start it with `make serve`" in at.error[0].value


def test_decision_page_needs_a_selection(fake):
    assert "Pick a complaint from the review queue" in texts(app("pages/decision.py"))


def test_confirm_product_calls_review(fake):
    at = app("pages/decision.py", decision_id=7)
    assert "Sent to review: low confidence (0.42); risk flag: Older American" in texts(at)
    at.text_input(key="reviewer").input("Ana")
    at.text_area(key="note").input("Checked the statement")
    at.button[[b.label for b in at.button].index("Confirm product")].click().run()
    assert fake.reviews == [(7, "Ana", "Credit card", "Checked the statement")]
    # back on the queue, with the confirmation
    assert at.title[0].value == "Review queue"
    assert "Review saved. Complaint C-7 confirmed as Credit card." in texts(at)


def test_correct_product_calls_review_with_new_product(fake):
    at = app("pages/decision.py", decision_id=7)
    at.text_input(key="reviewer").input("Ana")
    at.selectbox(key="product").select("Mortgage")
    at.button[[b.label for b in at.button].index("Correct product")].click().run()
    assert fake.reviews == [(7, "Ana", "Mortgage", None)]


def test_review_needs_a_name_and_a_real_correction(fake):
    at = app("pages/decision.py", decision_id=7)
    at.button[[b.label for b in at.button].index("Confirm product")].click().run()
    assert "Enter your name" in at.error[0].value
    at.text_input(key="reviewer").input("Ana")
    at.button[[b.label for b in at.button].index("Correct product")].click().run()
    assert "Choose a different product" in at.error[0].value
    assert fake.reviews == []


def test_reviewed_decision_shows_outcome_and_history(fake):
    t = texts(app("pages/decision.py", decision_id=9))
    assert "Reviewed by Ana" in t and "corrected to Mortgage" in t
    assert "Routed by tfidf_logreg" in t and "changed the product to Mortgage. Note: Mortgage servicer" in t


def test_route_page_example_and_submit(fake):
    at = app("pages/route.py")
    at.button(key="example_risk").click().run()
    assert len(at.text_area(key="route_text").value) > 100
    at.button[[b.label for b in at.button].index("Route complaint")].click().run()
    assert len(fake.routed) == 1 and fake.routed[0][0].startswith("DESK-")
    assert "Sent to review" in texts(at)


def test_audit_page(fake):
    at = app("pages/audit.py")
    df = at.dataframe[0].value
    assert len(df) == 3 and set(df["Model corrected"]) == {"", "Yes"}
    assert "changed the model's product in **1 of 1**" in texts(at)
    at.selectbox[1].select("Reviewed").run()
    assert len(at.dataframe[0].value) == 1


def test_about_page(fake):
    t = texts(app("pages/about.py"))
    assert "tfidf_logreg" in t and "0.673" in t and "0.60" in t and "Older American 80%" in t
    assert "Run `make compare`" in t
