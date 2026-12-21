"""Logins, roles, sessions and the access log (ADR 010).

The permission table is tested cell by cell: every endpoint against every caller (three roles, the
intake service, nobody). "Allowed" means the call got past the permission check (any status but 401/403).
"""
import sqlite3

import jwt
import pytest
from conftest import INTAKE_KEY, PASSWORDS

from complaint_intel.config import AuthConfig
from complaint_intel.service.auth import AuthStore, LoginRefused, RateLimiter, User, client_address

TEXT = "My credit card was charged twice for one purchase and the bank refuses to refund the duplicate charge."

# (method, path, body, who may call it): the table from ADR 010.
TABLE = [
    ("POST", "/route", {"complaint_id": "PERM-1", "text": TEXT}, {"intake"}),
    ("POST", "/route/preview", {"text": TEXT}, {"analyst", "supervisor"}),
    ("GET", "/queue", None, {"analyst", "supervisor"}),
    ("POST", "/review/999999", {"final_product": "Credit card"}, {"analyst", "supervisor"}),
    ("GET", "/audit", None, {"supervisor", "auditor"}),
    ("GET", "/audit?format=csv", None, {"supervisor", "auditor"}),
    ("GET", "/audit/999999", None, {"supervisor", "auditor"}),
    ("GET", "/stats", None, {"supervisor", "auditor"}),
    ("GET", "/audit/corrections", None, {"supervisor", "auditor"}),
    ("GET", "/access-log", None, {"auditor"}),
    ("GET", "/products", None, {"analyst", "supervisor", "auditor"}),
    ("GET", "/model", None, {"analyst", "supervisor", "auditor"}),
    ("GET", "/channels", None, {"analyst", "supervisor", "auditor"}),
    ("GET", "/auth/me", None, {"analyst", "supervisor", "auditor"}),
]
# Open to anyone by design: health check, sign-in, the sign-in page's options, and sign-out (which only ends
# the caller's own session, if any).
PUBLIC = {("GET", "/healthz"), ("POST", "/auth/token"), ("GET", "/auth/options"), ("POST", "/auth/demo"),
          ("POST", "/auth/logout")}
CALLERS = ["analyst", "supervisor", "auditor", "intake", None]


def _call(desk, caller, method, path, body):
    if caller == "intake":  # the intake service: API key only, no sign-in
        return desk(None, intake=False).request(method, path, json=body, headers={"X-API-Key": INTAKE_KEY})
    return desk(caller, intake=False).request(method, path, json=body)


@pytest.mark.parametrize("method,path,body,allowed", TABLE, ids=[f"{m} {p}" for m, p, _, _ in TABLE])
@pytest.mark.parametrize("caller", CALLERS, ids=lambda c: c or "anonymous")
def test_permission_table(desk, caller, method, path, body, allowed):
    r = _call(desk, caller, method, path, body)
    if caller in allowed:
        assert r.status_code not in (401, 403), r.text
    elif caller in (None, "intake"):
        assert r.status_code == 401, r.text  # not signed in (the intake key opens /route only)
    else:
        assert r.status_code == 403, r.text
        assert r.json()["detail"].startswith(f"{caller.capitalize()}s can't")


def test_every_endpoint_is_in_the_permission_table():
    """Guards the table against drift: a new endpoint without a row here fails this test."""
    import re

    from fastapi.routing import APIRoute

    from complaint_intel.service.app import app

    def template(path: str) -> str:
        return re.sub(r"/\d+", "/{decision_id}", path.split("?")[0])

    tested = {(m, template(p)) for m, p, _, _ in TABLE} | PUBLIC
    served = {(m, r.path) for r in app.routes if isinstance(r, APIRoute) for m in r.methods if m != "HEAD"}
    assert served - tested == set(), "endpoints missing from the permission table"
    assert tested - served == set(), "table rows for endpoints that don't exist"


def test_sign_in_is_rate_limited_through_the_api(desk, monkeypatch):
    from complaint_intel.service.app import get_services
    from complaint_intel.service.auth import RateLimiter

    s = get_services()
    monkeypatch.setattr(s.auth, "limiter", RateLimiter(2, 300))
    anon = desk(None)
    for _ in range(2):
        assert anon.post("/auth/token", data={"username": "nobody", "password": "wrong-password-1"}).status_code == 401
    r = anon.post("/auth/token", data={"username": "supervisor", "password": PASSWORDS["supervisor"]})
    assert r.status_code == 429 and "Too many" in r.json()["detail"]  # even the right password, from this address
    assert anon.post("/auth/demo", json={"role": "analyst"}).status_code == 429


def test_account_locks_through_the_api(desk):
    from complaint_intel.config import AUTH
    from complaint_intel.service.app import get_services

    get_services().auth.upsert_user("lockme", "L. Ock", "analyst", "lockme-password-123")
    anon = desk(None)
    for _ in range(AUTH.max_failures):
        assert anon.post("/auth/token", data={"username": "lockme", "password": "not-it-123456"}).status_code == 401
    r = anon.post("/auth/token", data={"username": "lockme", "password": "lockme-password-123"})
    assert r.status_code == 423 and "Try again in" in r.json()["detail"]
    log = desk("auditor").get("/access-log", params={"username": "lockme", "limit": 50}).json()["items"]
    assert {"login_failed", "lockout"} <= {e["event"] for e in log}


def test_wrong_intake_key_is_refused(desk):
    r = desk(None).post("/route", json={"complaint_id": "K-1", "text": TEXT}, headers={"X-API-Key": "nope"})
    assert r.status_code == 401


def test_health_and_sign_in_options_are_public(desk):
    anon = desk(None)
    assert anon.get("/healthz").status_code == 200
    assert anon.get("/auth/options").json() == {"demo_mode": True, "demo_roles": ["analyst", "supervisor", "auditor"]}


def test_reviewer_comes_from_the_login_not_the_body(desk):
    senior = "I am a retired senior on a fixed income and the bank froze my checking account. Case {}."
    for i in range(5):
        desk().post("/route", json={"complaint_id": f"WHO-{i}", "text": senior.format(i)})
    analyst = desk("analyst")
    body = analyst.get("/queue").json()[0]
    r = analyst.post(f"/review/{body['id']}", json={"reviewer": "Mallory", "final_product": body["product"]})
    assert r.status_code == 200, r.text
    assert r.json()["reviewer"] == "A. Patel"
    review = r.json()["reviews"][-1]
    assert review["reviewer"] == "A. Patel" and review["reviewer_username"] == "analyst"


def test_me_and_demo_sign_in(desk):
    anon = desk(None)
    tok = anon.post("/auth/demo", json={"role": "auditor"}).json()
    me = anon.get("/auth/me", headers={"Authorization": f"Bearer {tok['access_token']}"}).json()
    assert me["username"] == "auditor" and me["role"] == "auditor" and me["display_name"] == "M. Chen"
    assert "access_log" in me["permissions"] and "queue" not in me["permissions"]
    assert tok["expires_in"] == 30 * 60
    assert anon.post("/auth/demo", json={"role": "admin"}).status_code == 422  # no such role
    # Nobody can create an account: there is no endpoint for it.
    assert anon.post("/auth/register", json={}).status_code in (404, 405)


def test_sign_out_ends_the_session_at_once(desk):
    anon = desk(None)
    token = anon.post("/auth/token", data={"username": "analyst", "password": PASSWORDS["analyst"]}).json()["access_token"]
    auth = {"Authorization": f"Bearer {token}"}
    assert anon.get("/queue", headers=auth).status_code == 200
    assert anon.post("/auth/logout", headers=auth).status_code == 200
    assert anon.get("/queue", headers=auth).status_code == 401  # token not expired, but the session has ended


def test_forged_and_tampered_tokens_are_refused(desk):
    anon = desk(None)
    good = desk("auditor").token()
    claims = jwt.decode(good, options={"verify_signature": False})
    forged = jwt.encode({**claims, "role": "supervisor"}, "not-the-secret", algorithm="HS256")
    assert anon.get("/stats", headers={"Authorization": f"Bearer {forged}"}).status_code == 401
    assert anon.get("/stats", headers={"Authorization": f"Bearer {good[:-2]}xx"}).status_code == 401
    assert anon.get("/stats", headers={"Authorization": f"Bearer {good}"}).status_code == 200


def test_audit_list_never_carries_complaint_text(desk):
    desk().post("/route", json={"complaint_id": "TXT-1", "text": TEXT + " No text in lists."})
    items = desk("auditor").get("/audit", params={"limit": 500}).json()["items"]
    assert items and all("text" not in d for d in items)


def test_preview_stores_nothing(desk):
    sup = desk("supervisor")
    before = sup.get("/stats").json()["total"]
    r = sup.post("/route/preview", json={"text": TEXT})
    assert r.status_code == 200 and r.json()["stored"] is False and r.json()["product"]
    assert sup.get("/stats").json()["total"] == before


def test_access_log_records_sign_ins_denials_and_text_views(desk):
    anon = desk(None)
    anon.post("/auth/token", data={"username": "supervisor", "password": "wrong-password-1"})
    desk("auditor").get("/queue")  # denied
    sup = desk("supervisor")
    queue = sup.get("/queue").json()
    log = desk("auditor").get("/access-log", params={"limit": 500}).json()["items"]
    events = {(e["event"], e["username"], e["allowed"]) for e in log}
    assert ("login_failed", "supervisor", False) in events
    assert ("login", "supervisor", True) in events
    assert any(e["event"] == "request" and e["username"] == "auditor" and not e["allowed"]
               and e["endpoint"] == "GET /queue" for e in log)
    viewed = {e["complaint_id"] for e in log if e["event"] == "view_text" and e["username"] == "supervisor"}
    assert {d["complaint_id"] for d in queue} <= viewed
    assert desk("analyst").get("/access-log").status_code == 403


# ------------------------------------------------------------------ the store, directly

@pytest.fixture()
def store(tmp_path):
    s = AuthStore(tmp_path / "auth.sqlite", AuthConfig(secret="s" * 40, max_failures=3, lockout_minutes=15,
                                                       rate_limit_attempts=1000, session_minutes=30))
    s.upsert_user("ana", "Ana", "analyst", "correct-horse-battery")
    return s


def test_passwords_are_stored_only_as_argon2_hashes(store, tmp_path):
    row = sqlite3.connect(tmp_path / "auth.sqlite").execute("SELECT password_hash FROM users").fetchone()
    assert row[0].startswith("$argon2") and "correct-horse-battery" not in row[0]
    with pytest.raises(ValueError, match="12 characters"):
        store.upsert_user("bob", "Bob", "analyst", "short")
    with pytest.raises(ValueError, match="role"):
        store.upsert_user("bob", "Bob", "admin", "long-enough-password")


def test_lockout_after_repeated_failures_even_with_the_right_password(store):
    for _ in range(2):
        with pytest.raises(LoginRefused) as e:
            store.authenticate("ana", "wrong", "1.2.3.4")
        assert e.value.status == 401
    with pytest.raises(LoginRefused):
        store.authenticate("ana", "wrong", "1.2.3.4")  # third failure locks
    with pytest.raises(LoginRefused) as e:
        store.authenticate("ana", "correct-horse-battery", "1.2.3.4")
    assert e.value.status == 423 and "15 minutes" in e.value.message
    events = [r["event"] for r in store.access_log(limit=50)["items"]]
    assert "lockout" in events and events.count("login_failed") == 4


def test_unknown_usernames_get_the_same_answer_and_lock_too(store):
    with pytest.raises(LoginRefused) as e:
        store.authenticate("nobody", "x", "1.2.3.4")
    assert (e.value.status, e.value.message) == (401, "Wrong username or password.")
    for _ in range(2):
        with pytest.raises(LoginRefused):
            store.authenticate("nobody", "x", "1.2.3.4")
    with pytest.raises(LoginRefused) as e:
        store.authenticate("nobody", "x", "1.2.3.4")
    assert e.value.status == 423  # same as a real account: no way to tell which exist


def test_success_resets_the_failure_count(store):
    for _ in range(2):
        with pytest.raises(LoginRefused):
            store.authenticate("ana", "wrong", "1.2.3.4")
    assert store.authenticate("ana", "correct-horse-battery", "1.2.3.4").role == "analyst"
    for _ in range(2):
        with pytest.raises(LoginRefused):
            store.authenticate("ana", "wrong", "1.2.3.4")
    assert store.authenticate("ana", "correct-horse-battery", "1.2.3.4")  # not locked: count restarted


def test_rate_limit_per_client_address(tmp_path):
    s = AuthStore(tmp_path / "a.sqlite", AuthConfig(secret="s" * 40, rate_limit_attempts=3, rate_limit_seconds=60))
    s.upsert_user("ana", "Ana", "analyst", "correct-horse-battery")
    for _ in range(3):
        s.authenticate("ana", "correct-horse-battery", "9.9.9.9")
    with pytest.raises(LoginRefused) as e:
        s.authenticate("ana", "correct-horse-battery", "9.9.9.9")
    assert e.value.status == 429
    assert s.authenticate("ana", "correct-horse-battery", "8.8.8.8")  # another address is unaffected


def test_rate_limiter_window_slides():
    now = [0.0]
    rl = RateLimiter(2, 10, clock=lambda: now[0])
    assert rl.allow("a") and rl.allow("a") and not rl.allow("a")
    now[0] = 10.0
    assert rl.allow("a")


def test_sessions_expire(tmp_path):
    s = AuthStore(tmp_path / "a.sqlite", AuthConfig(secret="s" * 40, session_minutes=0))
    s.upsert_user("ana", "Ana", "analyst", "correct-horse-battery")
    token = s.start_session(User("ana", "Ana", "analyst"))["access_token"]
    assert s.user_from_token(token) is None


def test_forwarded_address_is_trusted_only_from_the_dashboard_server():
    assert client_address("127.0.0.1", "203.0.113.7", "127.0.0.1/32") == "203.0.113.7"
    assert client_address("198.51.100.1", "203.0.113.7", "127.0.0.1/32") == "198.51.100.1"  # spoofing ignored
    assert client_address("172.18.0.5", "203.0.113.7, 10.0.0.1", "172.16.0.0/12") == "203.0.113.7"
    assert client_address(None, None) == "unknown"
