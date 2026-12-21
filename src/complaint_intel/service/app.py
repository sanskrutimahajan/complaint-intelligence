"""FastAPI routing service.

Run:
    uvicorn complaint_intel.service.app:app --reload

Every endpoint except /healthz and sign-in needs a caller (ADR 010):
* people sign in (POST /auth/token, OAuth2 password flow) and send ``Authorization: Bearer <token>``;
  their role decides what they may call (``auth.PERMISSIONS``);
* the intake service sends complaints to POST /route with ``X-API-Key``.
The complaints desk's own server (Next.js) is the only browser-facing caller: it keeps the token in an
httpOnly cookie and adds it to each request, so the browser never calls this API directly and no CORS
opening is needed.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import date, datetime, timezone
from functools import lru_cache
from typing import Literal

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel, Field

from complaint_intel import __version__
from complaint_intel.config import AUTH, DEMO_USERS, PATHS, RISK, ROUTING, _min_confidence, load_routing_policy
from complaint_intel.data.prepare import clean_text
from complaint_intel.privacy.redact import Redactor, get_redactor, model_input
from complaint_intel.data.schema import CHANNELS
from complaint_intel.models.calibration import CalibratedRouter
from complaint_intel.models.tfidf import TfidfRouter
from complaint_intel.risk.flags import RiskFlagger
from complaint_intel.service.audit import AuditLog
from complaint_intel.service.auth import (ACTION_WORDS, INTAKE, PERMISSIONS, AuthStore, LoginRefused, User,
                                          client_address)
from complaint_intel.service.decision import RESPONSE_DAYS, decide

app = FastAPI(title="Complaint Intelligence Service", version=__version__)
oauth2 = OAuth2PasswordBearer(tokenUrl="/auth/token", auto_error=False)

# How the desk names models in plain sentences ("Routed by the TF-IDF model (v0.2)").
DISPLAY_NAMES = {"tfidf_logreg": "TF-IDF model"}

# CFPB "Submitted via" values (data/schema.py). Optional: a caller that doesn't know sends nothing.
Channel = Literal["Web", "Phone", "Email", "Postal mail", "Referral", "Fax"]
assert set(Channel.__args__) == set(CHANNELS)


class ComplaintIn(BaseModel):
    complaint_id: str = Field(..., examples=["C-1001"])
    text: str = Field(..., min_length=20, max_length=20_000)
    date_received: date | None = None
    channel: Channel | None = Field(None, examples=["Web"])


class PreviewIn(BaseModel):
    text: str = Field(..., min_length=20, max_length=20_000)
    date_received: date | None = None


class ReviewIn(BaseModel):
    """The reviewer is whoever is signed in; a ``reviewer`` field in the body is ignored."""
    final_product: str = Field(..., min_length=1)
    note: str | None = Field(None, max_length=2000)


class DemoIn(BaseModel):
    role: Literal["analyst", "supervisor", "auditor"]


class Services:
    """The model the service runs. ``artifacts/routing_policy.json`` (written by ``make calibrate``) names the
    calibrated model and its tuned threshold, so the two always change together. Without it: v0.1."""

    def __init__(self):
        policy = load_routing_policy()
        if policy:
            model_path = PATHS.artifacts_dir / policy["router_path"]
            self.router = CalibratedRouter.load(model_path)
            self.flagger = RiskFlagger.load(PATHS.artifacts_dir / policy["risk_flagger_path"])
            metrics_path = PATHS.artifacts_dir / f"metrics_tfidf_v{policy['model_version']}.json"
        else:
            model_path = PATHS.artifacts_dir / "router_tfidf.joblib"
            if not model_path.exists():
                raise RuntimeError("No trained model found. Run `python -m complaint_intel.train` first.")
            self.router = TfidfRouter.load(model_path)
            self.flagger = RiskFlagger.load(PATHS.artifacts_dir / "risk_flagger.joblib")
            metrics_path = PATHS.artifacts_dir / "metrics_tfidf.json"
        self.min_confidence = _min_confidence()  # env override, else the policy's, else 0.60
        # Loaded before anything can be stored: if redaction can't run, the service doesn't start (ADR 011).
        self.redactor: Redactor = _load_redactor()
        self.audit = AuditLog(PATHS.audit_db)
        self.auth = AuthStore(PATHS.audit_db)
        self.auth.ensure_demo_users(os.environ)
        self.model_info = _model_info(self.router, model_path, metrics_path, self.min_confidence, policy)


def _load_redactor() -> Redactor:
    from complaint_intel.config import REDACTION

    try:
        return get_redactor(REDACTION.spacy_model)
    except OSError as e:  # spaCy model not installed
        raise RuntimeError(
            f"Redaction needs the spaCy model {REDACTION.spacy_model!r}, which isn't installed. Install it with "
            "`make spacy-models` (or set CI_SPACY_MODEL=en_core_web_sm). The service won't run without "
            "redaction.") from e


def _read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def _model_info(router, model_path, metrics_path, min_confidence: float, policy: dict) -> dict:
    """What the service runs: name, model version, a content fingerprint, and its scores if recorded."""
    test = _read_json(metrics_path) or {}
    calibration = test.get("calibration", {})
    return {
        "name": router.name,
        "display_name": DISPLAY_NAMES.get(router.name, router.name),
        "version": getattr(router, "version", "0.1"),  # model version shown to people and stored on decisions
        "fingerprint": hashlib.sha256(model_path.read_bytes()).hexdigest()[:12],  # exact model file
        "trained_at": datetime.fromtimestamp(model_path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds"),
        "test_macro_f1": test.get("routing", {}).get("macro_f1"),
        "test_accuracy": test.get("routing", {}).get("accuracy"),
        "calibration": {"method": policy.get("calibration"),
                        "test_ece_before": calibration.get("before", {}).get("ece"),
                        "test_ece_after": calibration.get("after", {}).get("ece")} if policy else None,
        "routing_rules": {"min_confidence": min_confidence, "target_recall": dict(RISK.target_recall),
                          "response_days": RESPONSE_DAYS,
                          "threshold_rule": policy.get("threshold_rule"),
                          "target_auto_route_accuracy": ROUTING.target_auto_route_accuracy if policy else None,
                          "min_product_accuracy": ROUTING.min_product_accuracy if policy else None},
        "comparison": _read_json(PATHS.artifacts_dir / "comparison.json"),  # from `make compare`, if run
    }


@lru_cache(maxsize=1)
def get_services() -> Services:
    return Services()


def _client(request: Request) -> str:
    return client_address(request.client.host if request.client else None, request.headers.get("x-forwarded-for"))


def _endpoint(request: Request) -> str:
    return f"{request.method} {request.url.path}"


def allow(permission: str, log_allowed: bool = True):
    """Dependency: the signed-in user, if their role may use ``permission``. Logs denials always and
    allowed calls unless ``log_allowed`` is off (reference data like the product list)."""

    def dependency(request: Request, token: str | None = Depends(oauth2),
                   s: Services = Depends(get_services)) -> User:
        user = s.auth.user_from_token(token) if token else None
        where = {"endpoint": _endpoint(request), "client": _client(request)}
        # A call about one complaint (/audit/{id}, /review/{id}) names it in the log, refused or not, so an
        # auditor looking at a complaint also sees who tried to open it.
        if (raw_id := request.path_params.get("decision_id")) is not None and str(raw_id).isdigit():
            where["complaint_id"] = s.audit.complaint_id_for(int(raw_id))
        if user is None:
            s.auth.log("request", allowed=False, detail="not signed in, or session ended", **where)
            raise HTTPException(401, "Sign in to continue.", headers={"WWW-Authenticate": "Bearer"})
        if user.role not in PERMISSIONS[permission]:
            s.auth.log("request", username=user.username, role=user.role, allowed=False,
                       detail=f"role may not: {permission}", **where)
            raise HTTPException(403, f"{user.role.capitalize()}s can't {ACTION_WORDS[permission]}.")
        if log_allowed:
            s.auth.log("request", username=user.username, role=user.role, allowed=True, **where)
        return user

    return dependency


def intake_only(request: Request, x_api_key: str | None = Header(None), token: str | None = Depends(oauth2),
                s: Services = Depends(get_services)) -> str:
    """POST /route: only the intake service, by API key. A signed-in person is refused (403)."""
    where = {"endpoint": _endpoint(request), "client": _client(request)}
    if s.auth.intake_key_ok(x_api_key):
        return INTAKE
    user = s.auth.user_from_token(token) if token else None
    if user is not None:
        s.auth.log("request", username=user.username, role=user.role, allowed=False, detail="role may not: route", **where)
        raise HTTPException(403, f"{user.role.capitalize()}s can't {ACTION_WORDS['route']}.")
    s.auth.log("request", role=INTAKE, allowed=False, detail="missing or wrong intake API key", **where)
    raise HTTPException(401, "A valid intake API key is required (X-API-Key).")


def _log_text_views(s: Services, user: User, request: Request, complaint_ids: list[str]) -> None:
    """Every view of complaint text is logged, one row per complaint (ADR 010)."""
    if complaint_ids:
        s.auth.log_many([{"event": "view_text", "username": user.username, "role": user.role, "allowed": True,
                          "endpoint": _endpoint(request), "complaint_id": cid, "client": _client(request)}
                         for cid in complaint_ids])


@app.post("/auth/token")
def sign_in(request: Request, form: OAuth2PasswordRequestForm = Depends(), s: Services = Depends(get_services)) -> dict:
    """OAuth2 password flow. Rate-limited per address; repeated failures lock the account for a while."""
    try:
        user = s.auth.authenticate(form.username, form.password, _client(request))
    except LoginRefused as e:
        raise HTTPException(e.status, e.message)
    return s.auth.start_session(user)


@app.get("/auth/options")
def auth_options(s: Services = Depends(get_services)) -> dict:
    """What the sign-in page can offer: the demo buttons only when DEMO_MODE is on and the account exists."""
    roles = [u for u in DEMO_USERS if AUTH.demo_mode and s.auth.get_user(u)]
    return {"demo_mode": bool(roles), "demo_roles": roles}


@app.post("/auth/demo")
def sign_in_demo(body: DemoIn, request: Request, s: Services = Depends(get_services)) -> dict:
    """Public demo: sign into the demo account for a role, without a password. Off unless DEMO_MODE is set."""
    client = _client(request)
    if not AUTH.demo_mode:
        raise HTTPException(404, "Not found")
    if not s.auth.limiter.allow(client):
        s.auth.log("login_failed", username=body.role, allowed=False, detail="rate limited", client=client)
        raise HTTPException(429, "Too many sign-in attempts from this address. Wait a few minutes and try again.")
    user = s.auth.get_user(body.role)
    if user is None:
        raise HTTPException(404, "That demo account isn't set up.")
    s.auth.log("login", username=user.username, role=user.role, allowed=True, detail="demo button", client=client)
    return s.auth.start_session(user)


@app.post("/auth/logout")
def sign_out(request: Request, token: str | None = Depends(oauth2), s: Services = Depends(get_services)) -> dict:
    """Ends the session on the server, so the token stops working at once."""
    user = s.auth.user_from_token(token) if token else None
    if user is not None and user.sid:
        s.auth.end_session(user.sid)
        s.auth.log("logout", username=user.username, role=user.role, allowed=True, client=_client(request))
    return {"signed_out": True}


@app.get("/auth/me")
def me(user: User = Depends(allow("reference", log_allowed=False))) -> dict:
    return {**user.public(), "permissions": sorted(p for p, roles in PERMISSIONS.items() if user.role in roles)}


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "version": __version__}


_PUBLIC = ("complaint_id", "product", "confidence", "runner_up", "runner_up_confidence", "risk_flags", "risk_scores",
           "action", "reasons", "due_date")


def _protect(s: Services, raw: str) -> tuple[str, dict[str, int]]:
    """The first thing done to any text that comes in: personal details become typed placeholders.
    Only the result is stored, shown or given to a model; the original is never kept (ADR 011)."""
    finds = s.redactor.find(raw)
    counts: dict[str, int] = {}
    for f in finds:
        counts[f.type] = counts.get(f.type, 0) + 1
    return clean_text(s.redactor.redact(raw)), counts


def _predict(s: Services, safe_text: str, received: date | None) -> dict:
    """Score text that has already been through ``_protect``. Models get the typed placeholders collapsed
    to [REDACTED], the token they were trained on."""
    text = model_input(safe_text)
    proba = s.router.predict_proba([text])[0]
    first, second = np.argsort(proba)[::-1][:2]
    scores = {f: float(v[0]) for f, v in s.flagger.score([text]).items()}
    flags = [f for f, v in scores.items() if v >= s.flagger.thresholds[f]]
    d = decide(s.router.classes_[first], float(proba[first]), flags, received, s.min_confidence)
    return {"decision": d, "runner_up": s.router.classes_[second], "runner_up_confidence": round(float(proba[second]), 4),
            "risk_scores": {f: {"score": round(v, 4), "threshold": round(float(s.flagger.thresholds[f]), 4)}
                            for f, v in scores.items()}}


@app.post("/route")
def route(c: ComplaintIn, request: Request, caller: str = Depends(intake_only),
          s: Services = Depends(get_services)) -> dict:
    """Route a complaint (intake service only). Idempotent per complaint ID: sending the same complaint
    again returns its existing decision (``duplicate: true``) instead of logging a second one, so client
    retries and re-run seed scripts never create duplicates. The same ID with different text is a 409."""
    safe, redacted = _protect(s, c.text)
    try:
        is_new = s.audit.store_complaint(c.complaint_id, safe,
                                         c.date_received.isoformat() if c.date_received else None, c.channel)
    except ValueError as e:
        raise HTTPException(409, str(e))
    s.auth.log("request", role=INTAKE, allowed=True, endpoint=_endpoint(request), complaint_id=c.complaint_id,
               client=_client(request))
    if not is_new:
        existing = s.audit.latest_decision_for(c.complaint_id)
        if existing is not None:
            return {"decision_id": existing["id"], "duplicate": True, "redacted": redacted,
                    **{k: existing.get(k) for k in _PUBLIC}}

    p = _predict(s, safe, c.date_received)
    d = p["decision"]
    decision_id = s.audit.record(c.complaint_id, s.router.name, d, s.model_info["version"],
                                 p["runner_up"], p["runner_up_confidence"], p["risk_scores"])
    return {"decision_id": decision_id, "duplicate": False, "complaint_id": c.complaint_id, "redacted": redacted,
            **d.__dict__,
            "runner_up": p["runner_up"], "runner_up_confidence": p["runner_up_confidence"],
            "risk_scores": p["risk_scores"]}


@app.post("/route/preview")
def route_preview(c: PreviewIn, user: User = Depends(allow("route_preview")),
                  s: Services = Depends(get_services)) -> dict:
    """What the router would decide for this text. Stores nothing: no complaint, no decision, no queue item.
    Lets reviewers try the model without the intake service's right to create records. Shows the text as
    the service would keep it, after redaction."""
    safe, redacted = _protect(s, c.text)
    p = _predict(s, safe, c.date_received)
    return {**p["decision"].__dict__, "runner_up": p["runner_up"], "runner_up_confidence": p["runner_up_confidence"],
            "risk_scores": p["risk_scores"], "stored": False, "redacted_text": safe, "redacted": redacted}


@app.get("/queue")
def queue(request: Request, user: User = Depends(allow("queue")), s: Services = Depends(get_services)) -> list[dict]:
    """Complaints waiting for a reviewer, with what a reviewer needs (text, dates, days left, product,
    confidence, runner-up, risk flags with scores, reasons). Risk-flagged first, then by due date.
    Analysts see assigned + unassigned complaints; assignment isn't built, so that is all of them."""
    items = s.audit.queue()
    _log_text_views(s, user, request, [d["complaint_id"] for d in items])
    return items


@app.get("/products")
def products(user: User = Depends(allow("reference", log_allowed=False)), s: Services = Depends(get_services)) -> list[str]:
    return list(s.router.classes_)


@app.get("/stats")
def stats(user: User = Depends(allow("stats")), s: Services = Depends(get_services)) -> dict:
    return s.audit.stats()


@app.get("/model")
def model(user: User = Depends(allow("reference", log_allowed=False)), s: Services = Depends(get_services)) -> dict:
    return s.model_info


@app.post("/review/{decision_id}")
def review(decision_id: int, r: ReviewIn, user: User = Depends(allow("review")),
           s: Services = Depends(get_services)) -> dict:
    """Confirm or correct a decision. The reviewer is the signed-in user, never a name from the request."""
    if r.final_product not in s.router.classes_:
        raise HTTPException(422, f"Unknown product. Choose one of: {s.router.classes_}")
    try:
        note = _protect(s, r.note)[0] if r.note else r.note  # notes are free text too
        return s.audit.review(decision_id, user.display_name, r.final_product, note, reviewer_username=user.username)
    except KeyError:
        raise HTTPException(404, "Decision not found")
    except ValueError as e:
        raise HTTPException(409, str(e))


@app.get("/audit", response_model=None)
def audit(
    action: Literal["auto_route", "human_review"] | None = None,
    outcome: Literal["routed", "waiting", "confirmed", "corrected"] | None = None,
    product: str | None = None,
    channel: Channel | None = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    format: Literal["json", "csv"] = "json",
    user: User = Depends(allow("audit")),
    s: Services = Depends(get_services),
):
    """The decision log, newest first, filtered and paged. ``format=csv`` returns every matching decision.
    Neither includes complaint text: the log is about decisions, and text is shown only per complaint."""
    if format == "csv":
        return PlainTextResponse(s.audit.to_csv(action, outcome, product, channel), media_type="text/csv",
                                 headers={"Content-Disposition": 'attachment; filename="audit_log.csv"'})
    page = s.audit.search(action, outcome, product, limit, offset, channel=channel)
    page["items"] = [{k: v for k, v in d.items() if k != "text"} for d in page["items"]]
    return page


@app.get("/channels")
def channels(user: User = Depends(allow("reference", log_allowed=False))) -> list[str]:
    """The channels ``/route`` accepts and the audit log filters by."""
    return list(CHANNELS)


@app.get("/audit/corrections")
def corrections(user: User = Depends(allow("corrections")), s: Services = Depends(get_services)) -> list[dict]:
    """Reviewed count and correction rate per predicted product, highest rate first."""
    return s.audit.corrections()


@app.get("/audit/{decision_id}")
def audit_one(decision_id: int, request: Request, user: User = Depends(allow("audit")),
              s: Services = Depends(get_services)) -> dict:
    try:
        d = s.audit.get(decision_id)
    except KeyError:
        raise HTTPException(404, "Decision not found")
    _log_text_views(s, user, request, [d["complaint_id"]])
    return d


@app.get("/access-log")
def access_log(
    username: str | None = None,
    event: Literal["login", "login_failed", "lockout", "logout", "request", "view_text", "retention"] | None = None,
    allowed: bool | None = None,
    complaint_id: str | None = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    user: User = Depends(allow("access_log")),
    s: Services = Depends(get_services),
) -> dict:
    """Who did what, newest first: sign-ins, failures, lockouts, sign-outs, every request allowed or denied,
    and every view of complaint text. Auditors only."""
    return s.auth.access_log(limit, offset, username=username, event=event, allowed=allowed, complaint_id=complaint_id)
