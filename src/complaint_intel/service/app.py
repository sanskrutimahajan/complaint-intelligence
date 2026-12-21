"""FastAPI routing service.

Run:
    uvicorn complaint_intel.service.app:app --reload

The complaints desk (dashboard/) calls this API from the browser, so CORS is open to the dashboard's origin
only: ``DASHBOARD_ORIGIN`` (default http://localhost:3000), comma-separated for more than one.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import date, datetime, timezone
from functools import lru_cache
from typing import Literal

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from complaint_intel import __version__
from complaint_intel.config import PATHS, RISK, ROUTING, _min_confidence, load_routing_policy
from complaint_intel.data.prepare import clean_text
from complaint_intel.data.schema import CHANNELS
from complaint_intel.models.calibration import CalibratedRouter
from complaint_intel.models.tfidf import TfidfRouter
from complaint_intel.risk.flags import RiskFlagger
from complaint_intel.service.audit import AuditLog
from complaint_intel.service.decision import RESPONSE_DAYS, decide

app = FastAPI(title="Complaint Intelligence Service", version=__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("DASHBOARD_ORIGIN", "http://localhost:3000").split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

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


class ReviewIn(BaseModel):
    reviewer: str = Field(..., min_length=1)
    final_product: str = Field(..., min_length=1)
    note: str | None = None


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
        self.audit = AuditLog(PATHS.audit_db)
        self.model_info = _model_info(self.router, model_path, metrics_path, self.min_confidence, policy)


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


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "version": __version__}


_PUBLIC = ("complaint_id", "product", "confidence", "runner_up", "runner_up_confidence", "risk_flags", "risk_scores",
           "action", "reasons", "due_date")


@app.post("/route")
def route(c: ComplaintIn, s: Services = Depends(get_services)) -> dict:
    """Route a complaint. Idempotent per complaint ID: sending the same complaint again returns its
    existing decision (``duplicate: true``) instead of logging a second one, so client retries and
    re-run seed scripts never create duplicates. The same ID with different text is a 409."""
    try:
        is_new = s.audit.store_complaint(c.complaint_id, c.text,
                                         c.date_received.isoformat() if c.date_received else None, c.channel)
    except ValueError as e:
        raise HTTPException(409, str(e))
    if not is_new:
        existing = s.audit.latest_decision_for(c.complaint_id)
        if existing is not None:
            return {"decision_id": existing["id"], "duplicate": True, **{k: existing.get(k) for k in _PUBLIC}}

    text = clean_text(c.text)
    proba = s.router.predict_proba([text])[0]
    first, second = np.argsort(proba)[::-1][:2]
    scores = {f: float(v[0]) for f, v in s.flagger.score([text]).items()}
    flags = [f for f, v in scores.items() if v >= s.flagger.thresholds[f]]
    d = decide(s.router.classes_[first], float(proba[first]), flags, c.date_received, s.min_confidence)
    runner_up, runner_up_conf = s.router.classes_[second], round(float(proba[second]), 4)
    risk_scores = {f: {"score": round(v, 4), "threshold": round(float(s.flagger.thresholds[f]), 4)}
                   for f, v in scores.items()}
    decision_id = s.audit.record(c.complaint_id, s.router.name, d, s.model_info["version"],
                                 runner_up, runner_up_conf, risk_scores)
    return {"decision_id": decision_id, "duplicate": False, "complaint_id": c.complaint_id, **d.__dict__,
            "runner_up": runner_up, "runner_up_confidence": runner_up_conf, "risk_scores": risk_scores}


@app.get("/queue")
def queue(s: Services = Depends(get_services)) -> list[dict]:
    """Complaints waiting for a reviewer, with what a reviewer needs (text, dates, days left, product,
    confidence, runner-up, risk flags with scores, reasons). Risk-flagged first, then by due date."""
    return s.audit.queue()


@app.get("/products")
def products(s: Services = Depends(get_services)) -> list[str]:
    return list(s.router.classes_)


@app.get("/stats")
def stats(s: Services = Depends(get_services)) -> dict:
    return s.audit.stats()


@app.get("/model")
def model(s: Services = Depends(get_services)) -> dict:
    return s.model_info


@app.post("/review/{decision_id}")
def review(decision_id: int, r: ReviewIn, s: Services = Depends(get_services)) -> dict:
    if r.final_product not in s.router.classes_:
        raise HTTPException(422, f"Unknown product. Choose one of: {s.router.classes_}")
    try:
        return s.audit.review(decision_id, r.reviewer, r.final_product, r.note)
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
    s: Services = Depends(get_services),
):
    """The decision log, newest first, filtered and paged. ``format=csv`` returns every matching decision."""
    if format == "csv":
        return PlainTextResponse(s.audit.to_csv(action, outcome, product, channel), media_type="text/csv",
                                 headers={"Content-Disposition": 'attachment; filename="audit_log.csv"'})
    return s.audit.search(action, outcome, product, limit, offset, channel=channel)


@app.get("/channels")
def channels() -> list[str]:
    """The channels ``/route`` accepts and the audit log filters by."""
    return list(CHANNELS)


@app.get("/audit/corrections")
def corrections(s: Services = Depends(get_services)) -> list[dict]:
    """Reviewed count and correction rate per predicted product, highest rate first."""
    return s.audit.corrections()


@app.get("/audit/{decision_id}")
def audit_one(decision_id: int, s: Services = Depends(get_services)) -> dict:
    try:
        return s.audit.get(decision_id)
    except KeyError:
        raise HTTPException(404, "Decision not found")
