"""FastAPI routing service.

Run:
    uvicorn complaint_intel.service.app:app --reload
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from complaint_intel import __version__
from complaint_intel.config import PATHS, RISK, ROUTING
from complaint_intel.data.prepare import clean_text
from complaint_intel.models.base import predict
from complaint_intel.models.tfidf import TfidfRouter
from complaint_intel.risk.flags import RiskFlagger
from complaint_intel.service.audit import AuditLog
from complaint_intel.service.decision import RESPONSE_DAYS, decide

app = FastAPI(title="Complaint Intelligence Service", version=__version__)


class ComplaintIn(BaseModel):
    complaint_id: str = Field(..., examples=["C-1001"])
    text: str = Field(..., min_length=20, max_length=20_000)
    date_received: date | None = None


class ReviewIn(BaseModel):
    reviewer: str = Field(..., min_length=1)
    final_product: str = Field(..., min_length=1)
    note: str | None = None


class Services:
    def __init__(self):
        model_path = PATHS.artifacts_dir / "router_tfidf.joblib"
        if not model_path.exists():
            raise RuntimeError("No trained model found. Run `python -m complaint_intel.train` first.")
        self.router = TfidfRouter.load(model_path)
        self.flagger = RiskFlagger.load(PATHS.artifacts_dir / "risk_flagger.joblib")
        self.audit = AuditLog(PATHS.audit_db)
        self.model_info = _model_info(self.router, model_path)


def _read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def _model_info(router, model_path) -> dict:
    """What the service runs: name, a content hash as the version, and its scores if they were recorded."""
    test = _read_json(PATHS.artifacts_dir / "metrics_tfidf.json") or {}
    return {
        "name": router.name,
        "version": hashlib.sha256(model_path.read_bytes()).hexdigest()[:12],
        "trained_at": datetime.fromtimestamp(model_path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds"),
        "test_macro_f1": test.get("routing", {}).get("macro_f1"),
        "test_accuracy": test.get("routing", {}).get("accuracy"),
        "routing_rules": {"min_confidence": ROUTING.min_confidence, "target_recall": dict(RISK.target_recall),
                          "response_days": RESPONSE_DAYS},
        "comparison": _read_json(PATHS.artifacts_dir / "comparison.json"),  # from `make compare`, if run
    }


@lru_cache(maxsize=1)
def get_services() -> Services:
    return Services()


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/route")
def route(c: ComplaintIn, s: Services = Depends(get_services)) -> dict:
    """Route a complaint. Idempotent per complaint ID: sending the same complaint again returns its
    existing decision (``duplicate: true``) instead of logging a second one, so client retries and
    re-run seed scripts never create duplicates. The same ID with different text is a 409."""
    try:
        is_new = s.audit.store_complaint(c.complaint_id, c.text, c.date_received.isoformat() if c.date_received else None)
    except ValueError as e:
        raise HTTPException(409, str(e))
    if not is_new:
        existing = s.audit.latest_decision_for(c.complaint_id)
        if existing is not None:
            return {"decision_id": existing["id"], "duplicate": True, **_public(existing)}
    text = clean_text(c.text)
    [product], [conf] = predict(s.router, [text])
    [flags] = s.flagger.flag([text])
    d = decide(product, float(conf), flags, c.date_received)
    decision_id = s.audit.record(c.complaint_id, s.router.name, d)
    return {"decision_id": decision_id, "duplicate": False, "complaint_id": c.complaint_id, **d.__dict__}


def _public(d: dict) -> dict:
    keys = ("complaint_id", "product", "confidence", "risk_flags", "action", "reasons", "due_date")
    return {k: d[k] for k in keys}


@app.get("/queue")
def queue(s: Services = Depends(get_services)) -> list[dict]:
    """Pending reviews with what a reviewer needs: text, dates, days left, confidence, flags and reasons."""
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


@app.get("/audit")
def audit(limit: int = 50, s: Services = Depends(get_services)) -> list[dict]:
    return s.audit.recent(min(max(limit, 1), 500))


@app.get("/audit/{decision_id}")
def audit_one(decision_id: int, s: Services = Depends(get_services)) -> dict:
    try:
        return s.audit.get(decision_id)
    except KeyError:
        raise HTTPException(404, "Decision not found")
