"""FastAPI routing service.

Run:
    uvicorn complaint_intel.service.app:app --reload
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from complaint_intel import __version__
from complaint_intel.config import PATHS
from complaint_intel.data.prepare import clean_text
from complaint_intel.models.base import predict
from complaint_intel.models.tfidf import TfidfRouter
from complaint_intel.risk.flags import RiskFlagger
from complaint_intel.service.audit import AuditLog
from complaint_intel.service.decision import decide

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
        if not (PATHS.artifacts_dir / "router_tfidf.joblib").exists():
            raise RuntimeError("No trained model found. Run `python -m complaint_intel.train` first.")
        self.router = TfidfRouter.load(PATHS.artifacts_dir / "router_tfidf.joblib")
        self.flagger = RiskFlagger.load(PATHS.artifacts_dir / "risk_flagger.joblib")
        self.audit = AuditLog(PATHS.audit_db)


@lru_cache(maxsize=1)
def get_services() -> Services:
    return Services()


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/route")
def route(c: ComplaintIn, s: Services = Depends(get_services)) -> dict:
    text = clean_text(c.text)
    [product], [conf] = predict(s.router, [text])
    [flags] = s.flagger.flag([text])
    d = decide(product, float(conf), flags, c.date_received)
    decision_id = s.audit.record(c.complaint_id, s.router.name, d)
    return {"decision_id": decision_id, "complaint_id": c.complaint_id, **d.__dict__}


@app.get("/queue")
def queue(s: Services = Depends(get_services)) -> list[dict]:
    return s.audit.queue()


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
