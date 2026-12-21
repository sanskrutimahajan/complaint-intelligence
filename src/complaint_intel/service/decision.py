"""Routing policy: when to auto-route and when a person must review."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

from complaint_intel.config import ROUTING

RESPONSE_DAYS = 15  # CFPB expects an initial company response within about 15 days


@dataclass
class Decision:
    product: str
    confidence: float
    risk_flags: list[str] = field(default_factory=list)
    action: str = "auto_route"  # or "human_review"
    reasons: list[str] = field(default_factory=list)
    due_date: str | None = None


def decide(product: str, confidence: float, risk_flags: list[str], received: date | None = None,
           min_confidence: float = ROUTING.min_confidence) -> Decision:
    reasons = []
    if confidence < min_confidence:
        reasons.append(f"low confidence ({confidence:.2f} < {min_confidence:.2f})")
    if risk_flags:
        reasons.append("risk flags: " + ", ".join(risk_flags))
    due = (received or date.today()) + timedelta(days=RESPONSE_DAYS)
    return Decision(
        product=product,
        confidence=round(float(confidence), 4),
        risk_flags=risk_flags,
        action="human_review" if reasons else "auto_route",
        reasons=reasons,
        due_date=due.isoformat(),
    )
