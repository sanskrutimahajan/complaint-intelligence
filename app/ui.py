"""Shared wording and helpers for the dashboard pages.

Wording is written for a complaints analyst: plain, sentence case, and every status is spelled out in text
(never shown by colour alone).
"""
from __future__ import annotations

import re
from datetime import date

import streamlit as st

import api_client

QUEUE_PAGE = "pages/queue.py"
DECISION_PAGE = "pages/decision.py"
ROUTE_PAGE = "pages/route.py"
AUDIT_PAGE = "pages/audit.py"
ABOUT_PAGE = "pages/about.py"
ADR_URL = "https://github.com/sanskrutimahajan/complaint-intelligence/tree/main/docs/decisions"

FLAG_LABELS = {"older_american": "Older American", "servicemember": "Servicemember"}
STATUS_LABELS = {"routed": "Auto-routed", "pending_review": "Waiting for review", "reviewed": "Reviewed"}
ACTION_LABELS = {"auto_route": "Auto-route", "human_review": "Review"}


def client() -> api_client.ApiClient:
    return api_client.get_client()


def call(fn, *args, **kwargs):
    """Call the API; on failure show the reason and what to do, then stop the page."""
    try:
        return fn(*args, **kwargs)
    except api_client.ApiError as e:
        st.error(str(e))
        st.stop()


def flag_label(flag: str) -> str:
    return FLAG_LABELS.get(flag, flag.replace("_", " ").capitalize())


def flags_text(flags: list[str], none: str = "None") -> str:
    return ", ".join(flag_label(f) for f in flags) if flags else none


def plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def due_text(days: int | None) -> str:
    """'Due in 3 days', 'Due today', 'Overdue by 2 days'."""
    if days is None:
        return "No due date"
    if days < 0:
        return f"Overdue by {plural(-days, 'day')}"
    if days == 0:
        return "Due today"
    if days == 1:
        return "Due tomorrow"
    return f"Due in {days} days"


def short_date(iso: str | None) -> str:
    if not iso:
        return ""
    d = date.fromisoformat(iso[:10])
    return f"{d:%b} {d.day}, {d.year}" if d.year != date.today().year else f"{d:%b} {d.day}"


def reason_text(reason: str) -> str:
    """'low confidence (0.42 < 0.60)' -> 'low confidence (0.42)'; 'risk flags: older_american' -> 'risk flag: Older American'."""
    m = re.match(r"low confidence \((\d\.\d+)", reason)
    if m:
        return f"low confidence ({m.group(1)})"
    if reason.startswith("risk flags:"):
        flags = [f.strip() for f in reason.split(":", 1)[1].split(",") if f.strip()]
        return ("risk flag: " if len(flags) == 1 else "risk flags: ") + flags_text(flags)
    return reason


def decision_summary(d: dict) -> str:
    """'Auto-routed' or 'Sent to review: low confidence (0.42); risk flag: Older American'."""
    if d.get("action") == "auto_route":
        return "Auto-routed"
    return "Sent to review: " + "; ".join(reason_text(r) for r in d.get("reasons", []))


def lower_first(text: str) -> str:
    """'Sent to review: …' -> 'sent to review: …' without lowercasing names like Older American."""
    return text[:1].lower() + text[1:]


def upper_first(text: str) -> str:
    return text[:1].upper() + text[1:]


def review_outcome(d: dict) -> str:
    if not d.get("final_product"):
        return ""
    verb = "corrected to" if d["final_product"] != d["product"] else "confirmed"
    return f"{verb} {d['final_product']}"


def flash(message: str) -> None:
    """Show a message on the next page the analyst lands on."""
    st.session_state["flash"] = message


def show_flash() -> None:
    message = st.session_state.pop("flash", None)
    if message:
        st.success(message)


def open_decision(decision_id: int) -> None:
    st.session_state["decision_id"] = int(decision_id)
    st.switch_page(DECISION_PAGE)
