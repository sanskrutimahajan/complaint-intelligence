"""Fill the complaints desk with realistic demo content, through the API.

    make serve           # in one terminal
    make seed            # in another: about 300 test complaints, some reviewed

What it does:
1. Takes a stratified sample of the test split (every product represented, larger products proportionally
   more), fixed by a seed so every run picks the same complaints.
2. Sends each one through ``POST /route``, exactly like live traffic. The API is idempotent per complaint ID,
   so re-running this script creates no duplicates.
3. Reviews a fixed share of the complaints that went to review, so the audit log and corrections summary have
   content. Routing uses the intake service's key (``INTAKE_API_KEY``); reviews are made by the demo analyst
   and supervisor, signed in with their passwords from ``.env``, so each review is recorded against a real
   login like any other (ADR 010). The demo reviewer's answer is the product the CFPB recorded for the complaint, which is how a real
   reviewer's correction would usually look.

Dates: test complaints are from 2025, so their real due dates are long past. Each complaint's date received is
moved into the last 19 days (fixed per complaint ID), so the queue shows a realistic mix of "Due in 5 days" and
a few overdue ones. Only the demo's dates change; the text and labels are the CFPB's.

Channel: each complaint's CFPB "Submitted via" value, joined from the official CSV in prepare.py. Every
published narrative comes from the CFPB's web form, so in practice they are all "Web"; unmatched ones are sent
without a channel.

``--write-examples`` also picks the three example complaints on the Route page (dashboard/src/data/examples.json).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REVIEWER_ROLES = ["analyst", "supervisor"]
# The risk example should say why it is flagged in words a reader can see, not only carry the CFPB tag.
AGE_WORDS = r"\b(?:senior citizen|elderly|retiree|retired|years old|year old|on social security|fixed income)\b"
MAX_AGE_DAYS = 18  # received 0-18 days ago; due 15 days after receipt, so about 1 in 6 is overdue


def _h(complaint_id: str) -> int:
    """Stable per-complaint number (not Python's salted hash), so reruns make identical choices."""
    return int(hashlib.sha256(str(complaint_id).encode()).hexdigest()[:8], 16)


def stratified_sample(df: pd.DataFrame, n: int, seed: int, min_per_product: int = 8) -> pd.DataFrame:
    """Proportional by product, with a floor so small products still appear."""
    shares = df["product"].value_counts(normalize=True)
    alloc = (shares * n).round().astype(int).clip(lower=min_per_product)
    while alloc.sum() > n:  # trim the largest products back to n
        alloc[alloc.idxmax()] -= 1
    parts = [g.sample(n=min(int(alloc[p]), len(g)), random_state=seed) for p, g in df.groupby("product")]
    return pd.concat(parts).sort_values("complaint_id").reset_index(drop=True)


def demo_date(complaint_id: str, today: date) -> date:
    return today - timedelta(days=_h(complaint_id) % (MAX_AGE_DAYS + 1))


def _channel(row) -> str | None:
    from complaint_intel.data.schema import CHANNELS

    value = getattr(row, "channel", None)
    return value if value in CHANNELS else None


def sign_in(http: httpx.Client, role: str) -> dict[str, str]:
    """Bearer header for a demo user, signed in through the API like anyone else."""
    password = os.environ.get(f"DEMO_{role.upper()}_PASSWORD")
    if not password:
        sys.exit(f"Set DEMO_{role.upper()}_PASSWORD in .env (see .env.example) so the demo {role} can sign in.")
    r = http.post("/auth/token", data={"username": role, "password": password})
    if r.status_code != 200:
        sys.exit(f"The demo {role} couldn't sign in: {r.json().get('detail', r.text)}")
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def seed(api_url: str, n: int, review_share: float, seed_: int) -> dict:
    from complaint_intel.data.prepare import load_split

    sample = stratified_sample(load_split("test"), n, seed_)
    today = date.today()
    counts = {"routed": 0, "already_there": 0, "sent_to_review": 0, "reviewed": 0, "already_reviewed": 0}
    with httpx.Client(base_url=api_url, timeout=30) as http:
        try:
            http.get("/healthz").raise_for_status()
        except httpx.HTTPError:
            sys.exit(f"Can't reach the routing service at {api_url}. Start it with `make serve`, then run this again.")
        key = os.environ.get("INTAKE_API_KEY")
        if not key:
            sys.exit("Set INTAKE_API_KEY in .env (see .env.example): only the intake service may route complaints.")
        intake = {"X-API-Key": key}
        reviewers = {role: sign_in(http, role) for role in REVIEWER_ROLES}
        for i, row in enumerate(sample.itertuples(index=False), 1):
            cid = str(row.complaint_id)
            r = http.post("/route", json={"complaint_id": cid, "text": row.text,
                                          "date_received": demo_date(cid, today).isoformat(),
                                          "channel": _channel(row)}, headers=intake)
            r.raise_for_status()
            body = r.json()
            counts["already_there" if body.get("duplicate") else "routed"] += 1
            if body["action"] == "human_review":
                counts["sent_to_review"] += 1
                if (_h(cid) % 100) < review_share * 100:
                    who = reviewers[REVIEWER_ROLES[_h(cid) % len(REVIEWER_ROLES)]]
                    rv = http.post(f"/review/{body['decision_id']}", json={"final_product": row.product}, headers=who)
                    if rv.status_code == 409:
                        counts["already_reviewed"] += 1
                    else:
                        rv.raise_for_status()
                        counts["reviewed"] += 1
            print(f"\r  {i}/{len(sample)} complaints", end="", flush=True)
        print()
        counts["stats"] = http.get("/stats", headers=reviewers["supervisor"]).json()
        for who in reviewers.values():
            http.post("/auth/logout", headers=who)
    return counts


def write_examples(out: Path, seed_: int) -> list[dict]:
    """One auto-routed, one low-confidence and one risk-flagged complaint from the test set, chosen with the
    service's own models and policy, short enough to read on screen."""
    from complaint_intel.config import PATHS, ROUTING
    from complaint_intel.data.prepare import clean_text, load_split
    from complaint_intel.models.base import predict
    from complaint_intel.models.tfidf import TfidfRouter
    from complaint_intel.risk.flags import RiskFlagger

    test = load_split("test")
    test = test[test["text"].str.len().between(350, 900)].sample(n=20000, random_state=seed_)
    router = TfidfRouter.load(PATHS.artifacts_dir / "router_tfidf.joblib")
    flagger = RiskFlagger.load(PATHS.artifacts_dir / "risk_flagger.joblib")
    texts = [clean_text(t) for t in test["text"]]
    pred, conf = predict(router, texts)
    test = test.assign(pred=pred, conf=conf, flags=flagger.flag(texts))
    unflagged = test[test["flags"].str.len() == 0]
    picks = [
        ("auto", "Auto-routed example", "A clear complaint the model routes on its own",
         unflagged[(unflagged["conf"] >= 0.9) & (unflagged["pred"] == unflagged["product"])]),
        ("low_confidence", "Low-confidence example", "The model isn't sure, so a person decides",
         unflagged[(unflagged["conf"] < ROUTING.min_confidence) & (unflagged["conf"] > 0.35)]),
        ("risk", "Risk-flagged example", "Mentions an older consumer, so it always gets a review",
         test[test["flags"].apply(lambda f: "older_american" in f) & test["risk_older_american"].astype(bool)
              & (test["conf"] >= ROUTING.min_confidence)
              & test["text"].str.contains(AGE_WORDS, case=False, regex=True)]),
    ]
    examples = []
    for kind, label, hint, pool in picks:
        if pool.empty:
            raise SystemExit(f"No test complaint fits the '{kind}' example; widen the length range.")
        row = pool.iloc[0]
        examples.append({"kind": kind, "label": label, "hint": hint, "complaint_id": str(row["complaint_id"]),
                         "text": row["text"]})
    out.write_text(json.dumps(examples, indent=2) + "\n")
    return examples


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api-url", default=os.environ.get("API_URL", "http://localhost:8000"))
    ap.add_argument("-n", type=int, default=300, help="complaints to route (default 300)")
    ap.add_argument("--review-share", type=float, default=0.35, help="share of review-queue items to review")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--write-examples", action="store_true", help="also rewrite dashboard/src/data/examples.json")
    args = ap.parse_args()
    if args.write_examples:
        ex = write_examples(ROOT / "dashboard" / "src" / "data" / "examples.json", args.seed)
        print(f"Wrote {len(ex)} examples to dashboard/src/data/examples.json")
    c = seed(args.api_url, args.n, args.review_share, args.seed)
    s = c.pop("stats")
    print(f"Routed {c['routed']} new ({c['already_there']} were already there). "
          f"Reviewed {c['reviewed']} ({c['already_reviewed']} already reviewed).")
    share = s['today_auto_route_share']
    print(f"Desk now: {s['waiting']} waiting for review, {s['overdue']} overdue, "
          f"{s['reviewed']} reviewed" + (f", {share:.0%} of today's complaints routed without review." if share is not None else "."))


if __name__ == "__main__":
    main()
