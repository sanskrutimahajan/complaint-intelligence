"""Delete old complaint text under the retention policy: ``make retention`` (ADR 011, part 3).

    python -m complaint_intel.retention              # delete text older than RETENTION_DAYS (default 365)
    python -m complaint_intel.retention --dry-run    # only say what would be deleted
    python -m complaint_intel.retention --days 30

What goes: the complaint text and any reviewer notes on it. What stays: every decision, every review (who,
when, which product), the risk flags and the reasons, so the audit trail is complete without the text. The
audit log then shows "Text deleted under retention policy." Each deletion is also written to the access log
(event ``retention``), so an auditor can see when and why a complaint's text went.

Complaints still waiting for review are skipped and counted: their text is needed until someone decides.
The clock starts when the service stored the complaint. This is not scheduled here; when and how often it
runs is part of a bank's own retention schedule.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone

from complaint_intel.config import PATHS, RETENTION
from complaint_intel.service.audit import AuditLog
from complaint_intel.service.auth import AuthStore

REASON = "Text deleted under retention policy ({days} days)."


def run(days: int = RETENTION.days, dry_run: bool = False, now: datetime | None = None,
        audit: AuditLog | None = None, auth: AuthStore | None = None) -> dict:
    if days < 1:
        raise ValueError("Retention must be at least 1 day.")
    now = now or datetime.now(timezone.utc)
    audit = audit or AuditLog(PATHS.audit_db)
    cutoff = (now - timedelta(days=days)).isoformat(timespec="seconds")
    reason = REASON.format(days=days)
    result = audit.delete_old_text(cutoff, reason, at=now.isoformat(timespec="seconds"), dry_run=dry_run)
    if result["deleted"] and not dry_run:
        auth = auth or AuthStore(PATHS.audit_db)
        for cid in result["deleted"]:
            auth.log("retention", role="system", allowed=True, complaint_id=cid, detail=reason)
    return {**result, "cutoff": cutoff, "days": days, "dry_run": dry_run}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=RETENTION.days)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    r = run(a.days, a.dry_run)
    verb = "Would delete" if r["dry_run"] else "Deleted"
    print(f"{verb} the text of {len(r['deleted'])} complaints stored before {r['cutoff']} ({r['days']} days). "
          f"Skipped {r['skipped_waiting']} still waiting for review. Decisions and reviews are kept.")


if __name__ == "__main__":
    main()
