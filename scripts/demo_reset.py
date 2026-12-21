"""Put the public demo back to a clean state: ``make demo-reset``.

Deletes every complaint, decision, review, session, failed-login record and access-log row, keeps the user
accounts, then ``make demo-reset`` re-seeds through the API (scripts/seed_demo.py). Rows are deleted in place,
so a running API keeps working; everyone is signed out.

Refuses unless DEMO_MODE is on, so it can't be pointed at a desk holding real complaints. It is not scheduled:
running it nightly on a hosted demo is a deployment decision, made when the demo is deployed (Phase 4).
"""
from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

# Child tables first. users is kept: the demo accounts come from the environment and stay as they are.
DEMO_TABLES = ["reviews", "decisions", "complaints", "sessions", "login_failures", "access_log"]


def reset(db: Path) -> dict[str, int]:
    if not db.exists():
        return {}
    conn = sqlite3.connect(db, timeout=10)
    conn.execute("PRAGMA secure_delete = ON")  # deleted text is zeroed in the file, not just unlinked
    try:
        present = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        counts = {}
        with conn:
            for t in DEMO_TABLES:
                if t in present:
                    counts[t] = conn.execute(f"DELETE FROM {t}").rowcount  # noqa: S608 (fixed table names)
        return counts
    finally:
        conn.close()


def main() -> None:
    from complaint_intel.config import AUTH, PATHS

    if not AUTH.demo_mode:
        sys.exit("demo-reset only runs with DEMO_MODE=1: it deletes every complaint and review in "
                 f"{PATHS.audit_db}.")
    counts = reset(PATHS.audit_db)
    print(f"Cleared {PATHS.audit_db}: " + ", ".join(f"{n} {t}" for t, n in counts.items()) if counts
          else f"Nothing to clear: {PATHS.audit_db} doesn't exist yet.")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
