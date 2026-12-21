"""Re-encrypt stored complaint text and reviewer notes with the newest key: ``make rotate-key``.

Run it after putting a new key at the front of TEXT_ENCRYPTION_KEYS (see privacy/crypto.py for the steps).
It also encrypts anything still stored in the clear, for databases written before encryption existed.
Each row is updated on its own, so it is safe to run while the service is up, and safe to run again.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from complaint_intel.privacy.crypto import TextCipher, cipher_from_env, is_encrypted

FIELDS = [("complaints", "complaint_id", "text"), ("reviews", "id", "note")]


def rotate(db: Path, cipher: TextCipher) -> dict[str, int]:
    counts = {"encrypted": 0, "re_encrypted": 0}
    if not db.exists():
        return counts
    conn = sqlite3.connect(db, timeout=30)
    # The replaced values (old ciphertext, or clear text) are zeroed, not left in free pages.
    conn.execute("PRAGMA secure_delete = ON")
    try:
        for table, key, col in FIELDS:
            rows = conn.execute(f"SELECT {key}, {col} FROM {table} WHERE {col} IS NOT NULL").fetchall()  # noqa: S608
            for row_id, value in rows:
                counts["re_encrypted" if is_encrypted(value) else "encrypted"] += 1
                with conn:
                    conn.execute(f"UPDATE {table} SET {col}=? WHERE {key}=?", (cipher.rotate(value), row_id))  # noqa: S608
        if counts["encrypted"]:
            conn.execute("VACUUM")  # rebuild the file, so no page written before encryption survives
        return counts
    finally:
        conn.close()


def main() -> None:
    from complaint_intel.config import PATHS

    c = rotate(PATHS.audit_db, cipher_from_env())
    print(f"{PATHS.audit_db}: encrypted {c['encrypted']} values stored in the clear, "
          f"re-encrypted {c['re_encrypted']} with the newest key.")


if __name__ == "__main__":
    main()
