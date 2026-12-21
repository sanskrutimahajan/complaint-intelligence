"""Download complaint data.

Two sources (see docs/decisions/001-data-source.md):

* ``mirror`` (default): a Parquet mirror of the CFPB database on Hugging Face, pinned to a
  fixed revision. It still has complaint narratives; the live CFPB files no longer do.
* ``cfpb``: the official CFPB CSV. It has no narratives any more, so it is used only to
  check the mirror's IDs, dates, products and tags (``python -m complaint_intel.data.validate``).

Usage:
    python -m complaint_intel.data.download                # mirror -> data/raw/complaints.parquet
    python -m complaint_intel.data.download --source cfpb  # official CSV -> data/raw/cfpb_official.csv
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from complaint_intel.config import PATHS

CFPB_ZIP_URL = "https://files.consumerfinance.gov/ccdb/complaints.csv.zip"

MIRROR_REPO = "Mouwiya/cfpb-consumer-complaints"
# Pinned so every run sees the same data. Snapshot of the CFPB CSV taken 2026-07-06.
MIRROR_REVISION = "038f8f8b18879c9384abfee5d0b685b00c03b3cf"
MIRROR_FILES = 67  # data/complaints-00000.parquet ... complaints-00066.parquet
MIRROR_SOURCE_TZ = "Asia/Kolkata"  # time zone the mirror's author parsed dates in (see download_mirror)

# Only the columns the project uses; narratives make up most of the bytes either way.
MIRROR_COLUMNS = ["complaint_id", "date_received", "product", "sub_product", "issue", "consumer_complaint_narrative",
                  "company", "state", "tags"]


def _fetch(url: str, dst: Path, retries: int = 4) -> None:
    """Stream a URL to disk, retrying with backoff (Hugging Face rate-limits bursts)."""
    for attempt in range(retries):
        try:
            tmp = dst.with_suffix(dst.suffix + ".part")
            with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as out:  # noqa: S310 (fixed URLs)
                shutil.copyfileobj(resp, out, length=1 << 20)
            tmp.replace(dst)
            return
        except Exception as exc:  # network errors, 429s
            if attempt == retries - 1:
                raise RuntimeError(f"failed to download {url}: {exc}") from exc
            time.sleep(10 * (attempt + 1))


def download_mirror(out: Path = PATHS.raw_parquet) -> None:
    """Download the pinned mirror shards, keep only the needed columns and narrative rows, write one Parquet."""
    import duckdb

    shard_dir = out.parent / "mirror_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/datasets/{MIRROR_REPO}/resolve/{MIRROR_REVISION}/data"
    for i in range(MIRROR_FILES):
        name = f"complaints-{i:05d}.parquet"
        dst = shard_dir / name
        if not dst.exists():
            _fetch(f"{base}/{name}", dst)
        print(f"\r  shards {i + 1}/{MIRROR_FILES}", end="", flush=True)
    print()

    # The mirror stored CFPB's calendar dates as midnight in India time converted to UTC,
    # so 2025-01-02 appears as 2025-01-01T18:30Z. Convert back explicitly and keep a plain DATE,
    # so the result does not depend on the machine's time zone (checked in validate.py).
    cols = ", ".join(
        f"CAST(timezone('{MIRROR_SOURCE_TZ}', date_received) AS DATE) AS date_received" if c == "date_received" else c
        for c in MIRROR_COLUMNS
    )
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    con.execute(
        f"""COPY (
              SELECT {cols} FROM read_parquet('{shard_dir}/*.parquet', union_by_name = true)
              WHERE length(consumer_complaint_narrative) > 0
            ) TO '{out}' (FORMAT parquet, COMPRESSION zstd)"""
    )
    n = con.execute(f"SELECT count(*) FROM '{out}'").fetchall()[0][0]
    print(f"Saved {n:,} complaints with a narrative to {out}")


def download_cfpb(out: Path = PATHS.official_csv, url: str = CFPB_ZIP_URL) -> None:
    """Stream the official zip to disk, then stream the CSV out of it, so neither is held in memory."""
    out.parent.mkdir(parents=True, exist_ok=True)
    zip_path = out.with_suffix(".csv.zip")
    print(f"Downloading {url} ...")
    _fetch(url, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".csv"))
        with zf.open(name) as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
    zip_path.unlink()
    print(f"Saved to {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["mirror", "cfpb"], default="mirror")
    args = ap.parse_args()
    PATHS.raw_parquet.parent.mkdir(parents=True, exist_ok=True)
    try:
        download_mirror() if args.source == "mirror" else download_cfpb()
    except Exception as exc:  # pragma: no cover
        sys.exit(f"Download failed: {exc}")


if __name__ == "__main__":
    main()
