"""Check the Hugging Face mirror against the official CFPB CSV.

The official file has no narratives any more, but it still has every complaint's ID, date,
product, issue and tags. If the mirror's copies of those fields match the official ones,
that is good evidence its narratives are the real CFPB text, not edited or synthetic.

Usage:
    python -m complaint_intel.data.download --source cfpb   # once, ~6 GB
    python -m complaint_intel.data.validate

Writes data/processed/mirror_validation.json and exits non-zero if the match rate is too low.
"""
from __future__ import annotations

import json
import sys

from complaint_intel.config import DATA, PATHS

# Below this the mirror is not trusted. Small gaps are expected: CFPB can re-label or withdraw
# complaints after the mirror's snapshot date.
MIN_MATCH = 0.98


def validate(min_match: float = MIN_MATCH) -> dict:
    import duckdb

    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")  # results must not depend on the machine's time zone
    con.execute(
        f"""CREATE VIEW mirror AS
            SELECT CAST(complaint_id AS VARCHAR) AS id, CAST(date_received AS DATE) AS d,
                   product, issue, coalesce(tags, '') AS tags
            FROM read_parquet('{PATHS.raw_parquet}')
            WHERE CAST(date_received AS DATE) BETWEEN DATE '{DATA.date_min}' AND DATE '{DATA.date_max}'"""
    )
    con.execute(
        f"""CREATE VIEW official AS
            SELECT CAST("Complaint ID" AS VARCHAR) AS id, CAST("Date received" AS DATE) AS d,
                   "Product" AS product, "Issue" AS issue, coalesce("Tags", '') AS tags
            FROM read_csv('{PATHS.official_csv}', header = true, all_varchar = true)"""
    )
    row = con.execute(
        """SELECT count(*) AS mirror_rows,
                  count(o.id) AS found_in_official,
                  count(*) FILTER (WHERE o.d = m.d) AS date_match,
                  count(*) FILTER (WHERE o.product = m.product) AS product_match,
                  count(*) FILTER (WHERE o.issue = m.issue) AS issue_match,
                  count(*) FILTER (WHERE o.tags = m.tags) AS tags_match
           FROM mirror m LEFT JOIN official o USING (id)"""
    ).fetchone()
    names = ["mirror_rows", "found_in_official", "date_match", "product_match", "issue_match", "tags_match"]
    counts = dict(zip(names, row))
    found = max(counts["found_in_official"], 1)
    report = {
        "window": [DATA.date_min, DATA.date_max],
        "counts": counts,
        "rates": {
            "found_in_official": counts["found_in_official"] / max(counts["mirror_rows"], 1),
            # Field agreement is measured on complaints present in both files.
            **{k: counts[k] / found for k in ("date_match", "product_match", "issue_match", "tags_match")},
        },
        "min_match": min_match,
    }
    report["passed"] = all(v >= min_match for v in report["rates"].values())
    return report


def main() -> None:
    report = validate()
    out = PATHS.processed_dir / "mirror_validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    for k, v in report["rates"].items():
        print(f"{k:18s} {v:.4%}")
    print(f"{'PASSED' if report['passed'] else 'FAILED'} (threshold {report['min_match']:.0%}); report: {out}")
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
