# ADR 001: Data source after CFPB stopped publishing narratives

**Status:** accepted, 2026-12-21

## Context

The plan routes complaints on the **Consumer complaint narrative** text from the CFPB Consumer Complaint Database.

On 2026-12-21, the official bulk CSV (`files.consumerfinance.gov/ccdb/complaints.csv.zip`, last modified 2026-12-20, 5.7 GB) had 15 columns and no narrative column. The CFPB search API also returned no narrative field (`complaint_what_happened`), even with `has_narrative=true`. Narratives are no longer published, so the plan's fallback ("update `CFPB_ZIP_URL`") does not apply.

A public archived copy is needed.

## Options considered

| Option | Narratives through | Rows with narrative (window used) | Schema | Verdict |
|---|---|---|---|---|
| A. `BEE-spoke-data/consumer-finance-complaints` (HF) | Feb 2024 | ~1.0M (Feb 2021–Feb 2024) | original CFPB names | Works, but older data, and 2021–22 product names drift from current ones |
| **B. `Mouwiya/cfpb-consumer-complaints` (HF)** | ~Jun 2026, tapering from Jan 2026 | **~2.5M (2023–2025)** | snake_case, otherwise original | **Chosen** |
| C. Structured fields only (official CSV) | n/a | n/a | n/a | Rejected: no text means no NLP routing, which removes the project's core question |
| D. Kaggle copies | varies | varies | varies | Rejected: needs an account and API key, and offers nothing that A or B lacks |

Monthly unique narratives in B (measured by scanning all 67 shards):

- 2023: ~40K a month
- 2024: 44K–81K a month
- 2025: 57K–125K a month
- Jan–Apr 2026: 12K–22K a month
- May–Jun 2026: 7K, then 1.5K

Risk tags in B run at about 1.3K–2K Older American and 2.9K–5.4K Servicemember complaints a month, so both flags have enough positives in every split.

## Decision

- Use **B**, pinned to revision `038f8f8b18879c9384abfee5d0b685b00c03b3cf` (snapshot of 2026-07-06), so every run sees identical data.
- Use the **fixed window 2023-01-01 to 2025-12-31**.
  - **Why 3 years:** this follows the plan's 3-year rule, because CFPB product names were renamed over time.
  - **Why end at 2025:** narrative volume falls about 4× in 2026. With a time split, the newest 15% (the test set) would sit in that decline and measure the shutdown, not routing quality.
- **Verify the mirror against the official CSV** (`make validate-data`). The official file has no narratives but still has every complaint's ID, date, product, issue and tags. If those match for at least 98% of the mirror's complaints, the mirror is a faithful copy and its narratives can be trusted.
- Keep the official download (`--source cfpb`) for that check only.

## Validation result (2026-12-21)

The check covered 2,478,862 mirror complaints with a narrative from 2023–2025 (`data/processed/mirror_validation.json`):

| Check | Result |
|---|---|
| Found in official file | 99.994% |
| Date match | 99.995% |
| Product, issue and tags match | 100% |

The 149 complaints missing from the official file are consistent with CFPB withdrawing complaints after the snapshot.

**Date pitfall found during validation:** the mirror stored CFPB calendar dates as midnight India time converted to UTC. So 2025-01-02 is stored as `2025-01-01T18:30Z`. A UTC machine (CI, Docker) would shift every date back one day.

`download.py` converts explicitly from `Asia/Kolkata` and stores a plain `DATE`. The validation runs in UTC and passes, which proves the result no longer depends on the machine's time zone.

## Consequences

- The data is a third-party copy. Provenance rests on the field-level validation above and on the mirror's dataset card ("the original CFPB CSV ZIP file was downloaded and converted into compressed Parquet").
- The data ends in Dec 2025, so the system can't show behaviour on 2026 complaints. This goes in the README limitations.
- Training data is about 3× the size the plan assumed (~1.7M training rows for the TF-IDF baseline), which costs more CPU time.
- The mirror's license is listed as "other". The underlying CFPB data is a US government public-domain work.

## Revisit if

- CFPB resumes publishing narratives. In that case, switch back to the official source and drop the mirror.
- The pinned revision is deleted from Hugging Face. In that case, fall back to option A and re-run the validation against it.
- Validation drops below 98%.
