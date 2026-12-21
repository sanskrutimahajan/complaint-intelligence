# Complaint Intelligence System

Routes bank customer complaints to the right team, flags complaints that need escalation, sends uncertain or risky cases to a human review queue, and records every decision in an audit log. Built on the public [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/): about 2.5M real complaint narratives from 2023–2025.

**Who has this problem:** complaint and compliance teams at banks, card issuers and fintechs. Complaints must reach the right team quickly (CFPB expects an initial company response within about 15 days), complaints that signal regulatory risk must be escalated, and every decision must be auditable.

**The engineering question:** for routing, is a fine-tuned small model worth it compared with prompting a large one? This repo measures quality, risk recall, latency and cost for each approach on the same test set.

## Data

CFPB stopped publishing complaint narratives in 2026: the official download and API now have no narrative field. This project uses a **pinned Hugging Face mirror** of the CFPB database (`Mouwiya/cfpb-consumer-complaints`, snapshot of 2026-07-06), limited to **Jan 2023 – Dec 2025**.

To show the mirror is a faithful copy, `make validate-data` joins it to today's official CFPB file on complaint ID and checks that dates, products, issues and tags match. The reasoning and the alternatives are in [ADR 001](docs/decisions/001-data-source.md).

## Architecture

```
CFPB mirror ─► data prep (clean, 2023–2025 window, time-based split)
          ─► routing models (shared interface) ─► evaluation + MLflow
               TF-IDF baseline · prompting* · fine-tuned encoder* · LoRA LLM*
          ─► FastAPI service
               ├─ confident and not risk-flagged ─► auto-route
               └─ low confidence or risk flag ───► human review queue
          ─► SQLite audit log (decisions + reviews)
```
`*` planned (see Roadmap).

## Quickstart

```bash
make install            # pip install -e ".[dev]"
make data               # download the pinned CFPB mirror (~1 GB) and prepare splits
make validate-data      # optional: check the mirror against the official CFPB CSV (~6 GB)
make train              # train baseline + risk flagger, log to MLflow
make serve              # API at http://localhost:8000/docs
make test
```

No data yet? `make sample && make data-sample && make train` runs the whole pipeline on a small **synthetic** sample. Its metrics are meaningless; use it only to check the pipeline works.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/healthz` | Health check |
| POST | `/route` | Route one complaint: product, confidence, risk flags, action, due date |
| GET | `/queue` | Pending human reviews, risk-flagged first, then earliest due date |
| POST | `/review/{decision_id}` | A reviewer confirms or corrects the product |
| GET | `/audit`, `/audit/{id}` | Decision history with reviews |

## Repository layout

```
src/complaint_intel/
  config.py            settings and paths (overridable with environment variables)
  data/                download.py (mirror + official), validate.py (mirror vs official),
                       prepare.py (cleaning, time split, data card), schema.py
  models/              base.py (shared interface), tfidf.py (baseline)
  risk/flags.py        escalation flags from CFPB Tags, recall-first thresholds
  eval/metrics.py      macro-F1, per-class F1, confusion matrix, risk recall, auto-route share, latency, cost
  service/             app.py (FastAPI), decision.py (routing policy), audit.py (SQLite audit log)
  train.py             train, evaluate on newest complaints, log to MLflow
scripts/make_sample.py synthetic sample for tests
tests/                 data, models, policy, audit log and API tests
docs/decisions/        architecture decision records
```

## Design decisions

- **Time-based split:** train on older complaints, test on the newest, as the model would be used in practice.
- **Recall-first risk flags:** thresholds are tuned on validation data to reach a target recall, because a missed escalation costs more than an extra review.
- **Human review for uncertainty:** complaints below the confidence threshold are never auto-routed.
- **Redaction handling:** CFPB already redacts personal details as `XXXX`; these are collapsed to one `[REDACTED]` token.

## Results

To be filled from the real CFPB run.

| Approach | Macro-F1 | Risk recall | p50 latency | Cost / 1,000 complaints |
|---|---|---|---|---|
| TF-IDF + logistic regression | | | | |
| Prompting (large model) | | | | |
| Fine-tuned encoder | | | | |
| LoRA fine-tuned small LLM | | | | |

## Roadmap

- Phase 2: prompting baseline, fine-tuned encoder, LoRA fine-tuned small LLM (same interface, same evaluation)
- Phase 3: emerging-issue spike alerts, Streamlit complaints-desk dashboard, public demo

## Limitations

- Only complaints whose consumers consented to publish a narrative are included.
- Risk labels come from CFPB Tags, which cover older-American and servicemember complaints only.
- Product categories change over time; the data window is limited to recent years for consistent labels.
- CFPB no longer publishes narratives, so the data is a third-party mirror and ends in Dec 2025. Behaviour on 2026 complaints is untested.
