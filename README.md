# Complaint Intelligence System

**Routes bank complaints to the right team, flags the risky ones, and keeps a human in the loop.**

![Python](https://img.shields.io/badge/Python-3.10%2B-5B4636?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-baseline-5B4636?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-service-5B4636?style=flat-square)
![MLflow](https://img.shields.io/badge/MLflow-tracking-5B4636?style=flat-square)
![CI](https://github.com/sanskrutimahajan/complaint-intelligence/actions/workflows/ci.yml/badge.svg)

## Problem

Banks receive thousands of customer complaints every week. Each one has to reach the right team: mortgage, credit cards, debt collection and so on. The CFPB expects a first response within about 15 days. Sorting by hand is slow and inconsistent.

Some complaints carry extra regulatory risk, such as those from older Americans or servicemembers. Missing one of these is costly. Every routing decision also has to be explainable to an auditor.

## Who would use it

Complaint-handling and compliance teams at large US banks, card issuers and fintechs.

## Solution

- **Auto-routing:** reads the complaint text and predicts which of 11 product teams should handle it, with a confidence score.
- **Risk flags:** detects older-American and servicemember complaints, with alert thresholds tuned to catch 90% of them on validation data.
- **Human in the loop:** complaints the model is unsure about (below 60% confidence) or that carry a risk flag go to a review queue instead of being auto-routed.
- **Audit trail:** every decision and every human correction is logged with the model, time and reasons.
- **Model comparison:** measures whether fine-tuning a small model beats prompting a large one, on quality, risk recall, latency and cost.

## Architecture

1. **Data prep:** clean the complaint text, keep 2023–2025, and split by date. Train on older complaints and test on the newest.
2. **Router:** predicts the product team and a confidence score. Every model shares one interface, so they're all evaluated the same way.
3. **Risk flagger:** scores each complaint for escalation risk.
4. **Routing policy:** confident and unflagged complaints are auto-routed; everything else goes to the review queue. Each complaint gets a 15-day due date.
5. **Service and audit log:** a FastAPI service handles routing, the queue and reviews, and every step is stored in a SQLite audit log.

_Architecture diagram coming soon._

## Dataset

| | |
|---|---|
| Source | [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/): real complaints, personal details already redacted |
| Size | 1.34M complaints with text, Jan 2023 – Dec 2025, 11 products |
| Split | By date: 935K train / 200K validation / 200K test (newest) |
| Risk labels | CFPB tags: Older American (~4%), Servicemember (~8%) |

In 2026 the CFPB stopped publishing complaint text. This project therefore uses a pinned public mirror. It was checked against today's official CFPB file: 99.99% of complaints match on ID, date, product, issue and tags. See [ADR 001](docs/decisions/001-data-source.md).

## Results

Scored on the 200K newest complaints, which the model never saw in training.

| Approach | Macro-F1 | Risk recall | Auto-routed | p50 latency | Cost / 1,000 |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | _pending_ | _pending_ | _pending_ | _pending_ | $0 |
| Prompting a large model | Phase 2 | | | | |
| Fine-tuned encoder | Phase 2 | | | | |
| LoRA fine-tuned small LLM | Phase 2 | | | | |

## Key design decisions

- **Split by date, not at random.** The model is always tested on complaints newer than anything it learned from, as it would be in real use.
- **Risk flags favour recall.** A missed escalation costs more than an extra human review, so thresholds are set on validation data to catch 90% of risky complaints. Test-set recall is reported separately.
- **Uncertain means human.** Below 60% confidence, a complaint is never auto-routed.
- **One label set across a CFPB rename.** In Aug 2023 the CFPB renamed several products; old names are mapped to current ones. See [ADR 002](docs/decisions/002-product-labels.md).
- **Duplicates removed.** 1.1M copy-pasted template complaints are dropped, so the test set has no copies of training complaints.

## Getting started

```bash
make install        # install dependencies
make data           # download the data (~1 GB) and prepare splits
make train          # train and evaluate, log to MLflow
make serve          # API at http://localhost:8000/docs
make test           # run the tests
```

No time for the full download? Run `make sample && make data-sample && make train` to try the pipeline on a small synthetic sample. Its scores are meaningless.

## Limitations

- The data comes from a third-party mirror and ends in Dec 2025. Behaviour on newer complaints is untested.
- Only two risk types are covered, because those are the only ones the CFPB tags.
- Near-duplicate templates (copies with small edits) are not removed.
- Only complaints whose consumers agreed to publish their story are included.

## Roadmap

- **Phase 2:** prompting, a fine-tuned encoder and a LoRA small LLM, compared on the same test set.
- **Phase 3:** emerging-issue spike alerts and a Streamlit complaints-desk dashboard.
- **Phase 4:** public demo.
