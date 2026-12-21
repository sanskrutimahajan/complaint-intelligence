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
- **Risk flags:** gives older Americans and servicemembers added protection by sending their complaints to a person, never straight to a team.
- **Human in the loop:** complaints the model is unsure about or that carry a risk flag go to a review queue instead of being auto-routed. Confidence is calibrated, and the threshold is set so complaints routed without review are at least 95% right.
- **Audit trail:** every decision and every human correction is logged with the model, time and reasons.
- **Model comparison:** fine-tuned small models vs. prompting, with a locally hosted open model (Ollama) for when complaint data can't leave the bank, and a hosted API model (Gemini) as an upper-bound reference.

## Architecture

1. **Data prep:** clean the complaint text, keep 2023–2025, and split by date. Train on older complaints and test on the newest.
2. **Router:** predicts the product team and a confidence score. Every model shares one interface, so they're all evaluated the same way.
3. **Risk flagger:** flags complaints from older Americans and servicemembers. In production this status comes from the bank's records, with the text model as a fallback.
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
| Channel | CFPB "Submitted via", joined from the official file: every complaint with published text came in via the web |

In 2026 the CFPB stopped publishing complaint text. This project therefore uses a pinned public mirror. It was checked against today's official CFPB file: 99.99% of complaints match on ID, date, product, issue and tags. See [ADR 001](docs/decisions/001-data-source.md).

## Results

### Full system

Scored on the 200K newest complaints, which the model never saw in training.

| Model | Macro-F1 | Auto-routed (accuracy) | Review queue | Risk recall (OA / SM) | p50 / p95 latency | Cost / 1,000 |
|---|---|---|---|---|---|---|
| v0.1: TF-IDF + logistic regression, raw scores, threshold 0.60 | 0.673 | 51.4% (90.3%) | 48.6% | 80% / 60% | 0.3 / 0.7 ms | $0 |
| **v0.2: same model, calibrated, threshold 0.95 (in service)** | 0.695 | 23.6% (98.3%) | 76.4% | 81% / 61% | 2.1 / 4.0 ms | $0 |

v0.2 calibrates the model's confidence, so a score of 0.70 means right about 70% of the time. The threshold now comes from a rule: complaints routed without review must be at least 95% right, and so must every product at 85% or more. That makes unreviewed routing far more accurate (98.3%), but it sends about three in four complaints to a person. The model was already fairly well calibrated (test ECE 0.023, now 0.003); the gain is that the threshold means something. See [ADR 009](docs/decisions/009-calibrated-confidence.md).

![Threshold vs share auto-routed and accuracy](docs/images/threshold_tradeoff.png)

The bullets below describe v0.1.

- **Overall:** 81.3% of complaints go to the right team. The strongest products are Credit reporting (0.89 F1) and Mortgage (0.87); the weakest is Debt or credit management (0.21), a small team whose complaints read like credit reporting.
- **When it acts alone,** it's right 90.3% of the time (macro-F1 0.726). Everything else goes to a person.
- **Risk flag skill (PR-AUC):** 0.31 for Older American and 0.25 for Servicemember, against base rates of 3.7% and 7.3%.

### Model comparison (Phase 2)

Every approach is scored on the same fixed random sample of 2,000 test complaints. LLMs are expensive to run on all 200K. All prompting rows use the same prompt, the same 11 few-shot examples (one per product, from training data only), temperature 0, and a JSON schema that restricts the answer to the 11 products. An invalid answer is retried once, then counted as unparseable (and wrong). See [ADR 004](docs/decisions/004-prompting-comparison.md).

| Approach | Macro-F1 | Accuracy | Unparseable | p50 / p95 latency | Measured on | Cost / 1,000 | Est. paid cost / 1,000 |
|---|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.662 (95% CI 0.619–0.699) | 81.0% | 0% | 0.3 / 0.6 ms | Mac CPU (Apple silicon) | $0 | $0 |
| Ollama qwen2.5 7B, zero-shot (local) | 0.560 (95% CI 0.527–0.592) | 77.0% | 0% | 5,141 / 15,221 ms | Mac, local Ollama | $0 | n/a (local) |
| Ollama qwen2.5 7B, few-shot (local) | 0.592 (95% CI 0.550–0.627) | 78.4% | 0% | 5,064 / 13,706 ms | Mac, local Ollama | $0 | n/a (local) |
| Gemini 3.5 Flash-Lite, few-shot (free tier) | _running: 275 of 2,000_ | | | | Google API | $0 | _estimate_ |
| Fine-tuned DistilBERT encoder (GPU) | _pending (Colab)_ | | 0% | | Colab T4 GPU | $0 | $0 |
| Fine-tuned DistilBERT encoder (CPU) | same as GPU | | 0% | | Mac CPU | $0 | $0 |
| Qwen2.5 1.5B + LoRA (GPU) | _pending (Colab)_ | | 0% | | Colab T4 GPU | $0 | $0 |
| Qwen2.5 1.5B + LoRA (CPU) | same as GPU | | 0% | | Mac CPU | $0 | $0 |

Gemini zero-shot is not in this table. It was stopped at 200 complaints so the free-tier quota goes to few-shot, the stronger setup, and a macro-F1 on 200 complaints is not comparable with one on 2,000. It is reported on its own below.

**200-complaint subset: Gemini zero-shot.** Every model is re-scored on exactly the 200 complaints Gemini zero-shot answered. The intervals are much wider than on the full sample: that is the honest cost of 200 complaints. The last column is a paired bootstrap difference on the same complaints.

| Model (on these 200 complaints) | Macro-F1 (95% CI) | Accuracy | Difference vs Gemini zero-shot (95% CI) |
|---|---|---|---|
| Gemini 3.5 Flash-Lite, zero-shot (200-complaint subset) | 0.699 (0.579–0.775) | 84.0% | reference |
| TF-IDF + logistic regression | 0.685 (0.590–0.737) | 83.0% | -0.014 (-0.093 to +0.094), not significant |
| Ollama qwen2.5 7B, zero-shot | 0.578 (0.471–0.634) | 77.5% | -0.121 (-0.216 to -0.014) |
| Ollama qwen2.5 7B, few-shot | 0.591 (0.491–0.651) | 79.0% | -0.108 (-0.188 to -0.017) |

On these 200 complaints Gemini zero-shot is clearly ahead of the local Qwen model, but not distinguishable from TF-IDF. It is not eligible as the production router: it was not scored on the full sample. Its latency is not reported, because its answers were cached before the timing fix described under Limitations. `make compare` writes this table after the main one.

"Est. paid cost" multiplies the logged token counts by Google's published paid-tier prices. It is an estimate; nothing was billed.

How to read the latency column:
- Latency is per complaint, one at a time, on the hardware shown. Gemini's latency is the API call alone: free-tier pacing waits and retry backoff are not counted.
- The fine-tuned models are scored once on Colab's GPU; the CPU rows reuse those predictions (same quality) and time 200 complaints on the Mac.
- Models over the latency budget are excluded for speed on that hardware, not for quality. Their macro-F1 is still reported, so the trade-off is visible.

How the training data differs: TF-IDF trains on the full training set (935K complaints) with class weights. The encoder (43K) and LoRA (22K) train on balanced samples capped per product, to fit free Colab time. Balancing helps small products like prepaid cards and debt management, but means the fine-tuned models see far fewer examples of the large ones. The prompting models see no training data beyond the 11 examples.

`make compare` rebuilds this table with a bootstrap 95% interval per row and a confusion matrix per model, then picks the production router: the best macro-F1 among models within budget (p95 latency 200 ms, $1 per 1,000 complaints at paid prices, at most 1% unparseable), and only if it beats TF-IDF by more than chance. See [ADR 007](docs/decisions/007-production-model-selection.md). The encoder and LoRA models are trained on a free Colab GPU (ADRs [005](docs/decisions/005-fine-tuned-encoder.md), [006](docs/decisions/006-lora-small-llm.md)).

## Risk flags

Older Americans (62+) and servicemembers (including spouses and dependents) have extra legal protections, so a complaint flagged as theirs always goes to a person, never straight to a team.

The CFPB's tags for these groups are optional boxes the consumer ticks; complaint text rarely mentions age or military service. Catching 90% of tagged complaints from text alone would send 71% of all complaints to review. The flags therefore use per-flag recall targets of **80% for Older American and 60% for Servicemember**, chosen on validation data. The servicemember target is lower because text is a weaker signal for that status, not because that risk matters less.

**The real fix is better data, not a better text model.** Banks already hold this status in their own records, so production would look it up and use the text model only as a fallback. With perfect status data, the v0.1 review queue would fall from 47% to about 23%. For v0.2, the model in service, it would fall only from 76% to about 68%: its stricter confidence threshold, not the flags, now sends most complaints to review. Both are optimistic upper bounds. See [ADR 003](docs/decisions/003-risk-flag-targets.md).

## Key design decisions

- **Split by date, not at random.** The model is always tested on complaints newer than anything it learned from, as it would be in real use.
- **Risk thresholds chosen on validation, per flag.** Each flag's threshold is set to reach its recall target on validation data; the test set is scored once with everything fixed. See [ADR 003](docs/decisions/003-risk-flag-targets.md).
- **Uncertain means human, with a stated meaning.** Confidence is calibrated on one half of validation, and the threshold is tuned on the other: the lowest one where auto-routed complaints are at least 95% right (bootstrap lower bound) and every product at least 85%. The auto-route metric uses the same policy code as the live service. See [ADR 009](docs/decisions/009-calibrated-confidence.md).
- **One label set across a CFPB rename.** In Aug 2023 the CFPB renamed several products; old names are mapped to current ones. See [ADR 002](docs/decisions/002-product-labels.md).
- **Signed in, by role, and every view logged.** Analysts, supervisors and auditors sign in; one permission table decides what each may do, and only the bank's intake system may send complaints in. The session lives in an httpOnly cookie with CSRF protection, sign-out ends it on the server, and every view of complaint text is recorded in an access log. See [ADR 010](docs/decisions/010-sign-in-and-roles.md).
- **Personal details removed on the way in.** Card numbers, SSNs, account and routing numbers, phones, emails, names and street addresses become typed placeholders such as `[CARD_NUMBER]` before anything is stored or scored; the original text is never kept. Cards and SSNs are found by checked patterns (Luhn, SSA ranges), and CI fails if their recall on synthetic complaints drops below 100%. See [ADR 011](docs/decisions/011-personal-data.md).
- **Old text is deleted, decisions are kept.** `make retention` deletes complaint text and notes older than `RETENTION_DAYS` (default 365); every decision and review stays, and the audit log shows "Text deleted under retention policy." on the record.
- **Stored text is encrypted.** Complaint text and reviewer notes are encrypted field by field (Fernet) with keys from the environment, newest first, and `make rotate-key` moves everything to a new key. Auditors get an access log page showing who viewed or tried to view each complaint.
- **Duplicates removed.** 1.1M copy-pasted template complaints are dropped, so the test set has no copies of training complaints.

## Dashboard

A complaints desk for the analyst working through the queue, built in Next.js (`dashboard/`). Everyone signs in, and each role sees only what it may use: analysts work the queue, supervisors also see the audit log and statistics, and auditors get read-only access to the audit log. The browser only talks to the desk's own server, which holds the session in an httpOnly cookie and calls the routing API for it.

![Review desk](docs/images/review_desk.png)

- **Review queue:** a deadline rail shows every waiting complaint by days left in the 15-day response window, with overdue ones in a bin on the right. The queue below lists risk-flagged complaints first, then by due date. Selecting one opens its case file: the complaint, the model's best guess and runner-up, why it came to review, and its history. Confirm the product or save a correction; the next complaint opens. The selected complaint is in the URL (`/?id=2481930`).
- **Try the router:** paste a complaint in (or pick one of three test-set examples) and see where it would go and why. Nothing is saved; live complaints come only from the intake service.
- **Access log** (auditors): every view of complaint text, every refused request and every sign-in, filterable by event, result, user and complaint.
- **Audit log:** every decision and review, filterable by action, outcome and product, with a CSV download, and how often reviewers corrected the model, by product.
- **About the model:** the model in use and its version, the routing rules, and the comparison table from `make compare`.

![Audit log](docs/images/audit_log.png)

![Access log, as an auditor sees it: an analyst's refused attempt to open the audit log, and each complaint text they viewed](docs/images/access_log.png)

Run it locally (needs Node 22; first time: `make dashboard-install`). Copy `.env.example` to `.env` and fill in `AUTH_SECRET`, `INTAKE_API_KEY`, `TEXT_ENCRYPTION_KEYS` and the three `DEMO_*_PASSWORD` values (the file says how to generate them); set `DEMO_MODE=1` for the "Try as ..." buttons.

```bash
make serve       # routing API on http://localhost:8000
make seed        # about 300 test complaints through the API; safe to re-run
make dashboard   # complaints desk on http://localhost:3000; sign in, or use "Try as analyst"
```

`make demo-reset` clears the demo's complaints, reviews, sessions and access log and re-seeds; it runs only with `DEMO_MODE=1`.

Or with Docker, which starts both services (the API needs `artifacts/` from `make train`):

```bash
docker compose up --build   # API on :8000, dashboard on :3000 (DASHBOARD_PORT=3100 if 3000 is taken)
make seed                    # from the host, once the API is up
```

The dashboard's server reaches the API at `API_URL` (default `http://localhost:8000`; `http://api:8000` in Docker). `make dashboard-test` runs lint, unit tests and the build (also in CI); `make dashboard-e2e` runs one Playwright smoke test against the running stack.

The demo moves each test complaint's date received into the last three weeks, so due dates mean something (the originals are from 2025). Demo reviews are made by the demo analyst and supervisor and use the product the CFPB recorded as the reviewer's answer. See [ADR 008](docs/decisions/008-complaints-desk.md).

## Getting started

```bash
make install        # install dependencies and the spaCy models used for redaction
make data           # download the data (~1 GB) and prepare splits
make train          # train and evaluate, log to MLflow (v0.1)
make calibrate      # calibrate confidence, tune the threshold on validation (v0.2, used by the service)
make prompt-ollama  # prompting comparison with a local model (needs Ollama)
make prompt-gemini       # Gemini free tier, few-shot (needs GEMINI_API_KEY, see .env.example); run daily
make prompt-gemini-zero  # Gemini zero-shot: scores the 200 saved answers, sends no requests
make gemini-usage        # requests sent vs answers saved, per quota day
make compare             # results table, confusion matrices, production-model choice
make serve          # API at http://localhost:8000/docs
make seed           # demo data through the API
make dashboard      # complaints desk at http://localhost:3000 (Node 22)
make test           # run the tests
```

No time for the full download? Run `make sample && make data-sample && make train` to try the pipeline on a small synthetic sample. Its scores are meaningless.

## Path to production

What a bank's security and compliance review would ask for first, and where it stands. Closed means built, tested, and recorded in an ADR.

**Closed in this project**

| Gap | How it's closed | Tested in |
|---|---|---|
| Anyone could read and review everything | Sign-in with three roles (analyst, supervisor, auditor) plus an intake-service key; one permission table for every endpoint ([ADR 010](docs/decisions/010-sign-in-and-roles.md)) | `test_auth.py`: every endpoint x every caller, plus a check that no endpoint is missing from the table |
| The reviewer typed their own name | The reviewer comes from the session; any name in the request is ignored | `test_reviewer_comes_from_the_login_not_the_body` |
| Session theft and forged requests | Token in an httpOnly, SameSite=Strict cookie; CSRF token and Origin check on reviews and sign-out; 30-minute sessions; sign-out revokes the session on the server | `session.test.ts`, `test_sign_out_ends_the_session_at_once` |
| Password guessing | Rate limit per address and a 15-minute lockout per account; unknown usernames get the same answer; every sign-in, failure and lockout is logged | `test_sign_in_is_rate_limited_through_the_api`, `test_account_locks_through_the_api` |
| Personal data in complaint text | Redacted before anything is stored or scored; card and SSN recall gated at 100% in CI; the original text is never stored ([ADR 011](docs/decisions/011-personal-data.md)) | `test_redaction.py`, plus the CI redaction gate |
| Text readable by anyone with the database file | Field-level encryption of complaint text and notes, keys from the environment, `make rotate-key` | `test_encryption.py` |
| No record of who saw what | Access log of every text view, refusal and sign-in, with an auditor-only page | `test_access_log_*`, `AccessLog` component test |
| Text kept forever | `make retention` deletes old text and notes; decisions and reviews stay, and each deletion is on record | `test_retention.py` |

**What a bank still owns**

| Area | What's needed | Why it isn't here |
|---|---|---|
| Identity | Its single sign-on (OIDC or SAML) with MFA, roles from its directory groups. The permission table and access log stay as they are. | Passwords kept by the service are a stand-in for the demo. |
| Keys | Its key-management service or HSM, its rotation schedule, and envelope encryption if it wants keys per period. | An environment variable is enough to show rotation working. |
| Retention schedule | The number of days, when the clock starts (receipt, closure, last contact), legal holds that stop deletion, and how long the access log itself is kept. | These are legal decisions, not engineering ones. `RETENTION_DAYS` is a placeholder. |
| Redaction on its own data | Recall measured on a labelled sample of its own complaints, and recognizers for its own identifiers. | Only synthetic and already-redacted public data was available. |
| Assignment | Assigning complaints to analysts, and a queue filtered to "mine and unassigned". Today every analyst sees every waiting complaint. | Not built; the queue filter has a defined place in `GET /queue`. |
| Operations | Central logging and alerting on the access log, a shared rate limit across API processes, hosting behind TLS, backups, scheduling of retention. | Deployment decisions. |
| Risk-flag data | Older American and servicemember status from its own records, with the text model as a fallback ([ADR 003](docs/decisions/003-risk-flag-targets.md)). | Only the CFPB's self-reported tags were available. |

## Limitations

- Gemini runs on the free tier. Google does not publish a fixed free-tier daily limit: limits are per Google Cloud project (not per key), "not guaranteed", and shown per project at [aistudio.google.com/rate-limit](https://aistudio.google.com/rate-limit). Daily quotas reset at midnight Pacific time (1:30 pm IST). This project's page shows 15 requests a minute, 250K input tokens a minute and 500 requests a day for Gemini 3.5 Flash-Lite. The first day used 497 of the 500 requests for 475 saved answers (200 zero-shot, 275 few-shot) and one key test. The other 21 or so went on retries: the run hit the 15-a-minute limit, and one request was lost to a dropped connection. Planning uses about 475 answers a day, so few-shot needs about 4 more daily runs to reach 2,000. Every run now logs its requests next to its answers (`make gemini-usage`), so the real allowance is measured rather than assumed. If daily runs become a burden, few-shot stops at 1,000 complaints and is compared on those 1,000, with wider intervals.
- Every answer can cost more than one request: a retry after an invalid answer, and backoff retries after a 429, a 5xx or a dropped connection. Whether Google counts a rejected (429) request against the daily quota is not documented, so the run log counts those separately.
- Gemini zero-shot is reported on 200 complaints only, in its own table (see Model comparison). Only one hosted model was tested.
- The first 400 Gemini answers (all 200 zero-shot, the first 200 few-shot) were cached before a timing fix and included the free-tier pacing wait in their latency. Their answers count toward quality, but they are left out of the latency figures.
- The Gemini paid-tier cost is an estimate from token counts and published prices, not a billed amount.
- Free-tier Gemini requests may be used by Google to improve its products. That is acceptable here only because CFPB narratives are public. Never send non-public complaint data through the free tier; use the local Ollama path or a paid, no-training agreement.

- The data comes from a third-party mirror and ends in Dec 2025. Behaviour on newer complaints is untested.
- Only two risk types are covered, because those are the only ones the CFPB tags.
- Risk tags are optional and self-reported, so labels are noisy: an untagged complaint can still come from an older customer or a servicemember. Measured precision is a lower bound.
- The text flags miss about 20% of tagged older-American and 40% of tagged servicemember complaints; production relies on the bank's records to close that gap.
- At the 95% target about 76% of complaints go to review. A threshold per product or a stronger model would lower that; neither is done yet.
- Every complaint with text came in via the web, so nothing here shows how the model does on phone or mail complaints.
- The prompting models' self-reported confidence is not calibrated; only TF-IDF is calibrated so far (the encoder and LoRA wait for their Colab runs).
- The record-lookup results (23% review queue for v0.1, 68% for v0.2) are optimistic upper bounds: real bank records would flag more customers than the self-reported tags.
- Near-duplicate templates (copies with small edits) are not removed.
- The service stores complaint text, redacted and encrypted, so reviewers can read it. A bank might store a reference to its own complaint record instead.
- Redaction recall is measured on synthetic complaints written from templates; real complaints are messier, and a bank would check recall on a labelled sample of its own. On real CFPB text most name finds are false alarms (mostly company names), at a routing cost of about one complaint in 3,000.
- Only complaints whose consumers agreed to publish their story are included.

## Roadmap

- **Phase 2:** a fine-tuned encoder and a LoRA small LLM, compared with the prompting rows on the same sample.
- **Phase 3:** the complaints-desk dashboard (done), then emerging-issue spike alerts added to it.
- **Phase 4:** public demo.
