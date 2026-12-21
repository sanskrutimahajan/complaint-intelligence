# ADR 004: How prompting models are compared

**Status:** accepted, 2026-12-21

## Context

Phase 2 asks whether fine-tuning a small model beats prompting a large one. Paid APIs are out of scope. There are two free options for prompting:

- **Ollama:** an open model running locally. The data never leaves the machine, which is what a bank would need for real complaints.
- **Gemini on Google's free tier:** a stronger hosted model, used as an upper-bound reference. CFPB narratives are public, so sending them is acceptable. Free-tier content may be used by Google to improve its products.

For the comparison to mean anything, every difference in score must come from the model, not from the setup.

## Decision

All prompting backends share one core, `models/prompting.py`. A backend only turns a prompt into raw text plus token counts.

| Shared element | Choice | Why |
|---|---|---|
| Test sample | Fixed random sample of 2,000 test complaints (seed 42), saved to `data/processed/prompting/test_sample.parquet` | LLM calls are slow and rate-limited. A random (not class-balanced) sample mirrors real intake. |
| Few-shot examples | One per product from **training data only** (seed 7), trimmed to 600 characters, saved to `few_shot.json` | Covers every label once with a bounded prompt length. A test checks that no example overlaps the test sample. |
| Prompt | One system prompt and one user template (`prompt_version = v1`) | Identical text for every backend. The complaint is marked as data, not instructions (prompt-injection guard). |
| Output | JSON schema with `product` as an enum of the 11 training labels, plus a `confidence` value | Constrained decoding on both backends (Ollama `format`, Gemini `responseJsonSchema`). |
| Decoding | Temperature 0 | As close to deterministic as the APIs allow. |
| Validation | Retry once on an invalid answer, then count it as **unparseable** (and wrong); the rate is reported | Malformed output is a real cost of prompting and must show up in the score. |
| Requests | One complaint per request | Latency is comparable with a live service. |
| Long complaints | Trimmed to 4,000 characters for every backend | Keeps cost and latency bounded, the same for all. |

**Reference row.** TF-IDF + logistic regression is scored on the same 2,000 complaints, so the baseline sits in the same table.

**Model pins.**
- **Ollama:** `qwen2.5:7b-instruct`. It was already installed, and it's the same local model as the AML project.
- **Gemini:** `gemini-3.5-flash-lite`, the current stable Flash-Lite on Google's model list as of 2026-12-21. CargoClaim used `gemini-2.0-flash`, which is no longer listed.

**Free-tier handling.**
- **Rate limits:** Google no longer publishes free-tier limits in its docs; they appear only on each project's AI Studio rate-limit page. So none are hard-coded. Optional pacing comes from `GEMINI_RPM`.
- **429 errors:** these back off exponentially, honouring the server's `retryDelay`.
- **Resuming:** every answer is cached to disk by complaint ID. If the daily quota runs out, the run exits with code 3 and resumes on the next run.

**Cost.**
- **Billed cost:** $0 for every row.
- **Gemini estimate:** a separate column multiplies the logged tokens by Google's published paid-tier prices: $0.30 per 1M input tokens and $2.50 per 1M output tokens, with thinking tokens counted as output. It is labelled as an estimate.
- **Ollama:** shown as n/a, because a per-token price doesn't apply to local hardware.

## Alternatives considered

- **Class-balanced sample:** gives better per-product F1 estimates for small products, but doesn't reflect real intake mix or real cost. Rejected for the headline numbers.
- **Batching many complaints per request:** cheaper and faster on quota, but it changes the task, and latency would no longer be per complaint. Rejected.
- **Free-text answers mapped to labels afterwards:** this hides how often the model invents labels. Rejected in favour of a schema plus an explicit unparseable rate.

## Consequences

- The sample is 1% of the test set, so the 95% confidence interval on accuracy is about ±2 points. Small products have only a few dozen examples, so their per-product F1 is noisy.
- The confidence a prompted model states is not calibrated like a classifier's probability. It is reported, but auto-route thresholds tuned on TF-IDF probabilities do not transfer as-is.
- A Gemini run can span several days on the free tier. The cache makes that safe.

## Revisit if

- A paid, no-training API agreement becomes available. In that case, add a paid row and replace the estimate with billed cost.
- Google publishes stable free-tier limits. In that case, set default pacing.
