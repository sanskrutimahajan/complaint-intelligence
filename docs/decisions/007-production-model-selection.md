# ADR 007: How the production router is chosen

**Status:** accepted, 2026-12-21

## Context

Phase 2 produces up to seven routers: TF-IDF, four prompting rows (Ollama and Gemini, zero-shot and few-shot), a fine-tuned encoder and a LoRA small LLM. They differ by more than accuracy: some answer in under a millisecond for free, others take seconds and would cost money at scale. "Highest macro-F1 wins" would quietly pick a model a bank could not run. The rule has to be written down before the results are in, so the choice isn't fitted to the numbers.

## Decision

`python -m complaint_intel.eval.compare` (`make compare`) applies this rule on the shared 2,000-complaint test sample:

1. **Budget gate.** A finished model is eligible only if:
   - p95 latency is at most **200 ms** per complaint, one at a time (`CI_MAX_P95_MS`);
   - cost is at most **$1 per 1,000 complaints at paid-tier prices** (`CI_MAX_COST_PER_1K`). Free-tier cost is $0, but the free tier is not a production option, so the paid estimate is what counts;
   - unparseable answers are at most **1%**.
2. **Accuracy.** Among eligible models, take the highest macro-F1 (macro, so small product teams count as much as credit reporting).
3. **Significance.** If that model isn't TF-IDF, compare it with TF-IDF on the same complaints using a paired bootstrap: the 2,000 complaints are resampled together 1,000 times, and macro-F1(model) − macro-F1(TF-IDF) is computed on each resample. If the 95% interval for that difference includes 0, keep TF-IDF: a bigger model has to earn its extra cost and operational weight. Overlapping per-model intervals are *not* used for this decision; they are shown for context only, because two models scored on the same complaints are correlated.

Every row also gets its own 95% bootstrap interval, and a confusion-matrix PNG in `artifacts/confusion/`.

## Where latency is measured

Latency depends on hardware as much as on the model, so every latency in the table names where it was measured:

| Model | Measured on |
|---|---|
| TF-IDF | Mac CPU (Apple silicon), one complaint at a time |
| Ollama (Qwen2.5 7B) | the same Mac, through local Ollama |
| Gemini | Google's API over the internet: **the request alone**. Free-tier pacing (14 requests a minute) and backoff after "too many requests" are outside the timer. Answers cached before this fix are kept for quality but excluded from latency. |
| Encoder, LoRA | twice: a Colab T4 GPU (the scoring run) and the Mac CPU (200 complaints, using the same model). Quality is identical; the two rows show what the hardware buys. |

**Prompting models are expected to be excluded by latency, not by quality.** A 7B model on a laptop and a network round trip to Gemini both take far longer than 200 ms per complaint. A 1.5B LoRA model on CPU probably does too; on a GPU it may not. Their macro-F1 stays in the table so the trade-off is visible: a reader can see how much accuracy the budget costs, and rerun with a different budget (`CI_MAX_P95_MS`) for a GPU-backed deployment.

## Why these numbers

- **200 ms:** a complaint portal routes on submission, and roughly 2,000 complaints a day per large bank is light load. 200 ms leaves room for a CPU-served encoder while ruling out multi-second LLM calls on the hot path. It's a judgement call, kept in config.
- **$1 per 1,000:** the CFPB gets a few million complaints a year across all companies, so even a large bank's share costs a few hundred dollars a year at this rate. It's generous enough that a cheap hosted model could pass.
- **1% unparseable:** each unparseable answer becomes a manual triage task, which defeats the point of the router.

## Alternatives considered

- **Pure macro-F1:** ignores cost and latency; rejected for the reason above.
- **A weighted score (for example F1 − λ·cost):** the λ is arbitrary and hard to defend in an interview; hard budgets are easier to explain and to change.
- **McNemar's test instead of a bootstrap:** McNemar tests accuracy, not macro-F1. The paired bootstrap tests the metric we actually choose on.

## Consequences

- Prompting rows are reported but will almost certainly fail the latency budget. That's the expected finding: they show how close a general model gets without training, not a deployment candidate.
- Only the sample is compared, so intervals are wide (TF-IDF: 0.619–0.699). Small differences won't count as wins, which is the point of step 3.
- Budgets are environment-overridable, so the same comparison can be re-run under a different deployment assumption.
