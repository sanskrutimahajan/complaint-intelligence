# ADR 003: Risk flag recall targets, and where customer status should come from

**Status:** accepted, 2026-12-21

## Context

The system flags two groups of customers for added protection: **Older Americans** and **Servicemembers**. A flagged complaint is never auto-routed; a person reviews it.

The labels come from the CFPB **Tags** field. Tags are optional selections made by whoever submits the complaint. They are not derived from the complaint text.

| Tag | Covers |
|---|---|
| Older American | Consumers aged 62 or older |
| Servicemember | Servicemembers and their spouses or dependents. The CFPB's servicemember office also counts veterans. |

The first baseline used a single recall target of 90% for both flags. On the test set, that flagged 41% of complaints as Older American and 68% as Servicemember, while only 3.7% and 7.3% really carry those tags. As a result, 74.5% of complaints went to human review.

A metric bug had hidden this: the reported auto-route share ignored risk flags and showed 85%. It now uses the service's own `decide()` function, and a test covers it.

## How well the text predicts each tag (validation, 200K complaints)

| Flag | Base rate | PR-AUC | ROC-AUC |
|---|---|---|---|
| Older American | 3.2% | 0.320 | 0.887 |
| Servicemember | 7.7% | 0.243 | 0.724 |

A random model's PR-AUC equals the base rate, so both flags carry real signal. Servicemember status, though, is much harder to read from text: most servicemembers never mention their service in the complaint.

## Trade-off (validation; confidence threshold fixed at 0.60, not tuned)

| Recall target (OA / SM) | OA flagged | SM flagged | Auto-routed | Its accuracy | Its macro-F1 | Review queue |
|---|---|---|---|---|---|---|
| 90% / 90% | 35.6% | 65.6% | 28.7% | 94.5% | 0.675 | 71.3% |
| 90% / 50% | 35.6% | 24.2% | 49.7% | 90.5% | 0.692 | 50.3% |
| **80% / 60%** | **20.1%** | **32.5%** | **53.1%** | **90.1%** | **0.706** | **46.9%** |
| 70% / 50% | 12.8% | 24.2% | 61.2% | 89.0% | 0.716 | 38.8% |
| Record lookup (upper bound) | 3.2% | 7.7% | 77.2% | 87.3% | 0.732 | 22.8% |
| No flags | 0% | 0% | 85.4% | 86.7% | 0.732 | 14.6% |

The **record lookup** row treats the actual CFPB tags as perfect flags. It is an *optimistic* upper bound: a bank's own records would mark more customers than the self-reported tags do (every customer aged 62 or older, every customer covered by SCRA), so the real queue would be larger than 22.8%.

## Decision

- **Recall targets are set per flag**: 80% for Older American and 60% for Servicemember. They are configured in `config.py` (`RiskConfig.target_recall`) and can be overridden with `CI_TARGET_RECALL_<FLAG>`.
- **Thresholds are chosen on validation data only.** The test set is scored afterwards with everything fixed.

## Rationale

- **Detectability.** The targets follow what the text can support. Pushing servicemember recall from 60% to 90% would double its flag rate (32.5% to 65.6%) for a precision of about 11%.
- **Review capacity.** 80/60 keeps the review queue under half of all complaints, at 90% auto-route accuracy.
- **Not a ranking of harm.** The targets are not a judgement that one group matters more. Servicemember protections, such as the Servicemembers Civil Relief Act (SCRA) and the Military Lending Act, carry strict legal obligations. The lower target reflects only that complaint text is a weak signal for this status, and that is why the production design below doesn't rely on text.

## Production design

In a real deployment, customer status comes from the **bank's own records**. Banks already hold this data because the protections require it: SCRA status checks against the Defense Manpower Data Center, and date of birth for older-customer programs.

The text model is a **fallback** for when no record is available, such as non-customers or unmatched complaints. A flag from either source sends the complaint to review. The flags exist to give these customers extra attention, never to treat them differently.

## Test set results (scored once, 80/60, saved models)

| Metric | Result |
|---|---|
| Macro-F1 (all products) | 0.673 |
| Accuracy | 81.3% |
| Auto-routed | 51.4% |
| Auto-routed accuracy | 90.3% |
| Auto-routed macro-F1 | 0.726 |
| Review queue | 48.6% |
| Why complaints go to review | 33.4% flag only, 7.0% low confidence only, 8.1% both |
| Older American | recall 80.2%, precision 12.8%, PR-AUC 0.311 |
| Servicemember | recall 60.0%, precision 13.4%, PR-AUC 0.245 |

Full numbers are in `artifacts/metrics_tfidf.json` and the MLflow run.

**Disclosure:** the test set was scored once before this decision, with the original 90/90 targets, which is how the problem was found. The targets were then chosen using validation data only, and the test set was scored once more.

## Consequences

- **Labels are noisy.** An untagged complaint can still come from an older customer or a servicemember, because tagging is optional. Some "false positives" are therefore correct, and measured precision is a lower bound.
- **Missed flags.** At these targets, about 20% of tagged older-American complaints and 40% of tagged servicemember complaints are not flagged by text. In production, the record lookup covers customers the bank knows. This gap is stated in the README.
- **Most of the review queue comes from flags.** 33% of complaints are reviewed only because of a flag. Better status data, not a better text model, is the main lever on queue size.

## Revisit if

- Real customer-record data becomes available. In that case, measure the queue with lookup plus text fallback.
- Review capacity is known. In that case, set the targets from staffing rather than from this table.
- A stronger model in Phase 2 raises PR-AUC. In that case, re-run the trade-off.
