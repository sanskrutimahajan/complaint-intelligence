# ADR 009: Calibrated confidence and the auto-route threshold

**Status:** accepted, 2026-12-21. Model v0.2. Also records the complaint channel (CFPB "Submitted via").

## Context

The router sends a complaint without review only if its confidence is at least a threshold and no risk flag fires. In v0.1 the threshold was 0.60, fixed by judgement on raw scores, so "0.60" had no stated meaning: nobody could say how often a 0.60 complaint was routed correctly.

Calibration makes the score honest: among complaints the model gives 0.70, about 70% are right. Then the threshold can be chosen from a business rule instead of a guess.

The raw TF-IDF model was already fairly well calibrated (test ECE 0.023). So the main gain here is that **the threshold now means something**. It is not a big accuracy gain.

## Decisions

| Choice | Decision | Why | Alternative rejected |
|---|---|---|---|
| Data for calibration and tuning | Validation split in two by date, at a day boundary. First half (2025-04-10 to 06-12, 99,662 complaints) fits calibration. Second half (06-13 to 08-05, 100,686) measures it and tunes every threshold. Test is scored once, at the end. | No data is used twice. Calibrating and tuning on the same rows would overstate both. Splitting by date keeps the "train on the past, judge on the future" rule. | Cross-validated calibration on all of validation: the thresholds would then be tuned on data the calibration had seen. |
| How to calibrate | scikit-learn `CalibratedClassifierCV` on a frozen model (`FrozenEstimator`); the model is not refit. It is applied to the model's probabilities, so the same code calibrates TF-IDF, the encoder and LoRA. | Calibrating outputs leaves the trained model untouched and is cheap. | Retraining with a calibration-aware loss: slower, and it would change the model being compared. |
| Isotonic or sigmoid | Isotonic if the calibration half has at least 5,000 complaints and at least 100 per product, else sigmoid. Here: isotonic (99,662 complaints, smallest product 343). | Isotonic fits any monotone shape but overfits small samples; sigmoid is safe on little data. The rule looks only at sample size, so it cannot be tuned on results. | Trying both and keeping the better one on the tuning half: that would use the tuning half to choose, then again to measure. |
| Threshold rule | The lowest threshold at which: (1) auto-routed complaints are at least **95%** right, judged by the **lower end** of a bootstrap 95% interval on the tuning half; and (2) every product with at least 50 auto-routed complaints is at least **85%** right. Products routed fewer than 50 times are reported but don't decide. Search range 0.30 to 0.99 in steps of 0.01. | A misrouted complaint bounces between teams and eats into the 15-day deadline. "Complaints we route without review are at least 95% right" is a rule a complaints manager can sign off. The lower bound makes it hold with margin. The per-product floor stops small products being misrouted while the overall number looks fine. | See below: the first rule tried. |
| Rule tried first and dropped | "Lowest threshold with mean auto-routed accuracy of at least 90%." It picked 0.30, the bottom of the range, which switched the confidence check off. | A rule that lands on the edge of its search is set up wrong. With 11 products the top score is almost never below 0.30, and the risk flags already remove many hard complaints, so the average stayed above 90% while weak guesses slipped through. The pipeline now refuses a threshold at either end of the range (`ThresholdAtEdge`), and a test checks this. | Keeping it: on test it gave 87.3% auto-routed accuracy, worse than v0.1. |
| Two checks, two jobs | Risk flags decide what is sensitive; the confidence threshold decides what is likely misrouted. Risk thresholds were re-tuned on the tuning half for the same recall targets (80% and 60%, ADR 003). | Neither check should do the other's job. The risk target grid on the tuning half gave the same picture as before, so the targets are unchanged. | One combined score: hides why a complaint went to review. |
| Where the numbers live | Target 95%, floor 85% and minimum 50 are in `config.py` (`CI_TARGET_AUTO_ROUTE_ACCURACY`, `CI_MIN_PRODUCT_ACCURACY`, `CI_MIN_PRODUCT_ROWS`). The chosen threshold is written to `artifacts/routing_policy.json` with the model version it belongs to, and the service reads both from there. | A bank sets its own targets. The threshold always travels with the model it was tuned for, so a calibrated threshold is never paired with an uncalibrated model. | A hard-coded constant: v0.1's 0.60 and v0.2's 0.95 mean different things. |
| Test set | Scored once with everything fixed, saved as model **v0.2** (`artifacts/models/v0.2/`). v0.1 stays as it was. | Choosing a threshold for a calibrated model is a design change (the number now means something else), not tuning on test: the test set played no part in any choice. | Overwriting v0.1: would lose the before-and-after comparison. |

## Results

**Calibration** (top-product confidence, 15 bins):

| | ECE before | ECE after | Brier before | Brier after |
|---|---|---|---|---|
| Validation, second half (100,686) | 0.027 | 0.017 | 0.276 | 0.212 |
| Test, scored once (200,348) | 0.023 | 0.003 | 0.280 | 0.251 |

![Reliability before and after calibration](../images/calibration_reliability.png)

One-vs-rest isotonic calibration also changes the top product for some complaints. Test accuracy rose from 81.3% to 83.0% and macro-F1 from 0.673 to 0.695. That is a side effect, not the aim.

**Threshold.** The chosen threshold is **0.95**. The 95% overall target alone would be met at 0.71 (51.5% auto-routed on the tuning half). The **per-product floor** pushed it to 0.95, because complaints routed to five products stayed below 85% at lower thresholds: vehicle loan (72.6% at 0.71), payday loan (68.3%), student loan (77.6%), debt collection (80.5%) and prepaid card (80.4%). Payday loans held out until 0.95.

![Threshold vs share auto-routed and accuracy](../images/threshold_tradeoff.png)

| Policy (risk flags on) | Tuning half: auto-routed | Its accuracy | Test: auto-routed | Its accuracy | Test: review |
|---|---|---|---|---|---|
| v0.1: raw scores, 0.60 | 53.7% | 90.8% | 51.4% | 90.3% | 48.6% |
| v0.2: calibrated, 0.95 | 27.4% | 98.9% (lower bound 98.8%) | 23.6% | 98.3% | 76.4% |

**The 95% target sends much more to review.** About three in four complaints go to a person, compared with about half in v0.1. This is a real finding. The target is kept rather than lowered to make the numbers look better. On test, the review queue breaks down as:
- low confidence only: 33.4%
- risk flag only: 10.5%
- both: 32.4%

**Auto-routed accuracy per product** at 0.95, by the product routed to. On test, 91% of auto-routed complaints are credit reporting.

| Product routed to | Tuning half: n | Accuracy | Test: n | Accuracy |
|---|---|---|---|---|
| Credit reporting or other personal consumer reports | 25,778 | 99.2% | 43,185 | 98.6% |
| Checking or savings account | 457 | 96.7% | 1,142 | 95.7% |
| Money transfer, virtual currency, or money service | 296 | 94.3% | 828 | 96.4% |
| Student loan | 258 | 91.1% | 458 | 95.0% |
| Credit card | 237 | 97.9% | 596 | 98.7% |
| Debt collection | 184 | 92.9% | 410 | 95.4% |
| Vehicle loan or lease | 107 | 90.7% | 239 | 87.9% |
| Mortgage | 98 | 99.0% | 228 | 98.7% |
| Prepaid card | 77 | 90.9% | 148 | 93.2% |
| Payday loan, title loan, personal loan, or advance loan | 43 (not deciding) | 88.4% | 82 | 89.0% |
| Debt or credit management | 7 (not deciding) | 71.4% | 7 | 100% |

On test, every product with at least 50 auto-routed complaints stays above the 85% floor.

**Risk flags** (v0.2 thresholds, test): Older American recall 81.3%, precision 12.4%; Servicemember recall 61.3%, precision 13.2%.

## Other models

- **Encoder and LoRA:** the same calibration and rule apply (`make calibrate-encoder`, `make calibrate-lora`). Colab now also scores two 10,000-complaint samples, one from each date half of validation, leaving out the complaints used to pick the best epoch. It saves the full probability matrices, and the Mac fits and tunes from those. With 10,000 complaints and small products under 100, the size rule will pick sigmoid. Results are pending the Colab runs.
- **Prompting models (Ollama, Gemini):** their "confidence" is a number the model writes in its answer, not a probability. It is **not calibrated** and is not used to gate routing. Calibrating it would need many more answers than the 2,000-complaint sample, and the free tier's daily limit makes that impractical.

## Channel

CFPB's "Submitted via" field is now carried end to end:
- it is joined from the official CSV by complaint ID (the mirror doesn't have it);
- the data card counts it;
- `/route` accepts it (optional: Web, Phone, Email, Postal mail, Referral, Fax);
- it is stored on the complaint, shown in the queue, case view and audit log, and the audit log filters by it.

**Every published narrative in 2023–2025 was submitted via the web.** The official file has about 110,000 phone, referral and postal-mail complaints in the window, but none has a published narrative: CFPB publishes narratives from its web form. In our splits only 22, 26 and 98 complaints (train, validation, test) are "Unknown" (not found in the official file).

So metrics by channel cover one channel: Web, test accuracy 83.0%, macro-F1 0.695. Channels with fewer than 100 complaints are counted but not scored. Before routing phone or mail complaints, a bank would need to test on transcripts or scans from those channels; nothing here says how the model does on them.

## Consequences

- The threshold has a stated meaning a bank can audit and change: at 0.95, the complaints routed without review were 98.9% right on held-out data.
- The cost is review volume: about 76% of complaints go to a person, compared with about 49% in v0.1. Ways to lower it without lowering the target (not done here):
  - a separate threshold per product, since credit reporting clears 95% at much lower confidence than vehicle or payday loans;
  - a stronger model (the encoder or LoRA, once calibrated);
  - risk flags from the bank's own records instead of the text.
- `make train` rebuilds v0.1 (uncalibrated, 0.60). Run `make calibrate` after it to rebuild v0.2. The service runs whatever `routing_policy.json` names.
- The demo database was re-seeded under v0.2, so 22% of demo complaints are routed without review.
