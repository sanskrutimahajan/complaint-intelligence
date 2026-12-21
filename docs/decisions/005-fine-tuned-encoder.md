# ADR 005: Fine-tuned encoder (DistilBERT)

**Status:** accepted, 2026-12-21

## Context

Phase 2 compares fine-tuned small models with prompting. The first fine-tuned model is an encoder with a classification head. It's the standard and cheapest way to fine-tune for text classification.

Training needs a GPU, and the only free option is Colab's T4. The local Mac can't train it. Its PyTorch build also can't use the Apple GPU on this macOS version, so local inference runs on the CPU.

## Decision

| Choice | Value | Why |
|---|---|---|
| Base model | `distilbert-base-uncased` (66M parameters) | Small enough for a free T4 in well under an hour, and fast at inference on a CPU. It's the plan's named model, and a well-known baseline for interviews. |
| Training data | Class-balanced: up to 4,000 complaints per product, seed 13. That's 43,290 rows; the smallest product keeps all 3,290 of its complaints. | Fits free GPU time (the plan says 30–50K). Balance stops the model from simply learning "credit reporting" (61% of training data), which is what macro-F1 rewards. |
| Validation | 5,000 random complaints from the validation split, natural class mix | Picks the best epoch by macro-F1. The test set is never touched. |
| Training | 3 epochs, learning rate 5e-5, 6% warmup, batch size 32, 256 tokens, fp16, seed 42; best epoch kept | Standard DistilBERT fine-tuning settings, not tuned. 256 tokens covers the median complaint (~925 characters, about 200 tokens). |
| Code | `finetune/train_encoder.py`, standalone with no project imports, shipped in `finetune_bundle.zip` with the data | Colab can't install from the private repo. The same file is in git, so the training code is versioned. |
| Scoring | `eval/score_model.py`: the full 200K test set with the baseline's risk flags and routing policy, plus the fixed 2,000-complaint sample | The same two views as the TF-IDF and prompting rows, so every comparison is like-for-like. |

## Alternatives considered

- **Natural class mix (no balancing):** would get higher accuracy on the big class but lower macro-F1, and needs far more GPU time to see enough small-class examples. Rejected.
- **Larger encoders (BERT-base, RoBERTa, DeBERTa-v3):** likely 1–3 points better, but 2–3× slower to train and run on a CPU. Revisit if DistilBERT falls short of the baseline by a small margin.
- **Training on the Mac:** no usable GPU here, and CPU training on 43K rows would take hours. Rejected.

## Consequences

- **Prior shift.** Training on balanced data means the model's probabilities assume products are equally common. On real intake, which is 61% credit reporting, it will over-predict small products a little. That helps macro-F1, but can lower accuracy and change how many complaints pass the 0.60 confidence threshold. The auto-route share is therefore reported, not assumed equal to the baseline's. A prior correction (re-weighting probabilities by real class frequency) is a possible follow-up.
- **Local inference is CPU-only** because of the PyTorch and macOS mismatch, so CPU latency is what gets reported. That's realistic for a CPU-hosted demo.
- **Manual handoff.** The model comes back from Colab as a zip, which is unzipped into `artifacts/encoder/` (git-ignored). `train_report.json` records the GPU, run time and settings.
