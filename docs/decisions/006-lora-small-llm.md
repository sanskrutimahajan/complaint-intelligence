# ADR 006: LoRA fine-tuned small LLM (Qwen2.5-1.5B, QLoRA)

**Status:** accepted, 2026-12-21

## Context

The plan's fourth approach is a 1–3B open LLM fine-tuned with LoRA. The question it answers: does a small *generative* model, adapted cheaply, beat a purpose-built encoder or prompting?

Constraints:
- **GPU:** a free Colab T4 with 16 GB, and session time limits.
- **Local inference:** CPU only. This Mac's PyTorch build can't use the Apple GPU, and 4-bit quantization needs CUDA.

## Decision

| Choice | Value | Why |
|---|---|---|
| Base model | `Qwen/Qwen2.5-1.5B` | In the 1–3B range. Apache-2.0 with no gated access, so no Hugging Face token is needed (Llama 3.2 needs one). Same family as the Ollama model (`qwen2.5:7b-instruct`), which makes "fine-tuned 1.5B vs prompted 7B" a clean comparison. |
| Head | Sequence-classification head (`score`), not text generation | Gives a probability per product, like every other router. No parsing, no invalid labels, one forward pass. |
| Method | QLoRA: 4-bit NF4 base with double quantization, fp16 compute; LoRA rank 16, alpha 32, dropout 0.05, on q/k/v/o projections; gradient checkpointing | Fits a 1.5B model plus activations in a T4's 16 GB. Only about 2M parameters are trained on top of the head. |
| Data | A balanced 22K-row subset of the encoder's bundle (2,000 per product; the smallest keeps all it has), 1 epoch; the same 5K validation set | Keeps a run within free Colab time (about 1–1.5 hours). Same source data and validation as the encoder, so the comparison is fair. |
| Saved output | Adapters and the head only (`adapter_model.safetensors`, about 9 MB in the smoke test) | The plan's "adapters saved separately". Easy to move from Colab, and the base model downloads from Hugging Face. |
| Local inference | Full-precision base on the CPU with the adapters merged (`merge_and_unload`) | 4-bit needs CUDA. Merging removes adapter overhead per call. |
| Scoring | The fixed 2,000-complaint sample (`score_model lora --sample-only`) | A 1.5B model on a CPU takes roughly half a second or more per complaint, so 200K would take more than a day. The sample is the same one used for the prompting rows. |

## Alternatives considered

- **Generative fine-tuning (instruction format, decode the label):** closer to "prompting, but tuned", but it needs output parsing and can still produce invalid labels. Rejected for the main row; a classification head is the stronger and simpler baseline.
- **Bigger base (3B):** likely better, but it barely fits a T4 with QLoRA and doubles the time. Revisit if 1.5B is close to the best model.
- **Training on all 43K rows, or several epochs:** risks running past free Colab time. Kept as a flag (`--max-train`, `--epochs`).

## Consequences

- **Smaller training set.** The LoRA row sees about half the encoder's training data (22K against 43K). The README must say so; any comparison is "under a free-GPU budget".
- **Sample-only scores.** The LoRA row has no full-test (200K) numbers locally. If it turns out to be the best model, it should be scored on the full test set on a GPU before it's picked for production.
- **Latency depends on hardware.** CPU latency for a 1.5B model is far higher than DistilBERT's. That is the real trade-off to report, not a flaw in the setup.

## Smoke test (local, CPU)

`Qwen2.5-0.5B` (same architecture) without 4-bit, 32 rows, ran end to end:
- training: 2.2M trainable parameters, 2.1 minutes
- the classification head (`score.weight`) is in the saved adapter
- `LoraRouter` reloads it and returns valid 11-product probabilities

The full 1.5B QLoRA run happens in Colab.
