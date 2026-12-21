"""Score a trained encoder or LoRA model on the shared 2,000-complaint test sample, on Colab's GPU.

Standalone (no complaint_intel import): it ships inside finetune_bundle.zip next to test_sample.parquet.

    python score_sample.py --kind encoder --model-dir /content/encoder_model --sample test_sample.parquet
    python score_sample.py --kind lora    --model-dir /content/lora_adapter  --sample test_sample.parquet

Writes ``colab_scores.json`` into the model directory, so it is in the zip you download. Back on the Mac,
``python -m complaint_intel.eval.score_model <kind> --sample-only`` reads it: quality comes from these GPU
predictions (identical to CPU up to float rounding), and the Mac adds its own CPU latency as a second row.

With ``--calibration calib.parquet`` it also scores the two date-split validation samples from the bundle
and writes ``colab_val_proba.npz`` (probabilities by complaint ID), for ``make calibrate-encoder`` /
``make calibrate-lora`` on the Mac (ADR 009).

Latency is per complaint, one at a time (how a live service sees it), with CUDA synchronised so GPU time
is fully counted. The first 10 calls are warm-up and not timed.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def load(kind: str, model_dir: Path, device: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    dtype = torch.float16 if device == "cuda" else torch.float32
    if kind == "encoder":
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]
    else:
        from peft import PeftConfig, PeftModel

        labels = json.loads((model_dir / "labels.json").read_text())
        base_name = PeftConfig.from_pretrained(model_dir).base_model_name_or_path
        base = AutoModelForSequenceClassification.from_pretrained(base_name, num_labels=len(labels), torch_dtype=dtype)
        base.config.pad_token_id = tok.pad_token_id
        model = PeftModel.from_pretrained(base, model_dir).merge_and_unload()
    return tok, model.to(device=device, dtype=dtype).eval(), labels


def predict(tok, model, texts, device, batch_size, max_length):
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = tok(texts[i:i + batch_size], truncation=True, max_length=max_length, padding=True,
                        return_tensors="pt").to(device)
            out.append(torch.softmax(model(**batch).logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def latency(tok, model, texts, device, max_length, n=200, warmup=10):
    times = []
    for k, t in enumerate(texts[:n + warmup]):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        predict(tok, model, [t], device, 1, max_length)
        if device == "cuda":
            torch.cuda.synchronize()
        if k >= warmup:
            times.append((time.perf_counter() - start) * 1000)
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)), "n_timed": len(times)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["encoder", "lora"], required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--sample", type=Path, default=Path("test_sample.parquet"))
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, help="smoke test on the first N complaints")
    ap.add_argument("--calibration", type=Path, help="calib.parquet from the bundle: also score it for calibration")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sample = pd.read_parquet(args.sample)
    if args.limit:
        sample = sample.head(args.limit)
    texts = sample["text"].tolist()
    tok, model, labels = load(args.kind, args.model_dir, device)

    start = time.perf_counter()
    proba = predict(tok, model, texts, device, args.batch_size, args.max_length)
    batch_s = time.perf_counter() - start
    pred = [labels[i] for i in proba.argmax(axis=1)]
    acc = float(np.mean(np.asarray(pred) == sample["product"].to_numpy()))

    scores = {
        "kind": args.kind,
        "measured_on": torch.cuda.get_device_name(0) if device == "cuda" else "Colab CPU",
        "labels": labels,
        "complaint_id": sample["complaint_id"].astype(str).tolist(),
        "y_pred": pred,
        "confidence": proba.max(axis=1).round(6).tolist(),
        "proba": proba.round(6).tolist(),  # full matrix, so calibration can be applied on the Mac
        "latency": latency(tok, model, texts, device, args.max_length),
        "batched_seconds_total": batch_s,
        "accuracy_check": acc,
    }
    (args.model_dir / "colab_scores.json").write_text(json.dumps(scores))
    if args.calibration:
        calib = pd.read_parquet(args.calibration)
        if args.limit:
            calib = calib.groupby("half").head(args.limit)
        parts = {}
        for half in ("a", "b"):
            rows = calib[calib["half"] == half]
            parts[f"proba_{half}"] = predict(tok, model, rows["text"].tolist(), device, args.batch_size, args.max_length)
            parts[f"ids_{half}"] = rows["complaint_id"].astype(str).to_numpy()
        np.savez_compressed(args.model_dir / "colab_val_proba.npz", labels=np.asarray(labels), **parts)
        print(f"calibration samples scored: {len(parts['ids_a'])} + {len(parts['ids_b'])} -> colab_val_proba.npz")
    lat = scores["latency"]
    print(f"{args.kind} on {scores['measured_on']}: {len(pred)} complaints, accuracy {acc:.3f}, "
          f"p50 {lat['p50_ms']:.1f} ms, p95 {lat['p95_ms']:.1f} ms -> {args.model_dir / 'colab_scores.json'}")


if __name__ == "__main__":
    main()
