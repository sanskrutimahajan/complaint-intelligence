"""Fine-tune a small encoder (DistilBERT) to route complaints. STANDALONE: no project imports,
so it runs as-is in Colab from the fine-tuning bundle (see notebooks/train_encoder.ipynb).

    python train_encoder.py --data-dir . --out-dir encoder_model

Reads ft_train.parquet, ft_val.parquet and labels.json. Writes the model, tokenizer, labels.json
and train_report.json to --out-dir. The best epoch is chosen by validation macro-F1.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--out-dir", default="encoder_model")
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, help="use only N training rows (smoke test)")
    ap.add_argument("--cpu", action="store_true", help="force CPU (e.g. a local smoke test)")
    args = ap.parse_args(argv)

    import torch
    from datasets import Dataset
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments, set_seed)

    set_seed(args.seed)
    data = Path(args.data_dir)
    labels = json.loads((data / "labels.json").read_text())
    label2id = {label: i for i, label in enumerate(labels)}
    train = pd.read_parquet(data / "ft_train.parquet")
    val = pd.read_parquet(data / "ft_val.parquet")
    if args.limit:
        train, val = train.head(args.limit), val.head(max(args.limit // 4, 20))

    tok = AutoTokenizer.from_pretrained(args.model)

    def encode(df: pd.DataFrame) -> Dataset:
        ds = Dataset.from_dict({"text": df["text"].tolist(), "label": [label2id[p] for p in df["product"]]})
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=args.max_length), batched=True,
                      remove_columns=["text"])

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=label2id)

    def compute_metrics(pred):
        y_pred = pred.predictions.argmax(axis=1)
        return {"macro_f1": f1_score(pred.label_ids, y_pred, average="macro"),
                "accuracy": accuracy_score(pred.label_ids, y_pred)}

    out = Path(args.out_dir)
    total_steps = int(np.ceil(len(train) / args.batch_size) * args.epochs)
    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size * 2,
        warmup_steps=max(1, int(0.06 * total_steps)),  # 6% warmup (warmup_ratio was removed in transformers 5)
        weight_decay=0.01, eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True,
        save_total_limit=1, fp16=torch.cuda.is_available() and not args.cpu, use_cpu=args.cpu, seed=args.seed, report_to=[], logging_steps=100,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=encode(train), eval_dataset=encode(val),
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics)
    start = time.time()
    trainer.train()
    best = trainer.evaluate()

    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    (out / "labels.json").write_text(json.dumps(labels, indent=2))
    report = {
        "base_model": args.model, "train_rows": len(train), "val_rows": len(val), "epochs": args.epochs,
        "max_length": args.max_length, "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed,
        "val_macro_f1": best.get("eval_macro_f1"), "val_accuracy": best.get("eval_accuracy"),
        "train_minutes": round((time.time() - start) / 60, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    (out / "train_report.json").write_text(json.dumps(report, indent=2))
    import shutil
    shutil.rmtree(out / "checkpoints", ignore_errors=True)  # keep only the best model
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
