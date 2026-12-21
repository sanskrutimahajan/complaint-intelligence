"""QLoRA fine-tune of a small open LLM (Qwen2.5-1.5B) with a classification head. STANDALONE: no project
imports, so it runs as-is in Colab from the fine-tuning bundle (see notebooks/train_lora.ipynb).

    python train_lora.py --data-dir . --out-dir lora_adapter

The base model is loaded in 4-bit (bitsandbytes, needs a CUDA GPU); only the LoRA adapters and the
classification head are trained and saved, a few MB instead of the full model. The best epoch is
chosen by validation macro-F1, as for the encoder.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--out-dir", default="lora_adapter")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--max-train", type=int, default=22000,
                    help="balanced subset size; keeps a run inside free Colab GPU time")
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, help="use only N training rows (smoke test)")
    ap.add_argument("--no-4bit", action="store_true", help="skip 4-bit loading (CPU smoke test)")
    args = ap.parse_args(argv)

    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments, set_seed)

    set_seed(args.seed)
    data = Path(args.data_dir)
    labels = json.loads((data / "labels.json").read_text())
    label2id = {label: i for i, label in enumerate(labels)}
    train = pd.read_parquet(data / "ft_train.parquet")
    val = pd.read_parquet(data / "ft_val.parquet")
    if args.max_train and len(train) > args.max_train:
        # Keep the subset balanced: equal share per product, small products keep everything.
        per = args.max_train // len(labels)
        parts = [g.sample(n=min(per, len(g)), random_state=args.seed) for _, g in train.groupby("product")]
        train = pd.concat(parts).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    if args.limit:
        train, val = train.head(args.limit), val.head(max(args.limit // 4, 20))

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    quant = None
    if not args.no_4bit:
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=label2id,
        quantization_config=quant, torch_dtype=torch.float16 if quant else torch.float32)
    model.config.pad_token_id = tok.pad_token_id
    if quant:
        model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(task_type=TaskType.SEQ_CLS, r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, lora)  # SEQ_CLS keeps the new "score" head trainable and saves it
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def encode(df: pd.DataFrame) -> Dataset:
        ds = Dataset.from_dict({"text": df["text"].tolist(), "label": [label2id[p] for p in df["product"]]})
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=args.max_length), batched=True,
                      remove_columns=["text"])

    def compute_metrics(pred):
        logits = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
        y_pred = logits.argmax(axis=1)
        return {"macro_f1": f1_score(pred.label_ids, y_pred, average="macro"),
                "accuracy": accuracy_score(pred.label_ids, y_pred)}

    out = Path(args.out_dir)
    total_steps = int(np.ceil(len(train) / (args.batch_size * args.grad_accum)) * args.epochs)
    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.grad_accum, warmup_steps=max(1, int(0.05 * total_steps)),
        weight_decay=0.0, eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="macro_f1", greater_is_better=True, save_total_limit=1,
        fp16=bool(quant), gradient_checkpointing=bool(quant), seed=args.seed, report_to=[], logging_steps=50,
        use_cpu=not torch.cuda.is_available(),
    )
    trainer = Trainer(model=model, args=targs, train_dataset=encode(train), eval_dataset=encode(val),
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics)
    start = time.time()
    trainer.train()
    best = trainer.evaluate()

    model.save_pretrained(str(out))  # adapters + classification head only
    tok.save_pretrained(str(out))
    (out / "labels.json").write_text(json.dumps(labels, indent=2))
    report = {
        "base_model": args.model, "method": "QLoRA 4-bit" if quant else "LoRA (no quantization)",
        "rank": args.rank, "trainable_params": trainable, "train_rows": len(train), "val_rows": len(val),
        "epochs": args.epochs, "max_length": args.max_length, "batch_size": args.batch_size,
        "grad_accum": args.grad_accum, "lr": args.lr, "seed": args.seed,
        "val_macro_f1": best.get("eval_macro_f1"), "val_accuracy": best.get("eval_accuracy"),
        "train_minutes": round((time.time() - start) / 60, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    (out / "train_report.json").write_text(json.dumps(report, indent=2))
    shutil.rmtree(out / "checkpoints", ignore_errors=True)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
