"""Build the fine-tuning bundle: a class-balanced training sample, a validation sample, the label list,
and the standalone training script, zipped for upload to Colab (ADR 005).

Usage:
    python -m complaint_intel.finetune.data     # -> data/processed/finetune/finetune_bundle.zip
"""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import pandas as pd

from complaint_intel.config import PATHS
from complaint_intel.data.prepare import load_split

OUT_DIR = PATHS.processed_dir / "finetune"
PER_CLASS_CAP = 4000   # balanced: at most this many training complaints per product (~43K total)
VAL_SIZE = 5000        # validation sample for picking the best epoch (natural class mix)
SEED = 13


def balanced_sample(train: pd.DataFrame, cap: int = PER_CLASS_CAP, seed: int = SEED) -> pd.DataFrame:
    """Up to ``cap`` random complaints per product; small products keep everything they have."""
    parts = [g.sample(n=min(cap, len(g)), random_state=seed) for _, g in train.groupby("product")]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def build_bundle(out_dir: Path = OUT_DIR) -> Path:
    train, val = load_split("train"), load_split("val")
    labels = sorted(train["product"].unique())
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["complaint_id", "text", "product"]
    balanced_sample(train)[cols].to_parquet(out_dir / "ft_train.parquet", index=False)
    val.sample(n=min(VAL_SIZE, len(val)), random_state=SEED)[cols].to_parquet(out_dir / "ft_val.parquet", index=False)
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2))
    for script in ("train_encoder.py", "train_lora.py"):
        shutil.copy(Path(__file__).parent / script, out_dir / script)
    bundle = out_dir / "finetune_bundle.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ("ft_train.parquet", "ft_val.parquet", "labels.json", "train_encoder.py", "train_lora.py"):
            zf.write(out_dir / name, name)
    return bundle


if __name__ == "__main__":
    path = build_bundle()
    print(f"Bundle: {path} ({path.stat().st_size / 1e6:.1f} MB). Upload it to Colab with notebooks/train_encoder.ipynb.")
