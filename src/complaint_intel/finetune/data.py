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
CALIB_PER_HALF = 10_000  # per validation half, for calibrating the fine-tuned models (ADR 009)


def balanced_sample(train: pd.DataFrame, cap: int = PER_CLASS_CAP, seed: int = SEED) -> pd.DataFrame:
    """Up to ``cap`` random complaints per product; small products keep everything they have."""
    parts = [g.sample(n=min(cap, len(g)), random_state=seed) for _, g in train.groupby("product")]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def calibration_sample(val: pd.DataFrame, exclude: set[str], n: int = CALIB_PER_HALF, seed: int = SEED) -> pd.DataFrame:
    """Random complaints from each date half of validation (same halves as calibrate.py), minus those
    used to pick the best epoch, so calibration never reuses data the model was selected on."""
    from complaint_intel.calibrate import split_by_date

    val = val[~val["complaint_id"].astype(str).isin(exclude)]
    parts = []
    for half, part in zip("ab", split_by_date(val)):
        parts.append(part.sample(n=min(n, len(part)), random_state=seed)[["complaint_id", "text", "product"]].assign(half=half))
    return pd.concat(parts, ignore_index=True)


SCRIPTS = ("train_encoder.py", "train_lora.py", "score_sample.py")


def build_bundle(out_dir: Path = OUT_DIR) -> Path:
    train, val = load_split("train"), load_split("val")
    labels = sorted(train["product"].unique())
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["complaint_id", "text", "product"]
    balanced_sample(train)[cols].to_parquet(out_dir / "ft_train.parquet", index=False)
    val.sample(n=min(VAL_SIZE, len(val)), random_state=SEED)[cols].to_parquet(out_dir / "ft_val.parquet", index=False)
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2))
    calibration_sample(val, set(pd.read_parquet(out_dir / "ft_val.parquet")["complaint_id"].astype(str))).to_parquet(
        out_dir / "calib.parquet", index=False)
    # The shared 2,000-complaint test sample, so Colab can score it on the GPU (finetune/score_sample.py).
    from complaint_intel.models.prompting import SAMPLE_PATH, build_fixed_inputs

    if not SAMPLE_PATH.exists():
        build_fixed_inputs(train, load_split("test"))
    pd.read_parquet(SAMPLE_PATH)[cols].to_parquet(out_dir / "test_sample.parquet", index=False)
    for script in SCRIPTS:
        shutil.copy(Path(__file__).parent / script, out_dir / script)
    bundle = out_dir / "finetune_bundle.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ("ft_train.parquet", "ft_val.parquet", "test_sample.parquet", "calib.parquet", "labels.json", *SCRIPTS):
            zf.write(out_dir / name, name)
    return bundle


if __name__ == "__main__":
    path = build_bundle()
    print(f"Bundle: {path} ({path.stat().st_size / 1e6:.1f} MB). Upload it to Colab with notebooks/train_encoder.ipynb.")
