"""Clean CFPB complaints and make a time-based train/validation/test split.

Train on the oldest complaints, test on the newest, the way the model would be used.

Usage:
    python -m complaint_intel.data.prepare            # uses data/raw/complaints.parquet (the mirror)
    python -m complaint_intel.data.prepare --sample   # uses the committed sample
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from complaint_intel.config import DATA, PATHS, RISK, DataConfig
from complaint_intel.data.schema import CFPB_COLUMNS, MIRROR_COLUMNS, REQUIRED, current_product

_REDACTION = re.compile(r"X{2,}")
_SPACES = re.compile(r"\s+")


def load_raw(path: Path, chunksize: int = 200_000) -> pd.DataFrame:
    """Load complaints with a published narrative, as internal column names.

    Parquet is the Hugging Face mirror (snake_case columns); CSV is the official CFPB layout
    (used by the committed sample). The CSV is read in chunks because the full file is several GB.
    """
    if path.suffix == ".parquet":
        available = set(_parquet_columns(path))
        df = pd.read_parquet(path, columns=[c for c in MIRROR_COLUMNS if c in available]).rename(columns=MIRROR_COLUMNS)
        df = df.astype({c: "string" for c in df.columns if c != "date_received"})
        _check_required(df)
        return df[df["text"].notna()].reset_index(drop=True)
    parts = []
    for chunk in pd.read_csv(path, usecols=lambda c: c in CFPB_COLUMNS, dtype=str, chunksize=chunksize):
        chunk = chunk.rename(columns=CFPB_COLUMNS)
        _check_required(chunk)
        parts.append(chunk[chunk["text"].notna()])
    return pd.concat(parts, ignore_index=True)


def _parquet_columns(path: Path) -> list[str]:
    import pyarrow.parquet as pq

    return pq.read_schema(path).names


def _check_required(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

def clean_text(text: str) -> str:
    """Collapse CFPB redactions (XXXX) to one token and normalise whitespace."""
    text = _REDACTION.sub(" [REDACTED] ", text)
    return _SPACES.sub(" ", text).strip()


def add_risk_labels(df: pd.DataFrame) -> pd.DataFrame:
    tags = df.get("tags", pd.Series("", index=df.index)).fillna("")
    for flag, tag_value in RISK.flags.items():
        df[f"risk_{flag}"] = tags.str.contains(tag_value, regex=False).astype(int)
    return df


def clean(df: pd.DataFrame, cfg: DataConfig = DATA, stats: dict | None = None) -> pd.DataFrame:
    """Filter and normalise complaints. If ``stats`` is given, it is filled with rows dropped per step."""
    stats = {} if stats is None else stats
    n0 = len(df)
    df = df.dropna(subset=["text", "product", "date_received"]).copy()
    df["date_received"] = pd.to_datetime(df["date_received"], errors="coerce")
    df = df.dropna(subset=["date_received"])
    stats["missing_fields"] = n0 - len(df)

    n = len(df)
    if cfg.date_min and cfg.date_max:
        df = df[df["date_received"].between(pd.Timestamp(cfg.date_min), pd.Timestamp(cfg.date_max))]
    else:
        cutoff = df["date_received"].max() - pd.DateOffset(years=cfg.years_back)
        df = df[df["date_received"] >= cutoff]
    stats["outside_window"] = n - len(df)

    sub = df["sub_product"] if "sub_product" in df.columns else pd.Series(None, index=df.index)
    renamed = [current_product(p, s if isinstance(s, str) else None) for p, s in zip(df["product"], sub)]
    stats["product_renamed"] = int((pd.Series(renamed, index=df.index) != df["product"]).sum())
    df["product"] = renamed

    df["text"] = df["text"].astype(str).map(clean_text)
    n = len(df)
    df = df[df["text"].str.len() >= cfg.min_text_chars]
    stats["too_short"] = n - len(df)
    n = len(df)
    df = df.drop_duplicates(subset=["text"])
    stats["duplicate_text"] = n - len(df)

    n = len(df)
    counts = df["product"].value_counts()
    df = df[df["product"].isin(counts[counts >= cfg.min_class_count].index)]
    stats["rare_product"] = n - len(df)
    stats["kept"] = len(df)
    df = add_risk_labels(df)
    return df.sort_values("date_received").reset_index(drop=True)

def time_split(df: pd.DataFrame, cfg: DataConfig = DATA) -> dict[str, pd.DataFrame]:
    n = len(df)
    i_train = int(n * cfg.train_frac)
    i_val = int(n * (cfg.train_frac + cfg.val_frac))
    splits = {"train": df.iloc[:i_train], "val": df.iloc[i_train:i_val], "test": df.iloc[i_val:]}
    # Products unseen in training cannot be predicted; keep the label space consistent.
    known = set(splits["train"]["product"])
    for name in ("val", "test"):
        splits[name] = splits[name][splits[name]["product"].isin(known)]
    return {k: v.reset_index(drop=True) for k, v in splits.items()}


def data_card(splits: dict[str, pd.DataFrame], cleaning: dict | None = None) -> dict:
    card = {"cleaning_rows_dropped": cleaning or {}}
    for name, part in splits.items():
        card[name] = {
            "rows": len(part),
            "date_min": str(part["date_received"].min().date()) if len(part) else None,
            "date_max": str(part["date_received"].max().date()) if len(part) else None,
            "products": part["product"].value_counts().to_dict(),
            "risk_rates": {c: round(float(part[c].mean()), 4) for c in part.columns if c.startswith("risk_")},
        }
    return card


def run(raw_path: Path, out_dir: Path, cfg: DataConfig = DATA) -> dict[str, pd.DataFrame]:
    stats: dict = {}
    splits = time_split(clean(load_raw(raw_path), cfg, stats), cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part.to_parquet(out_dir / f"{name}.parquet", index=False) if _has_parquet() else part.to_csv(
            out_dir / f"{name}.csv", index=False
        )
    (out_dir / "data_card.json").write_text(json.dumps(data_card(splits, stats), indent=2))
    return splits


def load_split(name: str, out_dir: Path = PATHS.processed_dir) -> pd.DataFrame:
    pq, csv = out_dir / f"{name}.parquet", out_dir / f"{name}.csv"
    if pq.exists():
        return pd.read_parquet(pq)
    return pd.read_csv(csv, parse_dates=["date_received"])


def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", action="store_true", help="Use the committed sample instead of the full CSV")
    args = ap.parse_args()
    src = PATHS.sample_csv if args.sample else PATHS.raw_parquet
    # The synthetic sample has its own dates, so it uses the relative window.
    cfg = DataConfig(min_class_count=5, date_min=None, date_max=None) if args.sample else DATA
    splits = run(src, PATHS.processed_dir, cfg)
    for name, part in splits.items():
        print(f"{name:5s}: {len(part):>7,} rows")
    print(f"Data card: {PATHS.processed_dir / 'data_card.json'}")


if __name__ == "__main__":
    main()
