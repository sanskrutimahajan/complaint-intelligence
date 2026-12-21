"""Central configuration. Paths and settings can be overridden with environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _path(env: str, default: Path) -> Path:
    return Path(os.environ.get(env, default))


@dataclass(frozen=True)
class Paths:
    raw_parquet: Path = _path("CI_RAW_PARQUET", ROOT / "data" / "raw" / "complaints.parquet")  # mirror, with narratives
    official_csv: Path = _path("CI_OFFICIAL_CSV", ROOT / "data" / "raw" / "cfpb_official.csv")  # no narratives; validation only
    processed_dir: Path = _path("CI_PROCESSED_DIR", ROOT / "data" / "processed")
    sample_csv: Path = _path("CI_SAMPLE_CSV", ROOT / "data" / "sample" / "complaints_sample.csv")
    artifacts_dir: Path = _path("CI_ARTIFACTS_DIR", ROOT / "artifacts")
    audit_db: Path = _path("CI_AUDIT_DB", ROOT / "artifacts" / "audit.sqlite")


@dataclass(frozen=True)
class DataConfig:
    # Fixed 3-year window. CFPB product names were renamed over time, so older years are left out;
    # 2026 is left out because CFPB wound down narrative publishing that year (ADR 001).
    # Set date_min/date_max to None to fall back to "the last years_back years of the data".
    date_min: str | None = os.environ.get("CI_DATE_MIN", "2023-01-01")
    date_max: str | None = os.environ.get("CI_DATE_MAX", "2025-12-31")
    years_back: int = int(os.environ.get("CI_YEARS_BACK", 3))
    train_frac: float = 0.70
    val_frac: float = 0.15  # test = remainder (newest complaints)
    min_text_chars: int = 50
    min_class_count: int = 50  # products rarer than this are dropped


@dataclass(frozen=True)
class RiskConfig:
    # CFPB "Tags" values used as escalation labels.
    flags: dict[str, str] = field(
        default_factory=lambda: {"older_american": "Older American", "servicemember": "Servicemember"}
    )
    # Flag if probability >= threshold. Used only until thresholds are tuned on validation data.
    default_threshold: float = 0.30
    # Recall target per flag, used to pick each threshold on validation data (ADR 003).
    # They differ because the text predicts the two tags with different skill, not because one
    # risk matters more. Override with CI_TARGET_RECALL_<FLAG>, e.g. CI_TARGET_RECALL_SERVICEMEMBER=0.7.
    target_recall: dict[str, float] = field(
        default_factory=lambda: {
            "older_american": float(os.environ.get("CI_TARGET_RECALL_OLDER_AMERICAN", 0.80)),
            "servicemember": float(os.environ.get("CI_TARGET_RECALL_SERVICEMEMBER", 0.60)),
        }
    )


@dataclass(frozen=True)
class RoutingConfig:
    # Below this confidence the complaint goes to human review instead of auto-routing.
    # Fixed at 0.60 by judgement; it has not been tuned (README limitations).
    min_confidence: float = float(os.environ.get("CI_MIN_CONFIDENCE", 0.60))


PATHS = Paths()
DATA = DataConfig()
RISK = RiskConfig()
ROUTING = RoutingConfig()
