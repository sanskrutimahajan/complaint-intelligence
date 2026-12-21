"""Central configuration. Paths and settings can be overridden with environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Load KEY=VALUE lines from the git-ignored .env into the environment (real env vars win)."""
    if not path.exists() or os.environ.get("CI_SKIP_DOTENV"):
        return
    for line in path.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            if value.strip():
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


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
class SelectionConfig:
    """Budget for picking the production router (ADR 007). A model outside the budget cannot win on accuracy alone."""

    max_p95_ms: float = float(os.environ.get("CI_MAX_P95_MS", 200))  # per complaint, one at a time
    max_cost_per_1k_usd: float = float(os.environ.get("CI_MAX_COST_PER_1K", 1.0))  # at paid-tier prices
    max_unparseable_rate: float = 0.01
    bootstrap_samples: int = int(os.environ.get("CI_BOOTSTRAP_SAMPLES", 1000))
    bootstrap_seed: int = 0


@dataclass(frozen=True)
class RoutingConfig:
    # Below this confidence the complaint goes to human review instead of auto-routing.
    # Fixed at 0.60 by judgement; it has not been tuned (README limitations).
    min_confidence: float = float(os.environ.get("CI_MIN_CONFIDENCE", 0.60))


@dataclass(frozen=True)
class PromptingConfig:
    """Settings shared by every prompting backend, so Ollama and Gemini see identical inputs (ADR 004)."""
    prompt_version: str = "v1"
    sample_size: int = 2000          # fixed random sample of the test set
    sample_seed: int = 42
    few_shot_per_class: int = 1      # one training example per product
    few_shot_seed: int = 7
    max_example_chars: int = 600     # few-shot examples are trimmed to this
    max_complaint_chars: int = 4000  # complaints are trimmed to this (applies to all backends)
    temperature: float = 0.0
    # Ollama: local, free, data never leaves the machine.
    ollama_url: str = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = os.environ.get("CI_OLLAMA_MODEL", "qwen2.5:7b-instruct")
    # Gemini free tier. Model ID checked against Google's model list on 2026-12-21.
    gemini_model: str = os.environ.get("CI_GEMINI_MODEL", "gemini-3.5-flash-lite")
    gemini_url: str = "https://generativelanguage.googleapis.com/v1beta"
    # Published paid-tier prices (USD per 1M tokens) for gemini-3.5-flash-lite, used only to
    # ESTIMATE what the run would cost on the paid tier. Source: Google AI pricing page, 2026-12-21.
    gemini_price_in_per_m: float = 0.30
    gemini_price_out_per_m: float = 2.50
    # Optional client-side pacing. Not set by default: take the number from your own AI Studio
    # rate-limit page (Google no longer publishes free-tier limits). 429s are always backed off.
    gemini_rpm: float | None = float(os.environ["GEMINI_RPM"]) if os.environ.get("GEMINI_RPM") else None


PATHS = Paths()
DATA = DataConfig()
RISK = RiskConfig()
ROUTING = RoutingConfig()
SELECTION = SelectionConfig()
PROMPTING = PromptingConfig()
