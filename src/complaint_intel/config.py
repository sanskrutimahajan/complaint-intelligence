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


def routing_policy_path() -> Path:
    """Written by ``make calibrate``: which model version serves, and the threshold tuned for it (ADR 009)."""
    return _path("CI_ARTIFACTS_DIR", ROOT / "artifacts") / "routing_policy.json"


def load_routing_policy(path: Path | None = None) -> dict:
    import json

    path = path or routing_policy_path()
    return json.loads(path.read_text()) if path.exists() else {}


# v0.1's threshold on raw (uncalibrated) scores. train.py keeps using it, because the model it
# trains is uncalibrated; the tuned threshold belongs to the calibrated model only.
UNCALIBRATED_MIN_CONFIDENCE = 0.60


def _min_confidence() -> float:
    """Env override, else the threshold tuned with the calibrated model, else the original 0.60."""
    if os.environ.get("CI_MIN_CONFIDENCE"):
        return float(os.environ["CI_MIN_CONFIDENCE"])
    return float(load_routing_policy().get("min_confidence", UNCALIBRATED_MIN_CONFIDENCE))


@dataclass(frozen=True)
class RoutingConfig:
    # Below this confidence the complaint goes to human review instead of auto-routing.
    # v0.1 used 0.60, fixed by judgement on uncalibrated scores. From v0.2 it is tuned on the second
    # half of validation with calibrated confidence and read from artifacts/routing_policy.json (ADR 009).
    min_confidence: float = field(default_factory=_min_confidence)
    # Rule for tuning it (ADR 009): the lowest threshold at which
    #   1. complaints routed without review are at least 95% right, judged by the LOWER end of a
    #      bootstrap 95% interval on the tuning half of validation, so it holds with margin; and
    #   2. every product's auto-routed complaints are at least 85% right, so small products aren't
    #      misrouted while the overall number looks fine. Products with fewer than 50 auto-routed
    #      complaints are reported but don't decide.
    # Why 95%: a misrouted complaint bounces between teams and eats into the 15-day deadline. These are
    # business choices; a bank sets its own with the env vars below. If the target sends too much to
    # review, that is reported, and the target is kept.
    target_auto_route_accuracy: float = float(os.environ.get("CI_TARGET_AUTO_ROUTE_ACCURACY", 0.95))
    min_product_accuracy: float = float(os.environ.get("CI_MIN_PRODUCT_ACCURACY", 0.85))
    min_product_rows: int = int(os.environ.get("CI_MIN_PRODUCT_ROWS", 50))
    bootstrap_samples: int = int(os.environ.get("CI_BOOTSTRAP_SAMPLES", 1000))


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


@dataclass(frozen=True)
class AuthConfig:
    """Logins, sessions and roles (ADR 010). Secrets come only from the environment (.env, never committed)."""

    # Signs session tokens. Must be set in any shared deployment; without it the service makes a random
    # one at start-up, so sessions end when it restarts.
    secret: str = os.environ.get("AUTH_SECRET", "")
    session_minutes: int = int(os.environ.get("AUTH_SESSION_MINUTES", 30))
    # Lockout: this many failed sign-ins in a row on one account locks it for lockout_minutes.
    max_failures: int = int(os.environ.get("AUTH_MAX_FAILURES", 5))
    lockout_minutes: int = int(os.environ.get("AUTH_LOCKOUT_MINUTES", 15))
    # Rate limit per client address, on top of the lockout: attempts per window.
    rate_limit_attempts: int = int(os.environ.get("AUTH_RATE_LIMIT", 10))
    rate_limit_seconds: int = int(os.environ.get("AUTH_RATE_WINDOW_SECONDS", 300))
    # The intake system that sends complaints to POST /route authenticates with this key (X-API-Key).
    intake_api_key: str = os.environ.get("INTAKE_API_KEY", "")
    # Public demo: "Try as ..." buttons sign into these accounts without a password. Off unless set.
    demo_mode: bool = os.environ.get("DEMO_MODE", "") in ("1", "true", "yes")
    # Addresses allowed to tell us the real client address (X-Forwarded-For): the dashboard's server.
    trusted_proxies: str = os.environ.get("AUTH_TRUSTED_PROXIES", "127.0.0.1/32,::1/128")


@dataclass(frozen=True)
class RetentionConfig:
    """How long complaint text is kept (ADR 011). A bank sets this from its own retention schedule."""

    # Text older than this many days (counted from when the service stored it) is deleted by `make retention`.
    days: int = int(os.environ.get("RETENTION_DAYS", 365))


@dataclass(frozen=True)
class RedactionConfig:
    """Personal-data redaction (ADR 011). The spaCy model only affects name finding; cards, SSNs, account
    and routing numbers, phones, emails and addresses are found by patterns either way."""

    # Large model in production (better name recall); CI and tests set CI_SPACY_MODEL=en_core_web_sm.
    spacy_model: str = os.environ.get("CI_SPACY_MODEL", "en_core_web_lg")


# One demo account per role. Passwords come from the environment (DEMO_<ROLE>_PASSWORD); an account is
# created only if its password is set. Nobody can create accounts through the API.
DEMO_USERS = {
    "analyst": {"display_name": "A. Patel", "role": "analyst"},
    "supervisor": {"display_name": "J. Rivera", "role": "supervisor"},
    "auditor": {"display_name": "M. Chen", "role": "auditor"},
}

PATHS = Paths()
DATA = DataConfig()
RISK = RiskConfig()
ROUTING = RoutingConfig()
SELECTION = SelectionConfig()
PROMPTING = PromptingConfig()
AUTH = AuthConfig()
REDACTION = RedactionConfig()
RETENTION = RetentionConfig()
