"""Test setup: build the synthetic sample, prepare data and train into a temporary directory."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_TMP = Path(tempfile.mkdtemp(prefix="ci_test_"))
# Must be set before complaint_intel.config is imported.
os.environ["CI_SKIP_DOTENV"] = "1"  # tests never read a developer's .env (API keys, pacing)
os.environ.setdefault("CI_BOOTSTRAP_SAMPLES", "100")  # compare.py tests: speed over precision
os.environ["CI_PROCESSED_DIR"] = str(_TMP / "processed")
os.environ["CI_ARTIFACTS_DIR"] = str(_TMP / "artifacts")
os.environ["CI_AUDIT_DB"] = str(_TMP / "artifacts" / "audit.sqlite")
os.environ["CI_SAMPLE_CSV"] = str(ROOT / "data" / "sample" / "complaints_sample.csv")
# The synthetic sample has its own dates: use the relative "last N years" window, not the fixed real-data one.
os.environ["CI_DATE_MIN"] = ""
os.environ["CI_DATE_MAX"] = ""


@pytest.fixture(scope="session")
def trained():
    if not Path(os.environ["CI_SAMPLE_CSV"]).exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_sample.py")], check=True)
    from complaint_intel.config import DataConfig, PATHS
    from complaint_intel.data.prepare import run
    from complaint_intel.train import train_and_evaluate

    run(PATHS.sample_csv, PATHS.processed_dir, DataConfig(min_class_count=5))
    PATHS.artifacts_dir.mkdir(parents=True, exist_ok=True)
    return train_and_evaluate()
