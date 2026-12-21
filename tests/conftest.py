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
# Redaction (ADR 011): the small spaCy model in tests and CI; production uses the large one.
os.environ["CI_SPACY_MODEL"] = "en_core_web_sm"
# Encryption at rest (ADR 011): a fixed test-only key. Never a real one.
TEXT_KEY = "dGVzdC1vbmx5LWtleS1kby1ub3QtdXNlLTAxMjM0NTY="
os.environ["TEXT_ENCRYPTION_KEYS"] = TEXT_KEY
# Sign-in (ADR 010): test-only secrets, never real ones. A high rate limit so the suite isn't throttled;
# the rate-limit test builds its own store with a low one.
os.environ["AUTH_SECRET"] = "test-secret-" + "x" * 40
os.environ["INTAKE_API_KEY"] = INTAKE_KEY = "test-intake-key-0123456789"
os.environ["DEMO_MODE"] = "1"
os.environ["AUTH_RATE_LIMIT"] = "1000"
PASSWORDS = {"analyst": "analyst-pass-123456", "supervisor": "supervisor-pass-123456", "auditor": "auditor-pass-123456"}
for _role, _pw in PASSWORDS.items():
    os.environ[f"DEMO_{_role.upper()}_PASSWORD"] = _pw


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


from fastapi.testclient import TestClient  # noqa: E402


class DeskClient(TestClient):
    """A test client signed in as ``role`` (None: anonymous). POST /route goes with the intake key,
    because only the intake service may call it."""

    def __init__(self, app, role: str | None = "supervisor", intake: bool = True):
        super().__init__(app)
        self.role, self.intake, self._token = role, intake, None

    def token(self) -> str:
        if self._token is None:
            r = super().request("POST", "/auth/token", data={"username": self.role, "password": PASSWORDS[self.role]})
            assert r.status_code == 200, r.text
            self._token = r.json()["access_token"]
        return self._token

    def request(self, method, url, **kw):
        headers = dict(kw.pop("headers", None) or {})
        path = str(url).split("?")[0]
        if method.upper() == "POST" and path == "/route" and self.intake:
            headers.setdefault("X-API-Key", INTAKE_KEY)
        elif self.role and not path.startswith("/auth/token"):
            headers.setdefault("Authorization", f"Bearer {self.token()}")
        return super().request(method, url, headers=headers, **kw)


@pytest.fixture()
def desk(trained):
    """Make a signed-in client: desk("analyst"), desk(None) for anonymous."""
    from complaint_intel.service.app import app

    return lambda role="supervisor", intake=True: DeskClient(app, role, intake)
