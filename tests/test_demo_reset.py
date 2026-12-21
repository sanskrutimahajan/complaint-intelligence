"""make demo-reset: clears demo data, keeps accounts, and refuses outside demo mode."""
import importlib.util
import sqlite3
import pytest

from complaint_intel.config import ROOT


def _module():
    spec = importlib.util.spec_from_file_location("demo_reset", ROOT / "scripts" / "demo_reset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reset_clears_demo_data_and_keeps_accounts(desk, tmp_path):
    """On a copy of the service's database (other tests share the real one)."""
    import shutil

    from complaint_intel.config import PATHS

    c = desk("supervisor")
    assert c.post("/route", json={"complaint_id": "R1", "text": "My mortgage servicer lost my payment twice."}).status_code == 200
    assert c.get("/queue").status_code == 200  # signs in: a session and access-log rows to clear
    db = tmp_path / "audit.sqlite"
    shutil.copy(PATHS.audit_db, db)
    users_before = sqlite3.connect(db).execute("SELECT COUNT(*) FROM users").fetchone()[0]
    counts = _module().reset(db)
    assert counts["complaints"] >= 1 and counts["decisions"] >= 1 and counts["sessions"] >= 1 and counts["access_log"] >= 1
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == users_before >= 3  # accounts kept
    for t in ("complaints", "decisions", "reviews", "sessions", "login_failures", "access_log"):
        assert conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] == 0, t


def test_reset_of_a_missing_database_does_nothing(tmp_path):
    assert _module().reset(tmp_path / "none.sqlite") == {}


def test_refuses_without_demo_mode(monkeypatch):
    from complaint_intel import config

    from dataclasses import replace

    monkeypatch.setattr(config, "AUTH", replace(config.AUTH, demo_mode=False))
    with pytest.raises(SystemExit, match="DEMO_MODE=1"):
        _module().main()
