"""Calibration (ADR 009): it improves calibration on held-out data, the threshold rule behaves as specified
(target on a bootstrap lower bound, per-product floor, never at the edge of the search), and the threshold
reaches the service from config."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from complaint_intel.calibrate import ThresholdAtEdge, confidence_tradeoff, pick_threshold, split_by_date
from complaint_intel.eval.calibration import brier_score, calibration_report, expected_calibration_error, top_label
from complaint_intel.models.calibration import CalibratedRouter, ProbabilityCalibrator, choose_method

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["A", "B", "C", "D"]


def _overconfident(n: int, seed: int):
    """A model that is right about 77% of the time (70% plus lucky random guesses) but says ~0.95."""
    rng = np.random.default_rng(seed)
    y = rng.choice(CLASSES, size=n)
    pred = np.where(rng.random(n) < 0.7, y, rng.choice(CLASSES, size=n))
    proba = np.full((n, len(CLASSES)), 0.05 / 3)
    proba[np.arange(n), [CLASSES.index(p) for p in pred]] = 0.95
    proba += rng.normal(0, 0.01, proba.shape).clip(-0.004, 0.004)
    return proba / proba.sum(axis=1, keepdims=True), y.tolist()


def test_calibration_lowers_ece_and_brier_on_held_out_half():
    pa, ya = _overconfident(6000, 0)
    pb, yb = _overconfident(6000, 1)
    cal = ProbabilityCalibrator(CLASSES, choose_method(ya)[0]).fit(pa, ya)
    before, after = calibration_report(pb, CLASSES, yb), calibration_report(cal.transform(pb), CLASSES, yb)
    assert before["ece"] > 0.15  # says 0.95, right ~77%
    assert after["ece"] < 0.05 and after["brier"] < before["brier"]
    assert np.allclose(cal.transform(pb).sum(axis=1), 1)


def test_metrics_on_known_values():
    conf, correct = np.array([0.9, 0.9, 0.6, 0.6]), np.array([True, False, True, True])
    # bins: 0.9 -> accuracy 0.5 (gap 0.4); 0.6 -> accuracy 1.0 (gap 0.4)
    assert expected_calibration_error(conf, correct) == pytest.approx(0.4)
    proba = np.array([[1.0, 0.0], [0.5, 0.5]])
    assert brier_score(proba, ["x", "y"], ["x", "y"]) == pytest.approx((0 + 0.5) / 2)
    c, ok = top_label(proba, ["x", "y"], ["x", "x"])
    assert c.tolist() == [1.0, 0.5] and ok.tolist() == [True, True]


def test_method_choice_depends_only_on_calibration_data_size():
    assert choose_method(["A"] * 6000 + ["B"] * 200)[0] == "isotonic"
    assert choose_method(["A"] * 6000 + ["B"] * 20)[0] == "sigmoid"  # a product too small for isotonic
    assert choose_method(["A"] * 300 + ["B"] * 300)[0] == "sigmoid"


def test_calibrator_refuses_missing_products_and_keeps_column_order():
    with pytest.raises(ValueError, match="no complaints for"):
        ProbabilityCalibrator(CLASSES).fit(np.full((4, 4), 0.25), ["A", "A", "B", "B"])

    class Base:
        name, classes_ = "m", ["x", "y"]

    with pytest.raises(ValueError, match="disagree"):
        CalibratedRouter(Base(), ProbabilityCalibrator(["y", "x"]), "0.2")


def test_split_by_date_has_no_shared_day():
    days = pd.date_range("2025-01-01", periods=10).repeat(3)
    a, b = split_by_date(pd.DataFrame({"date_received": days, "x": range(30)}))
    assert a["date_received"].max() < b["date_received"].min() and len(a) + len(b) == 30


# ------------------------------------------------------------------ threshold rule

def _rows(spec):
    """spec: {threshold: (accuracy, n, {product: (n, accuracy)})} -> rows as confidence_tradeoff makes them."""
    rows = []
    for t, (acc, n, per) in sorted(spec.items()):
        rows.append({"min_confidence": t, "auto_route_share": n / 1000, "auto_route_accuracy": acc,
                     "auto_route_accuracy_low": acc - 0.005, "auto_routed": n,
                     "per_product": {p: {"n": k, "accuracy": a} for p, (k, a) in per.items()}})
    return rows


def test_picks_lowest_threshold_meeting_target_on_the_lower_bound():
    rows = _rows({0.3: (0.90, 900, {}), 0.5: (0.952, 700, {}), 0.6: (0.96, 600, {}), 0.9: (0.99, 100, {})})
    # 0.5 has mean 0.952 but lower bound 0.947 < 0.95, so it fails; 0.6 is the answer.
    chosen = pick_threshold(rows, target=0.95, floor=0.85, min_rows=50)
    assert chosen["min_confidence"] == 0.6 and chosen["met_target"]


def test_product_floor_binds_and_small_products_do_not_decide():
    rows = _rows({0.3: (0.90, 900, {}),
                  0.5: (0.97, 700, {"Big": (600, 0.99), "Weak": (100, 0.80)}),   # Weak below 85%: rejected
                  0.7: (0.98, 500, {"Big": (480, 0.99), "Weak": (20, 0.50)}),    # Weak too small to decide
                  0.9: (0.99, 100, {})})
    chosen = pick_threshold(rows, target=0.95, floor=0.85, min_rows=50)
    assert chosen["min_confidence"] == 0.7
    assert chosen["products_too_small_to_decide"] == ["Weak"] and chosen["products_below_floor"] == []


def test_threshold_at_either_end_of_the_search_is_refused():
    low = _rows({0.3: (0.99, 900, {}), 0.5: (0.99, 700, {}), 0.9: (0.99, 100, {})})
    with pytest.raises(ThresholdAtEdge, match="lowest value searched"):
        pick_threshold(low, target=0.95, floor=0.85, min_rows=50)
    high = _rows({0.3: (0.90, 900, {}), 0.5: (0.92, 700, {}), 0.9: (0.96, 100, {})})
    with pytest.raises(ThresholdAtEdge, match="highest value searched"):
        pick_threshold(high, target=0.95, floor=0.85, min_rows=50)


def test_unmet_target_is_reported_not_lowered():
    rows = _rows({0.3: (0.80, 900, {}), 0.5: (0.85, 700, {}), 0.9: (0.90, 100, {})})
    chosen = pick_threshold(rows, target=0.95, floor=0.85, min_rows=50)
    assert chosen["met_target"] is False and chosen["min_confidence"] == 0.9


def test_tradeoff_matches_the_routing_policy():
    """Auto-routed means confident AND unflagged, like decide(); accuracy is per product routed to."""
    y = ["A", "A", "B", "B"]
    pred = ["A", "B", "B", "B"]
    conf = np.array([0.9, 0.9, 0.9, 0.4])
    flags = [[], [], ["older_american"], []]
    [row] = confidence_tradeoff(y, pred, conf, flags, [0.5])
    assert row["auto_routed"] == 2 and row["auto_route_accuracy"] == 0.5
    assert row["per_product"] == {"A": {"n": 1, "accuracy": 1.0}, "B": {"n": 1, "accuracy": 0.0}}
    assert row["auto_route_accuracy_low"] <= row["auto_route_accuracy"]


@pytest.mark.skipif(not (ROOT / "artifacts" / "calibration" / "tfidf_tuning.json").exists(),
                    reason="needs make calibrate on the real data")
def test_real_threshold_is_inside_the_search_range():
    rep = json.loads((ROOT / "artifacts" / "calibration" / "tfidf_tuning.json").read_text())
    lo, hi = rep["search_range"]
    assert lo < rep["chosen"]["min_confidence"] < hi
    assert rep["tuning_half"]["after"]["ece"] < rep["tuning_half"]["before"]["ece"]


# ------------------------------------------------------------------ threshold from config

def test_threshold_loads_from_routing_policy_and_env_wins(tmp_path, monkeypatch):
    from complaint_intel import config

    monkeypatch.setenv("CI_ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.delenv("CI_MIN_CONFIDENCE", raising=False)
    assert config._min_confidence() == config.UNCALIBRATED_MIN_CONFIDENCE  # no policy: v0.1's 0.60
    (tmp_path / "routing_policy.json").write_text(json.dumps({"min_confidence": 0.83}))
    assert config._min_confidence() == 0.83
    assert config.RoutingConfig().min_confidence == 0.83
    monkeypatch.setenv("CI_MIN_CONFIDENCE", "0.7")
    assert config._min_confidence() == 0.7


def test_service_runs_the_calibrated_model_and_its_threshold(trained, tmp_path, monkeypatch):
    """With a routing policy, /route uses the calibrated v0.2 model and the policy's threshold."""
    from fastapi.testclient import TestClient

    from complaint_intel import config
    from complaint_intel.data.prepare import load_split
    from complaint_intel.models.tfidf import TfidfRouter
    from complaint_intel.risk.flags import RiskFlagger
    from complaint_intel.service import app as app_module

    base = TfidfRouter.load(config.PATHS.artifacts_dir / "router_tfidf.joblib")
    val = load_split("val")
    cal = ProbabilityCalibrator(base.classes_, "sigmoid").fit(base.predict_proba(val["text"].tolist()),
                                                               val["product"].tolist())
    CalibratedRouter(base, cal, "0.2").save(tmp_path / "models" / "v0.2" / "router.joblib")
    RiskFlagger.load(config.PATHS.artifacts_dir / "risk_flagger.joblib").save(tmp_path / "models" / "v0.2" / "risk_flagger.joblib")
    (tmp_path / "routing_policy.json").write_text(json.dumps({
        "model_version": "0.2", "router_path": "models/v0.2/router.joblib",
        "risk_flagger_path": "models/v0.2/risk_flagger.joblib", "min_confidence": 0.99, "calibration": "sigmoid"}))
    monkeypatch.setenv("CI_ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.delenv("CI_MIN_CONFIDENCE", raising=False)
    monkeypatch.setattr(app_module, "PATHS", config.Paths(artifacts_dir=tmp_path, audit_db=tmp_path / "a.sqlite"))
    app_module.get_services.cache_clear()
    try:
        client = TestClient(app_module.app)
        model = client.get("/model").json()
        assert model["version"] == "0.2" and model["routing_rules"]["min_confidence"] == 0.99
        assert model["calibration"]["method"] == "sigmoid"
        body = client.post("/route", json={"complaint_id": "CAL-1", "text": "My credit card was charged twice "
                                           "and the bank refuses to refund the duplicate charge."}).json()
        assert body["action"] == "human_review" and any("< 0.99" in r for r in body["reasons"])
        assert client.get(f"/audit/{body['decision_id']}").json()["model_version"] == "0.2"
    finally:
        app_module.get_services.cache_clear()
