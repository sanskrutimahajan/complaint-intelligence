import numpy as np

from complaint_intel.models.base import predict
from complaint_intel.models.tfidf import TfidfRouter


def test_tfidf_router_outputs_probabilities():
    texts = ["card charged twice"] * 5 + ["mortgage escrow payment"] * 5
    labels = ["Credit card"] * 5 + ["Mortgage"] * 5
    m = TfidfRouter(max_features=100).fit(texts * 2, labels * 2)
    proba = m.predict_proba(["my card was charged twice"])
    assert proba.shape == (1, 2) and np.isclose(proba.sum(), 1.0)
    preds, conf = predict(m, ["escrow payment on my mortgage"])
    assert preds == ["Mortgage"] and 0 <= conf[0] <= 1


def test_training_metrics_are_complete(trained):
    for key in ("routing", "auto_route", "latency", "risk", "cost_per_1k_usd"):
        assert key in trained
    assert 0 <= trained["routing"]["macro_f1"] <= 1


def test_auto_route_share_excludes_risk_flagged():
    from complaint_intel.eval.metrics import auto_route_metrics

    m = auto_route_metrics(
        y_true=["A", "A", "B", "B"], y_pred=["A", "A", "B", "A"],
        confidence=np.array([0.9, 0.9, 0.3, 0.9]),
        risk_flags=[[], ["servicemember"], [], []],
        min_confidence=0.6,
    )
    # Only rows 0 and 3 are confident and unflagged; row 3 is wrong.
    assert m["auto_route_share"] == 0.5 and m["auto_route_accuracy"] == 0.5
    assert m["review_reasons"] == {"low_confidence_only": 0.25, "risk_flag_only": 0.25, "both": 0.0}


def test_per_flag_recall_targets_load_from_config():
    from complaint_intel.config import RISK

    assert RISK.target_recall == {"older_american": 0.80, "servicemember": 0.60}
    assert set(RISK.target_recall) == set(RISK.flags)


def test_per_flag_target_can_be_overridden_by_env():
    import os
    import subprocess
    import sys

    env = {**os.environ, "CI_TARGET_RECALL_SERVICEMEMBER": "0.7"}
    out = subprocess.run([sys.executable, "-c", "from complaint_intel.config import RISK; print(RISK.target_recall)"],
                         env=env, capture_output=True, text=True, check=True).stdout
    assert "'servicemember': 0.7" in out and "'older_american': 0.8" in out


def test_thresholds_are_tuned_per_flag_target():
    from complaint_intel.risk.flags import RiskFlagger

    rng = np.random.default_rng(0)
    texts = [f"text {i}" for i in range(200)]
    y = (rng.random(200) < 0.3).astype(int)
    flagger = RiskFlagger(flags=["a", "b"])
    scores = np.where(y == 1, rng.uniform(0.3, 1.0, 200), rng.uniform(0.0, 0.7, 200))

    class Fixed:  # stands in for a fitted pipeline with known scores
        def predict_proba(self, _):
            return np.column_stack([1 - scores, scores])

    flagger.models = {"a": Fixed(), "b": Fixed()}
    th = flagger.tune_thresholds(texts, {"a": y, "b": y}, {"a": 0.9, "b": 0.5})
    assert th["a"] < th["b"]  # a higher recall target needs a lower threshold
    for f, target in (("a", 0.9), ("b", 0.5)):
        assert ((scores >= th[f]) & (y == 1)).sum() / y.sum() >= target
