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
