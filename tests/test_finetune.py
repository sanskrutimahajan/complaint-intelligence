import pandas as pd
import pytest

from complaint_intel.finetune.data import balanced_sample


def test_balanced_sample_caps_each_product_and_keeps_small_ones():
    df = pd.DataFrame({"product": ["A"] * 50 + ["B"] * 5, "text": [f"t{i}" for i in range(55)]})
    out = balanced_sample(df, cap=10, seed=0)
    assert out["product"].value_counts().to_dict() == {"A": 10, "B": 5}


def test_balanced_sample_is_reproducible():
    df = pd.DataFrame({"product": ["A"] * 50, "text": [f"t{i}" for i in range(50)]})
    assert balanced_sample(df, cap=10, seed=3).equals(balanced_sample(df, cap=10, seed=3))


def test_encoder_needs_a_trained_model(tmp_path):
    pytest.importorskip("transformers")  # optional dependency: skipped in CI
    from complaint_intel.models.encoder import EncoderRouter

    with pytest.raises(FileNotFoundError):
        EncoderRouter.load(tmp_path)
    with pytest.raises(NotImplementedError):
        EncoderRouter().fit(["x"], ["y"])


def test_lora_needs_a_trained_adapter(tmp_path):
    pytest.importorskip("peft")  # optional dependency: skipped in CI
    from complaint_intel.models.lora import LoraRouter

    with pytest.raises(FileNotFoundError):
        LoraRouter.load(tmp_path)
    with pytest.raises(NotImplementedError):
        LoraRouter().fit(["x"], ["y"])


def test_bundle_scripts_are_standalone():
    """The Colab scripts must not import the project package: Colab only has the bundle."""
    import re
    from pathlib import Path

    from complaint_intel.finetune.data import SCRIPTS

    assert "score_sample.py" in SCRIPTS
    for name in SCRIPTS:
        src = (Path(__file__).resolve().parents[1] / "src/complaint_intel/finetune" / name).read_text()
        assert not re.search(r"^\s*(import|from)\s+complaint_intel", src, re.M), name


def test_score_from_colab_reports_gpu_and_cpu_rows(tmp_path, monkeypatch):
    """GPU predictions give quality; CPU latency is timed locally; both views share the same macro-F1."""
    import numpy as np
    import pandas as pd

    from complaint_intel.eval import score_model

    from complaint_intel import config

    monkeypatch.setattr(config, "PATHS", config.Paths(artifacts_dir=tmp_path))

    class FakeRouter:
        classes_ = ["A", "B"]

        def predict_proba(self, texts):
            return np.tile([0.7, 0.3], (len(texts), 1))

    df = pd.DataFrame({"complaint_id": ["1", "2", "3"], "text": ["x", "y", "z"], "product": ["A", "B", "A"]})
    scores = {"complaint_id": ["3", "2", "1"], "y_pred": ["A", "A", "A"], "labels": ["A", "B"],
              "latency": {"p50_ms": 3.0, "p95_ms": 5.0, "n_timed": 3}, "measured_on": "Tesla T4"}
    out = score_model.score_from_colab(FakeRouter(), df, scores, latency_n=3, save_as="fake")
    assert out["sample"]["routing"]["accuracy"] == out["sample_gpu"]["routing"]["accuracy"] == 2 / 3
    assert out["sample_gpu"]["latency"]["measured_on"] == "Tesla T4"
    assert "CPU" in out["sample"]["latency"]["measured_on"]
    assert (tmp_path / "predictions" / "fake.parquet").exists()

    with pytest.raises(ValueError, match="different test sample"):
        score_model.score_from_colab(FakeRouter(), df, {**scores, "complaint_id": ["9", "2", "1"]}, 3, "fake")
