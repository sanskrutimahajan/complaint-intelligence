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
    from pathlib import Path

    for name in ("train_encoder.py", "train_lora.py"):
        src = (Path(__file__).resolve().parents[1] / "src/complaint_intel/finetune" / name).read_text()
        assert "complaint_intel" not in src, name
