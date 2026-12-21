"""compare.py on synthetic artifacts: pending rows, budget, significance rule."""
import json

import numpy as np
import pandas as pd
import pytest

from complaint_intel.eval import compare
from complaint_intel.eval.metrics import routing_metrics

LABELS = ["A", "B", "C"]


def _write(tmp, key, fname, y, pred, section=None, **extra):
    m = {"n": len(y), "routing": routing_metrics(y, pred, LABELS), "latency": {"p50_ms": 1.0, "p95_ms": 2.0},
         "cost_per_1k_usd": 0.0, "unparseable_rate": 0.0, **extra}
    (tmp / fname).write_text(json.dumps({section: m} if section else m))
    (tmp / "predictions").mkdir(exist_ok=True)
    pd.DataFrame({"complaint_id": [str(i) for i in range(len(y))], "y_true": y, "y_pred": pred}).to_parquet(
        tmp / "predictions" / f"{key}.parquet")


def _data(n=600, acc_base=0.7, acc_other=0.7, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.choice(LABELS, n)
    def noisy(acc):
        wrong = rng.random(n) > acc
        return np.where(wrong, rng.choice(LABELS, n), y)
    return list(y), list(noisy(acc_base)), list(noisy(acc_other))


def test_pending_rows_are_kept(tmp_path):
    y, base, _ = _data()
    _write(tmp_path, "tfidf", "metrics_tfidf_sample.json", y, base)
    out = compare.run(tmp_path, plots=False)
    rows = {r["key"]: r for r in out["report"]["rows"]}
    assert rows["tfidf"]["status"] == "done" and rows["encoder"]["status"] == "pending"
    assert len(rows) == len(compare.MODELS)
    assert out["report"]["decision"]["model"] == "tfidf"
    assert "pending" in out["markdown"]
    lo, hi = rows["tfidf"]["f1_ci"]
    assert lo <= rows["tfidf"]["macro_f1"] <= hi


def test_significantly_better_model_wins(tmp_path):
    y, base, enc = _data(acc_base=0.6, acc_other=0.95)
    _write(tmp_path, "tfidf", "metrics_tfidf_sample.json", y, base)
    _write(tmp_path, "encoder", "metrics_encoder.json", y, enc, section="sample")
    d = compare.run(tmp_path, plots=False)["report"]["decision"]
    assert d["model"] == "encoder" and d["vs_baseline"]["significant"]


def test_insignificant_lead_keeps_simpler_model(tmp_path):
    y, base, _ = _data(acc_base=0.8)
    enc = list(base)
    enc[0] = y[0]  # one extra correct answer: higher F1 but not a real difference
    _write(tmp_path, "tfidf", "metrics_tfidf_sample.json", y, base)
    _write(tmp_path, "encoder", "metrics_encoder.json", y, enc, section="sample")
    d = compare.run(tmp_path, plots=False)["report"]["decision"]
    assert d["model"] == "tfidf" and not d["vs_baseline"]["significant"]


def test_over_budget_model_cannot_win(tmp_path):
    y, base, good = _data(acc_base=0.6, acc_other=0.95)
    _write(tmp_path, "tfidf", "metrics_tfidf_sample.json", y, base)
    _write(tmp_path, "prompt_gemini_few", "metrics_prompt_gemini_few.json", y, good,
           latency={"p50_ms": 900.0, "p95_ms": 1500.0}, estimated_paid_cost_per_1k_usd=0.2)
    out = compare.run(tmp_path, plots=False)
    rows = {r["key"]: r for r in out["report"]["rows"]}
    assert not rows["prompt_gemini_few"]["eligible"] and "p95" in rows["prompt_gemini_few"]["why_not"]
    assert out["report"]["decision"]["model"] == "tfidf"


def test_paid_tier_cost_is_what_the_budget_uses(tmp_path):
    y, base, _ = _data()
    _write(tmp_path, "tfidf", "metrics_tfidf_sample.json", y, base, estimated_paid_cost_per_1k_usd=5.0)
    rows = {r["key"]: r for r in compare.run(tmp_path, plots=False)["report"]["rows"]}
    assert not rows["tfidf"]["eligible"] and "$5.00" in rows["tfidf"]["why_not"]


def test_confusion_plot_written(tmp_path):
    pytest.importorskip("matplotlib")
    y, base, _ = _data(n=60)
    _write(tmp_path, "tfidf", "metrics_tfidf_sample.json", y, base)
    compare.run(tmp_path, plots=True)
    assert (tmp_path / "confusion" / "tfidf.png").stat().st_size > 0


def test_subset_model_gets_its_own_table_on_the_same_complaints(tmp_path):
    """A model scored on 200 of 600 complaints is kept out of the main table and selection, and every other
    model is re-scored on exactly those 200 complaints, with wider intervals."""
    y, base, other = _data(n=600, acc_base=0.7, acc_other=0.9)
    _write(tmp_path, "tfidf", "metrics_tfidf_sample.json", y, base)
    _write(tmp_path, "prompt_ollama_few", "metrics_prompt_ollama_few.json", y, other)
    _write(tmp_path, "prompt_gemini_zero", "metrics_prompt_gemini_zero.json", y[:200], other[:200])
    out = compare.run(tmp_path, plots=False)
    rows = {r["key"]: r for r in out["report"]["rows"]}
    assert rows["prompt_gemini_zero"]["status"] == "subset" and not rows["prompt_gemini_zero"]["eligible"]
    assert out["report"]["decision"]["model"] != "prompt_gemini_zero"

    main_table, _, subset_part = out["markdown"].partition("200-complaint subset")
    assert "Gemini 3.5 Flash-Lite, zero-shot" not in main_table  # never mixed into the main table
    assert "Gemini 3.5 Flash-Lite, zero-shot (200-complaint subset)" in subset_part

    (sub,) = out["report"]["subsets"]
    assert sub["n"] == 200
    by_key = {e["key"]: e for e in sub["rows"]}
    assert set(by_key) == {"prompt_gemini_zero", "tfidf", "prompt_ollama_few"}
    assert by_key["prompt_gemini_zero"]["vs_subset_model"] is None
    assert by_key["tfidf"]["vs_subset_model"]["n"] == 200  # paired on the same complaints
    # Same complaints, same predictions: identical F1 for the model whose 200 answers equal its first 200.
    assert by_key["prompt_ollama_few"]["macro_f1"] == pytest.approx(by_key["prompt_gemini_zero"]["macro_f1"])
    # Fewer complaints, wider interval than the same model on the full sample.
    full_ci = rows["tfidf"]["f1_ci"]
    sub_ci = by_key["tfidf"]["f1_ci"]
    assert sub_ci[1] - sub_ci[0] > full_ci[1] - full_ci[0]
