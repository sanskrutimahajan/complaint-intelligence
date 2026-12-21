"""Calibrate the router's confidence and re-tune the routing policy for it: model v0.2 (ADR 009).

No data is used twice:
  validation, first half by date  -> fit the calibration map (the model itself is not refit)
  validation, second half by date -> measure calibration; re-tune risk thresholds and the confidence threshold
  test                            -> scored once at the end, everything fixed

Choosing a threshold for a calibrated model is a design change (what the number means has changed),
not tuning on test: the test set plays no part in any choice.

Usage:
    python -m complaint_intel.calibrate                 # TF-IDF (needs make train)
    python -m complaint_intel.calibrate --kind encoder  # from Colab's saved probabilities (see finetune/score_sample.py)
    python -m complaint_intel.calibrate --kind lora
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from complaint_intel.config import PATHS, RISK, ROUTING, UNCALIBRATED_MIN_CONFIDENCE, routing_policy_path
from complaint_intel.data.prepare import load_split
from complaint_intel.eval.calibration import calibration_report, reliability_chart, threshold_chart
from complaint_intel.eval.metrics import auto_route_metrics, latency_ms, metrics_by_group, risk_metrics, routing_metrics
from complaint_intel.eval.risk_tradeoff import tradeoff_report
from complaint_intel.models.calibration import CalibratedRouter, ProbabilityCalibrator, choose_method
from complaint_intel.risk.flags import RiskFlagger

VERSION = "0.2"
OUT_DIR = PATHS.artifacts_dir / "calibration"
THRESHOLD_GRID = np.round(np.arange(0.30, 0.991, 0.01), 2)


def split_by_date(val: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two halves by date, at a day boundary so no day is in both. First half calibrates, second tunes."""
    days = pd.to_datetime(val["date_received"]).dt.normalize()
    cutoff = days.sort_values().iloc[len(days) // 2]
    a, b = val[days < cutoff], val[days >= cutoff]
    if a.empty or b.empty:  # tiny data (tests): fall back to a positional split
        a, b = val.iloc[: len(val) // 2], val.iloc[len(val) // 2:]
    return a.reset_index(drop=True), b.reset_index(drop=True)


class ThresholdAtEdge(ValueError):
    """The rule picked the first or last threshold searched: the rule is set up wrong, not 'no check needed'."""


def _accuracy_lower_bound(correct: np.ndarray, samples: int, seed: int = 0) -> float:
    """Lower end of a bootstrap 95% interval for the share correct. Resampling n complaints with
    replacement and averaging 0/1 outcomes is a binomial draw, so it is sampled directly."""
    n = len(correct)
    if n == 0:
        return 0.0
    draws = np.random.default_rng(seed).binomial(n, correct.mean(), size=samples) / n
    return float(np.percentile(draws, 2.5))


def confidence_tradeoff(y_true, pred, conf, flags, grid=THRESHOLD_GRID) -> list[dict]:
    """For each threshold: share auto-routed, its accuracy (with bootstrap lower bound) and accuracy per product.

    Per product means per product the complaint was routed TO: what the receiving team sees.
    The auto-route decision is the same as ``decide()``: confident and no risk flag.
    """
    y_true, pred, conf = np.asarray(y_true), np.asarray(pred), np.asarray(conf)
    flagged = np.asarray([len(f) > 0 for f in flags], dtype=bool)
    rows = []
    for t in grid:
        auto = (conf >= t) & ~flagged
        correct = y_true[auto] == pred[auto]
        per_product = {}
        for prod in sorted(set(pred[auto])):
            m = pred[auto] == prod
            per_product[str(prod)] = {"n": int(m.sum()), "accuracy": float(correct[m].mean())}
        rows.append({
            "min_confidence": float(t),
            "auto_route_share": float(auto.mean()),
            "auto_route_accuracy": float(correct.mean()) if auto.any() else 0.0,
            "auto_route_accuracy_low": _accuracy_lower_bound(correct, ROUTING.bootstrap_samples),
            "auto_routed": int(auto.sum()),
            "review_share": float(1 - auto.mean()),
            "review_reasons": {"low_confidence_only": float(((conf < t) & ~flagged).mean()),
                               "risk_flag_only": float(((conf >= t) & flagged).mean()),
                               "both": float(((conf < t) & flagged).mean())},
            "per_product": per_product,
        })
    return rows


def _check(row: dict, target: float, floor: float, min_rows: int) -> dict:
    deciding = {p: v for p, v in row["per_product"].items() if v["n"] >= min_rows}
    below = sorted(p for p, v in deciding.items() if v["accuracy"] < floor)
    return {"overall_ok": row["auto_route_accuracy_low"] >= target and row["auto_routed"] > 0,
            "products_below_floor": below,
            "products_too_small_to_decide": sorted(p for p, v in row["per_product"].items() if v["n"] < min_rows)}


def pick_threshold(rows: list[dict], target: float | None = None, floor: float | None = None,
                   min_rows: int | None = None) -> dict:
    """Lowest threshold meeting the accuracy target (bootstrap lower bound) and the per-product floor.

    Raises ``ThresholdAtEdge`` if that is the first or last value searched, and returns
    ``met_target: False`` (and the highest threshold) if no value meets the rule: the target is kept
    and the review volume reported, never lowered to make the numbers look better.
    """
    target = ROUTING.target_auto_route_accuracy if target is None else target
    floor = ROUTING.min_product_accuracy if floor is None else floor
    min_rows = ROUTING.min_product_rows if min_rows is None else min_rows
    checked = [(r, _check(r, target, floor, min_rows)) for r in rows]
    ok = [(i, r, c) for i, (r, c) in enumerate(checked) if c["overall_ok"] and not c["products_below_floor"]]
    if not ok:
        r, c = checked[-1]
        return {**r, **c, "met_target": False}
    i, r, c = ok[0]
    if i == 0 or i == len(rows) - 1:
        raise ThresholdAtEdge(
            f"The threshold rule picked {r['min_confidence']}, the {'lowest' if i == 0 else 'highest'} value searched "
            f"({rows[0]['min_confidence']}-{rows[-1]['min_confidence']}). The rule or the search range is set up "
            "wrong; fix that rather than ship this threshold.")
    return {**r, **c, "met_target": True}


def _top(proba: np.ndarray, classes) -> tuple[list[str], np.ndarray]:
    return [classes[i] for i in proba.argmax(axis=1)], proba.max(axis=1)


def calibrate_and_tune(classes, proba_a, y_a, proba_b, y_b, flags_b) -> dict:
    """Fit the calibrator on half A; on half B report before/after and pick the confidence threshold."""
    method, why = choose_method(y_a)
    calibrator = ProbabilityCalibrator(classes, method).fit(proba_a, y_a)
    cal_b = calibrator.transform(proba_b)
    before, after = calibration_report(proba_b, classes, y_b), calibration_report(cal_b, classes, y_b)
    pred_b, conf_b = _top(cal_b, classes)
    rows = confidence_tradeoff(y_b, pred_b, conf_b, flags_b)
    chosen = pick_threshold(rows)
    raw_pred, raw_conf = _top(proba_b, classes)
    v01 = auto_route_metrics(y_b, raw_pred, raw_conf, flags_b, UNCALIBRATED_MIN_CONFIDENCE)
    return {
        "calibrator": calibrator,
        "report": {
            "method": method, "method_reason": why,
            "rows": {"calibration_half": len(y_a), "tuning_half": len(y_b)},
            "tuning_half": {"before": before, "after": after},
            "threshold_rule": (f"lowest threshold where auto-routed complaints are >= "
                               f"{ROUTING.target_auto_route_accuracy:.0%} right (lower end of a bootstrap 95% interval) "
                               f"and every product with >= {ROUTING.min_product_rows} auto-routed complaints is >= "
                               f"{ROUTING.min_product_accuracy:.0%} right, on the tuning half"),
            "targets": {"auto_route_accuracy": ROUTING.target_auto_route_accuracy,
                        "min_product_accuracy": ROUTING.min_product_accuracy, "min_product_rows": ROUTING.min_product_rows},
            "search_range": [float(THRESHOLD_GRID[0]), float(THRESHOLD_GRID[-1])],
            "threshold_tradeoff": rows,
            "chosen": chosen,
            "v01_policy_on_tuning_half": {"min_confidence": UNCALIBRATED_MIN_CONFIDENCE,
                                          **{k: v01[k] for k in ("auto_route_share", "auto_route_accuracy", "review_share")}},
        },
    }


def calibrate_tfidf() -> dict:
    from complaint_intel.models.tfidf import TfidfRouter
    from complaint_intel.train import RISK_PATH, ROUTER_PATH

    router, flagger = TfidfRouter.load(ROUTER_PATH), RiskFlagger.load(RISK_PATH)
    val, test = load_split("val"), load_split("test")
    a, b = split_by_date(val)
    risk_cols = {f: f"risk_{f}" for f in RISK.flags}

    # Risk thresholds re-tuned on the tuning half only (the calibration half is spent on calibration).
    thresholds = flagger.tune_thresholds(b["text"], {f: b[c] for f, c in risk_cols.items()}, RISK.target_recall)
    flags_b = flagger.flag(b["text"].tolist())

    out = calibrate_and_tune(router.classes_, router.predict_proba(a["text"].tolist()), a["product"].tolist(),
                             router.predict_proba(b["text"].tolist()), b["product"].tolist(), flags_b)
    rep, threshold = out["report"], out["report"]["chosen"]["min_confidence"]
    calibrated = CalibratedRouter(router, out["calibrator"], VERSION,
                                  info={"calibrated_on": "validation, first half by date"})
    rep["risk_thresholds"] = dict(thresholds)
    rep["risk_tradeoff_tuning_half"] = tradeoff_report(calibrated, flagger, b, threshold)
    rep["dates"] = {"calibration_half": [str(a["date_received"].min())[:10], str(a["date_received"].max())[:10]],
                    "tuning_half": [str(b["date_received"].min())[:10], str(b["date_received"].max())[:10]]}

    # Test set, once, with everything fixed. The raw probabilities give the "before" numbers from the same pass.
    texts = test["text"].tolist()
    raw = router.predict_proba(texts)
    cal = out["calibrator"].transform(raw)
    y_pred, conf = _top(cal, router.classes_)
    scores, flags = flagger.score(texts), flagger.flag(texts)
    metrics = {
        "model": router.name, "version": VERSION, "params": calibrated.params,
        "rows": {"calibration_half": len(a), "tuning_half": len(b), "test": len(test)},
        "routing": routing_metrics(test["product"], y_pred, router.classes_),
        "auto_route": auto_route_metrics(test["product"], y_pred, conf, flags, threshold),
        "calibration": {"before": calibration_report(raw, router.classes_, test["product"]),
                        "after": calibration_report(cal, router.classes_, test["product"])},
        "auto_route_by_product": confidence_tradeoff(test["product"], y_pred, conf, flags, [threshold])[0]["per_product"],
        "by_channel": metrics_by_group(test["product"], y_pred, test["channel"], router.classes_)
        if "channel" in test.columns else {},
        "latency": latency_ms(calibrated.predict_proba, texts),
        "cost_per_1k_usd": 0.0,
        "risk": {f: {**risk_metrics(test[c], [int(f in fl) for fl in flags], scores[f]),
                     "target_recall": RISK.target_recall[f], "threshold": thresholds.get(f)}
                 for f, c in risk_cols.items() if f in flagger.models},
    }
    _save("tfidf", rep, metrics, test_reports=metrics["calibration"])
    model_dir = PATHS.artifacts_dir / "models" / f"v{VERSION}"
    calibrated.save(model_dir / "router.joblib")
    flagger.save(model_dir / "risk_flagger.joblib")
    policy = {"model_version": VERSION, "model": router.name, "router_path": f"models/v{VERSION}/router.joblib",
              "risk_flagger_path": f"models/v{VERSION}/risk_flagger.joblib", "min_confidence": threshold,
              "risk_thresholds": dict(thresholds), "target_recall": dict(RISK.target_recall),
              "calibration": rep["method"], "threshold_rule": rep["threshold_rule"]}
    routing_policy_path().write_text(json.dumps(policy, indent=2))
    return metrics


def calibrate_colab(kind: str) -> dict:
    """Encoder / LoRA: calibrate from the probabilities Colab saved (finetune/score_sample.py --calibration).

    Colab scores two date-split validation samples (``calib.parquet`` in the bundle) and the shared test
    sample, saving full probability matrices by complaint ID; text and labels are looked up here.
    """
    import joblib

    from complaint_intel.models.prompting import SAMPLE_PATH

    model_dir = PATHS.artifacts_dir / kind
    val_path, scores_path = model_dir / "colab_val_proba.npz", model_dir / "colab_scores.json"
    if not val_path.exists() or not scores_path.exists():
        raise SystemExit(f"Missing {val_path.name} or {scores_path.name} in {model_dir}. Run score_sample.py in Colab "
                         "with --calibration (see notebooks/train_encoder.ipynb) and unzip the result there.")
    z = np.load(val_path, allow_pickle=False)
    classes = [str(c) for c in z["labels"]]
    val = load_split("val").set_index(load_split("val")["complaint_id"].astype(str))
    a, b = val.loc[[str(i) for i in z["ids_a"]]], val.loc[[str(i) for i in z["ids_b"]]]
    flagger = RiskFlagger.load(PATHS.artifacts_dir / "models" / f"v{VERSION}" / "risk_flagger.joblib")
    out = calibrate_and_tune(classes, z["proba_a"], a["product"].tolist(), z["proba_b"], b["product"].tolist(),
                             flagger.flag(b["text"].tolist()))
    rep, threshold = out["report"], out["report"]["chosen"]["min_confidence"]

    s = json.loads(scores_path.read_text())
    if "proba" not in s:
        raise SystemExit("colab_scores.json has no probability matrix: re-run the updated score_sample.py in Colab.")
    sample = pd.read_parquet(SAMPLE_PATH)
    sample = sample.set_index(sample["complaint_id"].astype(str)).loc[s["complaint_id"]]
    raw = np.asarray(s["proba"], dtype=float)
    cal = out["calibrator"].transform(raw)
    y_true = sample["product"].tolist()
    y_pred, conf = _top(cal, classes)
    metrics = {"model": kind, "version": VERSION,
               "rows": {"calibration_half": len(a), "tuning_half": len(b), "test_sample": len(y_true)},
               "routing": routing_metrics(y_true, y_pred, classes),
               "auto_route": auto_route_metrics(y_true, y_pred, conf, flagger.flag(sample["text"].tolist()), threshold),
               "calibration": {"before": calibration_report(raw, classes, y_true),
                               "after": calibration_report(cal, classes, y_true)}}
    joblib.dump(out["calibrator"], model_dir / "calibrator.joblib")
    _save(kind, rep, metrics, test_reports=metrics["calibration"])
    return metrics


def _save(kind: str, rep: dict, metrics: dict, test_reports: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{kind}_tuning.json").write_text(json.dumps(rep, indent=2))
    (PATHS.artifacts_dir / f"metrics_{kind}_v{VERSION}.json").write_text(json.dumps(metrics, indent=2))
    reliability_chart({"Before (raw scores)": rep["tuning_half"]["before"], "After calibration": rep["tuning_half"]["after"]},
                      OUT_DIR / f"{kind}_reliability_validation.png",
                      f"{kind}: validation, second half ({rep['rows']['tuning_half']:,} complaints)")
    threshold_chart(rep, OUT_DIR / f"{kind}_threshold_tradeoff.png")
    reliability_chart({"Before (raw scores)": test_reports["before"], "After calibration": test_reports["after"]},
                      OUT_DIR / f"{kind}_reliability_test.png", f"{kind}: test set, scored once")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["tfidf", "encoder", "lora"], default="tfidf")
    args = ap.parse_args()
    m = calibrate_tfidf() if args.kind == "tfidf" else calibrate_colab(args.kind)
    rep = json.loads((OUT_DIR / f"{args.kind}_tuning.json").read_text())
    b, c, ar = rep["tuning_half"], m["calibration"], m["auto_route"]
    print(f"{args.kind} v{VERSION}: {rep['method']} ({rep['method_reason']})")
    print(f"  validation half 2: ECE {b['before']['ece']:.3f} -> {b['after']['ece']:.3f}, "
          f"Brier {b['before']['brier']:.3f} -> {b['after']['brier']:.3f}")
    ch = rep["chosen"]
    print(f"  threshold {ch['min_confidence']:.2f} (met: {ch['met_target']}): validation half 2 auto-routed "
          f"{ch['auto_route_share']:.1%} at {ch['auto_route_accuracy']:.3f} (lower bound {ch['auto_route_accuracy_low']:.3f}); "
          f"too small to decide: {ch['products_too_small_to_decide']}")
    print(f"  test: ECE {c['before']['ece']:.3f} -> {c['after']['ece']:.3f}, Brier {c['before']['brier']:.3f} -> "
          f"{c['after']['brier']:.3f}, macro-F1 {m['routing']['macro_f1']:.3f}, auto-routed {ar['auto_route_share']:.1%} "
          f"at accuracy {ar['auto_route_accuracy']:.3f}, review {ar['review_share']:.1%}")


if __name__ == "__main__":
    main()
