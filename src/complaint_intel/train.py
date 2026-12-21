"""Train the baseline router and risk flagger, evaluate on the newest complaints, log to MLflow.

This is v0.1: the raw, uncalibrated model at the original 0.60 threshold. ``make calibrate``
(complaint_intel.calibrate) builds v0.2 on top of it; re-run it after re-training.

Order matters: models are fit on train, thresholds and the trade-off report use validation only,
and the test set is scored last.

Usage:
    python -m complaint_intel.train                  # fit everything (~35 min on the full data)
    python -m complaint_intel.train --reuse-models   # keep saved models; re-tune thresholds and re-evaluate
    python -m complaint_intel.train --no-mlflow
"""
from __future__ import annotations

import argparse
import json
import os

from complaint_intel.config import PATHS, RISK, UNCALIBRATED_MIN_CONFIDENCE
from complaint_intel.data.prepare import load_split
from complaint_intel.eval.metrics import auto_route_metrics, latency_ms, risk_metrics, routing_metrics
from complaint_intel.eval.risk_tradeoff import tradeoff_report
from complaint_intel.models.base import predict
from complaint_intel.models.tfidf import TfidfRouter
from complaint_intel.risk.flags import RiskFlagger

ROUTER_PATH = PATHS.artifacts_dir / "router_tfidf.joblib"
RISK_PATH = PATHS.artifacts_dir / "risk_flagger.joblib"
METRICS_PATH = PATHS.artifacts_dir / "metrics_tfidf.json"
TRADEOFF_PATH = PATHS.artifacts_dir / "risk_tradeoff_val.json"


def train_and_evaluate(reuse_models: bool = False) -> dict:
    train, val, test = (load_split(s) for s in ("train", "val", "test"))
    risk_cols = {f: f"risk_{f}" for f in RISK.flags}

    # 1. Fit on train (or load the saved models).
    if reuse_models:
        router, flagger = TfidfRouter.load(ROUTER_PATH), RiskFlagger.load(RISK_PATH)
    else:
        router = TfidfRouter().fit(train["text"], train["product"])
        flagger = RiskFlagger().fit(train["text"], {f: train[c] for f, c in risk_cols.items()})

    # 2. Validation only: per-flag thresholds and the trade-off report.
    thresholds = flagger.tune_thresholds(val["text"], {f: val[c] for f, c in risk_cols.items()}, RISK.target_recall)
    TRADEOFF_PATH.write_text(json.dumps(tradeoff_report(router, flagger, val, UNCALIBRATED_MIN_CONFIDENCE), indent=2))

    # 3. Test set, scored once with everything fixed.
    texts = test["text"].tolist()
    y_pred, conf = predict(router, texts)
    scores = flagger.score(texts)
    flags = flagger.flag(texts)

    metrics = {
        "model": router.name,
        "params": router.params,
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "routing": routing_metrics(test["product"], y_pred, router.classes_),
        "auto_route": auto_route_metrics(test["product"], y_pred, conf, flags, UNCALIBRATED_MIN_CONFIDENCE),
        "latency": latency_ms(router.predict_proba, texts),
        "cost_per_1k_usd": 0.0,  # runs locally on CPU
        "risk": {
            f: {
                **risk_metrics(test[c], [int(f in fl) for fl in flags], scores[f]),
                "target_recall": RISK.target_recall[f],
                "threshold": thresholds.get(f),
            }
            for f, c in risk_cols.items()
            if f in flagger.models
        },
    }
    router.save(ROUTER_PATH)
    flagger.save(RISK_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


def log_to_mlflow(metrics: dict) -> None:
    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{PATHS.artifacts_dir / 'mlflow.db'}"))
    mlflow.set_experiment("complaint-routing")
    with mlflow.start_run(run_name=metrics["model"]):
        mlflow.log_params({**metrics["params"], "min_confidence": UNCALIBRATED_MIN_CONFIDENCE,
                           **{f"target_recall_{f}": t for f, t in RISK.target_recall.items()}})
        ar = metrics["auto_route"]
        mlflow.log_metrics(
            {
                "macro_f1": metrics["routing"]["macro_f1"],
                "accuracy": metrics["routing"]["accuracy"],
                "auto_route_share": ar["auto_route_share"],
                "auto_route_accuracy": ar["auto_route_accuracy"],
                "auto_route_macro_f1": ar["auto_route_macro_f1"],
                "review_share": ar["review_share"],
                "p50_ms": metrics["latency"]["p50_ms"],
                "p95_ms": metrics["latency"]["p95_ms"],
                "cost_per_1k_usd": metrics["cost_per_1k_usd"],
                **{f"risk_{f}_{k}": m[k] for f, m in metrics["risk"].items()
                   for k in ("recall", "precision", "pr_auc") if k in m},
            }
        )
        mlflow.log_artifact(str(METRICS_PATH))
        if TRADEOFF_PATH.exists():
            mlflow.log_artifact(str(TRADEOFF_PATH))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--reuse-models", action="store_true", help="load saved models instead of refitting")
    args = ap.parse_args()
    PATHS.artifacts_dir.mkdir(parents=True, exist_ok=True)
    m = train_and_evaluate(reuse_models=args.reuse_models)
    if not args.no_mlflow:
        log_to_mlflow(m)
    ar = m["auto_route"]
    print(f"macro-F1 {m['routing']['macro_f1']:.3f} | accuracy {m['routing']['accuracy']:.3f} | "
          f"auto-routed {ar['auto_route_share']:.1%} (acc {ar['auto_route_accuracy']:.3f}, macro-F1 "
          f"{ar['auto_route_macro_f1']:.3f}) | review {ar['review_share']:.1%} | p50 {m['latency']['p50_ms']:.2f} ms")
    for f, r in m["risk"].items():
        print(f"risk {f}: recall {r['recall']:.2f}, precision {r['precision']:.2f}, PR-AUC {r.get('pr_auc', 0):.2f} "
              f"(target {r['target_recall']:.0%}, threshold {r['threshold']:.3f})")


if __name__ == "__main__":
    main()
