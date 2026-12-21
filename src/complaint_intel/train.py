"""Train the baseline router and risk flagger, evaluate on the newest complaints, log to MLflow.

Usage:
    python -m complaint_intel.train                 # after `python -m complaint_intel.data.prepare`
    python -m complaint_intel.train --no-mlflow
"""
from __future__ import annotations

import argparse
import json
import os

from complaint_intel.config import PATHS, RISK, ROUTING
from complaint_intel.data.prepare import load_split
from complaint_intel.eval.metrics import auto_route_metrics, latency_ms, risk_metrics, routing_metrics
from complaint_intel.models.base import predict
from complaint_intel.models.tfidf import TfidfRouter
from complaint_intel.risk.flags import RiskFlagger

ROUTER_PATH = PATHS.artifacts_dir / "router_tfidf.joblib"
RISK_PATH = PATHS.artifacts_dir / "risk_flagger.joblib"
METRICS_PATH = PATHS.artifacts_dir / "metrics_tfidf.json"


def train_and_evaluate() -> dict:
    train, val, test = (load_split(s) for s in ("train", "val", "test"))
    risk_cols = {f: f"risk_{f}" for f in RISK.flags}

    router = TfidfRouter().fit(train["text"], train["product"])
    y_pred, conf = predict(router, test["text"].tolist())

    flagger = RiskFlagger().fit(train["text"], {f: train[c] for f, c in risk_cols.items()})
    thresholds = flagger.tune_thresholds(val["text"], {f: val[c] for f, c in risk_cols.items()})
    flags = flagger.flag(test["text"].tolist())

    metrics = {
        "model": router.name,
        "params": router.params,
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "routing": routing_metrics(test["product"], y_pred, router.classes_),
        "auto_route": auto_route_metrics(test["product"], y_pred, conf, ROUTING.min_confidence),
        "latency": latency_ms(router.predict_proba, test["text"].tolist()),
        "cost_per_1k_usd": 0.0,  # runs locally on CPU
        "risk": {
            f: {**risk_metrics(test[c], [int(f in fl) for fl in flags]), "threshold": thresholds.get(f)}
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
        mlflow.log_params(metrics["params"])
        mlflow.log_metrics(
            {
                "macro_f1": metrics["routing"]["macro_f1"],
                "accuracy": metrics["routing"]["accuracy"],
                "auto_route_share": metrics["auto_route"]["auto_route_share"],
                "auto_route_accuracy": metrics["auto_route"]["auto_route_accuracy"],
                "p50_ms": metrics["latency"]["p50_ms"],
                "p95_ms": metrics["latency"]["p95_ms"],
                "cost_per_1k_usd": metrics["cost_per_1k_usd"],
                **{f"risk_{f}_recall": m["recall"] for f, m in metrics["risk"].items()},
            }
        )
        mlflow.log_artifact(str(METRICS_PATH))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    PATHS.artifacts_dir.mkdir(parents=True, exist_ok=True)
    m = train_and_evaluate()
    if not args.no_mlflow:
        log_to_mlflow(m)
    print(f"macro-F1 {m['routing']['macro_f1']:.3f} | accuracy {m['routing']['accuracy']:.3f} | "
          f"auto-routed {m['auto_route']['auto_route_share']:.0%} at {m['auto_route']['auto_route_accuracy']:.3f} acc | "
          f"p50 {m['latency']['p50_ms']:.1f} ms")
    for f, r in m["risk"].items():
        print(f"risk {f}: recall {r['recall']:.2f}, precision {r['precision']:.2f} (threshold {r['threshold']:.2f})")


if __name__ == "__main__":
    main()
