"""Score a trained routing model exactly like the baseline, for the comparison.

Two views, both written to artifacts/ and logged to MLflow:
* full test set (200K): routing quality plus the same risk flags and routing policy as the service,
  so auto-route share and review queue are comparable with the baseline row;
* the fixed 2,000-complaint prompting sample: same rows as the prompting models.

Usage:
    python -m complaint_intel.eval.score_model encoder
    python -m complaint_intel.eval.score_model encoder --sample-only
"""
from __future__ import annotations

import argparse
import json
import os

from complaint_intel.config import PATHS, ROUTING
from complaint_intel.data.prepare import load_split
from complaint_intel.eval.metrics import auto_route_metrics, latency_ms, routing_metrics, save_predictions
from complaint_intel.models.base import predict
from complaint_intel.models.prompting import SAMPLE_PATH
from complaint_intel.risk.flags import RiskFlagger


def load_router(kind: str):
    if kind == "encoder":
        from complaint_intel.models.encoder import EncoderRouter
        return EncoderRouter.load()
    if kind == "lora":
        from complaint_intel.models.lora import LoraRouter
        return LoraRouter.load()
    if kind == "tfidf":
        from complaint_intel.models.tfidf import TfidfRouter
        return TfidfRouter.load(PATHS.artifacts_dir / "router_tfidf.joblib")
    raise ValueError(kind)


def score(router, df, with_policy: bool, save_as: str | None = None) -> dict:
    texts = df["text"].tolist()
    y_pred, conf = predict(router, texts)
    if save_as:
        save_predictions(save_as, df["complaint_id"], df["product"], y_pred)
    out = {"n": len(df), "routing": routing_metrics(df["product"], y_pred, router.classes_),
           "latency": latency_ms(router.predict_proba, texts), "cost_per_1k_usd": 0.0}
    if with_policy:
        flagger = RiskFlagger.load(PATHS.artifacts_dir / "risk_flagger.joblib")  # same flags as the baseline
        out["auto_route"] = auto_route_metrics(df["product"], y_pred, conf, flagger.flag(texts), ROUTING.min_confidence)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=["encoder", "lora", "tfidf"])
    ap.add_argument("--sample-only", action="store_true", help="skip the 200K full test set (slow on CPU)")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    import pandas as pd

    router = load_router(args.model)
    results = {"sample": score(router, pd.read_parquet(SAMPLE_PATH), with_policy=False, save_as=args.model)}
    if not args.sample_only:
        results["full_test"] = score(router, load_split("test"), with_policy=True)
    metrics = {"model": router.name, "params": router.params, **results}
    path = PATHS.artifacts_dir / f"metrics_{args.model}.json"
    path.write_text(json.dumps(metrics, indent=2, default=str))
    for view, m in results.items():
        line = f"{router.name} [{view}]: macro-F1 {m['routing']['macro_f1']:.3f} | accuracy {m['routing']['accuracy']:.3f}"
        if "auto_route" in m:
            line += f" | auto-routed {m['auto_route']['auto_route_share']:.1%} at {m['auto_route']['auto_route_accuracy']:.1%}"
        print(line + f" | p50 {m['latency']['p50_ms']:.1f} ms")

    if not args.no_mlflow:
        import mlflow

        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{PATHS.artifacts_dir / 'mlflow.db'}"))
        mlflow.set_experiment("complaint-routing")
        with mlflow.start_run(run_name=router.name):
            mlflow.log_params({k: v for k, v in router.params.items() if not isinstance(v, (dict, list))})
            for view, m in results.items():
                mlflow.log_metrics({f"{view}_macro_f1": m["routing"]["macro_f1"],
                                    f"{view}_accuracy": m["routing"]["accuracy"],
                                    f"{view}_p50_ms": m["latency"]["p50_ms"]})
            mlflow.log_artifact(str(path))


if __name__ == "__main__":
    main()
