"""Score a trained routing model exactly like the baseline, for the comparison.

Two views, both written to artifacts/ and logged to MLflow:
* full test set (200K): routing quality plus the same risk flags and routing policy as the service,
  so auto-route share and review queue are comparable with the baseline row;
* the fixed 2,000-complaint prompting sample: same rows as the prompting models.

If the model directory holds ``colab_scores.json`` (written by finetune/score_sample.py on Colab's GPU), the
sample's predictions come from there instead of a slow CPU pass, and two latency views are reported:
``sample_gpu`` (Colab T4) and ``sample`` (this machine's CPU, timed on 200 complaints). Quality is the same
in both; only where it runs differs.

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


def model_dir(kind: str):
    from complaint_intel.models.encoder import ENCODER_DIR
    from complaint_intel.models.lora import LORA_DIR

    return {"encoder": ENCODER_DIR, "lora": LORA_DIR}.get(kind)


def score_from_colab(router, df, scores: dict, latency_n: int, save_as: str) -> dict:
    """Sample views from Colab GPU predictions; CPU latency measured here on ``latency_n`` complaints."""
    pred = dict(zip(scores["complaint_id"], scores["y_pred"]))
    ids = df["complaint_id"].astype(str).tolist()
    missing = [i for i in ids if i not in pred]
    if missing:
        raise ValueError(f"colab_scores.json is missing {len(missing)} sample complaints: it was made from a "
                         "different test sample. Rebuild the bundle and score again in Colab.")
    y_pred = [pred[i] for i in ids]
    save_predictions(save_as, ids, df["product"], y_pred)
    base = {"n": len(df), "routing": routing_metrics(df["product"], y_pred, router.classes_), "cost_per_1k_usd": 0.0}
    gpu = {**base, "latency": {**scores["latency"], "measured_on": scores["measured_on"]}}
    cpu = {**base, "latency": latency_ms(router.predict_proba, df["text"].tolist(), n=latency_n)}
    return {"sample": cpu, "sample_gpu": gpu}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=["encoder", "lora", "tfidf"])
    ap.add_argument("--sample-only", action="store_true", help="skip the 200K full test set (slow on CPU)")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--latency-n", type=int, default=200, help="complaints timed one at a time for CPU latency")
    args = ap.parse_args()

    import pandas as pd

    router = load_router(args.model)
    sample = pd.read_parquet(SAMPLE_PATH)
    colab = model_dir(args.model) / "colab_scores.json" if model_dir(args.model) else None
    if colab is not None and colab.exists():
        print(f"Using GPU predictions from {colab}; timing CPU latency on {args.latency_n} complaints.")
        results = score_from_colab(router, sample, json.loads(colab.read_text()), args.latency_n, args.model)
    else:
        results = {"sample": score(router, sample, with_policy=False, save_as=args.model)}
    if not args.sample_only:
        results["full_test"] = score(router, load_split("test"), with_policy=True)
    metrics = {"model": router.name, "params": router.params, **results}
    path = PATHS.artifacts_dir / f"metrics_{args.model}.json"
    path.write_text(json.dumps(metrics, indent=2, default=str))
    for view, m in results.items():
        line = f"{router.name} [{view}]: macro-F1 {m['routing']['macro_f1']:.3f} | accuracy {m['routing']['accuracy']:.3f}"
        if "auto_route" in m:
            line += f" | auto-routed {m['auto_route']['auto_route_share']:.1%} at {m['auto_route']['auto_route_accuracy']:.1%}"
        print(line + f" | p50 {m['latency']['p50_ms']:.1f} ms on {m['latency'].get('measured_on', '?')}")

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
