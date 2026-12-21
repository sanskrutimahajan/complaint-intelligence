"""Run the prompting comparison on the fixed 2,000-complaint test sample.

Usage:
    python -m complaint_intel.eval.run_prompting --backend ollama            # zero-shot and few-shot
    python -m complaint_intel.eval.run_prompting --backend gemini --mode few
    python -m complaint_intel.eval.run_prompting --backend ollama --limit 20  # quick smoke run

Answers are cached per complaint, so re-running resumes an interrupted run. If the Gemini free-tier
quota runs out, the run stops with exit code 3; run the same command again later.

Writes artifacts/metrics_prompt_<backend>_<mode>.json and logs to MLflow. The TF-IDF baseline is
also scored on the same sample (artifacts/metrics_tfidf_sample.json) so every row is comparable.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from complaint_intel.config import PATHS, PROMPTING
from complaint_intel.data.prepare import load_split
from complaint_intel.eval.metrics import routing_metrics, save_predictions
from complaint_intel.models.base import predict
from complaint_intel.models.prompting import TIMING, UNPARSEABLE, PromptRouter, QuotaExhausted, build_fixed_inputs


def prompt_metrics(y_true, records: list[dict], labels: list[str], price_in: float = 0.0, price_out: float = 0.0,
                   measured_on: str = "", call_only_latency: bool = False) -> dict:
    """Same metrics as the other models, plus the unparseable rate and an estimated paid-tier cost.

    ``call_only_latency``: use only records timed without pacing waits (Gemini; see prompting.TIMING).
    Quality metrics always use every record.
    """
    y_pred = [r["product"] for r in records]  # unparseable answers count as wrong for every product
    timed = [r for r in records if r.get("timing") == TIMING] if call_only_latency else records
    lat = np.array([r["latency_ms"] for r in timed])
    tok_in = sum(r["input_tokens"] for r in records)
    tok_out = sum(r["output_tokens"] for r in records)
    n = max(len(records), 1)
    return {
        "n": len(records),
        "routing": routing_metrics(y_true, y_pred, labels),
        "unparseable_rate": sum(r["status"] == "unparseable" for r in records) / n,
        "retried_rate": sum(r["attempts"] > 1 for r in records) / n,
        "latency": {"p50_ms": float(np.percentile(lat, 50)) if len(lat) else None,
                    "p95_ms": float(np.percentile(lat, 95)) if len(lat) else None,
                    "n_timed": len(timed), "measured_on": measured_on},
        "tokens": {"input_per_complaint": tok_in / n, "output_per_complaint": tok_out / n},
        "cost_per_1k_usd": 0.0,  # actually billed: free tier / local
        "estimated_paid_cost_per_1k_usd": 1000 * (tok_in * price_in + tok_out * price_out) / 1e6 / n,
    }


MEASURED_ON = {"ollama": "Mac, local Ollama", "gemini": "Google API over the internet"}


def _backend(name: str):
    if name == "ollama":
        from complaint_intel.models.prompting_ollama import OllamaBackend
        return OllamaBackend(), 0.0, 0.0  # local: no per-token price
    from complaint_intel.models.prompting_gemini import GeminiBackend
    return GeminiBackend(), PROMPTING.gemini_price_in_per_m, PROMPTING.gemini_price_out_per_m


def score_tfidf_on_sample(sample) -> dict:
    from complaint_intel.eval.metrics import latency_ms
    from complaint_intel.models.tfidf import TfidfRouter

    router = TfidfRouter.load(PATHS.artifacts_dir / "router_tfidf.joblib")
    pred, _ = predict(router, sample["text"].tolist())
    save_predictions("tfidf", sample["complaint_id"], sample["product"], pred)
    return {"n": len(sample), "routing": routing_metrics(sample["product"], pred, router.classes_),
            "unparseable_rate": 0.0, "latency": latency_ms(router.predict_proba, sample["text"].tolist()),
            "cost_per_1k_usd": 0.0, "estimated_paid_cost_per_1k_usd": 0.0}


def log_to_mlflow(run_name: str, params: dict, m: dict, path) -> None:
    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{PATHS.artifacts_dir / 'mlflow.db'}"))
    mlflow.set_experiment("complaint-routing")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({**params, "sample_size": m["n"]})
        metrics = {"macro_f1": m["routing"]["macro_f1"], "accuracy": m["routing"]["accuracy"],
                            "unparseable_rate": m["unparseable_rate"], "p50_ms": m["latency"]["p50_ms"],
                            "p95_ms": m["latency"]["p95_ms"], "cost_per_1k_usd": m["cost_per_1k_usd"],
                            "estimated_paid_cost_per_1k_usd": m["estimated_paid_cost_per_1k_usd"]}
        mlflow.log_metrics({k: v for k, v in metrics.items() if v is not None})
        mlflow.log_artifact(str(path))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["ollama", "gemini"], required=True)
    ap.add_argument("--mode", choices=["zero", "few", "both"], default="both")
    ap.add_argument("--limit", type=int, help="only the first N sampled complaints (smoke test; not logged)")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    train, test = load_split("train"), load_split("test")
    sample, examples = build_fixed_inputs(train, test)
    labels = sorted(train["product"].unique())
    if args.limit:
        sample = sample.head(args.limit)
    PATHS.artifacts_dir.mkdir(parents=True, exist_ok=True)

    tfidf_path = PATHS.artifacts_dir / "metrics_tfidf_sample.json"
    if not args.limit and not (PATHS.artifacts_dir / "predictions" / "tfidf.parquet").exists() and (PATHS.artifacts_dir / "router_tfidf.joblib").exists():
        tfidf_path.write_text(json.dumps(score_tfidf_on_sample(sample), indent=2))

    backend, price_in, price_out = _backend(args.backend)
    modes = ["zero", "few"] if args.mode == "both" else [args.mode]
    routers = {mode: PromptRouter(backend=backend, few_shot=(mode == "few")).fit(train["product"], train["product"], examples)
               for mode in modes}
    ids, texts = sample["complaint_id"].astype(str).tolist(), sample["text"].tolist()

    # Interleave the modes in small chunks: complaint k gets both answers before complaint k+chunk starts.
    # On a daily quota, every finished day leaves both modes covering the same complaints, so a partial
    # run is still a like-for-like comparison (and nothing is spent twice: answers are cached).
    chunk = 25
    try:
        for start in range(0, len(ids), chunk):
            for router in routers.values():
                router.predict_records(ids[start:start + chunk], texts[start:start + chunk])
            print(f"\r  {args.backend}: {min(start + chunk, len(ids))}/{len(ids)} complaints, modes: {', '.join(modes)}",
                  end="", flush=True)
        print()
    except QuotaExhausted as e:
        done = {m: _cached_count(r, ids) for m, r in routers.items()}
        print(f"\nStopped: {e}. Cached so far: {done} of {len(ids)}. Run the same command again later to resume.")
        sys.exit(3)

    for mode, router in routers.items():
        recs = router.predict_records(ids, texts)  # all cached now: no requests sent
        m = {"model": router.name, "params": router.params,
             **prompt_metrics(sample["product"].tolist(), recs, labels, price_in, price_out,
                                measured_on=MEASURED_ON[args.backend], call_only_latency=args.backend == "gemini")}
        print(f"{router.name}: macro-F1 {m['routing']['macro_f1']:.3f} | accuracy {m['routing']['accuracy']:.3f} | "
              f"unparseable {m['unparseable_rate']:.1%} | p50 {m['latency']['p50_ms'] or float('nan'):.0f} ms | "
              f"est. paid ${m['estimated_paid_cost_per_1k_usd']:.3f}/1k")
        if args.limit:
            continue  # smoke runs are not saved as results
        save_predictions(f"prompt_{args.backend}_{mode}", sample["complaint_id"], sample["product"],
                         [r["product"] for r in recs])
        path = PATHS.artifacts_dir / f"metrics_prompt_{args.backend}_{mode}.json"
        path.write_text(json.dumps(m, indent=2))
        if not args.no_mlflow:
            log_to_mlflow(router.name, router.params, m, path)


def _cached_count(router: PromptRouter, ids: list[str]) -> int:
    wanted = set(ids)
    return sum(1 for cid in router._load_cache() if cid in wanted)

if __name__ == "__main__":
    main()
