"""Run the prompting comparison on the fixed 2,000-complaint test sample.

Usage:
    python -m complaint_intel.eval.run_prompting --backend ollama            # zero-shot and few-shot
    python -m complaint_intel.eval.run_prompting --backend gemini --mode few
    python -m complaint_intel.eval.run_prompting --backend ollama --limit 20  # quick smoke run
    python -m complaint_intel.eval.run_prompting --backend gemini --mode zero --score-cached  # partial run

Answers are cached per complaint, so re-running resumes an interrupted run. If the Gemini free-tier
quota runs out, the run stops with exit code 3; run the same command again later.

Every run, however it ends, prints the requests it sent (retries included) next to the answers it saved,
and appends the same counts to artifacts/logs/<backend>_runs.jsonl. That log is how the real daily allowance
is measured: Google does not publish a fixed free-tier figure.

Writes artifacts/metrics_prompt_<backend>_<mode>.json and logs to MLflow. The TF-IDF baseline is
also scored on the same sample (artifacts/metrics_tfidf_sample.json) so every row is comparable.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np

from complaint_intel.config import PATHS, PROMPTING
from complaint_intel.data.prepare import load_split
from complaint_intel.eval.metrics import routing_metrics, save_predictions
from complaint_intel.models.base import predict
from complaint_intel.models.prompting import (TIMING, UNPARSEABLE, PromptRouter, QuotaExhausted, RequestCount,
                                              build_fixed_inputs)

RUN_LOG_DIR = PATHS.artifacts_dir / "logs"


def log_run(backend: str, model: str, modes: list[str], requests: RequestCount, outcome: str,
            cached: dict[str, int], limit: int | None = None, now: datetime | None = None, log_dir=None) -> dict:
    """Append one line per run: requests sent (retries included) next to answers saved, and how the run ended.

    ``quota_day`` is the Pacific date, because Google resets daily quotas at midnight Pacific time: summing
    ``sent`` per quota_day gives the requests a day's allowance actually covered.
    """
    now = now or datetime.now(timezone.utc)
    rec = {"finished_utc": now.isoformat(timespec="seconds"),
           "quota_day": now.astimezone(ZoneInfo("America/Los_Angeles")).date().isoformat(),
           "backend": backend, "model": model, "modes": modes, "outcome": outcome, "limit": limit,
           "requests": requests.as_dict(), "cached_total": cached}
    log_dir = log_dir or RUN_LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / f"{backend}_runs.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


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


def usage_by_day(backend: str, log_dir=None) -> dict[str, dict]:
    """Requests sent and answers saved per quota day (Pacific date), summed over every run that day."""
    path = (log_dir or RUN_LOG_DIR) / f"{backend}_runs.jsonl"
    days: dict[str, dict] = {}
    for line in (path.read_text().splitlines() if path.exists() else []):
        rec = json.loads(line)
        d = days.setdefault(rec["quota_day"], {"runs": 0, "sent": 0, "answers_saved": 0, "daily_quota_hit": False})
        d["runs"] += 1
        d["sent"] += rec["requests"]["sent"]
        d["answers_saved"] += rec["requests"]["answers_saved"]
        d["daily_quota_hit"] |= rec["outcome"] == "daily_quota"
    return days


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["ollama", "gemini"], required=True)
    ap.add_argument("--mode", choices=["zero", "few", "both"], default="both")
    ap.add_argument("--limit", type=int, help="only the first N sampled complaints (smoke test; not logged)")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--score-cached", action="store_true",
                    help="send no requests: score only the complaints already answered (a subset run, which "
                         "compare.py reports in its own table)")
    ap.add_argument("--usage", action="store_true", help="print requests per quota day from the run log, then exit")
    args = ap.parse_args()
    if args.usage:
        for day, d in sorted(usage_by_day(args.backend).items()):
            note = "quota reached: 'sent' is that day's real allowance" if d["daily_quota_hit"] else "quota not reached"
            print(f"{day} (Pacific): {d['sent']} requests, {d['answers_saved']} answers saved, {d['runs']} run(s); {note}")
        return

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
    requests = RequestCount()  # one count for the whole run, across modes
    routers = {mode: PromptRouter(backend=backend, few_shot=(mode == "few"), requests=requests)
               .fit(train["product"], train["product"], examples) for mode in modes}
    ids, texts = sample["complaint_id"].astype(str).tolist(), sample["text"].tolist()
    if args.score_cached:
        for mode, router in routers.items():
            cache = router._load_cache()
            keep = [i for i, cid in enumerate(ids) if cid in cache]
            if not keep:
                print(f"{router.name}: nothing cached yet")
                continue
            _score_and_save(args, router, mode, sample.iloc[keep], [cache[ids[i]] for i in keep], labels,
                            price_in, price_out)
        return

    outcome = "crashed"  # replaced below unless an unexpected error ends the run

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
        outcome = "complete"
    except QuotaExhausted as e:
        outcome = "daily_quota" if requests.daily_quota else "rate_limited"
        done = {m: _cached_count(r, ids) for m, r in routers.items()}
        print(f"\nStopped: {e}. Cached so far: {done} of {len(ids)}. Run the same command again later to resume.")
        sys.exit(3)
    except KeyboardInterrupt:
        outcome = "interrupted"
        raise
    finally:
        print(requests.summary())
        log_run(args.backend, backend.model, modes, requests, outcome,
                {m: _cached_count(r, ids) for m, r in routers.items()}, args.limit)

    for mode, router in routers.items():
        recs = router.predict_records(ids, texts)  # all cached now: no requests sent
        _score_and_save(args, router, mode, sample, recs, labels, price_in, price_out)


def _score_and_save(args, router: PromptRouter, mode: str, sample, recs: list[dict], labels, price_in, price_out):
    m = {"model": router.name, "params": router.params,
         **prompt_metrics(sample["product"].tolist(), recs, labels, price_in, price_out,
                          measured_on=MEASURED_ON[args.backend], call_only_latency=args.backend == "gemini")}
    print(f"{router.name}: macro-F1 {m['routing']['macro_f1']:.3f} | accuracy {m['routing']['accuracy']:.3f} | "
          f"unparseable {m['unparseable_rate']:.1%} | p50 {m['latency']['p50_ms'] or float('nan'):.0f} ms | "
          f"est. paid ${m['estimated_paid_cost_per_1k_usd']:.3f}/1k | n {m['n']}")
    if args.limit:
        return  # smoke runs are not saved as results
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
