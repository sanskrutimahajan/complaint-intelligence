"""Evaluation used for every approach: quality, risk recall, speed and cost."""
from __future__ import annotations

import time
from typing import Callable, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def routing_metrics(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> dict:
    report = classification_report(y_true, y_pred, labels=list(labels), output_dict=True, zero_division=0)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0)),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "per_class_f1": {c: float(report[c]["f1-score"]) for c in labels if c in report},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(labels)).tolist(),
        "labels": list(labels),
    }


def risk_metrics(y_true: Sequence[int], y_pred: Sequence[int], scores: Sequence[float] | None = None) -> dict:
    """Recall and precision at the chosen threshold; PR-AUC and ROC-AUC (threshold-free skill) if scores are given.

    PR-AUC is the more telling skill measure for rare flags: a random model scores the base rate.
    """
    y = np.asarray(y_true)
    out = {
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "flag_rate": float(np.mean(y_pred)),
        "positives": int(y.sum()),
        "base_rate": float(y.mean()) if len(y) else 0.0,
    }
    if scores is not None and 0 < y.sum() < len(y):
        out["pr_auc"] = float(average_precision_score(y, scores))
        out["roc_auc"] = float(roc_auc_score(y, scores))
    return out

def auto_route_metrics(y_true: Sequence[str], y_pred: Sequence[str], confidence: np.ndarray,
                       risk_flags: Sequence[Sequence[str]], min_confidence: float) -> dict:
    """What the routing policy actually does: share auto-routed, its accuracy, and why the rest go to review.

    Uses the same ``decide`` function as the live service, so a complaint counts as auto-routed only
    if it is confident AND has no risk flag. (An earlier version ignored flags and overstated the share.)
    """
    from complaint_intel.service.decision import decide

    actions = [decide(p, float(c), list(f), min_confidence=min_confidence).action
               for p, c, f in zip(y_pred, confidence, risk_flags)]
    auto = np.asarray(actions) == "auto_route"
    low_conf = np.asarray(confidence) < min_confidence
    flagged = np.asarray([len(f) > 0 for f in risk_flags], dtype=bool)
    yt, yp = np.asarray(y_true)[auto], np.asarray(y_pred)[auto]
    return {
        "min_confidence": min_confidence,
        "auto_route_share": float(auto.mean()) if len(auto) else 0.0,
        "auto_route_accuracy": float(np.mean(yt == yp)) if auto.any() else 0.0,
        # Macro-F1 on the auto-routed slice, over the products that actually occur in it.
        "auto_route_macro_f1": float(f1_score(yt, yp, labels=sorted(set(yt)), average="macro", zero_division=0))
        if auto.any() else 0.0,
        "review_share": float(1 - auto.mean()) if len(auto) else 0.0,
        "review_reasons": {
            "low_confidence_only": float((low_conf & ~flagged).mean()),
            "risk_flag_only": float((~low_conf & flagged).mean()),
            "both": float((low_conf & flagged).mean()),
        },
    }

def local_hardware() -> str:
    """Where a locally measured latency came from, e.g. "Mac arm64 CPU" (latency means little without it)."""
    import platform

    return f"{ {'Darwin': 'Mac'}.get(platform.system(), platform.system()) } {platform.machine()} CPU"


def latency_ms(fn: Callable[[list[str]], object], texts: Sequence[str], n: int = 200) -> dict:
    """Per-complaint latency, one text at a time (how a live service sees it), on this machine's CPU."""
    times = []
    for t in list(texts)[:n]:
        start = time.perf_counter()
        fn([t])
        times.append((time.perf_counter() - start) * 1000)
    arr = np.asarray(times)
    return {"p50_ms": float(np.percentile(arr, 50)), "p95_ms": float(np.percentile(arr, 95)),
            "n_timed": len(arr), "measured_on": local_hardware()}


def cost_per_1k(total_cost_usd: float, n_complaints: int) -> float:
    return 1000 * total_cost_usd / max(n_complaints, 1)


def save_predictions(name: str, complaint_ids, y_true, y_pred) -> "Path":
    """Per-complaint predictions on the shared sample, used by compare.py (bootstrap CIs, confusion matrices)."""
    import pandas as pd

    from complaint_intel.config import PATHS

    out = PATHS.artifacts_dir / "predictions" / f"{name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"complaint_id": [str(c) for c in complaint_ids], "y_true": list(y_true), "y_pred": list(y_pred)}).to_parquet(out, index=False)
    return out


def metrics_by_group(y_true: Sequence[str], y_pred: Sequence[str], groups: Sequence[str], labels: Sequence[str],
                     min_rows: int = 100) -> dict:
    """Accuracy and macro-F1 per group (e.g. channel). Groups under ``min_rows`` are counted but not scored:
    a score on a handful of complaints would look like evidence and isn't."""
    yt, yp, g = np.asarray(y_true), np.asarray(y_pred), np.asarray(groups)
    out = {}
    for name in sorted(set(g), key=lambda x: -int((g == x).sum())):
        m = g == name
        row: dict = {"rows": int(m.sum())}
        if m.sum() >= min_rows:
            row["accuracy"] = float(np.mean(yt[m] == yp[m]))
            row["macro_f1"] = float(f1_score(yt[m], yp[m], labels=list(labels), average="macro", zero_division=0))
        else:
            row["note"] = f"fewer than {min_rows} complaints: not scored"
        out[str(name)] = row
    return out
