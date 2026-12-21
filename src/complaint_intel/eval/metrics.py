"""Evaluation used for every approach: quality, risk recall, speed and cost."""
from __future__ import annotations

import time
from typing import Callable, Sequence

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score


def routing_metrics(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> dict:
    report = classification_report(y_true, y_pred, labels=list(labels), output_dict=True, zero_division=0)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0)),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "per_class_f1": {c: float(report[c]["f1-score"]) for c in labels if c in report},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(labels)).tolist(),
        "labels": list(labels),
    }


def risk_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    return {
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "positives": int(np.sum(y_true)),
    }


def auto_route_metrics(y_true: Sequence[str], y_pred: Sequence[str], confidence: np.ndarray, min_confidence: float) -> dict:
    """Share of complaints routed automatically at a threshold, and accuracy on that share."""
    mask = confidence >= min_confidence
    yt, yp = np.asarray(y_true)[mask], np.asarray(y_pred)[mask]
    return {
        "min_confidence": min_confidence,
        "auto_route_share": float(mask.mean()) if len(mask) else 0.0,
        "auto_route_accuracy": float(np.mean(yt == yp)) if mask.any() else 0.0,
    }


def latency_ms(fn: Callable[[list[str]], object], texts: Sequence[str], n: int = 200) -> dict:
    """Per-complaint latency, one text at a time (how a live service sees it)."""
    times = []
    for t in list(texts)[:n]:
        start = time.perf_counter()
        fn([t])
        times.append((time.perf_counter() - start) * 1000)
    arr = np.asarray(times)
    return {"p50_ms": float(np.percentile(arr, 50)), "p95_ms": float(np.percentile(arr, 95))}


def cost_per_1k(total_cost_usd: float, n_complaints: int) -> float:
    return 1000 * total_cost_usd / max(n_complaints, 1)
