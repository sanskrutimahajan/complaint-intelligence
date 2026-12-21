"""Risk-flag trade-off on the validation set: recall target vs review-queue size (ADR 003).

Used to choose the per-flag recall targets. It never reads the test set.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from complaint_intel.config import ROUTING
from complaint_intel.eval.metrics import auto_route_metrics, risk_metrics
from complaint_intel.models.base import predict
from complaint_intel.risk.flags import RiskFlagger, threshold_for_recall

DEFAULT_GRID = [(0.9, 0.9), (0.9, 0.5), (0.8, 0.6), (0.7, 0.5)]


def _flags_from_masks(masks: dict[str, np.ndarray]) -> list[list[str]]:
    n = len(next(iter(masks.values())))
    return [[f for f, m in masks.items() if m[i]] for i in range(n)]


def tradeoff_report(router, flagger: RiskFlagger, val: pd.DataFrame, min_confidence: float | None = None,
                    grid: Sequence[tuple[float, float]] = DEFAULT_GRID) -> dict:
    """Per-flag skill, and the routing outcome for each (older_american, servicemember) target pair.

    Also adds two reference rows:
    * ``record_lookup``: the real CFPB tags used as perfect flags, an optimistic upper bound
      for a bank looking up customer status in its own records.
    * ``no_flags``: confidence-only routing, which shows how much of the queue the flags cause.
    """
    min_confidence = ROUTING.min_confidence if min_confidence is None else min_confidence
    texts = val["text"].tolist()
    y_true = val["product"].tolist()
    pred, conf = predict(router, texts)
    scores = flagger.score(texts)
    labels = {f: val[f"risk_{f}"].to_numpy() for f in scores}

    skill = {f: risk_metrics(labels[f], np.zeros_like(labels[f]), scores[f]) for f in scores}
    skill = {f: {k: m[k] for k in ("base_rate", "pr_auc", "roc_auc")} for f, m in skill.items()}

    def outcome(masks: dict[str, np.ndarray]) -> dict:
        r = auto_route_metrics(y_true, pred, conf, _flags_from_masks(masks), min_confidence)
        return {
            "flag_rates": {f: float(m.mean()) for f, m in masks.items()},
            "precision": {f: float(labels[f][m].mean()) if m.any() else 0.0 for f, m in masks.items()},
            **{k: r[k] for k in ("auto_route_share", "auto_route_accuracy", "auto_route_macro_f1", "review_share")},
        }

    rows = []
    for t_oa, t_sm in grid:
        targets = {"older_american": t_oa, "servicemember": t_sm}
        masks = {f: scores[f] >= threshold_for_recall(labels[f], scores[f], targets[f]) for f in scores}
        rows.append({"targets": targets, **outcome(masks)})

    return {
        "split": "validation",
        "min_confidence": min_confidence,
        "skill": skill,
        "grid": rows,
        "record_lookup": {"note": "optimistic upper bound: CFPB tags as perfect flags",
                          **outcome({f: labels[f].astype(bool) for f in scores})},
        "no_flags": outcome({f: np.zeros(len(texts), dtype=bool) for f in scores}),
    }
