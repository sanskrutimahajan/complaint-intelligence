"""Risk flags: complaints that need escalation (older Americans, servicemembers).

Labels come from the CFPB Tags field. Thresholds are chosen recall-first,
because missing a risky complaint costs more than an extra human review.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline

from complaint_intel.config import RISK


def threshold_for_recall(y: np.ndarray, scores: np.ndarray, target: float) -> float:
    """Highest score threshold whose recall on (y, scores) is at least ``target``."""
    _, recall, thr = precision_recall_curve(y, scores)
    ok = [t for r, t in zip(recall[:-1], thr) if r >= target]
    return float(max(ok)) if ok else float(thr.min())


class RiskFlagger:
    def __init__(self, flags: Sequence[str] | None = None):
        self.flags = list(flags or RISK.flags.keys())
        self.models: dict[str, Pipeline] = {}
        self.thresholds: dict[str, float] = {f: RISK.default_threshold for f in self.flags}

    @staticmethod
    def _pipeline() -> Pipeline:
        return Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=30_000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ]
        )

    def fit(self, texts: Sequence[str], labels: dict[str, Sequence[int]]) -> "RiskFlagger":
        for flag in self.flags:
            y = np.asarray(labels[flag])
            if y.sum() == 0 or y.sum() == len(y):
                continue  # not learnable from this data; flag stays off
            self.models[flag] = self._pipeline().fit(list(texts), y)
        return self

    def tune_thresholds(self, texts: Sequence[str], labels: dict[str, Sequence[int]],
                        target_recall: dict[str, float] | None = None) -> dict[str, float]:
        """Per flag, pick the highest threshold that still reaches that flag's recall target on validation data."""
        targets = target_recall or RISK.target_recall
        for flag, model in self.models.items():
            y = np.asarray(labels[flag])
            if y.sum() == 0:
                continue
            p = model.predict_proba(list(texts))[:, 1]
            self.thresholds[flag] = threshold_for_recall(y, p, targets[flag])
        return self.thresholds

    def score(self, texts: Sequence[str]) -> dict[str, np.ndarray]:
        return {f: m.predict_proba(list(texts))[:, 1] for f, m in self.models.items()}

    def flag(self, texts: Sequence[str]) -> list[list[str]]:
        scores = self.score(texts)
        out: list[list[str]] = [[] for _ in texts]
        for f, p in scores.items():
            for i, v in enumerate(p):
                if v >= self.thresholds[f]:
                    out[i].append(f)
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "RiskFlagger":
        return joblib.load(path)
