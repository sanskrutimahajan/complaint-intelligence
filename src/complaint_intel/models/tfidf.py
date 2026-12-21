"""Baseline: TF-IDF features + logistic regression. Cheap, fast, and the bar every other model must beat."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


class TfidfRouter:
    name = "tfidf_logreg"

    def __init__(self, max_features: int = 50_000, ngram_max: int = 2, C: float = 4.0, class_weight: str | None = "balanced"):
        self.params = {"max_features": max_features, "ngram_max": ngram_max, "C": C, "class_weight": class_weight}
        self.pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=(1, ngram_max), sublinear_tf=True, min_df=2)),
                ("clf", LogisticRegression(C=C, max_iter=2000, class_weight=class_weight)),
            ]
        )
        self.classes_: list[str] = []

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "TfidfRouter":
        self.pipeline.fit(list(texts), list(labels))
        self.classes_ = list(self.pipeline.classes_)
        return self

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return self.pipeline.predict_proba(list(texts))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "TfidfRouter":
        return joblib.load(path)
