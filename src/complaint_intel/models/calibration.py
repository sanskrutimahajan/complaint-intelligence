"""Calibrated confidence for any routing model, without refitting the model (ADR 009).

Calibration is learned on the model's *probabilities*, not its inputs, so the same code serves
TF-IDF (scored here), the encoder and LoRA (scored on Colab, probabilities saved to disk).
scikit-learn's ``CalibratedClassifierCV`` is given a frozen pass-through estimator whose
``predict_proba`` returns the probabilities it is handed; it then fits one-vs-rest isotonic or
sigmoid maps per product and renormalises, exactly as it would for a frozen sklearn model.

Note: one-vs-rest calibration can change which product has the highest probability, so a
calibrated model's predictions (and macro-F1) are re-measured, not assumed unchanged.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

# Isotonic calibration is non-parametric: it can fit any monotone shape but overfits small samples
# (scikit-learn advises well over 1,000 rows). Sigmoid (Platt) has two parameters per product and is
# safe on little data. The choice is made from the calibration half's size alone, before looking at
# any result, so it cannot be tuned on the tuning half.
ISOTONIC_MIN_ROWS = 5_000
ISOTONIC_MIN_PER_CLASS = 100


class _ProbaPassthrough(ClassifierMixin, BaseEstimator):
    """A 'model' whose inputs are already probabilities. Lets sklearn calibrate any model's output."""

    def __init__(self, classes: Sequence[str] = ()):
        self.classes = classes

    def fit(self, X, y=None):
        self.classes_ = np.asarray(self.classes)
        return self

    def predict_proba(self, X):
        return np.asarray(X, dtype=float)

    def predict(self, X):
        return self.classes_[np.asarray(X).argmax(axis=1)]


def choose_method(y: Sequence[str]) -> tuple[str, str]:
    """Isotonic if the calibration data is large enough for every product, else sigmoid; with the reason."""
    _, counts = np.unique(np.asarray(y), return_counts=True)
    n, smallest = len(y), int(counts.min()) if len(counts) else 0
    if n >= ISOTONIC_MIN_ROWS and smallest >= ISOTONIC_MIN_PER_CLASS:
        return "isotonic", (f"{n:,} calibration complaints, smallest product {smallest:,} "
                            f"(isotonic needs >= {ISOTONIC_MIN_ROWS:,} and >= {ISOTONIC_MIN_PER_CLASS} per product)")
    return "sigmoid", (f"only {n:,} calibration complaints, smallest product {smallest:,}: too few for isotonic "
                       f"(needs >= {ISOTONIC_MIN_ROWS:,} and >= {ISOTONIC_MIN_PER_CLASS} per product)")


class ProbabilityCalibrator:
    """Maps a model's probability matrix (columns ordered as ``classes``) to calibrated probabilities."""

    def __init__(self, classes: Sequence[str], method: str = "isotonic"):
        self.classes_ = list(classes)
        self.method = method
        self._cal: CalibratedClassifierCV | None = None

    def fit(self, proba: np.ndarray, y: Sequence[str]) -> "ProbabilityCalibrator":
        missing = set(self.classes_) - set(y)
        if missing:
            raise ValueError(f"Calibration data has no complaints for: {sorted(missing)}")
        base = FrozenEstimator(_ProbaPassthrough(self.classes_).fit(None))
        self._cal = CalibratedClassifierCV(base, method=self.method).fit(np.asarray(proba), np.asarray(y))
        assert list(self._cal.classes_) == self.classes_, "column order must not change"
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        if self._cal is None:
            raise RuntimeError("fit the calibrator first")
        return self._cal.predict_proba(np.asarray(proba))


class CalibratedRouter:
    """A trained router plus its calibrator. Same interface as every router (``models/base.py``)."""

    def __init__(self, base, calibrator: ProbabilityCalibrator, version: str, info: dict | None = None):
        if list(base.classes_) != calibrator.classes_:
            raise ValueError("calibrator and model disagree on the product list")
        self.base, self.calibrator, self.version = base, calibrator, version
        self.name = base.name
        self.classes_ = list(base.classes_)
        self.params = {**getattr(base, "params", {}), "calibration": calibrator.method}
        self.info = info or {}

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return self.calibrator.transform(self.base.predict_proba(texts))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "CalibratedRouter":
        return joblib.load(path)
