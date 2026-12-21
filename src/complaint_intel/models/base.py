"""Common interface every routing model implements, so all four approaches are compared the same way."""
from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np


class RoutingModel(Protocol):
    name: str
    classes_: list[str]

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "RoutingModel": ...

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (n_texts, n_classes) array of probabilities, columns ordered as classes_."""
        ...


def predict(model: RoutingModel, texts: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """Top label and its confidence for each text."""
    proba = model.predict_proba(texts)
    idx = proba.argmax(axis=1)
    return [model.classes_[i] for i in idx], proba.max(axis=1)
