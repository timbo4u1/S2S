"""Pre-registered estimator construction for 3F.3A.1.

Fixed families/hyperparameters from spec.MODELS; train-only preprocessing.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.cross_embodiment.milestone_3f3 import spec


def make_estimator(name: str) -> Any:
    cfg = spec.MODELS[name]
    if cfg["family"].endswith("LogisticRegression"):
        clf = LogisticRegression(**cfg["params"])
        if cfg.get("scaler") == "standard":
            return make_pipeline(StandardScaler(), clf)
        return clf
    if cfg["family"].endswith("HistGradientBoostingClassifier"):
        return HistGradientBoostingClassifier(**cfg["params"])
    raise ValueError(f"unknown estimator {name}")


def majority_predict(y_train: np.ndarray, n_test: int) -> np.ndarray:
    """Predict the modal training class for every test row."""
    vals, counts = np.unique(y_train, return_counts=True)
    return np.full(n_test, vals[np.argmax(counts)], dtype=y_train.dtype)
