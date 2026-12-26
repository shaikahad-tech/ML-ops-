"""Shared positive-class and threshold prediction semantics."""

from __future__ import annotations

import numpy as np


def positive_probabilities(model, features) -> np.ndarray:
    """Return probabilities for class 1 using the estimator's class order."""
    probabilities = np.asarray(model.predict_proba(features), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] == 0:
        raise ValueError("predict_proba must return a two-dimensional array")
    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "named_steps"):
        classes = getattr(model.named_steps.get("classifier"), "classes_", None)
    if classes is None:
        raise ValueError("Model does not expose class labels")
    labels = list(classes)
    positive_index = next(
        (index for index, label in enumerate(labels) if label == 1 or str(label) == "1"),
        None,
    )
    if positive_index is None:
        raise ValueError("Model does not contain the positive churn class (1)")
    return probabilities[:, positive_index]


def predict_with_threshold(model, features, threshold: float = 0.5):
    """Return probabilities and labels using one shared decision rule."""
    if not 0 < threshold < 1:
        raise ValueError("decision_threshold must be between 0 and 1")
    probabilities = positive_probabilities(model, features)
    return probabilities, (probabilities >= threshold).astype(int)
