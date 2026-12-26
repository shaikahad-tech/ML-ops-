"""Dependency-light population stability index (PSI) drift detection.

Only NumPy and pandas are needed for the calculations.  Numeric features use
reference quantile bins (with open outer bins), while categorical features use
the union of categories from both populations.  A small pseudocount keeps the
log ratio finite when a bin or category is absent from one population.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

# Keep this module independent of sklearn: importing the preprocessing module
# would otherwise make a simple PSI calculation require the full ML stack.
NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_calls",
    "num_products",
]
CATEGORICAL_FEATURES = ["contract_type", "internet_service", "payment_method"]
DEFAULT_THRESHOLD = 0.25


def _as_series(values) -> pd.Series:
    if isinstance(values, pd.DataFrame):
        raise ValueError("PSI expects one feature at a time")
    return values if isinstance(values, pd.Series) else pd.Series(values)


def _psi_from_counts(
    reference_counts: np.ndarray,
    current_counts: np.ndarray,
    epsilon: float = 1e-6,
) -> float:
    """Calculate PSI from two count vectors using smoothed proportions."""
    reference = np.asarray(reference_counts, dtype=float)
    current = np.asarray(current_counts, dtype=float)
    if reference.shape != current.shape or reference.ndim != 1:
        raise ValueError("PSI count vectors must have the same one-dimensional shape")
    if reference.sum() == 0 or current.sum() == 0:
        raise ValueError("PSI requires non-empty reference and current samples")
    if (reference < 0).any() or (current < 0).any():
        raise ValueError("PSI counts must be non-negative")
    if epsilon <= 0:
        raise ValueError("PSI epsilon must be positive")

    reference_props = (reference + epsilon) / (reference.sum() + epsilon * len(reference))
    current_props = (current + epsilon) / (current.sum() + epsilon * len(current))
    score = np.sum((current_props - reference_props) * np.log(current_props / reference_props))
    # Round-off can produce a tiny negative value for identical distributions.
    return max(0.0, float(score))


def _numeric_values(values: pd.Series, name: str) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    invalid = values.notna() & numeric.isna()
    if invalid.any():
        raise ValueError(f"{name} contains non-numeric values")
    numeric = numeric.dropna()
    if numeric.empty:
        raise ValueError("PSI requires non-empty reference and current samples")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError(f"{name} contains non-finite values")
    return numeric


def _numeric_psi(reference: pd.Series, current: pd.Series, bins: int) -> float:
    reference = _numeric_values(reference, "reference")
    current = _numeric_values(current, "current")

    # A constant reference has no useful quantile intervals.  Treating its
    # values as categories still detects a changed constant population and
    # gives zero for identical constant samples.
    if reference.nunique() <= 1:
        return _categorical_psi(reference, current)

    quantiles = np.quantile(reference.to_numpy(dtype=float), np.linspace(0, 1, bins + 1))
    edges = np.unique(quantiles)
    if len(edges) == 1:
        return _categorical_psi(reference, current)
    if len(edges) == 2:
        # Keep one finite interior edge.  Collapsing both endpoints to
        # infinities would incorrectly put every value in a single bin.
        edges = np.array([-np.inf, edges[-1], np.inf])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf

    reference_counts, _ = np.histogram(reference.to_numpy(dtype=float), bins=edges)
    current_counts, _ = np.histogram(current.to_numpy(dtype=float), bins=edges)
    return _psi_from_counts(reference_counts, current_counts)


def _categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    reference = reference.dropna()
    current = current.dropna()
    if reference.empty or current.empty:
        raise ValueError("PSI requires non-empty reference and current samples")

    # pd.unique preserves appearance order and also works for mixed categorical
    # types, unlike sorting a union of differently typed Index objects.
    categories = pd.unique(pd.concat([reference, current], ignore_index=True))
    reference_counts = (
        reference.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    )
    current_counts = current.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    return _psi_from_counts(reference_counts, current_counts)


def numeric_psi(reference, current, bins: int = 10) -> float:
    """Compute PSI for two numeric samples."""
    if not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError("PSI bins must be a positive integer")
    return _numeric_psi(_as_series(reference), _as_series(current), int(bins))


def categorical_psi(reference, current, bins: int | None = None) -> float:
    """Compute PSI for two categorical samples.

    ``bins`` is accepted for callers that use a shared PSI signature; categorical
    features use their observed categories rather than numeric bins.
    """
    if bins is not None and (not isinstance(bins, (int, np.integer)) or bins < 1):
        raise ValueError("PSI bins must be a positive integer")
    return _categorical_psi(_as_series(reference), _as_series(current))


def population_stability_index(
    reference,
    current,
    bins: int = 10,
    numeric: bool | None = None,
    categorical: bool | None = None,
) -> float:
    """Compute PSI for numeric or categorical samples.

    Numeric samples are detected from their pandas dtypes.  Pass ``numeric``
    explicitly to force numeric or categorical handling when dtype inference
    is ambiguous (for example, numeric values stored as strings).  The
    ``categorical`` keyword is an equivalent opt-in for categorical handling.
    """
    if not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError("PSI bins must be a positive integer")
    reference_series = _as_series(reference)
    current_series = _as_series(current)
    if categorical is not None:
        if numeric is not None and numeric == categorical:
            raise ValueError("numeric and categorical PSI options conflict")
        numeric = not categorical
    if numeric is None:
        numeric = pd.api.types.is_numeric_dtype(reference_series) and pd.api.types.is_numeric_dtype(
            current_series
        )
    if numeric:
        return _numeric_psi(reference_series, current_series, int(bins))
    return _categorical_psi(reference_series, current_series)


# Common spellings used by monitoring callers.
calculate_psi = population_stability_index
psi = population_stability_index
psi_numeric = numeric_psi
psi_categorical = categorical_psi


def _load_frame(value: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value
    if isinstance(value, (str, Path)):
        return pd.read_csv(value)
    raise ValueError("Expected a pandas DataFrame or CSV path")


def compute_drift(
    reference: pd.DataFrame | str | Path,
    current: pd.DataFrame | str | Path,
    features: Iterable[str] | None = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """Return per-feature PSI scores and an overall drift decision.

    ``reference`` and ``current`` may be DataFrames or CSV paths.  The default
    feature set is the model's numeric and categorical feature contract.
    """
    reference_df = _load_frame(reference)
    current_df = _load_frame(current)
    if features is None:
        selected = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    elif isinstance(features, str):
        selected = [features]
    else:
        selected = list(features)
    missing = [name for name in selected if name not in reference_df or name not in current_df]
    if missing:
        raise ValueError(f"Drift feature(s) missing from one dataset: {', '.join(missing)}")
    try:
        threshold = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("Drift threshold must be a non-negative number") from exc
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Drift threshold must be non-negative")

    scores = {
        name: population_stability_index(reference_df[name], current_df[name]) for name in selected
    }
    values = list(scores.values())
    return {
        "features": scores,
        "max_psi": max(values, default=0.0),
        "mean_psi": float(np.mean(values)) if values else 0.0,
        "threshold": threshold,
        "drift_detected": any(score > threshold for score in values),
        "n_reference": len(reference_df),
        "n_current": len(current_df),
    }


drift_report = compute_drift
calculate_drift = compute_drift
