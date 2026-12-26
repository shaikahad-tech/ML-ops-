"""Tests for dependency-light numeric and categorical PSI drift checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlops.drift import (
    categorical_psi,
    compute_drift,
    numeric_psi,
    population_stability_index,
)


def test_numeric_psi_is_zero_for_identical_samples_and_high_for_shift():
    reference = pd.Series(np.arange(100, dtype=float))
    assert population_stability_index(reference, reference.copy()) == pytest.approx(0, abs=1e-8)
    assert numeric_psi(reference, reference + 1000) > 1


def test_numeric_psi_includes_values_outside_reference_range():
    reference = pd.Series([1.0, 2.0, 3.0, 4.0])
    current = pd.Series([100.0, 101.0, 102.0, 103.0])
    score = population_stability_index(reference, current)
    assert np.isfinite(score)
    assert score > 1


def test_categorical_psi_handles_unseen_categories():
    reference = pd.Series(["a"] * 50 + ["b"] * 50)
    identical = reference.copy()
    current = pd.Series(["a"] * 50 + ["new-category"] * 50)

    assert categorical_psi(reference, identical) == pytest.approx(0, abs=1e-8)
    assert population_stability_index(reference, current) > 1


def test_categorical_psi_detects_changed_proportions():
    reference = pd.Series(["a", "a", "b", "b"])
    current = pd.Series(["a", "a", "a", "b"])
    assert categorical_psi(reference, current) > 0
    assert population_stability_index(reference, current, categorical=True) > 0


def test_numeric_psi_rejects_non_finite_values():
    with pytest.raises(ValueError, match="non-finite"):
        numeric_psi([1.0, np.inf], [1.0, 2.0])


def test_compute_drift_returns_feature_scores_and_decision():
    reference = pd.DataFrame(
        {"age": np.arange(100, dtype=float), "plan": ["basic"] * 50 + ["pro"] * 50}
    )
    current = reference.copy()
    report = compute_drift(reference, current, features=["age", "plan"])

    assert set(report["features"]) == {"age", "plan"}
    assert report["max_psi"] == pytest.approx(0, abs=1e-8)
    assert report["mean_psi"] == pytest.approx(0, abs=1e-8)
    assert report["drift_detected"] is False
    assert report["n_reference"] == report["n_current"] == 100

    shifted = reference.copy()
    shifted["age"] += 1000
    shifted["plan"] = "new-plan"
    drifted = compute_drift(reference, shifted, features=["age", "plan"], threshold=0.25)
    assert drifted["drift_detected"] is True
    assert drifted["max_psi"] > 0.25


def test_compute_drift_accepts_csv_paths(tmp_path):
    reference = pd.DataFrame({"age": [1, 2, 3, 4], "plan": ["a", "b", "a", "b"]})
    current = reference.copy()
    reference_path = tmp_path / "reference.csv"
    current_path = tmp_path / "current.csv"
    reference.to_csv(reference_path, index=False)
    current.to_csv(current_path, index=False)

    report = compute_drift(reference_path, current_path, features=["age", "plan"])
    assert report["drift_detected"] is False


@pytest.mark.parametrize("bad_bins", [0, -1, 1.5])
def test_psi_rejects_invalid_bin_counts(bad_bins):
    with pytest.raises(ValueError, match="bins"):
        population_stability_index([1, 2], [1, 2], bins=bad_bins)


def test_psi_rejects_empty_samples():
    with pytest.raises(ValueError, match="non-empty"):
        population_stability_index(pd.Series([], dtype=float), pd.Series([1.0]))


def test_compute_drift_rejects_missing_features_and_negative_threshold():
    frame = pd.DataFrame({"age": [1, 2]})
    with pytest.raises(ValueError, match="missing"):
        compute_drift(frame, frame, features=["plan"])
    with pytest.raises(ValueError, match="threshold"):
        compute_drift(frame, frame, features=["age"], threshold=-1)
