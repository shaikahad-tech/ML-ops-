"""Deterministic synthetic data with train-only calibration and valid features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mlops.config import Config, resolve_path
from mlops.logging_utils import get_logger
from mlops.validation import validate_dataframe

log = get_logger("data.generate")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _calibrate_labels(
    labels: np.ndarray, probabilities: np.ndarray, target_rate: float
) -> np.ndarray:
    """Compatibility helper for calibrating an existing labelled sample.

    New datasets use train-only intercept calibration in ``generate_customer_data``.
    """
    labels_array = np.asarray(labels)
    probabilities_array = np.asarray(probabilities, dtype=float)
    if labels_array.ndim != 1 or probabilities_array.shape != labels_array.shape:
        raise ValueError("labels and probabilities must have equal one-dimensional shapes")
    if not np.isin(labels_array, [0, 1]).all():
        raise ValueError("labels must contain only 0 and 1")
    if not np.isfinite(probabilities_array).all():
        raise ValueError("probabilities must be finite")
    if not np.isfinite(target_rate) or not 0 <= target_rate <= 1:
        raise ValueError("churn positive rate must be between 0 and 1")
    calibrated = labels_array.astype(int, copy=True)
    desired = int(round(target_rate * len(calibrated)))
    current = int(calibrated.sum())
    if current < desired:
        candidates = np.flatnonzero(calibrated == 0)
        order = candidates[np.argsort(-probabilities_array[candidates], kind="stable")]
        calibrated[order[: desired - current]] = 1
    elif current > desired:
        candidates = np.flatnonzero(calibrated == 1)
        order = candidates[np.argsort(probabilities_array[candidates], kind="stable")]
        calibrated[order[: current - desired]] = 0
    return calibrated


def _calibrate_intercept(linear: np.ndarray, target_rate: float) -> tuple[np.ndarray, float]:
    """Find one intercept using training features only."""
    low, high = -30.0, 30.0
    for _ in range(80):
        midpoint = (low + high) / 2
        if _sigmoid(linear + midpoint).mean() < target_rate:
            low = midpoint
        else:
            high = midpoint
    intercept = (low + high) / 2
    return _sigmoid(linear + intercept), float(intercept)


def _sample_exact_count(
    probabilities: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    """Sample an exact class count with probability-proportional weights."""
    labels = np.zeros(len(probabilities), dtype=int)
    if count == 0:
        return labels
    if count == len(labels):
        labels[:] = 1
        return labels
    weights = probabilities / probabilities.sum()
    selected = rng.choice(len(labels), size=count, replace=False, p=weights)
    labels[selected] = 1
    return labels


def generate_customer_data(cfg: Config) -> pd.DataFrame:
    """Generate features, then calibrate labels on the training split only."""
    from sklearn.model_selection import train_test_split

    rng = np.random.default_rng(cfg.seed)
    n = cfg.data.n_samples
    if not isinstance(n, (int, np.integer)) or n <= 1:
        raise ValueError("data.n_samples must be greater than one")
    target_rate = cfg.data.churn_positive_rate
    if not np.isfinite(target_rate) or not 0 < target_rate < 1:
        raise ValueError("churn positive rate must be between 0 and 1")

    tenure_months = rng.integers(1, 73, size=n)
    shape = (65.0 / 30.0) ** 2
    scale = (30.0**2) / 65.0
    monthly_charges = np.round(np.clip(rng.gamma(shape, scale, size=n), 1, 500), 2)
    total_charges = np.round(
        np.clip(
            tenure_months * monthly_charges * rng.uniform(0.85, 1.15, n),
            monthly_charges,
            20000,
        ),
        2,
    )
    total_charges = np.maximum(total_charges, monthly_charges)
    num_support_calls = rng.integers(0, 8, size=n)
    num_products = rng.integers(1, 5, size=n)
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.25, 0.20]
    )
    internet_service = rng.choice(["DSL", "Fiber optic", "No"], size=n, p=[0.34, 0.52, 0.14])
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n,
        p=[0.34, 0.23, 0.22, 0.21],
    )
    linear = (
        -0.04 * tenure_months
        + 0.015 * monthly_charges
        + 0.55 * num_support_calls
        - 0.30 * num_products
        + 1.6 * (contract_type == "Month-to-month")
        - 1.2 * (contract_type == "Two year")
        + 0.5 * (internet_service == "Fiber optic")
        + 0.4 * (payment_method == "Electronic check")
        + rng.normal(0, 0.6, n)
    )

    indices = np.arange(n)
    train_indices, test_indices = train_test_split(
        indices, test_size=cfg.data.test_size, random_state=cfg.data.random_state
    )
    train_probabilities, intercept = _calibrate_intercept(linear[train_indices], target_rate)
    test_probabilities = _sigmoid(linear[test_indices] + intercept)
    desired_train = int(round(target_rate * len(train_indices)))
    desired_train = max(1, min(len(train_indices) - 1, desired_train))
    train_labels = _sample_exact_count(train_probabilities, desired_train, rng)
    test_labels = (rng.uniform(0, 1, len(test_indices)) < test_probabilities).astype(int)
    labels = np.empty(n, dtype=int)
    labels[train_indices] = train_labels
    labels[test_indices] = test_labels

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:06d}" for i in range(n)],
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "num_support_calls": num_support_calls,
            "num_products": num_products,
            "contract_type": contract_type,
            "internet_service": internet_service,
            "payment_method": payment_method,
            "churn": labels,
        }
    )
    df.attrs["train_indices"] = train_indices.tolist()
    df.attrs["test_indices"] = test_indices.tolist()
    df.attrs["calibration"] = {
        "scope": "train_only",
        "intercept": intercept,
        "target_rate": target_rate,
    }
    validate_dataframe(df, require_target=True)
    log.info("Generated %d rows | train churn rate=%.3f", n, train_labels.mean())
    return df


def save_data(df: pd.DataFrame, cfg: Config) -> tuple[Path, Path]:
    """Validate and atomically persist the generated or supplied split."""
    from sklearn.model_selection import train_test_split

    validate_dataframe(df, require_target=True)
    data_dir = resolve_path(cfg, cfg.data.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    train_indices = df.attrs.get("train_indices")
    test_indices = df.attrs.get("test_indices")
    if train_indices is not None and test_indices is not None:
        train_df = df.iloc[train_indices].copy()
        test_df = df.iloc[test_indices].copy()
        if train_df["churn"].nunique() != 2:
            raise ValueError("Both classes are required in the generated training split")
        # A small held-out split may contain one class. Keep it pristine and
        # let evaluation report undefined AUC instead of resampling the labels.
    else:
        class_counts = df["churn"].value_counts()
        if len(class_counts) != 2 or class_counts.min() < 2:
            raise ValueError("Both churn classes need at least two rows for a stratified split")
        train_df, test_df = train_test_split(
            df,
            test_size=cfg.data.test_size,
            random_state=cfg.data.random_state,
            stratify=df["churn"],
        )

    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"
    tmp_train = train_path.with_name(f".{train_path.name}.tmp")
    tmp_test = test_path.with_name(f".{test_path.name}.tmp")
    try:
        train_df.to_csv(tmp_train, index=False)
        test_df.to_csv(tmp_test, index=False)
        tmp_train.replace(train_path)
        tmp_test.replace(test_path)
    finally:
        tmp_train.unlink(missing_ok=True)
        tmp_test.unlink(missing_ok=True)
    log.info("Saved train=%d rows -> %s", len(train_df), train_path)
    log.info("Saved test=%d rows -> %s", len(test_df), test_path)
    return train_path, test_path
