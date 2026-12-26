"""Unit tests for data generation, calibration, and preprocessing."""

import numpy as np
import pandas as pd
import pytest

from mlops.config import Config
from mlops.data.generate import _calibrate_labels, generate_customer_data
from mlops.data.preprocess import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    build_model,
    split_features_target,
)


def test_generate_data_shape_and_columns():
    cfg = Config()
    cfg.data.n_samples = 200
    df = generate_customer_data(cfg)
    assert len(df) == 200
    for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]:
        assert col in df.columns


def test_churn_is_binary():
    cfg = Config()
    cfg.data.n_samples = 200
    df = generate_customer_data(cfg)
    assert set(df["churn"].unique()).issubset({0, 1})


@pytest.mark.parametrize("target_rate", [0.05, 0.265, 0.8])
def test_generate_hits_configured_churn_rate_on_training_split_only(target_rate):
    cfg = Config()
    cfg.data.n_samples = 1000
    cfg.data.churn_positive_rate = target_rate
    df = generate_customer_data(cfg)

    train = df.iloc[df.attrs["train_indices"]]
    assert int(train["churn"].sum()) == round(target_rate * len(train))
    assert abs(train["churn"].mean() - target_rate) <= 1 / len(train)
    assert df.attrs["calibration"]["scope"] == "train_only"
    assert set(df.attrs["train_indices"]).isdisjoint(df.attrs["test_indices"])


def test_calibration_flips_in_both_directions_using_probability_order():
    labels = np.array([1, 1, 0, 0])
    probabilities = np.array([0.9, 0.2, 0.8, 0.7])

    # Removing one positive removes the least likely positive (0.2).
    downward = _calibrate_labels(labels, probabilities, 0.25)
    assert downward.tolist() == [1, 0, 0, 0]

    # Adding one positive adds the most likely negative (0.8).
    upward = _calibrate_labels(labels, probabilities, 0.75)
    assert upward.tolist() == [1, 1, 1, 0]

    # Calibration is a pure transformation and does not destroy the input.
    assert labels.tolist() == [1, 1, 0, 0]


def test_calibration_supports_extreme_rounded_rates():
    labels = np.array([0, 1, 0, 1])
    probabilities = np.array([0.1, 0.4, 0.8, 0.9])
    assert _calibrate_labels(labels, probabilities, 0.0).sum() == 0
    assert _calibrate_labels(labels, probabilities, 1.0).sum() == 4


@pytest.mark.parametrize("target_rate", [-0.01, 1.01, np.nan, np.inf])
def test_generate_rejects_invalid_churn_rate(target_rate):
    cfg = Config()
    cfg.data.n_samples = 100
    cfg.data.churn_positive_rate = target_rate
    with pytest.raises(ValueError, match="positive rate"):
        generate_customer_data(cfg)


def test_charges_are_positive_and_within_serving_ranges():
    cfg = Config()
    cfg.data.n_samples = 5000
    df = generate_customer_data(cfg)

    assert (df["monthly_charges"] > 0).all()
    assert df["monthly_charges"].between(0, 500).all()
    assert (df["total_charges"] > 0).all()
    assert df["total_charges"].between(0, 20000).all()


def test_build_model_pipeline():
    cfg = Config()
    pipe = build_model(cfg)
    assert pipe.steps[0][0] == "preprocessor"
    assert pipe.steps[1][0] == "classifier"


def test_split_features_target():
    cfg = Config()
    cfg.data.n_samples = 200
    df = generate_customer_data(cfg)
    X, y = split_features_target(df)
    assert isinstance(X, pd.DataFrame)
    assert isinstance(y, pd.Series)
    assert "churn" not in X.columns
    assert len(X) == len(y)
