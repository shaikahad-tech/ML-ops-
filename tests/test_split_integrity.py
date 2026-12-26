"""Regression tests for train-only calibration and held-out integrity."""

from pathlib import Path

import pandas as pd

from mlops.config import Config
from mlops.data.generate import generate_customer_data, save_data


def test_generated_split_is_persisted_without_re_splitting(tmp_path: Path):
    cfg = Config()
    cfg.data.n_samples = 500
    cfg.data.data_dir = str(tmp_path)
    frame = generate_customer_data(cfg)
    train_path, test_path = save_data(frame, cfg)

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    assert (
        train["customer_id"].tolist()
        == frame.iloc[frame.attrs["train_indices"]]["customer_id"].tolist()
    )
    assert (
        test["customer_id"].tolist()
        == frame.iloc[frame.attrs["test_indices"]]["customer_id"].tolist()
    )
    assert set(train["customer_id"]).isdisjoint(set(test["customer_id"]))


def test_test_labels_are_not_rewritten_on_save(tmp_path: Path):
    cfg = Config()
    cfg.data.n_samples = 1000
    cfg.data.churn_positive_rate = 0.8
    cfg.data.data_dir = str(tmp_path)
    frame = generate_customer_data(cfg)
    expected = frame.iloc[frame.attrs["test_indices"]]["churn"].tolist()

    _train_path, test_path = save_data(frame, cfg)

    assert pd.read_csv(test_path)["churn"].tolist() == expected
    assert frame.attrs["calibration"]["scope"] == "train_only"
