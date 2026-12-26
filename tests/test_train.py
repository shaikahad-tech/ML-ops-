"""End-to-end smoke tests and small training-contract checks."""

from pathlib import Path

import numpy as np
import pandas as pd

from mlops.config import Config
from mlops.data.generate import generate_customer_data, save_data
from mlops.train import _positive_probabilities, evaluate_model, train


def _smoke_cfg(tmp_path: Path) -> Config:
    cfg = Config()
    cfg.output_dir = str(tmp_path)
    cfg.data.n_samples = 300
    cfg.data.data_dir = "data"
    cfg.data.random_state = cfg.seed
    cfg.model.random_state = cfg.seed
    cfg.train.tracking_uri = f"file:{tmp_path}/mlruns"
    cfg.train.register_model = False
    cfg.train.experiment_name = "smoke-test"
    cfg.train.run_name = "pytest"
    cfg.model.n_estimators = 20
    return cfg


def test_end_to_end_training(tmp_path: Path):
    cfg = _smoke_cfg(tmp_path)
    df = generate_customer_data(cfg)
    train_path, test_path = save_data(df, cfg)
    summary = train(cfg, train_path, test_path)

    assert "f1" in summary
    assert 0.0 <= summary["f1"] <= 1.0
    assert summary["roc_auc"] is None or 0.0 <= summary["roc_auc"] <= 1.0
    assert summary["n_train"] > 0
    assert summary["n_test"] > 0


def test_evaluate_model_metrics():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 1, 1]
    y_prob = [0.1, 0.2, 0.9, 0.8]
    metrics = evaluate_model(y_true, y_pred, y_prob)
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0


def test_positive_probability_uses_model_class_order():
    class ReorderedModel:
        classes_ = np.array([1, 0])

        def predict_proba(self, X):
            return np.array([[0.8, 0.2], [0.3, 0.7]])

    probabilities = _positive_probabilities(ReorderedModel(), pd.DataFrame({"feature": [1, 2]}))
    assert probabilities.tolist() == [0.8, 0.3]


def test_train_pipeline_delegates_to_canonical_cli(monkeypatch):
    import mlops.train_pipeline as train_pipeline

    calls = []
    monkeypatch.setattr(train_pipeline, "cli_main", lambda argv: calls.append(argv) or 0)
    assert train_pipeline.main(["--seed", "7"]) == 0
    assert calls == [["train", "--seed", "7"]]
