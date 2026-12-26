"""Extended training, MLflow artifact, and registry correctness tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import mlflow
import pytest
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

import mlops.train as train_module
from mlops.config import Config, resolve_tracking_uri
from mlops.data.generate import generate_customer_data, save_data
from mlops.train import (
    _json_safe_metrics,
    _numeric_metrics,
    evaluate_model,
    train,
)


class _RegistryClient:
    """Capture registry mutations without requiring a SQL-backed registry."""

    def __init__(self):
        self.aliases = []
        self.tags = []

    def set_registered_model_alias(self, name, alias, version):
        self.aliases.append((name, alias, version))

    def set_model_version_tag(self, name, version, key, value):
        self.tags.append((name, version, key, value))


def _tiny_cfg(tmp_path: Path, register: bool = False, seed: int = 42) -> Config:
    return Config.from_dict(
        {
            "seed": seed,
            "output_dir": str(tmp_path),
            "data": {"n_samples": 160, "data_dir": "data"},
            "model": {"n_estimators": 5},
            "train": {
                "tracking_uri": f"file:{tmp_path}/mlruns",
                "register_model": register,
                "experiment_name": "train-test",
                "run_name": "pytest",
            },
        }
    )


def _make_training_data(cfg: Config):
    frame = generate_customer_data(cfg)
    return save_data(frame, cfg)


def _use_registry(monkeypatch, registry: _RegistryClient) -> None:
    monkeypatch.setattr(train_module, "MlflowClient", lambda tracking_uri: registry)


def test_train_logs_metrics_and_returns_summary(tmp_path: Path):
    cfg = _tiny_cfg(tmp_path)
    train_path, test_path = _make_training_data(cfg)
    summary = train(cfg, train_path, test_path)

    assert summary["n_train"] > 0
    assert summary["n_test"] > 0
    for key in ("accuracy", "precision", "recall", "f1"):
        assert 0.0 <= summary[key] <= 1.0
    assert summary["roc_auc"] is None or 0.0 <= summary["roc_auc"] <= 1.0
    assert summary["experiment"] == "train-test"


def test_train_writes_and_logs_metrics_json(tmp_path: Path):
    cfg = _tiny_cfg(tmp_path)
    train_path, test_path = _make_training_data(cfg)
    summary = train(cfg, train_path, test_path)

    local_metrics = Path(cfg.output_dir) / "metrics.json"
    assert local_metrics.exists()
    assert json.loads(local_metrics.read_text(encoding="utf-8"))["f1"] == summary["f1"]

    client = MlflowClient(tracking_uri=resolve_tracking_uri(cfg, cfg.train.tracking_uri))
    artifact_paths = {item.path for item in client.list_artifacts(summary["run_id"])}
    assert "metrics.json" in artifact_paths
    download_dir = tmp_path / "downloaded"
    download_dir.mkdir()
    downloaded = Path(
        client.download_artifacts(summary["run_id"], "metrics.json", dst_path=str(download_dir))
    )
    if downloaded.is_dir():
        downloaded = downloaded / "metrics.json"
    artifact_metrics = json.loads(downloaded.read_text(encoding="utf-8"))
    assert artifact_metrics["f1"] == summary["f1"]

    run = client.get_run(summary["run_id"])
    assert run.data.metrics["f1"] == pytest.approx(summary["f1"])
    assert all(math.isfinite(value) for value in run.data.metrics.values())


def test_registration_sets_candidate_alias_and_metric_tags(tmp_path: Path, monkeypatch):
    cfg = _tiny_cfg(tmp_path, register=True)
    train_path, test_path = _make_training_data(cfg)
    registry = _RegistryClient()
    _use_registry(monkeypatch, registry)
    monkeypatch.setattr(mlflow, "register_model", lambda **kwargs: SimpleNamespace(version="7"))

    logged_model = {}
    original_log_model = mlflow.sklearn.log_model

    def capture_log_model(*args, **kwargs):
        logged_model.update(kwargs)
        return original_log_model(*args, **kwargs)

    monkeypatch.setattr(mlflow.sklearn, "log_model", capture_log_model)
    summary = train(cfg, train_path, test_path)

    assert summary["model_version"] == "7"
    assert summary["candidate_alias"] == "candidate"
    assert registry.aliases == [("churn-classifier", "candidate", "7")]
    tags = {(name, version, key): value for name, version, key, value in registry.tags}
    assert tags[("churn-classifier", "7", "f1")] == str(summary["f1"])
    assert tags[("churn-classifier", "7", "accuracy")] == str(summary["accuracy"])
    assert "metrics.json" in {key for _name, _version, key in tags}
    assert "input_example" not in logged_model
    assert logged_model["signature"] is not None


@pytest.mark.parametrize(
    "error",
    [
        MlflowException("authentication failed", error_code="UNAUTHENTICATED"),
        RuntimeError("network unavailable"),
    ],
)
def test_registration_failures_propagate(tmp_path: Path, monkeypatch, error):
    cfg = _tiny_cfg(tmp_path, register=True)
    train_path, test_path = _make_training_data(cfg)
    _use_registry(monkeypatch, _RegistryClient())

    def fail_registration(**kwargs):
        raise error

    monkeypatch.setattr(mlflow, "register_model", fail_registration)
    with pytest.raises(type(error)):
        train(cfg, train_path, test_path)


def test_duplicate_registration_is_non_fatal(tmp_path: Path, monkeypatch):
    cfg = _tiny_cfg(tmp_path, register=True)
    train_path, test_path = _make_training_data(cfg)
    registry = _RegistryClient()
    _use_registry(monkeypatch, registry)

    def duplicate_registration(**kwargs):
        raise MlflowException("already exists", error_code="RESOURCE_ALREADY_EXISTS")

    monkeypatch.setattr(mlflow, "register_model", duplicate_registration)
    summary = train(cfg, train_path, test_path)
    assert summary["model_version"] is None
    assert registry.aliases == []
    assert registry.tags == []


def test_alias_failure_is_not_suppressed(tmp_path: Path, monkeypatch):
    cfg = _tiny_cfg(tmp_path, register=True)
    train_path, test_path = _make_training_data(cfg)
    registry = _RegistryClient()

    def fail_alias(name, alias, version):
        raise MlflowException("registry unavailable", error_code="INTERNAL_ERROR")

    registry.set_registered_model_alias = fail_alias
    _use_registry(monkeypatch, registry)
    monkeypatch.setattr(mlflow, "register_model", lambda **kwargs: SimpleNamespace(version="8"))
    with pytest.raises(MlflowException, match="registry unavailable"):
        train(cfg, train_path, test_path)


def test_evaluate_model_all_zeros_has_undefined_auc():
    metrics = evaluate_model([0, 0, 0, 0], [0, 0, 0, 0], [0.1, 0.2, 0.3, 0.4])
    assert metrics["roc_auc"] is None
    assert metrics["accuracy"] == 1.0


def test_evaluate_model_single_class_true_has_undefined_auc():
    metrics = evaluate_model([1, 1, 1], [1, 1, 1], [0.9, 0.8, 0.7])
    assert metrics["roc_auc"] is None
    assert metrics["f1"] == 1.0


def test_evaluate_model_non_finite_probabilities_has_undefined_auc():
    metrics = evaluate_model([0, 1], [0, 1], [float("nan"), 0.7])
    assert metrics["roc_auc"] is None


def test_evaluate_model_imperfect():
    metrics = evaluate_model([0, 0, 1, 1], [0, 1, 1, 1], [0.2, 0.6, 0.9, 0.8])
    assert metrics["accuracy"] == 0.75
    assert 0 < metrics["f1"] < 1.0


def test_evaluate_model_metrics_are_finite_floats_or_null():
    metrics = evaluate_model([0, 1], [0, 1], [0.3, 0.7])
    for value in metrics.values():
        if value is not None:
            assert isinstance(value, float)
            assert math.isfinite(value)


def test_non_numeric_metrics_are_filtered_before_mlflow_logging():
    metrics = {
        "finite": 0.25,
        "undefined": None,
        "text": "0.5",
        "nan": float("nan"),
        "infinite": float("inf"),
    }
    assert _numeric_metrics(metrics) == {"finite": 0.25}
    assert _json_safe_metrics(metrics) == {
        "finite": 0.25,
        "undefined": None,
        "text": None,
        "nan": None,
        "infinite": None,
    }


def test_seed_is_consistent_and_logged(tmp_path: Path, monkeypatch):
    cfg = _tiny_cfg(tmp_path, seed=123)
    train_path, test_path = _make_training_data(cfg)
    logged_params = {}
    monkeypatch.setattr(mlflow, "log_params", lambda params: logged_params.update(params))
    train(cfg, train_path, test_path)

    assert cfg.seed == cfg.data.random_state == cfg.model.random_state == 123
    assert logged_params["seed"] == 123
    assert logged_params["data_random_state"] == 123
    assert logged_params["model_random_state"] == 123


def test_train_deterministic_with_same_seed(tmp_path: Path):
    cfg = _tiny_cfg(tmp_path)
    train_path, test_path = _make_training_data(cfg)
    first = train(cfg, train_path, test_path)
    second = train(cfg, train_path, test_path)

    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        if first[key] is None:
            assert second[key] is None
        else:
            assert first[key] == pytest.approx(second[key], abs=1e-12)
