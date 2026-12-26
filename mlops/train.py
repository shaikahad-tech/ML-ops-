"""Training, evaluation, registry promotion, and model export."""

from __future__ import annotations

import json
import math
from numbers import Real
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from mlops.artifact import write_serving_metadata, write_sha256_manifest
from mlops.config import Config, resolve_path, resolve_tracking_uri
from mlops.data.preprocess import build_model, split_features_target
from mlops.logging_utils import get_logger
from mlops.prediction import positive_probabilities as _shared_positive_probabilities
from mlops.prediction import predict_with_threshold
from mlops.registry import registry_write_lock
from mlops.registry import set_model_alias as _shared_set_model_alias
from mlops.validation import validate_dataframe, validate_split_pair

log = get_logger("train")
CANDIDATE_ALIAS = "candidate"


def _expected_calibration_error(y_true, probabilities: np.ndarray, bins: int = 10) -> float:
    """Compute binned expected calibration error."""
    truth = np.asarray(y_true, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    assignments = np.digitize(probabilities, edges[1:-1], right=True)
    error = 0.0
    for index in range(bins):
        mask = assignments == index
        if not mask.any():
            continue
        confidence = float(probabilities[mask].mean())
        accuracy = float(truth[mask].mean())
        error += float(mask.mean()) * abs(accuracy - confidence)
    return error


def evaluate_model(y_true, y_pred, y_prob) -> dict[str, float | None]:
    """Compute classification and calibration metrics without invented values."""
    metrics: dict[str, float | None] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": None,
        "pr_auc": None,
        "brier_score": None,
        "ece": None,
    }
    try:
        probabilities = np.asarray(y_prob, dtype=float)
        valid = (
            probabilities.ndim == 1
            and len(probabilities) == len(y_true)
            and np.isfinite(probabilities).all()
            and ((0 <= probabilities) & (probabilities <= 1)).all()
        )
        if not valid:
            return metrics
        metrics["brier_score"] = float(brier_score_loss(y_true, probabilities))
        metrics["ece"] = float(_expected_calibration_error(y_true, probabilities))
        if len(np.unique(y_true)) < 2:
            return metrics
        metrics["roc_auc"] = float(roc_auc_score(y_true, probabilities))
        metrics["pr_auc"] = float(average_precision_score(y_true, probabilities))
    except (TypeError, ValueError):
        # Undefined metrics remain null rather than becoming plausible fakes.
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
    return metrics


def _numeric_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Return only finite real values that MLflow can accept as metrics."""
    numeric: dict[str, float] = {}
    for key, value in metrics.items():
        if value is None or isinstance(value, (bool, np.bool_)):
            continue
        if not isinstance(value, (Real, np.integer, np.floating)):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(number):
            numeric[key] = number
    return numeric


def _json_safe_metrics(metrics: dict[str, Any]) -> dict[str, float | None]:
    """Keep numeric values and represent undefined/non-numeric metrics as null."""
    numeric = _numeric_metrics(metrics)
    return {key: numeric.get(key) for key in metrics}


def _positive_probabilities(model, X: pd.DataFrame) -> np.ndarray:
    """Compatibility wrapper around the shared positive-class implementation."""
    return _shared_positive_probabilities(model, X)


def _load_evaluation_frame(test_path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(test_path)
    validate_dataframe(frame, require_target=True)
    return split_features_target(frame)


def evaluate_model_uri(
    model_uri: str, test_path: str | Path, decision_threshold: float = 0.5
) -> dict[str, float | None]:
    """Evaluate a model URI using the same threshold as training and serving."""
    model = mlflow.sklearn.load_model(model_uri)
    X_test, y_test = _load_evaluation_frame(test_path)
    probabilities, predictions = predict_with_threshold(model, X_test, decision_threshold)
    return evaluate_model(y_test, predictions, probabilities)


_registry_write_lock = registry_write_lock


def _set_model_alias(client: MlflowClient, model_name: str, alias: str, version: str) -> None:
    """Set an alias through the shared, locked registry implementation."""
    _shared_set_model_alias(client, model_name, alias, version)


def _version_for_alias(client: MlflowClient, model_name: str, alias: str, version: str | None):
    if version is not None:
        return client.get_model_version(model_name, version)
    try:
        return client.get_model_version_by_alias(model_name, alias)
    except MlflowException as exc:
        raise ValueError(f"Model version for alias '{alias}' was not found") from exc


def promote_model(
    cfg: Config,
    test_path: str | Path,
    alias: str = "champion",
    min_roc_auc: float = 0.5,
    min_f1: float = 0.5,
    version: str | None = None,
) -> dict[str, Any]:
    """Evaluate a candidate and promote it only when quality gates pass."""
    tracking_uri = resolve_tracking_uri(cfg, cfg.train.tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    model_version = _version_for_alias(client, cfg.train.model_name, CANDIDATE_ALIAS, version)
    metrics = evaluate_model_uri(
        f"models:/{cfg.train.model_name}/{model_version.version}",
        test_path,
        decision_threshold=cfg.model.decision_threshold,
    )
    roc_auc = metrics["roc_auc"]
    if roc_auc is None or roc_auc < min_roc_auc or metrics["f1"] < min_f1:
        raise ValueError(
            f"Promotion rejected: roc_auc={roc_auc}, f1={metrics['f1']}, "
            f"required roc_auc>={min_roc_auc}, f1>={min_f1}"
        )
    with _registry_write_lock(tracking_uri):
        _set_model_alias(client, cfg.train.model_name, alias, str(model_version.version))
        client.set_model_version_tag(
            cfg.train.model_name, model_version.version, "promotion_metrics", json.dumps(metrics)
        )
    log.info("Promoted %s version %s to %s", cfg.train.model_name, model_version.version, alias)
    return {
        "model_name": cfg.train.model_name,
        "version": model_version.version,
        "alias": alias,
        "metrics": metrics,
    }


def export_model(
    cfg: Config,
    output: str | Path,
    alias: str = CANDIDATE_ALIAS,
    version: str | None = None,
) -> dict[str, str]:
    """Export a registry model to a stable local directory for imaging."""
    tracking_uri = resolve_tracking_uri(cfg, cfg.train.tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    model_version = _version_for_alias(client, cfg.train.model_name, alias, version)
    model = mlflow.sklearn.load_model(f"models:/{cfg.train.model_name}/{model_version.version}")
    output_path = resolve_path(cfg, output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mlflow.sklearn.save_model(model, str(output_path))
    tags = getattr(model_version, "tags", {}) or {}
    write_serving_metadata(
        output_path,
        decision_threshold=float(tags.get("decision_threshold", cfg.model.decision_threshold)),
        model_name=cfg.train.model_name,
        model_version=str(model_version.version),
        model_alias=alias,
    )
    write_sha256_manifest(output_path)
    log.info("Exported model version %s -> %s", model_version.version, output_path)
    return {
        "model_name": cfg.train.model_name,
        "version": model_version.version,
        "path": str(output_path),
    }


def _is_duplicate_registration_error(exc: MlflowException) -> bool:
    """Identify only an already-existing model registration, not other failures."""
    error_code = str(getattr(exc, "error_code", "")).upper()
    if error_code in {"RESOURCE_ALREADY_EXISTS", "ALREADY_EXISTS"}:
        return True
    # Some MLflow versions coerce string error codes to INTERNAL_ERROR.
    if error_code not in {"", "INTERNAL_ERROR"}:
        return False
    message = str(exc).lower().strip()
    if message in {"already exists", "duplicate", "duplicate registration"}:
        return True
    if "duplicate registration" in message:
        return True
    if "already exists" in message:
        return "model" in message or "registration" in message
    return "duplicate" in message and "registration" in message


def train(cfg: Config, train_path: str | Path, test_path: str | Path) -> dict[str, Any]:
    """Fit, evaluate, log, and register one reproducible training run."""
    tracking_uri = resolve_tracking_uri(cfg, cfg.train.tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg.train.experiment_name)
    client = MlflowClient(tracking_uri=tracking_uri)

    if Path(train_path).resolve() == Path(test_path).resolve():
        raise ValueError("train_path and test_path must be different files")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    validate_dataframe(train_df, require_target=True)
    validate_dataframe(test_df, require_target=True)
    validate_split_pair(train_df, test_df)
    X_train, y_train = split_features_target(train_df)
    X_test, y_test = split_features_target(test_df)
    model = build_model(cfg)

    with mlflow.start_run(run_name=cfg.train.run_name) as run:
        mlflow.log_params(
            {
                "model": cfg.model.name,
                "n_estimators": cfg.model.n_estimators,
                "max_depth": cfg.model.max_depth,
                "min_samples_split": cfg.model.min_samples_split,
                "min_samples_leaf": cfg.model.min_samples_leaf,
                "class_weight": cfg.model.class_weight,
                "decision_threshold": cfg.model.decision_threshold,
                "seed": cfg.seed,
                "data_random_state": cfg.data.random_state,
                "model_random_state": cfg.model.random_state,
                "version": cfg.version,
                "config_fingerprint": cfg.fingerprint(),
                "n_train_rows": len(train_df),
                "n_test_rows": len(test_df),
            }
        )
        model.fit(X_train, y_train)
        probabilities, predictions = predict_with_threshold(
            model, X_test, cfg.model.decision_threshold
        )
        metrics = _json_safe_metrics(evaluate_model(y_test, predictions, probabilities))
        mlflow.log_metrics(_numeric_metrics(metrics))
        metrics_json = json.dumps(metrics, indent=2, allow_nan=False)
        metrics_path = resolve_path(cfg, "metrics.json")
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(metrics_json, encoding="utf-8")
        mlflow.log_artifact(str(metrics_path))

        # Infer only a schema; feature rows are never persisted as an example.
        signature_input = X_train.head(5)
        signature = infer_signature(signature_input, model.predict(signature_input))
        mlflow.sklearn.log_model(model, artifact_path="model", signature=signature)

        model_version: str | None = None
        if cfg.train.register_model:
            # Register, alias, and tag as one serialized file-store transaction.
            with _registry_write_lock(tracking_uri):
                model_uri = f"runs:/{run.info.run_id}/model"
                try:
                    registered = mlflow.register_model(
                        model_uri=model_uri, name=cfg.train.model_name
                    )
                except MlflowException as exc:
                    if not _is_duplicate_registration_error(exc):
                        raise
                    log.warning("Model registration skipped because it already exists: %s", exc)
                else:
                    model_version = str(registered.version)
                    _set_model_alias(client, cfg.train.model_name, CANDIDATE_ALIAS, model_version)
                    for key, value in _numeric_metrics(metrics).items():
                        client.set_model_version_tag(
                            cfg.train.model_name, model_version, key, str(value)
                        )
                    client.set_model_version_tag(
                        cfg.train.model_name,
                        model_version,
                        "metrics.json",
                        json.dumps(metrics, allow_nan=False),
                    )
                    client.set_model_version_tag(
                        cfg.train.model_name,
                        model_version,
                        "decision_threshold",
                        str(cfg.model.decision_threshold),
                    )
                    log.info(
                        "Registered model '%s' version %s as candidate",
                        cfg.train.model_name,
                        model_version,
                    )

    summary: dict[str, Any] = {
        "run_id": run.info.run_id,
        "model_name": cfg.train.model_name,
        "model_version": model_version,
        "candidate_alias": CANDIDATE_ALIAS if model_version else None,
        "experiment": cfg.train.experiment_name,
        "n_train": len(train_df),
        "n_test": len(test_df),
        **metrics,
    }
    log.info(
        "Training complete | run_id=%s | f1=%.4f | roc_auc=%s",
        summary["run_id"],
        summary["f1"],
        summary["roc_auc"],
    )
    return summary
