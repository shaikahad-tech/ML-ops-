"""Canonical command-line interface for the churn MLOps project.

The module intentionally imports heavyweight runtime dependencies inside command
handlers.  This keeps ``mlops --help`` and ``python -m mlops --help`` usable in
minimal build environments while preserving the public Python interfaces used
by the data and training modules.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from mlops.artifact import write_serving_metadata, write_sha256_manifest
from mlops.config import (
    Config,
    ConfigError,
    add_common_args,
    load_config,
    resolve_path,
    resolve_tracking_uri,
)


# Small proxies keep the CLI straightforward to test and ensure that the
# implementations remain in their canonical modules.
def generate_customer_data(cfg: Config):
    from mlops.data.generate import generate_customer_data as implementation

    return implementation(cfg)


def save_data(df, cfg: Config):
    from mlops.data.generate import save_data as implementation

    return implementation(df, cfg)


def train(cfg: Config, train_path, test_path):
    from mlops.train import train as implementation

    return implementation(cfg, train_path, test_path)


def evaluate_model(y_true, y_pred, y_prob):
    from mlops.train import evaluate_model as implementation

    return implementation(y_true, y_pred, y_prob)


def compute_drift(reference, current, **kwargs):
    """Delegate to the canonical drift implementation."""
    from mlops.drift import compute_drift as implementation

    return implementation(reference, current, **kwargs)


def _config_for(args: argparse.Namespace) -> Config:
    cfg = load_config(args)
    data_dir = getattr(args, "data_dir", None)
    if data_dir is not None:
        cfg.data.data_dir = data_dir
    # data/save_data and train own resolution of their respective paths.  Keep
    # the config intact here so those public interfaces receive the YAML/CLI
    # values exactly once.
    return cfg


def _resolve_tracking(cfg: Config) -> Config:
    if not getattr(cfg, "_mlops_tracking_resolved", False):
        cfg.train.tracking_uri = resolve_tracking_uri(cfg, cfg.train.tracking_uri)
        cfg._mlops_tracking_resolved = True
    return cfg


def _get_mlflow(cfg: Config):
    _resolve_tracking(cfg)
    mlflow = importlib.import_module("mlflow")
    mlflow.set_tracking_uri(cfg.train.tracking_uri)
    return mlflow


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


def _read_csv(path: str | Path):
    pd = importlib.import_module("pandas")
    return pd.read_csv(path)


def _model_name(args: argparse.Namespace, cfg: Config) -> str:
    return getattr(args, "model_name", None) or cfg.train.model_name


def _client(mlflow):
    client_factory = getattr(mlflow, "MlflowClient", None)
    if client_factory is None:
        client_factory = mlflow.tracking.MlflowClient
    return client_factory()


def _load_model(mlflow, model_uri: str):
    sklearn_module = getattr(mlflow, "sklearn", None)
    if sklearn_module is None:
        sklearn_module = importlib.import_module("mlflow.sklearn")
    return sklearn_module.load_model(model_uri)


def _save_model(
    mlflow,
    model,
    destination: Path,
    *,
    decision_threshold: float = 0.5,
    model_name: str = "unknown",
    model_version: str = "local",
    model_alias: str = "local",
) -> None:
    sklearn_module = getattr(mlflow, "sklearn", None)
    if sklearn_module is None:
        sklearn_module = importlib.import_module("mlflow.sklearn")
    destination.parent.mkdir(parents=True, exist_ok=True)
    sklearn_module.save_model(model, str(destination))
    write_serving_metadata(
        destination,
        decision_threshold=decision_threshold,
        model_name=model_name,
        model_version=model_version,
        model_alias=model_alias,
    )
    write_sha256_manifest(destination)


def _model_name_from_uri(model_uri: str) -> str | None:
    match = re.match(r"^models:/([^/@]+)(?:[/@]|$)", model_uri)
    return match.group(1) if match else None


def _version_from_uri(model_uri: str) -> str | None:
    match = re.match(r"^models:/[^/@]+/([^/@]+)/?$", model_uri)
    return match.group(1) if match else None


def _alias_from_uri(model_uri: str) -> str | None:
    match = re.match(r"^models:/[^/@]+@([^/@]+)/?$", model_uri)
    return match.group(1) if match else None


def _latest_version(client, name: str) -> str | None:
    versions = client.get_latest_versions(name)
    if not versions:
        return None
    return str(max(versions, key=lambda item: int(item.version)).version)


def _version_for_alias(client, name: str, alias: str) -> str:
    return str(client.get_model_version_by_alias(name, alias).version)


def _set_model_alias(client, name: str, alias: str, version: str) -> None:
    """Use the shared locked registry implementation."""
    from mlops.registry import set_model_alias

    set_model_alias(client, name, alias, version)


def _resolve_model(
    cfg: Config,
    args: argparse.Namespace,
    mlflow,
    *,
    require_version: bool = False,
) -> tuple[str, str | None]:
    """Return a loadable model URI and, when known, its registered version."""
    explicit_uri = getattr(args, "model_uri", None)
    name = _model_name_from_uri(explicit_uri) if explicit_uri else None
    name = name or _model_name(args, cfg)
    version = getattr(args, "version", None)
    source_alias = getattr(args, "source_alias", None)
    if source_alias is None and not require_version:
        # evaluate/export use --alias as their source selector. Promotion never
        # reaches this branch because its explicit alias flags are mandatory.
        source_alias = getattr(args, "alias", None)
    run_id = getattr(args, "run_id", None)
    client = None

    def get_client():
        nonlocal client
        if client is None:
            client = _client(mlflow)
        return client

    if explicit_uri:
        uri_version = _version_from_uri(explicit_uri)
        uri_alias = _alias_from_uri(explicit_uri)
        if version is not None or source_alias or run_id:
            raise ValueError(
                "Conflicting model selectors: --model-uri cannot be combined with "
                "--version, --source-alias/--alias, or --run-id"
            )
        if uri_version is not None:
            version = uri_version
        elif uri_alias:
            version = _version_for_alias(get_client(), name, uri_alias)
        elif require_version:
            raise ValueError("Promotion requires an explicit version or source alias")
        if _model_name_from_uri(explicit_uri) and version is not None:
            # Load exactly the version that will be evaluated/exported, even
            # when the input URI used an alias that could move concurrently.
            return f"models:/{name}/{version}", version
        return explicit_uri, version

    if sum(value is not None for value in (version, source_alias, run_id)) > 1:
        raise ValueError(
            "Conflicting model selectors: choose only one of --version, "
            "--source-alias/--alias, or --run-id"
        )

    if run_id:
        versions = get_client().search_model_versions(f"run_id='{run_id}'")
        if not versions:
            raise ValueError(f"No registered model version found for run_id={run_id!r}.")
        selected = max(versions, key=lambda item: int(item.version))
        version = str(selected.version)
        return f"models:/{name}/{version}", version

    if source_alias:
        version = _version_for_alias(get_client(), name, source_alias)
        return f"models:/{name}/{version}", version

    if version is not None:
        version = str(version)
        return f"models:/{name}/{version}", version

    raise ValueError(
        f"No model selector supplied for {name!r}; use --version, --source-alias, "
        "--run-id, or --model-uri"
    )


def _source_alias(args: argparse.Namespace) -> str | None:
    return getattr(args, "source_alias", None) or getattr(args, "alias", None)


def _positive_probabilities(model, features):
    """Compatibility wrapper around the shared positive-class implementation."""
    from mlops.prediction import positive_probabilities

    return positive_probabilities(model, features)


def _evaluate_file(model, data_path: str | Path, decision_threshold: float = 0.5) -> dict[str, Any]:
    from mlops.data.preprocess import split_features_target
    from mlops.validation import validate_dataframe

    frame = _read_csv(data_path)
    validate_dataframe(frame, require_target=True)
    features, target = split_features_target(frame)
    from mlops.prediction import predict_with_threshold

    probabilities, predictions = predict_with_threshold(model, features, decision_threshold)
    return evaluate_model(target, predictions, probabilities)


def _cmd_data(args: argparse.Namespace) -> int:
    cfg = _config_for(args)
    frame = generate_customer_data(cfg)
    train_path, test_path = save_data(frame, cfg)
    print(f"Saved training data to {train_path}")
    print(f"Saved test data to {test_path}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = _config_for(args)
    train_path = getattr(args, "train_path", None)
    test_path = getattr(args, "test_path", None)
    if bool(train_path) != bool(test_path):
        raise ValueError("--train-path and --test-path must be supplied together.")

    if train_path is None:
        frame = generate_customer_data(cfg)
        train_path, test_path = save_data(frame, cfg)
    else:
        train_path = resolve_path(cfg, train_path)
        test_path = resolve_path(cfg, test_path)

    summary = train(cfg, train_path, test_path)
    print("\n=== Training summary ===")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    cfg = _config_for(args)
    _resolve_tracking(cfg)
    os.environ["MLFLOW_TRACKING_URI"] = cfg.train.tracking_uri
    uvicorn = importlib.import_module("uvicorn")
    uvicorn.run(
        "mlops.serving.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    cfg = _config_for(args)
    mlflow = _get_mlflow(cfg)
    model_uri, version = _resolve_model(cfg, args, mlflow)
    model = _load_model(mlflow, model_uri)
    data_path = resolve_path(cfg, args.data)
    metrics = _evaluate_file(model, data_path, cfg.model.decision_threshold)
    _print_json({"model_uri": model_uri, "version": version, "metrics": metrics})
    if getattr(args, "output", None):
        output_path = resolve_path(cfg, args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    return 0


def _cmd_promote(args: argparse.Namespace) -> int:
    cfg = _config_for(args)
    if args.alias:
        raise ValueError(
            "For promotion, use --source-alias and --target-alias; --alias is not accepted"
        )
    has_source = any(
        getattr(args, key, None) for key in ("model_uri", "version", "run_id", "source_alias")
    )
    if not has_source or not args.target_alias:
        raise ValueError(
            "Promotion requires an explicit source selector (--source-alias, --version, "
            "--run-id, or --model-uri) and --target-alias"
        )
    mlflow = _get_mlflow(cfg)
    model_uri, version = _resolve_model(cfg, args, mlflow, require_version=True)
    if version is None:
        raise ValueError(
            "Promotion needs a registered version; pass --version, --source-alias, "
            "or a versioned --model-uri."
        )

    model = _load_model(mlflow, model_uri)
    metrics = _evaluate_file(model, resolve_path(cfg, args.data), cfg.model.decision_threshold)
    failures: list[str] = []
    roc_auc = metrics.get("roc_auc")
    f1 = metrics.get("f1")
    if args.min_roc_auc is not None and (roc_auc is None or float(roc_auc) < args.min_roc_auc):
        failures.append(f"roc_auc={roc_auc} < required {args.min_roc_auc}")
    if args.min_f1 is not None and (f1 is None or float(f1) < args.min_f1):
        failures.append(f"f1={f1} < required {args.min_f1}")
    if failures:
        print("Promotion rejected: " + "; ".join(failures), file=sys.stderr)
        return 1

    name = _model_name_from_uri(model_uri) or _model_name(args, cfg)
    alias = args.target_alias or "champion"
    _set_model_alias(_client(mlflow), name, alias, str(version))
    _print_json(
        {
            "promoted": True,
            "model_name": name,
            "version": version,
            "alias": alias,
            "metrics": metrics,
        }
    )
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    cfg = _config_for(args)
    mlflow = _get_mlflow(cfg)
    if getattr(args, "alias", None) and not getattr(args, "source_alias", None):
        args.source_alias = args.alias
    model_uri, version = _resolve_model(cfg, args, mlflow)
    model = _load_model(mlflow, model_uri)

    if getattr(args, "output", None):
        destination = resolve_path(cfg, args.output)
    else:
        destination = resolve_path(cfg, cfg.train.model_name)
    name = _model_name_from_uri(model_uri) or _model_name(args, cfg)
    threshold = cfg.model.decision_threshold
    if version is not None:
        version_obj = _client(mlflow).get_model_version(name, version)
        tags = getattr(version_obj, "tags", {}) or {}
        if isinstance(tags, dict):
            threshold = float(tags.get("decision_threshold", threshold))
    source_alias = getattr(args, "source_alias", None) or getattr(args, "alias", None)
    _save_model(
        mlflow,
        model,
        destination,
        decision_threshold=threshold,
        model_name=name,
        model_version=str(version or "local"),
        model_alias=source_alias or "local",
    )
    _print_json({"exported": str(destination), "model_uri": model_uri, "version": version})
    return 0


def _cmd_drift(args: argparse.Namespace) -> int:
    cfg = _config_for(args)
    if args.reference:
        reference_path = resolve_path(cfg, args.reference)
    else:
        reference_path = Path(cfg.data.data_dir) / "train.csv"
    if args.current:
        current_path = resolve_path(cfg, args.current)
    else:
        current_path = Path(cfg.data.data_dir) / "test.csv"

    if args.threshold is None:
        result = compute_drift(reference_path, current_path)
    else:
        result = compute_drift(reference_path, current_path, threshold=args.threshold)
    _print_json(result)
    if getattr(args, "output", None):
        output_path = resolve_path(cfg, args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
    return 0


def _add_model_selection_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model-uri", "--candidate-uri", "--candidate", dest="model_uri", default=None
    )
    parser.add_argument("--model-name", default=None, help="Registered MLflow model name.")
    parser.add_argument("--version", "--model-version", dest="version", default=None)
    parser.add_argument("--source-alias", default=None, help="Source MLflow alias.")
    parser.add_argument("--run-id", default=None, help="MLflow run that produced the model.")
    parser.add_argument(
        "--alias",
        default=None,
        help="Source alias for evaluate/export; promotion uses explicit flags.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mlops", description="Customer-churn MLOps CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    data_parser = subparsers.add_parser("data", help="Generate and split synthetic data.")
    add_common_args(data_parser)
    data_parser.add_argument("--n-samples", type=int, default=None)
    data_parser.add_argument("--data-dir", default=None, help="Override the data directory.")
    data_parser.set_defaults(handler=_cmd_data)

    train_parser = subparsers.add_parser("train", help="Generate data and train a model.")
    add_common_args(train_parser)
    train_parser.add_argument("--n-samples", type=int, default=None)
    train_parser.add_argument("--train-path", default=None)
    train_parser.add_argument("--test-path", default=None)
    train_parser.set_defaults(handler=_cmd_train)

    serve_parser = subparsers.add_parser("serve", help="Start the FastAPI model server.")
    add_common_args(serve_parser)
    serve_parser.add_argument("--host", default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--reload", action="store_true")
    serve_parser.set_defaults(handler=_cmd_serve)

    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate a registered model.")
    add_common_args(evaluate_parser)
    _add_model_selection_args(evaluate_parser)
    evaluate_parser.add_argument(
        "--data", required=True, help="CSV containing features and churn label."
    )
    evaluate_parser.add_argument(
        "--output", default=None, help="Optional metrics JSON destination."
    )
    evaluate_parser.set_defaults(handler=_cmd_evaluate)

    promote_parser = subparsers.add_parser("promote", help="Evaluate and alias a candidate model.")
    add_common_args(promote_parser)
    _add_model_selection_args(promote_parser)
    promote_parser.add_argument(
        "--data", required=True, help="CSV containing features and churn label."
    )
    promote_parser.add_argument("--min-roc-auc", type=float, default=0.5)
    promote_parser.add_argument("--min-f1", type=float, default=0.5)
    promote_parser.add_argument(
        "--target-alias", default=None, help="Alias to set after passing gates."
    )
    promote_parser.set_defaults(handler=_cmd_promote)

    export_parser = subparsers.add_parser("export", help="Load and save a model locally.")
    add_common_args(export_parser)
    _add_model_selection_args(export_parser)
    export_parser.add_argument("--output", "--output-path", dest="output", default=None)
    export_parser.set_defaults(handler=_cmd_export)

    drift_parser = subparsers.add_parser("drift", help="Compare reference and current datasets.")
    add_common_args(drift_parser)
    drift_parser.add_argument(
        "--reference", "--baseline", "--reference-data", dest="reference", default=None
    )
    drift_parser.add_argument("--current", "--data", "--current-data", dest="current", default=None)
    drift_parser.add_argument("--threshold", type=float, default=None)
    drift_parser.add_argument("--output", default=None, help="Optional drift JSON destination.")
    drift_parser.set_defaults(handler=_cmd_drift)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args) or 0)
    except ConfigError as exc:
        parser.exit(2, f"mlops: configuration error: {exc}\n")
    except ValueError as exc:
        print(f"mlops: error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"mlops: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
