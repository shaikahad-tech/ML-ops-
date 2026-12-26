"""Configuration loading, validation, and path resolution.

The YAML representation is deliberately small and strict: unknown keys and
values of the wrong type are configuration errors rather than silently
ignored typos.  CLI values are applied only after the YAML file has been
validated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, get_type_hints

import yaml


class ConfigError(ValueError):
    """Raised when a configuration mapping is invalid."""


@dataclass
class DataConfig:
    n_samples: int = 5000
    test_size: float = 0.2
    random_state: int = 42
    churn_positive_rate: float = 0.265
    data_dir: str = "data"


@dataclass
class ModelConfig:
    name: str = "random_forest"
    n_estimators: int = 300
    max_depth: int = 12
    min_samples_split: int = 5
    min_samples_leaf: int = 2
    random_state: int = 42
    class_weight: str = "balanced_subsample"
    decision_threshold: float = 0.5


@dataclass
class TrainConfig:
    experiment_name: str = "churn-prediction"
    run_name: str = "baseline"
    tracking_uri: str = "file:./mlruns"
    register_model: bool = True
    model_name: str = "churn-classifier"


@dataclass
class Config:
    seed: int = 42
    version: str = "v1"
    output_dir: str = "."
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        """Load and validate a YAML configuration file."""
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        # An empty YAML file is equivalent to an empty mapping.  Non-mapping
        # YAML documents are rejected by from_dict with a useful message.
        if raw is None:
            raw = {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Config:
        """Build a config from a mapping, rejecting unknown keys and bad types.

        When a nested section is present in YAML and omits ``random_state``,
        it inherits the top-level ``seed``.  Explicit nested random states are
        always preserved.  Omitted sections retain their dataclass defaults;
        this also keeps ``Config.from_dict({"seed": ...})`` backwards
        compatible for callers that only override the global seed.
        """
        if not isinstance(raw, Mapping):
            raise ConfigError(f"Configuration root must be a mapping, got {type(raw).__name__}.")
        raw = dict(raw)
        _check_keys(raw, {"seed", "version", "output_dir", "data", "model", "train"}, "config")

        seed = raw.get("seed", 42)
        _validate_value("seed", seed, int)
        version = raw.get("version", "v1")
        _validate_value("version", version, str)
        output_dir = raw.get("output_dir", ".")
        _validate_path_value("output_dir", output_dir)

        sections: dict[str, Any] = {}
        for section_name, section_type in (
            ("data", DataConfig),
            ("model", ModelConfig),
            ("train", TrainConfig),
        ):
            section_raw = raw.get(section_name, {})
            if not isinstance(section_raw, Mapping):
                raise ConfigError(
                    f"config.{section_name} must be a mapping, got {type(section_raw).__name__}."
                )
            section_raw = dict(section_raw)
            allowed = {item.name for item in _dataclass_fields(section_type)}
            _check_keys(section_raw, allowed, f"config.{section_name}")

            # A section explicitly present in YAML inherits an omitted nested
            # seed from the global seed.  Never overwrite an explicit value.
            if "seed" in raw and "random_state" not in section_raw:
                if section_name in {"data", "model"}:
                    section_raw["random_state"] = seed

            for key, value in section_raw.items():
                expected = _section_types(section_type)[key]
                if key in {"data_dir", "output_dir"}:
                    _validate_path_value(f"config.{section_name}.{key}", value)
                else:
                    _validate_value(f"config.{section_name}.{key}", value, expected)
            _validate_section_ranges(section_name, section_raw)
            sections[section_name] = section_type(**section_raw)

        return cls(
            seed=seed,
            version=version,
            output_dir=str(output_dir),
            data=sections["data"],
            model=sections["model"],
            train=sections["train"],
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def fingerprint(self) -> str:
        """Stable hash of the config, used for run naming and artifact paths."""
        payload = json.dumps(self.to_dict(), sort_keys=True, default=str).encode()
        return hashlib.sha256(payload).hexdigest()[:12]


def _dataclass_fields(config_type: type) -> tuple[Any, ...]:
    # Local import avoids making dataclasses.fields part of the public API.
    from dataclasses import fields

    return tuple(fields(config_type))


def _section_types(config_type: type) -> dict[str, type]:
    return get_type_hints(config_type)


def _check_keys(raw: Mapping[str, Any], allowed: set[str], prefix: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        choices = ", ".join(sorted(allowed))
        raise ConfigError(
            f"Unknown configuration key(s) at {prefix}: {', '.join(unknown)}. "
            f"Allowed keys: {choices}."
        )


def _validate_value(path: str, value: Any, expected: type) -> None:
    if value is None:
        raise ConfigError(f"{path} must not be null; expected {expected.__name__}.")
    if expected is int:
        valid = isinstance(value, int) and not isinstance(value, bool)
    elif expected is float:
        valid = isinstance(value, (int, float)) and not isinstance(value, bool)
    else:
        valid = isinstance(value, expected)
    if not valid:
        raise ConfigError(
            f"{path} must be {expected.__name__}, got {type(value).__name__}: {value!r}."
        )


def _validate_path_value(path: str, value: Any) -> None:
    if value is None:
        raise ConfigError(f"{path} must not be null; expected a path string.")
    if not isinstance(value, (str, Path)):
        raise ConfigError(f"{path} must be a path string, got {type(value).__name__}: {value!r}.")


def _validate_section_ranges(section: str, values: Mapping[str, Any]) -> None:
    if section == "data":
        if "n_samples" in values and values["n_samples"] <= 0:
            raise ConfigError("config.data.n_samples must be greater than zero.")
        if "test_size" in values and not 0 < float(values["test_size"]) < 1:
            raise ConfigError("config.data.test_size must be between 0 and 1.")
        if "churn_positive_rate" in values and not 0 <= float(values["churn_positive_rate"]) <= 1:
            raise ConfigError("config.data.churn_positive_rate must be between 0 and 1.")
    elif section == "model":
        for key in ("n_estimators", "max_depth", "min_samples_split", "min_samples_leaf"):
            if key in values and values[key] <= 0:
                raise ConfigError(f"config.model.{key} must be greater than zero.")
        if "decision_threshold" in values and not 0 < float(values["decision_threshold"]) < 1:
            raise ConfigError("config.model.decision_threshold must be between 0 and 1.")


def resolve_path(cfg: Config, value: str | Path) -> Path:
    """Resolve a path relative to ``cfg.output_dir`` unless it is absolute.

    Already output-relative paths are left alone.  This makes the helper safe
    for callers that resolve a config once and then pass it through a module
    which resolves the same value again.
    """
    if not isinstance(value, (str, Path)):
        raise TypeError(f"Path value must be a string or Path, got {type(value).__name__}.")
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    output_dir = Path(cfg.output_dir).expanduser()
    if output_dir == Path("."):
        return path
    if path == output_dir or output_dir in path.parents:
        return path
    return output_dir / path


def resolve_tracking_uri(cfg: Config, uri: str) -> str:
    """Resolve local MLflow file URIs while leaving remote URIs unchanged."""
    if not isinstance(uri, str):
        raise TypeError(f"Tracking URI must be a string, got {type(uri).__name__}.")
    if not uri.startswith("file:"):
        return uri
    if Path(cfg.output_dir).expanduser() == Path("."):
        # With no output root override, preserve the original URI spelling.
        return uri

    raw_path = uri[len("file:") :]
    resolved = resolve_path(cfg, raw_path)
    # Preserve the common file:///absolute/path spelling as well as the
    # file:./relative/path spelling used by the original project.
    if raw_path.startswith("//"):
        return f"file://{resolved.as_posix()}"
    return f"file:{resolved.as_posix()}"


def load_config(cli_args: argparse.Namespace | None = None) -> Config:
    """Load config from an optional YAML file, then apply CLI overrides."""
    config_path = getattr(cli_args, "config", None) if cli_args else None
    if config_path:
        cfg = Config.from_yaml(config_path)
    else:
        cfg = Config()

    if cli_args is not None:
        seed = getattr(cli_args, "seed", None)
        if seed is not None:
            _validate_value("seed", seed, int)
            # A CLI seed is authoritative, including over explicit YAML
            # nested random_state values.
            cfg.seed = seed
            cfg.data.random_state = seed
            cfg.model.random_state = seed

        output_dir = getattr(cli_args, "output_dir", None)
        if output_dir is not None:
            _validate_path_value("output_dir", output_dir)
            cfg.output_dir = str(output_dir)

        n_samples = getattr(cli_args, "n_samples", None)
        if n_samples is not None:
            _validate_value("data.n_samples", n_samples, int)
            if n_samples <= 0:
                raise ConfigError("data.n_samples must be greater than zero.")
            cfg.data.n_samples = n_samples

        for attribute, section, key in (
            ("experiment_name", "train", "experiment_name"),
            ("run_name", "train", "run_name"),
            ("tracking_uri", "train", "tracking_uri"),
        ):
            value = getattr(cli_args, attribute, None)
            if value is not None:
                _validate_value(f"config.{section}.{key}", value, str)
                setattr(getattr(cfg, section), key, value)

    return cfg


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Shared CLI flags added to every subcommand."""
    parser.add_argument("--config", type=str, default=None, help="Path to a YAML config file.")
    parser.add_argument("--seed", type=int, default=None, help="Override the global random seed.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Root directory for relative data, tracking, and export paths.",
    )
    parser.add_argument("--experiment-name", type=str, default=None, help="MLflow experiment name.")
    parser.add_argument("--run-name", type=str, default=None, help="MLflow run name.")
    parser.add_argument("--tracking-uri", type=str, default=None, help="MLflow tracking URI.")
    return parser
