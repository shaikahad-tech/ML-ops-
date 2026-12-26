from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from mlops.artifact import (
    SERVING_METADATA_NAME,
    read_serving_metadata,
    verify_sha256_manifest,
    write_serving_metadata,
    write_sha256_manifest,
)
from mlops.serving import app as app_module

PAYLOAD = {
    "tenure_months": 12,
    "monthly_charges": 85.5,
    "total_charges": 1026.0,
    "num_support_calls": 2,
    "num_products": 2,
    "contract_type": "Month-to-month",
    "internet_service": "Fiber optic",
    "payment_method": "Electronic check",
}


def test_exported_serving_metadata_preserves_threshold_and_manifest(tmp_path: Path):
    model_file = tmp_path / "model.pkl"
    model_file.write_bytes(b"model")
    write_serving_metadata(
        tmp_path,
        decision_threshold=0.3,
        model_name="churn-classifier",
        model_version="7",
        model_alias="champion",
    )
    write_sha256_manifest(tmp_path)

    verify_sha256_manifest(tmp_path, required=True)
    metadata = read_serving_metadata(tmp_path)
    assert metadata["decision_threshold"] == 0.3
    assert metadata["model_version"] == "7"
    assert SERVING_METADATA_NAME in (tmp_path / "SHA256SUMS").read_text(encoding="utf-8")


def test_serving_uses_exported_threshold(monkeypatch, tmp_path: Path):
    model_file = tmp_path / "model.pkl"
    model_file.write_bytes(b"model")
    write_serving_metadata(
        tmp_path,
        decision_threshold=0.3,
        model_name="churn-classifier",
        model_version="7",
        model_alias="champion",
    )
    write_sha256_manifest(tmp_path)
    monkeypatch.setenv("MLOPS_MODEL_PATH", str(tmp_path))
    monkeypatch.delenv("MLOPS_DECISION_THRESHOLD", raising=False)
    monkeypatch.delenv("MLOPS_ENV", raising=False)
    monkeypatch.delenv("MLOPS_REQUIRE_MODEL_MANIFEST", raising=False)
    monkeypatch.setattr(
        app_module.mlflow, "sklearn", SimpleNamespace(load_model=lambda _: object())
    )
    monkeypatch.setattr(app_module, "_MODEL", None)

    app_module._load_model()

    assert app_module._DECISION_THRESHOLD == 0.3
    assert app_module._MODEL_METADATA["model_version"] == "7"
    assert app_module._MODEL_METADATA["model_alias"] == "champion"


def test_production_requires_threshold_metadata_or_explicit_override(monkeypatch, tmp_path: Path):
    (tmp_path / "model.pkl").write_bytes(b"model")
    write_sha256_manifest(tmp_path)
    monkeypatch.setenv("MLOPS_MODEL_PATH", str(tmp_path))
    monkeypatch.setenv("MLOPS_ENV", "production")
    monkeypatch.delenv("MLOPS_DECISION_THRESHOLD", raising=False)
    monkeypatch.setattr(
        app_module.mlflow, "sklearn", SimpleNamespace(load_model=lambda _: object())
    )

    with pytest.raises(RuntimeError, match="serving metadata"):
        app_module._load_model()

    monkeypatch.setenv("MLOPS_DECISION_THRESHOLD", "0.4")
    app_module._load_model()
    assert app_module._DECISION_THRESHOLD == 0.4


def test_chunked_body_over_limit_is_rejected(monkeypatch):
    monkeypatch.delenv("MLOPS_API_KEY", raising=False)
    monkeypatch.delenv("MLOPS_ENV", raising=False)
    monkeypatch.delenv("MLOPS_REQUIRE_AUTH", raising=False)
    monkeypatch.setattr(app_module, "_MODEL", (object(), "1"))
    app_module.reset_rate_limits()
    client = TestClient(app_module.app)
    chunks = [b"x" * (1024 * 1024) for _ in range(3)]

    response = client.post(
        "/predict",
        content=iter(chunks),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 413
    assert response.json() == {"detail": "Request too large"}


def test_chunked_body_within_limit_is_replayed(monkeypatch):
    class Model:
        classes_ = [0, 1]

        def predict_proba(self, frame):
            return [[0.2, 0.8] for _ in range(len(frame))]

    monkeypatch.delenv("MLOPS_API_KEY", raising=False)
    monkeypatch.delenv("MLOPS_ENV", raising=False)
    monkeypatch.delenv("MLOPS_REQUIRE_AUTH", raising=False)
    monkeypatch.setattr(app_module, "_MODEL", (Model(), "1"))
    monkeypatch.setattr(
        app_module,
        "_MODEL_METADATA",
        {"model_name": "test", "model_version": "1", "model_alias": "champion"},
    )
    app_module.reset_rate_limits()
    body = json.dumps(PAYLOAD).encode("utf-8")
    chunks = [body[:7], body[7:19], body[19:]]

    response = TestClient(app_module.app).post(
        "/predict",
        content=iter(chunks),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["churn_probability"] == 0.8
    assert response.json()["churn_label"] == 1


def test_non_ascii_api_key_is_unauthorized_not_500(monkeypatch):
    monkeypatch.setenv("MLOPS_API_KEY", "secret")
    monkeypatch.delenv("MLOPS_ENV", raising=False)
    monkeypatch.delenv("MLOPS_REQUIRE_AUTH", raising=False)
    app_module.reset_rate_limits()
    client = TestClient(app_module.app)

    response = client.post("/predict", json=PAYLOAD, headers={"X-API-Key": "sécret".encode()})

    assert response.status_code == 401
    assert response.json() == {"detail": "Unauthorized"}


def test_registry_lock_covers_bare_file_store_paths(tmp_path: Path, monkeypatch):
    from mlops import registry

    calls = []

    class FakeLock:
        def __init__(self, path, is_singleton):
            calls.append((path, is_singleton))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(registry, "FileLock", FakeLock)
    bare = tmp_path / "mlruns"
    with registry.registry_write_lock(str(bare)):
        pass
    with registry.registry_write_lock(f"file:{bare}"):
        pass

    assert len(calls) == 2
    assert calls[0][0] == calls[1][0]
    assert calls[0][1] is True


def test_promote_rejects_ambiguous_alias_option():
    from mlops.cli import main

    assert main(["promote", "--data", "unused.csv", "--alias", "champion"]) == 2
    assert (
        main(
            [
                "promote",
                "--data",
                "unused.csv",
                "--source-alias",
                "candidate",
                "--alias",
                "staging",
            ]
        )
        == 2
    )


def test_serving_metadata_rejects_invalid_threshold(tmp_path: Path):
    (tmp_path / SERVING_METADATA_NAME).write_text(
        json.dumps({"decision_threshold": "not-a-number"}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="invalid threshold"):
        read_serving_metadata(tmp_path)


def test_export_metadata_uses_registered_version_threshold(monkeypatch, tmp_path: Path):
    from mlops import cli

    class FakeSklearn:
        @staticmethod
        def save_model(model, path):
            Path(path).mkdir(parents=True)
            (Path(path) / "model.pkl").write_bytes(b"model")

    fake_mlflow = SimpleNamespace(sklearn=FakeSklearn())
    destination = tmp_path / "model"
    cli._save_model(
        fake_mlflow,
        object(),
        destination,
        decision_threshold=0.25,
        model_name="churn-classifier",
        model_version="9",
        model_alias="champion",
    )

    metadata = read_serving_metadata(destination)
    assert metadata["decision_threshold"] == 0.25
    assert metadata["model_version"] == "9"
    verify_sha256_manifest(destination, required=True)


def test_model_uri_rejects_conflicting_selectors():
    from mlops.cli import _resolve_model
    from mlops.config import Config

    args = SimpleNamespace(
        model_uri="models:/churn/3",
        model_name=None,
        version=None,
        source_alias="candidate",
        alias=None,
        run_id=None,
    )
    with pytest.raises(ValueError, match="Conflicting model selectors"):
        _resolve_model(Config(), args, object())

    args.model_uri = None
    args.version = "5"
    with pytest.raises(ValueError, match="Conflicting model selectors"):
        _resolve_model(Config(), args, object())


def test_alias_uri_resolves_to_concrete_load_uri(monkeypatch):
    from mlops import cli
    from mlops.config import Config

    class Client:
        def get_model_version_by_alias(self, name, alias):
            assert (name, alias) == ("churn", "candidate")
            return SimpleNamespace(version="7")

    monkeypatch.setattr(cli, "_client", lambda _mlflow: Client())
    args = SimpleNamespace(
        model_uri="models:/churn@candidate",
        model_name=None,
        version=None,
        source_alias=None,
        alias=None,
        run_id=None,
    )
    uri, version = cli._resolve_model(Config(), args, object())
    assert uri == "models:/churn/7"
    assert version == "7"


def test_root_path_is_removed_before_protected_route_matching():
    request = SimpleNamespace(
        url=SimpleNamespace(path="/prefix/predict"), scope={"root_path": "/prefix"}
    )
    assert app_module._request_route_path(request) == "/predict"


def test_rate_limit_client_map_is_bounded(monkeypatch):
    monkeypatch.setattr(app_module, "_MAX_RATE_BUCKET_CLIENTS", 2)
    monkeypatch.setattr(app_module, "_RATE_BUCKET_CLEANUP_SECONDS", 1000)
    app_module.reset_rate_limits()
    assert not app_module._rate_limit_exceeded("a", 10)
    assert not app_module._rate_limit_exceeded("b", 10)
    assert not app_module._rate_limit_exceeded("c", 10)
    assert len(app_module._RATE_BUCKETS) == 2
    app_module.reset_rate_limits()


def test_manifest_without_threshold_fails_before_deserialization(monkeypatch, tmp_path: Path):
    (tmp_path / "model.pkl").write_bytes(b"model")
    write_sha256_manifest(tmp_path)
    monkeypatch.setenv("MLOPS_MODEL_PATH", str(tmp_path))
    monkeypatch.delenv("MLOPS_DECISION_THRESHOLD", raising=False)
    monkeypatch.delenv("MLOPS_ENV", raising=False)
    monkeypatch.delenv("MLOPS_REQUIRE_MODEL_MANIFEST", raising=False)

    def unexpected_load(_path):
        raise AssertionError("model must not be deserialized without threshold metadata")

    monkeypatch.setattr(app_module.mlflow, "sklearn", SimpleNamespace(load_model=unexpected_load))
    with pytest.raises(RuntimeError, match="metadata"):
        app_module._load_model()
