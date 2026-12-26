import hashlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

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


def test_rate_limit_buckets(monkeypatch):
    app_module.reset_rate_limits()
    assert not app_module._rate_limit_exceeded("client", 2)
    assert not app_module._rate_limit_exceeded("client", 2)
    assert app_module._rate_limit_exceeded("client", 2)


def test_api_key_and_ready_errors_are_generic(monkeypatch):
    monkeypatch.setenv("MLOPS_API_KEY", "secret")
    monkeypatch.setattr(app_module, "_MODEL", None)
    monkeypatch.setattr(
        app_module, "_load_model", lambda: (_ for _ in ()).throw(RuntimeError("secret path"))
    )
    client = TestClient(app_module.app)
    assert client.post("/predict", json=PAYLOAD).status_code == 401
    assert client.get("/ready").status_code == 503
    assert "secret path" not in client.get("/ready").text


def test_batch_accepts_exactly_1000_rows(monkeypatch):
    class Model:
        classes_ = [0, 1]

        def predict_proba(self, frame):
            return np.tile([0.4, 0.6], (len(frame), 1))

    monkeypatch.setattr(app_module, "_MODEL", (Model(), "1"))
    monkeypatch.setattr(
        app_module,
        "_MODEL_METADATA",
        {"model_name": "test", "model_version": "1", "model_alias": "champion"},
    )
    response = TestClient(app_module.app).post("/predict/batch", json=[PAYLOAD] * 1000)
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 1000


def test_export_manifest_detects_tampering(tmp_path):
    artifact = tmp_path / "model.pkl"
    artifact.write_bytes(b"model")
    digest = hashlib.sha256(b"model").hexdigest()
    (tmp_path / "SHA256SUMS").write_text(f"{digest}  model.pkl\n", encoding="utf-8")
    app_module._verify_local_model(tmp_path)
    artifact.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="integrity"):
        app_module._verify_local_model(tmp_path)
