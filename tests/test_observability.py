"""Tests for the serving app's private Prometheus registry."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from mlops import observability


@pytest.fixture(autouse=True)
def clean_metrics():
    observability.reset_metrics()
    observability.set_model_info("churn-classifier", "7", "champion")
    yield
    observability.reset_metrics()


def test_custom_registry_records_requests_latency_and_model_info():
    prometheus_client = pytest.importorskip("prometheus_client")

    assert observability.registry is not prometheus_client.REGISTRY
    observability.record_request("POST", "/predict", 200, 0.25)
    observability.set_model_info("churn-classifier", "8", "champion")

    payload = observability.render_metrics().decode("utf-8")
    assert "mlops_requests_total" in payload
    assert 'path="/predict"' in payload
    assert "mlops_request_duration_seconds_bucket" in payload
    assert "mlops_model_info" in payload
    assert 'model_version="8"' in payload


def test_model_info_exposes_available_metric_tags():
    info = observability.get_model_info()

    assert info["model_name"] == "churn-classifier"
    assert info["model_version"] == "7"
    assert info["model_alias"] == "champion"
    assert {"method", "path", "status", "model_name"} <= set(info["metric_tags"])
    assert info["metrics"]["mlops_requests_total"] == ["method", "path", "status"]


def test_metrics_endpoint_uses_custom_registry():
    from mlops.serving import app as app_module

    response = TestClient(app_module.app).get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "mlops_requests_total" in response.text
    assert "mlops_model_info" in response.text
