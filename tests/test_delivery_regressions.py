from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import yaml
from fastapi.testclient import TestClient

from mlops.serving import app as app_module

ROOT = Path(__file__).parents[1]


def test_bearer_metrics_auth_and_invalid_token(monkeypatch):
    monkeypatch.setenv("MLOPS_API_KEY", "secret")
    monkeypatch.delenv("MLOPS_ENV", raising=False)
    monkeypatch.delenv("MLOPS_REQUIRE_AUTH", raising=False)
    app_module.reset_rate_limits()
    client = TestClient(app_module.app)

    assert client.get("/metrics", headers={"Authorization": "Bearer secret"}).status_code == 200
    assert client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_forwarded_proxy_is_trusted_only_from_allowlist(monkeypatch):
    monkeypatch.setenv("MLOPS_TRUSTED_PROXY_IPS", "10.0.0.8")
    monkeypatch.delenv("MLOPS_TRUST_PROXY_HEADERS", raising=False)
    request = SimpleNamespace(
        client=SimpleNamespace(host="10.0.0.8"),
        headers={"X-Forwarded-For": "198.51.100.99, 203.0.113.10"},
    )
    assert app_module._client_key(request) == "203.0.113.10"

    request.client.host = "10.0.0.9"
    assert app_module._client_key(request) == "10.0.0.9"


def test_unknown_urls_use_bounded_metric_label(monkeypatch):
    paths = []
    monkeypatch.setattr(
        app_module.observability,
        "record_request",
        lambda _method, path, *_args, **_kwargs: paths.append(path),
    )
    monkeypatch.delenv("MLOPS_API_KEY", raising=False)
    monkeypatch.delenv("MLOPS_ENV", raising=False)
    monkeypatch.delenv("MLOPS_REQUIRE_AUTH", raising=False)

    response = TestClient(app_module.app).get("/not-a-route/" + "x" * 200)

    assert response.status_code == 404
    assert paths == ["unmatched"]


def test_argo_stable_canary_wiring_and_fail_closed_queries():
    rollout = yaml.safe_load((ROOT / "deploy/argocd/rollout.yaml").read_text(encoding="utf-8"))
    canary = rollout["spec"]["strategy"]["canary"]
    assert canary["stableService"] == "mlops-api"
    assert canary["canaryService"] == "mlops-api-canary"
    assert canary["trafficRouting"]["nginx"]["stableIngress"] == "mlops-api"
    assert "ingress" not in canary

    analysis = yaml.safe_load(
        (ROOT / "deploy/argocd/analysis-template.yaml").read_text(encoding="utf-8")
    )
    queries = {
        metric["name"]: metric["provider"]["prometheus"]["query"]
        for metric in analysis["spec"]["metrics"]
    }
    assert 'job="mlops-api-canary"' in queries["successful-rate"]
    assert 'job="mlops-api-canary"' in queries["p95-latency"]
    assert queries["successful-rate"].rstrip().endswith("or vector(0)")
    assert queries["p95-latency"].rstrip().endswith("or vector(1)")
    volume = next(
        metric
        for metric in analysis["spec"]["metrics"]
        if metric["name"] == "canary-request-volume"
    )
    assert volume["failureCondition"] == "result[0] <= 0"
    assert 'job="mlops-api-canary"' in volume["provider"]["prometheus"]["query"]


def test_public_ingress_does_not_expose_metrics():
    for relative in ("deploy/kubernetes/api-ingress.yaml", "deploy/argocd/ingress.yaml"):
        ingress = yaml.safe_load((ROOT / relative).read_text(encoding="utf-8"))
        paths = ingress["spec"]["rules"][0]["http"]["paths"]
        assert all(item["path"] != "/metrics" for item in paths)
        root = next(item for item in paths if item["path"] == "/")
        assert root["pathType"] == "Exact"


def test_prometheus_example_uses_two_authenticated_jobs():
    config = yaml.safe_load((ROOT / "deploy/monitoring/prometheus.yml").read_text(encoding="utf-8"))
    jobs = {job["job_name"]: job for job in config["scrape_configs"]}
    assert set(jobs) == {"mlops-api", "mlops-api-canary"}
    for job in jobs.values():
        assert job["metrics_path"] == "/metrics"
        assert job["authorization"]["credentials_file"].endswith("mlops-api-key")
        assert "credentials" not in job["authorization"]


def test_dvc_shipping_config_is_not_ignored():
    for relative in (".dvc/config", ".dvc/.gitignore"):
        result = subprocess.run(["git", "check-ignore", "-q", relative], cwd=ROOT, check=False)
        assert result.returncode != 0, f"{relative} must be shipped"
    result = subprocess.run(
        ["git", "check-ignore", "-q", ".dvc/config.local"], cwd=ROOT, check=False
    )
    assert result.returncode == 0
