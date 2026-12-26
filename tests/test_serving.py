"""Smoke test for the FastAPI app using TestClient (no live model needed)."""

from fastapi.testclient import TestClient


def test_health_endpoint():
    from mlops.serving import app as app_module

    client = TestClient(app_module.app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_input_validation():
    """Missing required fields should be rejected with 422."""
    from mlops.serving import app as app_module

    client = TestClient(app_module.app)
    response = client.post("/predict", json={"tenure_months": 5})
    assert response.status_code == 422


def test_web_ui_uses_ready_dynamic_metadata_and_accessible_fallbacks():
    from mlops.serving import app as app_module

    html = (app_module._STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert "fetch('/ready')" in html
    assert "fetch('/model/info')" in html
    assert "valueAsNumber" in html
    assert "parseInt" not in html
    assert "Array.isArray(detail)" in html
    assert "<noscript>" in html
    assert 'role="alert"' in html
    assert "statAccuracy" not in html
