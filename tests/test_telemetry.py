"""Tests for optional, idempotent OpenTelemetry initialization."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from mlops import telemetry


@pytest.fixture(autouse=True)
def reset_telemetry_state(monkeypatch):
    monkeypatch.setattr(telemetry, "_PROVIDER_CONFIGURED", False)
    monkeypatch.setattr(telemetry, "_PROVIDER", None)
    monkeypatch.setattr(telemetry, "_INITIALIZED", False)
    monkeypatch.setattr(telemetry, "_INSTRUMENTED_APP_IDS", set())
    monkeypatch.delenv("OTEL_ENABLED", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)


def _fake_otel(monkeypatch, instrumentor=None):
    package = ModuleType("opentelemetry")
    package.__path__ = []
    trace = SimpleNamespace()
    package.trace = trace
    monkeypatch.setitem(sys.modules, "opentelemetry", package)
    if instrumentor is not None:
        instrumentation = ModuleType("opentelemetry.instrumentation")
        instrumentation.__path__ = []
        fastapi_module = ModuleType("opentelemetry.instrumentation.fastapi")
        fastapi_module.FastAPIInstrumentor = instrumentor
        monkeypatch.setitem(sys.modules, "opentelemetry.instrumentation", instrumentation)
        monkeypatch.setitem(sys.modules, "opentelemetry.instrumentation.fastapi", fastapi_module)
    return trace


def test_disabled_telemetry_is_a_noop(monkeypatch):
    provider_factory = Mock()
    monkeypatch.setattr(telemetry, "_new_provider", provider_factory)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")

    assert telemetry.initialize_telemetry() is None
    provider_factory.assert_not_called()
    assert telemetry._PROVIDER_CONFIGURED is False


def test_enabled_telemetry_requires_endpoint(monkeypatch):
    monkeypatch.setenv("OTEL_ENABLED", "true")
    provider_factory = Mock()
    monkeypatch.setattr(telemetry, "_new_provider", provider_factory)

    assert telemetry.initialize_telemetry() is None
    provider_factory.assert_not_called()


def test_enabled_telemetry_initializes_provider_only_once(monkeypatch):
    trace = _fake_otel(monkeypatch)
    provider = object()
    provider_factory = Mock(return_value=provider)
    monkeypatch.setattr(telemetry, "_new_provider", provider_factory)
    monkeypatch.setenv("OTEL_ENABLED", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")

    assert telemetry.initialize_telemetry() is provider
    assert telemetry.initialize_telemetry() is provider
    provider_factory.assert_called_once_with(trace, "http://collector:4318")
    assert telemetry._INITIALIZED is True


def test_fastapi_instrumentation_is_not_duplicated(monkeypatch):
    instrumentor = SimpleNamespace(instrument_app=Mock())
    _fake_otel(monkeypatch, instrumentor)
    monkeypatch.setattr(telemetry, "_new_provider", Mock(return_value=object()))
    monkeypatch.setenv("OTEL_ENABLED", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")
    app = object()

    telemetry.initialize_telemetry(app)
    telemetry.initialize_telemetry(app)

    instrumentor.instrument_app.assert_called_once_with(app)
