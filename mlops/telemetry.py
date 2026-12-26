"""Optional OpenTelemetry initialization for the serving application.

OpenTelemetry packages are locked project dependencies. Imports happen inside
:func:`initialize_telemetry`, and telemetry failures never prevent the FastAPI
application from starting.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

logger = logging.getLogger(__name__)

_LOCK = threading.RLock()
_PROVIDER_CONFIGURED = False
_PROVIDER: Any = None
# Kept as a public-ish compatibility flag for callers that used the original
# initialization helper.  The app-id set below is the authoritative guard for
# FastAPI instrumentation.
_INITIALIZED = False
_INSTRUMENTED_APP_IDS: set[int] = set()

_TRUE_VALUES = {"1", "true", "yes", "on"}


def _enabled() -> bool:
    return os.getenv("OTEL_ENABLED", "").strip().lower() in _TRUE_VALUES


def telemetry_enabled() -> bool:
    """Return whether both required telemetry environment settings are present."""

    return _enabled() and bool(os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip())


def _new_provider(trace: Any, endpoint: str) -> Any:
    """Create and install a provider, respecting an existing real provider."""

    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
    except ImportError:
        # gRPC is a fallback for installations that only include that exporter.
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter,
        )

    get_provider = getattr(trace, "get_tracer_provider", None)
    existing = get_provider() if callable(get_provider) else None
    if existing is not None:
        is_sdk_provider = isinstance(existing, TracerProvider)
        is_otel_provider = (
            existing.__class__.__module__.startswith("opentelemetry.")
            and existing.__class__.__name__ != "ProxyTracerProvider"
        )
        if is_sdk_provider or is_otel_provider:
            return existing

    provider = TracerProvider()
    exporter = OTLPSpanExporter(endpoint=endpoint)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return provider


def _instrument_app(app: Any) -> None:
    """Instrument one FastAPI app at most once."""

    app_id = id(app)
    if app_id in _INSTRUMENTED_APP_IDS:
        return
    if getattr(app, "_is_instrumented_by_opentelemetry", False):
        _INSTRUMENTED_APP_IDS.add(app_id)
        return

    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    except ImportError:
        logger.warning("OpenTelemetry FastAPI instrumentation is not installed")
        return

    try:
        FastAPIInstrumentor.instrument_app(app)
    except Exception:
        # Telemetry is optional and must not turn a healthy inference service
        # into an unavailable one.  The exception stays in server logs only.
        logger.exception("Could not instrument FastAPI with OpenTelemetry")
        return
    _INSTRUMENTED_APP_IDS.add(app_id)


def initialize_telemetry(app: Any | None = None) -> Any | None:
    """Initialize OpenTelemetry once when explicitly enabled.

    Both ``OTEL_ENABLED`` and ``OTEL_EXPORTER_OTLP_ENDPOINT`` must be set.  The
    optional FastAPI instrumentor is applied to ``app`` once, while the tracer
    provider and exporter are shared by subsequent calls.  ``None`` is returned
    when telemetry is disabled or its optional dependencies are unavailable.
    """

    global _PROVIDER, _PROVIDER_CONFIGURED, _INITIALIZED

    if not telemetry_enabled():
        return None
    endpoint = os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"].strip()

    with _LOCK:
        if not _PROVIDER_CONFIGURED:
            try:
                from opentelemetry import trace

                provider = _new_provider(trace, endpoint)
                _PROVIDER = provider
            except ImportError:
                logger.warning(
                    "OpenTelemetry is enabled but its optional packages are not installed"
                )
                return None
            except Exception:
                logger.exception("Could not initialize OpenTelemetry")
                return None
            _PROVIDER_CONFIGURED = True
            _INITIALIZED = True
        else:
            provider = _PROVIDER

        if app is not None:
            _instrument_app(app)
        return provider


# Common naming variants for applications that prefer a shorter helper.
init_telemetry = initialize_telemetry
setup_telemetry = initialize_telemetry


__all__ = [
    "init_telemetry",
    "initialize_telemetry",
    "setup_telemetry",
    "telemetry_enabled",
]
