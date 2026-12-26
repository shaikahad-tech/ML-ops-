"""Prometheus instrumentation for the serving application.

A private collector registry is used instead of the process-wide default
registry.  This keeps importing or reloading the serving app from registering
the same metrics twice and makes the metrics straightforward to test.

``prometheus_client`` is a locked project dependency. The small fallback keeps
minimal test environments usable, while normal serving exports Prometheus text.
"""

from __future__ import annotations

import threading
from typing import Any

try:  # pragma: no cover - which branch runs depends on the runtime image
    from prometheus_client import (
        CONTENT_TYPE_LATEST,
        CollectorRegistry,
        Counter,
        Histogram,
        Info,
        generate_latest,
    )
except ImportError:  # pragma: no cover - exercised in minimal runtime images
    CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"
    CollectorRegistry = None
    Counter = None
    Histogram = None
    Info = None
    generate_latest = None


REQUEST_METRIC_NAME = "mlops_requests_total"
LATENCY_METRIC_NAME = "mlops_request_duration_seconds"
MODEL_METRIC_NAME = "mlops_model_info"

# The label names are part of the public /model/info contract.  Keep them in
# one place so the endpoint and the collectors cannot drift apart.
METRIC_DEFINITIONS: dict[str, tuple[str, ...]] = {
    REQUEST_METRIC_NAME: ("method", "path", "status"),
    LATENCY_METRIC_NAME: ("method", "path", "status"),
    MODEL_METRIC_NAME: ("model_name", "model_version", "model_alias"),
}

if CollectorRegistry is not None:  # pragma: no cover - depends on optional package
    registry = CollectorRegistry()
    REQUEST_COUNT = Counter(
        REQUEST_METRIC_NAME,
        "Total HTTP requests handled by the serving API.",
        list(METRIC_DEFINITIONS[REQUEST_METRIC_NAME]),
        registry=registry,
    )
    REQUEST_LATENCY = Histogram(
        LATENCY_METRIC_NAME,
        "HTTP request latency in seconds.",
        list(METRIC_DEFINITIONS[LATENCY_METRIC_NAME]),
        registry=registry,
    )
    # Info appends the conventional ``_info`` suffix to the sample name.
    MODEL_INFO = Info(
        "mlops_model",
        "Information about the currently loaded model.",
        registry=registry,
    )
else:  # pragma: no cover - depends on optional package
    registry = None
    REQUEST_COUNT = None
    REQUEST_LATENCY = None
    MODEL_INFO = None

# Upper-case and lower-case aliases make the instrumentation convenient to
# use from small integrations without creating additional collectors.
REGISTRY = registry
REQUEST_COUNTER = REQUEST_COUNT
REQUESTS_TOTAL = REQUEST_COUNT
REQUEST_DURATION = REQUEST_LATENCY
MODEL_INFO_METRIC = MODEL_INFO

_METADATA_LOCK = threading.Lock()
_FALLBACK_LOCK = threading.Lock()
_DEFAULT_MODEL_METADATA = {
    "model_name": "churn-classifier",
    "model_version": "unknown",
    "model_alias": "champion",
}
_MODEL_METADATA: dict[str, str] = dict(_DEFAULT_MODEL_METADATA)
if MODEL_INFO is not None:  # pragma: no cover - depends on optional package
    MODEL_INFO.info(dict(_MODEL_METADATA))
# These structures are used only when prometheus_client is unavailable.  They
# also provide a useful, dependency-free text fallback for minimal images.
_FALLBACK_REQUESTS: dict[tuple[str, str, str], int] = {}
_FALLBACK_LATENCIES: dict[tuple[str, str, str], list[float]] = {}


def get_available_metrics() -> list[str]:
    """Return the metric names exposed by this module."""

    return list(METRIC_DEFINITIONS)


def get_metric_definitions() -> dict[str, list[str]]:
    """Return available metric names and their Prometheus label names."""

    return {name: list(labels) for name, labels in METRIC_DEFINITIONS.items()}


def get_metric_tags() -> list[str]:
    """Return the distinct tags available on the exported metrics."""

    return list(dict.fromkeys(tag for labels in METRIC_DEFINITIONS.values() for tag in labels))


def get_model_metadata() -> dict[str, str]:
    """Return a copy of the metadata attached to the model-info metric."""

    with _METADATA_LOCK:
        return dict(_MODEL_METADATA)


def set_model_info(
    model_name: str | None = None,
    model_version: str | None = None,
    model_alias: str | None = None,
    **extra_tags: Any,
) -> None:
    """Set model metadata on the custom registry.

    ``name``, ``version`` and ``alias`` are accepted as keyword aliases for
    callers that use the shorter terminology.  Extra tags are retained in the
    metadata and, when valid Prometheus label names, on the info metric too.
    """

    model_name = model_name or extra_tags.pop("name", None) or "unknown"
    model_version = model_version or extra_tags.pop("version", None) or "unknown"
    model_alias = model_alias or extra_tags.pop("alias", None) or "unknown"
    info = {
        "model_name": str(model_name),
        "model_version": str(model_version),
        "model_alias": str(model_alias),
    }
    for key, value in extra_tags.items():
        if key.isidentifier() and not key.startswith("_"):
            info[key] = str(value)

    with _METADATA_LOCK:
        _MODEL_METADATA.clear()
        _MODEL_METADATA.update(info)

    if MODEL_INFO is not None:  # pragma: no cover - depends on optional package
        # Replacing the info value avoids accumulating stale label sets when a
        # deployment switches model versions during its lifetime.
        clear = getattr(MODEL_INFO, "clear", None)
        if callable(clear):
            clear()
        MODEL_INFO.info(info)


def record_request(
    method: str,
    path: str | None = None,
    status: int | str = 200,
    duration: float = 0.0,
    *,
    endpoint: str | None = None,
    status_code: int | str | None = None,
    latency: float | None = None,
) -> None:
    """Record one request counter and latency observation.

    ``endpoint``, ``status_code`` and ``latency`` are accepted as aliases to
    keep the helper convenient for middleware and direct use in tests.
    """

    path = path if path is not None else endpoint or "unknown"
    status = status_code if status_code is not None else status
    duration = latency if latency is not None else duration
    duration = max(0.0, float(duration))
    labels = {
        "method": str(method),
        "path": str(path),
        "status": str(status),
    }

    if REQUEST_COUNT is not None and REQUEST_LATENCY is not None:  # pragma: no cover
        REQUEST_COUNT.labels(**labels).inc()
        REQUEST_LATENCY.labels(**labels).observe(duration)
        return

    key = (labels["method"], labels["path"], labels["status"])
    with _FALLBACK_LOCK:
        _FALLBACK_REQUESTS[key] = _FALLBACK_REQUESTS.get(key, 0) + 1
        _FALLBACK_LATENCIES.setdefault(key, []).append(duration)


# A descriptive alias for middleware authored by callers.
observe_request = record_request


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _fallback_metrics() -> bytes:
    """Render a small valid text exposition when the client is missing."""

    lines = [
        "# HELP mlops_requests_total Total HTTP requests handled by the serving API.",
        "# TYPE mlops_requests_total counter",
    ]
    with _FALLBACK_LOCK:
        requests = dict(_FALLBACK_REQUESTS)
        latencies = {key: list(values) for key, values in _FALLBACK_LATENCIES.items()}
    for (method, path, status), count in requests.items():
        labels = ",".join(
            f'{key}="{_escape_label(value)}"'
            for key, value in (("method", method), ("path", path), ("status", status))
        )
        lines.append(f"mlops_requests_total{{{labels}}} {count}")
    lines.extend(
        [
            "# HELP mlops_request_duration_seconds HTTP request latency in seconds.",
            "# TYPE mlops_request_duration_seconds histogram",
        ]
    )
    for (method, path, status), values in latencies.items():
        labels = ",".join(
            f'{key}="{_escape_label(value)}"'
            for key, value in (("method", method), ("path", path), ("status", status))
        )
        lines.append(f"mlops_request_duration_seconds_count{{{labels}}} {len(values)}")
        lines.append(f"mlops_request_duration_seconds_sum{{{labels}}} {sum(values)}")
    metadata = get_model_metadata()
    labels = ",".join(f'{key}="{_escape_label(value)}"' for key, value in metadata.items())
    lines.extend(
        [
            "# HELP mlops_model_info Information about the currently loaded model.",
            "# TYPE mlops_model_info gauge",
            f"mlops_model_info{{{labels}}} 1",
        ]
    )
    return ("\n".join(lines) + "\n").encode("utf-8")


def render_metrics() -> bytes:
    """Return Prometheus text for the private registry."""

    if registry is not None and generate_latest is not None:  # pragma: no cover
        return generate_latest(registry)
    return _fallback_metrics()


def get_metrics() -> bytes:
    """Compatibility wrapper returning the rendered metrics payload."""

    return render_metrics()


def get_model_info() -> dict[str, Any]:
    """Return model metadata together with available metric descriptions."""

    definitions = get_metric_definitions()
    return {
        **get_model_metadata(),
        "metric_tags": get_metric_tags(),
        "available_metrics": get_available_metrics(),
        "metric_definitions": definitions,
        # ``metrics`` is retained as a convenient alias for API consumers that
        # want to discover the available tags without scraping /metrics.
        "metrics": definitions,
    }


def reset_metrics() -> None:
    """Clear collected values; intended for isolated tests and local tooling."""

    if registry is not None:  # pragma: no cover - depends on optional package
        for metric in (REQUEST_COUNT, REQUEST_LATENCY, MODEL_INFO):
            if metric is not None:
                metric.clear()
    with _FALLBACK_LOCK:
        _FALLBACK_REQUESTS.clear()
        _FALLBACK_LATENCIES.clear()
    set_model_info(**_DEFAULT_MODEL_METADATA)


__all__ = [
    "CONTENT_TYPE_LATEST",
    "LATENCY_METRIC_NAME",
    "METRIC_DEFINITIONS",
    "MODEL_INFO",
    "MODEL_METRIC_NAME",
    "REGISTRY",
    "REQUEST_COUNT",
    "REQUEST_LATENCY",
    "get_available_metrics",
    "get_metric_definitions",
    "get_metric_tags",
    "get_metrics",
    "get_model_info",
    "get_model_metadata",
    "observe_request",
    "record_request",
    "render_metrics",
    "reset_metrics",
    "set_model_info",
]
