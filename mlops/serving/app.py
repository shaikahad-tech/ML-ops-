"""FastAPI model-serving application.

The app serves a local MLflow artifact when ``MLOPS_MODEL_PATH`` is explicitly
configured, or resolves ``MLOPS_MODEL_ALIAS`` in the MLflow registry.  Model
loading is lazy and protected by a lock so concurrent first requests share one
artifact load.  Client-facing errors intentionally contain no exception text.

Run:
    uvicorn mlops.serving.app:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import logging
import math
import os
import secrets
import threading
import time
from collections import deque
from pathlib import Path
from typing import Annotated, Any, Literal

import mlflow
import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mlops import observability
from mlops.artifact import read_serving_metadata, verify_sha256_manifest
from mlops.data.preprocess import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from mlops.telemetry import initialize_telemetry

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "churn-classifier"
DEFAULT_MODEL_ALIAS = "champion"
DEFAULT_TRACKING_URI = "file:./mlruns"
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
_DISABLE_DOCS = os.getenv("MLOPS_ENV", "").lower() == "production" or os.getenv(
    "MLOPS_DISABLE_DOCS", "true"
).lower() in {"1", "true", "yes", "on"}

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Scores a single customer (or batch) for churn probability.",
    version="0.2.0",
    docs_url=None if _DISABLE_DOCS else "/docs",
    redoc_url=None if _DISABLE_DOCS else "/redoc",
    openapi_url=None if _DISABLE_DOCS else "/openapi.json",
)

# ── Serve the web UI ──────────────────────────────────────────────
_STATIC_DIR = Path(__file__).parent / "static"
if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    """Serve the Minimalist Monochrome prediction UI."""

    index_path = _STATIC_DIR / "index.html"
    if index_path.exists():
        return HTMLResponse(content=index_path.read_text(encoding="utf-8"))
    return HTMLResponse(
        content="<h1>Churn Prediction API</h1><p>Web UI not found. Use POST /predict for predictions.</p>",
        status_code=200,
    )


class CustomerFeatures(BaseModel):
    """One customer's features — order-independent (sent as JSON object)."""

    tenure_months: int = Field(..., ge=0, le=72)
    monthly_charges: float = Field(..., ge=0, le=500)
    total_charges: float = Field(..., ge=0, le=20000)
    num_support_calls: int = Field(..., ge=0, le=50)
    num_products: int = Field(..., ge=1, le=20)
    contract_type: Literal["Month-to-month", "One year", "Two year"]
    internet_service: Literal["DSL", "Fiber optic", "No"]
    payment_method: Literal["Electronic check", "Mailed check", "Bank transfer", "Credit card"]


class PredictionResponse(BaseModel):
    """Response for one prediction."""

    churn_probability: float = Field(..., ge=0, le=1)
    churn_label: int = Field(..., ge=0, le=1)
    model_version: str
    # These fields are optional to preserve compatibility with callers that
    # construct the original three-field response model directly.
    model_name: str | None = None
    model_alias: str | None = None
    latency_ms: float | None = Field(default=None, ge=0)


class BatchPrediction(BaseModel):
    """One item in a batch prediction response."""

    churn_probability: float = Field(..., ge=0, le=1)
    churn_label: int = Field(..., ge=0, le=1)


# A descriptive alias for users of the schema in generated clients.
PredictionItem = BatchPrediction


class BatchPredictionResponse(BaseModel):
    """Response for a bounded batch prediction request."""

    predictions: list[BatchPrediction]
    model_version: str
    model_name: str | None = None
    model_alias: str | None = None
    latency_ms: float | None = Field(default=None, ge=0)


class ModelInfoResponse(BaseModel):
    """Model identity and the metric tags available to API consumers."""

    model_name: str
    model_version: str
    model_alias: str
    source: str = "registry"
    metric_tags: list[str] = Field(default_factory=list)
    available_metrics: list[str] = Field(default_factory=list)
    metric_definitions: dict[str, list[str]] = Field(default_factory=dict)
    # Alias of metric_definitions, useful for simple UI metric discovery.
    metrics: dict[str, list[str]] = Field(default_factory=dict)


# ── Thread-safe model cache ───────────────────────────────────────
_MODEL: tuple[Any, str] | None = None
_MODEL_METADATA: dict[str, str] = {}
_DECISION_THRESHOLD = 0.5
_MODEL_CHECKED_AT = 0.0
_MODEL_LOCK = threading.RLock()
_RATE_BUCKETS: dict[str, deque[float]] = {}
_RATE_LOCK = threading.Lock()
_MAX_RATE_BUCKET_CLIENTS = 10_000
_RATE_BUCKET_IDLE_SECONDS = 300.0
_RATE_BUCKET_CLEANUP_SECONDS = 60.0
_RATE_BUCKET_LAST_CLEANUP = 0.0


def _model_name() -> str:
    return os.getenv("MLOPS_MODEL_NAME") or DEFAULT_MODEL_NAME


def _model_alias() -> str:
    return os.getenv("MLOPS_MODEL_ALIAS") or DEFAULT_MODEL_ALIAS


def _local_metadata(version: str) -> dict[str, str]:
    return {
        "model_name": _model_name(),
        "model_version": str(version),
        "model_alias": "local",
        "source": "local",
    }


def _registry_metadata(name: str, version: str, alias: str) -> dict[str, str]:
    return {
        "model_name": name,
        "model_version": str(version),
        "model_alias": alias,
        "source": "registry",
    }


def _fallback_metadata(version: str) -> dict[str, str]:
    """Build metadata when a test or integration replaces ``_load_model``."""

    if os.environ.get("MLOPS_MODEL_PATH") is not None:
        return _local_metadata(version)
    return _registry_metadata(_model_name(), version, _model_alias())


def _resolve_registry_version(client: Any, name: str, alias: str) -> str:
    """Resolve an alias to a concrete MLflow model version."""

    get_by_alias = getattr(client, "get_model_version_by_alias", None)
    if callable(get_by_alias):
        registered = get_by_alias(name, alias)
        if registered is None:
            raise RuntimeError(f"Model alias {alias!r} was not found for {name!r}")
        version = getattr(registered, "version", None)
        if version is None and isinstance(registered, dict):
            version = registered.get("version")
        if version is None:
            raise RuntimeError(f"Model alias {alias!r} returned no version")
        return str(version)

    raise RuntimeError("The installed MLflow client does not support registry aliases")


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _production() -> bool:
    return os.getenv("MLOPS_ENV", "").lower() == "production"


def _auth_required() -> bool:
    return _production() or _env_flag("MLOPS_REQUIRE_AUTH")


def _verify_local_model(path: Path) -> None:
    """Verify an exported model manifest before deserializing it."""

    verify_sha256_manifest(
        path,
        required=_env_flag("MLOPS_REQUIRE_MODEL_MANIFEST") or _production(),
    )


def _validated_threshold(value: Any) -> float:
    try:
        threshold = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError("Decision threshold must be a finite number between 0 and 1") from exc
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise RuntimeError("Decision threshold must be a finite number between 0 and 1")
    return threshold


def _load_model() -> tuple[Any, str]:
    """Load the configured model and return ``(model, concrete_version)``.

    An explicitly configured local path is never silently ignored: a missing
    path raises ``FileNotFoundError`` instead of falling back to the registry.
    """

    global _MODEL_METADATA, _DECISION_THRESHOLD

    local_path = os.environ.get("MLOPS_MODEL_PATH")
    name = _model_name()
    alias = _model_alias()

    if local_path is not None:
        if not local_path or not Path(local_path).exists():
            raise FileNotFoundError(
                f"Configured MLOPS_MODEL_PATH does not exist: {local_path or '<empty>'}"
            )
        local_root = Path(local_path)
        _verify_local_model(local_root)
        serving_metadata = read_serving_metadata(local_root)
        version = str(serving_metadata.get("model_version", "local"))
        threshold_value = os.getenv("MLOPS_DECISION_THRESHOLD")
        if threshold_value is None:
            threshold_value = serving_metadata.get("decision_threshold")
        if threshold_value is None:
            manifest_present = (local_root / "SHA256SUMS").exists()
            if _production() or _env_flag("MLOPS_REQUIRE_MODEL_MANIFEST") or manifest_present:
                raise RuntimeError(
                    "Exported serving metadata or MLOPS_DECISION_THRESHOLD is required"
                )
            # Only a legacy raw local directory without a manifest gets the
            # development fallback; exported artifacts always carry metadata.
            threshold_value = 0.5
        _DECISION_THRESHOLD = _validated_threshold(threshold_value)
        model = mlflow.sklearn.load_model(local_path)
        metadata = _local_metadata(version)
        for key in ("model_name", "model_alias"):
            value = serving_metadata.get(key)
            if isinstance(value, str) and value:
                metadata[key] = value
    else:
        if _production():
            raise RuntimeError(
                "Registry loading is disabled in production; use a baked model with SHA256SUMS"
            )
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
        mlflow.set_tracking_uri(tracking_uri)
        client = mlflow.tracking.MlflowClient()
        version = _resolve_registry_version(client, name, alias)
        version_obj = client.get_model_version(name, version)
        threshold_value = os.getenv("MLOPS_DECISION_THRESHOLD")
        if threshold_value is None:
            tags = getattr(version_obj, "tags", {}) or {}
            threshold_value = tags.get("decision_threshold")
        if threshold_value is None:
            raise RuntimeError(
                "Registry model threshold metadata or MLOPS_DECISION_THRESHOLD is required"
            )
        _DECISION_THRESHOLD = _validated_threshold(threshold_value)
        model_uri = f"models:/{name}/{version}"
        model = mlflow.sklearn.load_model(model_uri)
        metadata = _registry_metadata(name, version, alias)

    if not 0 < _DECISION_THRESHOLD < 1:
        raise RuntimeError("Decision threshold must be between 0 and 1")
    # Publish metadata only after the artifact has loaded successfully.
    _MODEL_METADATA = metadata
    return model, version


def _registry_alias_changed() -> bool:
    if os.environ.get("MLOPS_MODEL_PATH") is not None or _MODEL is None:
        return False
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    current = _resolve_registry_version(client, _model_name(), _model_alias())
    return current != str(_MODEL[1])


def get_model() -> tuple[Any, str]:
    """Cache the model and re-resolve registry aliases after a short throttle."""

    global _MODEL, _MODEL_METADATA, _MODEL_CHECKED_AT

    now = time.monotonic()
    reload_seconds = float(os.getenv("MLOPS_MODEL_RELOAD_SECONDS", "60"))
    if _MODEL is not None and (_MODEL_CHECKED_AT == 0 or now - _MODEL_CHECKED_AT < reload_seconds):
        if _MODEL_CHECKED_AT == 0:
            _MODEL_CHECKED_AT = now
        return _MODEL
    with _MODEL_LOCK:
        now = time.monotonic()
        if _MODEL is not None and now - _MODEL_CHECKED_AT < reload_seconds:
            return _MODEL
        if _MODEL is not None and _registry_alias_changed():
            _MODEL = None
            _MODEL_METADATA = {}
        if _MODEL is None:
            _MODEL_METADATA = {}
            loaded = _load_model()
            version = str(loaded[1])
            metadata = _MODEL_METADATA or _fallback_metadata(version)
            metadata["model_version"] = version
            _MODEL_METADATA = metadata
            _MODEL = loaded
            try:
                observability.set_model_info(
                    model_name=metadata["model_name"],
                    model_version=version,
                    model_alias=metadata["model_alias"],
                )
            except Exception:
                logger.exception("Could not update model metrics")
        _MODEL_CHECKED_AT = time.monotonic()
        return _MODEL


def _response_metadata(version: str) -> dict[str, str]:
    with _MODEL_LOCK:
        metadata = dict(_MODEL_METADATA)
    if not metadata or metadata.get("model_version") != str(version):
        metadata = _fallback_metadata(str(version))
    metadata["model_version"] = str(version)
    return metadata


def _model_or_503(detail: str = "Model not loaded") -> tuple[Any, str]:
    try:
        return get_model()
    except Exception:
        logger.exception("Model loading failed")
        raise HTTPException(status_code=503, detail=detail) from None


def _positive_probability_column(model: Any, frame: pd.DataFrame) -> np.ndarray:
    """Compatibility wrapper around the shared positive-class implementation."""
    from mlops.prediction import positive_probabilities

    return positive_probabilities(model, frame)


def _probability_and_label(value: Any) -> tuple[float, int]:
    """Round for display while deriving the label from the raw probability."""

    probability = float(value)
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError("Model returned an invalid churn probability")
    rounded = round(probability, 4)
    return rounded, int(probability >= _DECISION_THRESHOLD)


def _latency_ms(started: float) -> float:
    return round(max(0.0, time.perf_counter() - started) * 1000, 3)


def _rate_limit_exceeded(client: str, limit: int) -> bool:
    global _RATE_BUCKET_LAST_CLEANUP

    now = time.monotonic()
    with _RATE_LOCK:
        if now - _RATE_BUCKET_LAST_CLEANUP >= _RATE_BUCKET_CLEANUP_SECONDS:
            for key in list(_RATE_BUCKETS):
                active = [
                    stamp for stamp in _RATE_BUCKETS[key] if now - stamp < _RATE_BUCKET_IDLE_SECONDS
                ]
                if active:
                    _RATE_BUCKETS[key] = deque(active)
                else:
                    del _RATE_BUCKETS[key]
            _RATE_BUCKET_LAST_CLEANUP = now

        if client not in _RATE_BUCKETS and len(_RATE_BUCKETS) >= _MAX_RATE_BUCKET_CLIENTS:
            oldest = min(
                _RATE_BUCKETS,
                key=lambda key: _RATE_BUCKETS[key][-1] if _RATE_BUCKETS[key] else 0.0,
            )
            del _RATE_BUCKETS[oldest]

        bucket = [stamp for stamp in _RATE_BUCKETS.get(client, deque()) if now - stamp < 60]
        if len(bucket) >= limit:
            _RATE_BUCKETS[client] = deque(bucket)
            return True
        bucket.append(now)
        _RATE_BUCKETS[client] = deque(bucket)
        return False


def reset_rate_limits() -> None:
    global _RATE_BUCKET_LAST_CLEANUP

    with _RATE_LOCK:
        _RATE_BUCKETS.clear()
        _RATE_BUCKET_LAST_CLEANUP = 0.0


def _trusted_proxy_ips() -> set[str]:
    return {
        item.strip() for item in os.getenv("MLOPS_TRUSTED_PROXY_IPS", "").split(",") if item.strip()
    }


def _client_key(request: Request) -> str:
    """Return a rate-limit key without trusting spoofable proxy headers.

    Set ``MLOPS_TRUSTED_PROXY_IPS`` to the ingress/proxy addresses. Forwarded
    addresses are walked from right to left so a client-supplied left-most
    value cannot choose the bucket when a proxy appends the real peer address.
    The legacy boolean is honored only for a loopback proxy; production should
    use the explicit allowlist.
    """

    peer = request.client.host if request.client else "unknown"
    trusted = _trusted_proxy_ips()
    trust_boolean = os.getenv("MLOPS_TRUST_PROXY_HEADERS", "false").lower() in {
        "1",
        "true",
        "yes",
    }
    if trust_boolean and not trusted and peer in {"127.0.0.1", "::1"}:
        trusted = {peer}
    if peer not in trusted:
        return peer
    forwarded = [
        item.strip()
        for item in request.headers.get("X-Forwarded-For", "").split(",")
        if item.strip()
    ]
    if not forwarded:
        return peer
    for address in reversed(forwarded):
        if address not in trusted:
            return address
    return forwarded[0]


def _request_api_key(request: Request) -> str | None:
    """Read X-API-Key or Bearer auth, rejecting ambiguous/non-ASCII values."""

    header_key = request.headers.get("X-API-Key", "")
    authorization = request.headers.get("Authorization", "")
    bearer_key = ""
    if authorization:
        scheme, separator, credentials = authorization.partition(" ")
        if not separator or scheme.lower() != "bearer":
            return None
        bearer_key = credentials.strip()
        if not bearer_key:
            return None
    if header_key and bearer_key:
        if not header_key.isascii() or not bearer_key.isascii():
            return None
        if not secrets.compare_digest(header_key, bearer_key):
            return None
    key = header_key or bearer_key
    return key if key.isascii() else None


def _request_route_path(request: Request) -> str:
    """Return the path Starlette routes on, excluding any ASGI root_path."""

    path = request.url.path
    root_path = request.scope.get("root_path", "").rstrip("/")
    if root_path and (path == root_path or path.startswith(root_path + "/")):
        path = path[len(root_path) :] or "/"
    return path.rstrip("/") or "/"


_PROTECTED_PATHS = {"/predict", "/predict/batch", "/model/info", "/metrics"}
_KNOWN_METRIC_PATHS = _PROTECTED_PATHS | {"/", "/health", "/ready"}
_MAX_DECLARED_BODY_BYTES = 2 * 1024 * 1024


async def _bounded_body_messages(receive):
    """Read bounded ASGI request messages for public downstream replay."""

    messages = []
    total = 0
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            messages.append(message)
            return messages
        if message["type"] != "http.request":
            continue
        chunk = message.get("body", b"")
        if total + len(chunk) > _MAX_DECLARED_BODY_BYTES:
            return None
        total += len(chunk)
        messages.append(message)
        if not message.get("more_body", False):
            return messages


def _rate_limit() -> int:
    raw = os.getenv("MLOPS_RATE_LIMIT_PER_MINUTE", "60")
    try:
        limit = int(raw)
    except ValueError:
        logger.warning("Invalid MLOPS_RATE_LIMIT_PER_MINUTE; using 60 requests/minute")
        return 60
    if limit < 0 or (limit == 0 and _production()):
        logger.warning("Invalid production rate limit; using 60 requests/minute")
        return 60
    return limit


class ObservabilityMiddleware:
    """Pure-ASGI auth, rate limiting, bounded bodies, and request metrics."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request = Request(scope, receive, send)
        started = time.perf_counter()
        status_code = 500
        response_started = False
        path = "unmatched"
        downstream_receive = receive

        async def send_with_status(message):
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                status_code = message["status"]
                response_started = True
            await send(message)

        async def respond(status, content, headers=None):
            response = JSONResponse(status_code=status, content=content, headers=headers)
            await response(scope, receive, send_with_status)

        try:
            path = _request_route_path(request)
            protected = path in _PROTECTED_PATHS
            if protected:
                expected_key = os.getenv("MLOPS_API_KEY", "")
                supplied_key = _request_api_key(request) or ""
                # Supplying a key always enables authentication. Production also
                # requires it, and fails closed if the secret was not configured.
                if (expected_key or _auth_required()) and (
                    not expected_key
                    or not supplied_key.isascii()
                    or not expected_key.isascii()
                    or not secrets.compare_digest(supplied_key, expected_key)
                ):
                    await respond(401, {"detail": "Unauthorized"})
                    return

                content_length = request.headers.get("Content-Length")
                if content_length is not None:
                    try:
                        declared_length = int(content_length)
                        too_large = (
                            declared_length < 0 or declared_length > _MAX_DECLARED_BODY_BYTES
                        )
                    except ValueError:
                        too_large = True
                    if too_large:
                        await respond(413, {"detail": "Request too large"})
                        return

                limit = _rate_limit()
                if limit > 0 and _rate_limit_exceeded(_client_key(request), limit):
                    await respond(
                        429,
                        {"detail": "Rate limit exceeded"},
                        headers={"Retry-After": "60"},
                    )
                    return
                if request.method in {"POST", "PUT", "PATCH"}:
                    messages = await _bounded_body_messages(receive)
                    if messages is None:
                        await respond(413, {"detail": "Request too large"})
                        return

                    async def replay_receive():
                        if messages:
                            return messages.pop(0)
                        return await receive()

                    downstream_receive = replay_receive
            await self.app(scope, downstream_receive, send_with_status)
        except Exception:
            logger.exception("Unhandled request error")
            if response_started:
                raise
            await respond(500, {"detail": "Internal server error"})
        finally:
            route = scope.get("route")
            metric_path = getattr(route, "path", None)
            if not metric_path:
                metric_path = path if path in _KNOWN_METRIC_PATHS else "unmatched"
            try:
                observability.record_request(
                    request.method,
                    metric_path,
                    status_code,
                    time.perf_counter() - started,
                )
            except Exception:
                logger.exception("Could not record request metrics")


app.add_middleware(ObservabilityMiddleware)


@app.on_event("startup")
def start_telemetry() -> None:
    """Initialize optional telemetry once during application startup."""

    initialize_telemetry(app)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    try:
        get_model()
    except Exception:
        logger.exception("Model readiness check failed")
        raise HTTPException(status_code=503, detail="Model not ready") from None
    return {"status": "ready"}


@app.get("/metrics")
def metrics():
    """Expose only the application's private Prometheus registry."""

    return Response(
        content=observability.render_metrics(),
        media_type=observability.CONTENT_TYPE_LATEST,
    )


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info():
    """Return the concrete loaded model and discoverable metric tags."""

    try:
        _, version = get_model()
    except Exception:
        logger.exception("Model information could not be loaded")
        raise HTTPException(status_code=503, detail="Model information unavailable") from None

    info = observability.get_model_info()
    info.update(_response_metadata(version))
    return ModelInfoResponse(**info)


@app.post("/predict", response_model=PredictionResponse)
def predict(features: CustomerFeatures):
    started = time.perf_counter()
    model, version = _model_or_503()
    try:
        X = pd.DataFrame([features.model_dump()])[FEATURE_COLUMNS]
        probability, label = _probability_and_label(_positive_probability_column(model, X)[0])
        metadata = _response_metadata(version)
        return PredictionResponse(
            churn_probability=probability,
            churn_label=label,
            model_version=str(version),
            model_name=metadata["model_name"],
            model_alias=metadata["model_alias"],
            latency_ms=_latency_ms(started),
        )
    except Exception:
        logger.exception("Single prediction failed")
        raise HTTPException(status_code=500, detail="Internal server error") from None


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(
    rows: Annotated[
        list[CustomerFeatures],
        Body(min_length=1, max_length=1000, description="Between 1 and 1000 rows"),
    ],
):
    """Score a batch containing between 1 and 1000 customers."""

    started = time.perf_counter()
    model, version = _model_or_503()
    try:
        records = [row.model_dump() for row in rows]
        X = pd.DataFrame(records)[FEATURE_COLUMNS]
        probabilities = _positive_probability_column(model, X)
        if len(probabilities) != len(rows):
            raise ValueError("Model returned an unexpected number of predictions")
        predictions = []
        for row_probability in probabilities:
            probability, label = _probability_and_label(row_probability)
            predictions.append(
                BatchPrediction(
                    churn_probability=probability,
                    churn_label=label,
                )
            )
        metadata = _response_metadata(version)
        return BatchPredictionResponse(
            predictions=predictions,
            model_version=str(version),
            model_name=metadata["model_name"],
            model_alias=metadata["model_alias"],
            latency_ms=_latency_ms(started),
        )
    except Exception:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail="Internal server error") from None
