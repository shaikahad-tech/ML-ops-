# MLOps Platform API Reference

Base URL for local development: `http://localhost:8000`. Production ingress must use HTTPS.

## Authentication and request limits

Protected endpoints are `/predict`, `/predict/batch`, `/model/info`, and `/metrics`. Supply the key in `X-API-Key` or as a Bearer token:

```bash
curl -H "X-API-Key: ${MLOPS_API_KEY}" https://mlops.example.com/model/info
curl -H "Authorization: Bearer ${MLOPS_API_KEY}" https://mlops.example.com/metrics
```

The Bearer form allows Prometheus to use its standard `authorization.credentials_file` setting. Do not put the key in the scrape configuration or commit it.

Setting `MLOPS_API_KEY` enables authentication. Production (`MLOPS_ENV=production`) or `MLOPS_REQUIRE_AUTH=true` fails closed when the key is missing or incorrect. Keys are compared with a constant-time comparison and are never returned in errors or logs.

Batches contain 1–1000 rows. Request bodies larger than 2 MiB are rejected, including chunked/streamed bodies; a declared `Content-Length` is checked before reading the body. The default rate limit is 60 requests per minute per client; configure it with `MLOPS_RATE_LIMIT_PER_MINUTE` (a positive value is required in production). Set `MLOPS_TRUSTED_PROXY_IPS` to the comma-separated ingress/proxy IPs before trusting `X-Forwarded-For`; the legacy boolean is honored only for loopback proxies.

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness probe |
| GET | `/ready` | Model readiness and integrity probe |
| POST | `/predict` | Single prediction |
| POST | `/predict/batch` | Batch prediction with 1–1000 rows |
| GET | `/metrics` | Prometheus text metrics (protected) |
| GET | `/model/info` | Loaded model identity and metric metadata (protected) |

Interactive `/docs`, `/redoc`, and `/openapi.json` are disabled by default and are always disabled in production.

## Prediction request

All feature keys are required. Values must satisfy the configured ranges and categorical enums.

```json
{
  "tenure_months": 12,
  "monthly_charges": 85.5,
  "total_charges": 1026.0,
  "num_support_calls": 2,
  "num_products": 2,
  "contract_type": "Month-to-month",
  "internet_service": "Fiber optic",
  "payment_method": "Electronic check"
}
```

`contract_type`: `Month-to-month`, `One year`, or `Two year`.
`internet_service`: `DSL`, `Fiber optic`, or `No`.
`payment_method`: `Electronic check`, `Mailed check`, `Bank transfer`, or `Credit card`.

## Prediction response

```json
{
  "churn_probability": 0.8721,
  "churn_label": 1,
  "model_version": "3",
  "model_name": "churn-classifier",
  "model_alias": "champion",
  "latency_ms": 2.45
}
```

Batch responses contain a `predictions` array and the same model metadata. `churn_probability` is rounded to four decimal places for display, while `churn_label` is intentionally derived from the unrounded probability and the configured decision threshold; clients should not recompute the label from the rounded display value.

The default public Ingress exposes only the API/UI paths. `/metrics` remains available on the internal Service for authenticated Prometheus scrapes; see `deploy/monitoring/prometheus.yml`.

## Errors

| Status | Meaning |
|---|---|
| 200 | Success |
| 401 | Missing or invalid API key |
| 413 | Declared or streamed request body exceeds 2 MiB |
| 422 | Invalid request body or batch size outside 1–1000 |
| 429 | Rate limit exceeded; `Retry-After` is included |
| 500 | Prediction failed; details are logged server-side only |
| 503 | Model is not ready or failed integrity verification |

Error responses use generic messages and do not include registry URIs, file paths, credentials, or exception text.
