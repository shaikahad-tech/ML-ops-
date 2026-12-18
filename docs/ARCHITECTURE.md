# Architecture

## Overview

A production-style MLOps reference project for telecom customer churn prediction.
Self-contained: synthetic data generation, training, experiment tracking, model
serving, and CI — no external services required.

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│    Data     │────▶│  Training   │────▶│  Registry   │────▶│  Serving    │
│  Generation │     │  (sklearn)  │     │  (MLflow)   │     │  (FastAPI)  │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
       │                   │                   │                   │
       └───────────────────┴───────────────────┴───────────────────┘
                              │
                    ┌─────────────────┐
                    │   CI / Tests    │
                    │  (GitHub Actions)│
                    └─────────────────┘
```

## Components

| Component | Path | Description |
|-----------|------|-------------|
| Config | `mlops/config.py` | Dataclass-based config, YAML loading, CLI overrides, fingerprinting |
| Data generation | `mlops/data/generate.py` | Synthetic customer data with logistic churn signal |
| Preprocessing | `mlops/data/preprocess.py` | sklearn ColumnTransformer + Pipeline (train/serve parity) |
| Training | `mlops/train.py` | Model fit, evaluation, MLflow logging, model registration |
| Serving | `mlops/serving/app.py` | FastAPI prediction API with web UI |
| CLI | `run.py` | Unified entry point: `data` / `train` / `serve` |
| Tests | `tests/` | Unit + integration tests (pytest) |
| CI | `.github/workflows/ci.yml` | Test, lint, Docker build on push/PR |

## Data Flow

1. **Generate** — synthetic customer records with a known churn signal
2. **Split** — stratified train/test split (configurable ratio)
3. **Train** — sklearn Pipeline (preprocessor + RandomForest), logged to MLflow
4. **Register** — model versioned in MLflow Model Registry
5. **Serve** — FastAPI loads latest registered model, exposes `/predict`, `/predict/batch`, `/health`, `/ready`

## Design Principles

- **Config-driven** — every parameter lives in YAML, overridable via CLI
- **Reproducible** — fixed seeds, config fingerprinting, deterministic splits
- **Train/serve parity** — the same `Pipeline` artifact is used in training and serving
- **Structured logging** — consistent format across modules
- **Self-contained** — synthetic data means zero external dependencies
- **Tested** — unit tests per module + end-to-end smoke test

## Deployment Options

- **Local**: `python run.py serve` or `make serve`
- **Docker**: `docker build -t churn-api .` then `docker run -p 8000:8000 churn-api`
- **Docker Compose**: `docker-compose up` (API + optional training container)
- **Kubernetes**: manifests in `deploy/kubernetes/` (Deployment, Service, HPA, Ingress)
- **Helm**: chart in `deploy/helm/`
