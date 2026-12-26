# Architecture

## Flow

```text
YAML config + CLI
  → deterministic feature generation
  → train-only calibration and stratified artifact persistence
  → shared imputation/scaling/one-hot Pipeline
  → held-out evaluation and MLflow run artifacts
  → candidate registration and metric tags
  → evaluated champion promotion
  → local export with SHA256SUMS or registry alias serving
  → FastAPI predictions, Prometheus metrics, and optional OTLP traces
```

## Components

- `mlops.cli`: the only public command surface (`data`, `train`, `serve`, `evaluate`, `promote`, `export`, `drift`).
- `mlops.config`: strict configuration and output path resolution.
- `mlops.data`: deterministic generation, validation, imputation, and feature pipeline.
- `mlops.train` / `mlops.registry`: evaluation, candidate/champion aliases, locked file-store writes, and export.
- `mlops.serving`: alias/local model loading, bounded prediction APIs, security controls, and web UI.
- `mlops.observability` / `mlops.telemetry`: Prometheus and optional OpenTelemetry.
- `mlops.drift`: numeric and categorical PSI reports.
- `deploy/`: standard Kubernetes, Helm, blue/green, and Argo Rollouts options.
- `infra/`: AWS networking, storage, registry, database, cache, and remote state.

## Deployment choices

Use one delivery mechanism per environment. The baked serving image contains `/app/model` and does not need an MLflow service or shared volume. Registry-based deployments must use an authenticated SQL-backed MLflow server and encrypted artifact storage.

The Argo Rollouts manifests use `mlops-api` as the stable Service/Ingress and `mlops-api-canary` as the canary Service. Apply the supporting base ServiceAccount/RBAC/PDB/NetworkPolicy resources and the Argo bundle instead of the base Deployment/HPA; the stable Service/Ingress copies are identical to the base resources. `trafficRouting.nginx.stableIngress` points at the stable backend. Helm uses `fullnameOverride: mlops-api` to keep resource names stable.

Prometheus scrapes the internal stable and canary Services with Bearer credentials from `deploy/monitoring/prometheus.yml`; `/metrics` is deliberately absent from the public Ingress. Argo SLO queries filter `job="mlops-api-canary"` and use failure-valued fallbacks when metrics are missing.

## Reproducibility and integrity

- `uv.lock` is canonical for Python dependencies.
- Container base images are digest-pinned and runtime users are non-root.
- Exported models include `SHA256SUMS`; the serving image requires the manifest.
- CI runs tests, lint, wheel install/CLI smoke tests, container readiness/prediction smoke tests, manifest validation, Terraform validation, dependency audit, SBOM generation, and image scanning.
