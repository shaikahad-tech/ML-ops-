# Operations Runbook

## Local training and promotion

```bash
uv sync --frozen --extra dev
uv run --frozen mlops train --config configs/default.yaml --output-dir .
uv run --frozen mlops evaluate \
  --config configs/default.yaml --data data/test.csv --source-alias candidate \
  --output evaluation.json
uv run --frozen mlops promote \
  --config configs/default.yaml --data data/test.csv \
  --source-alias candidate --target-alias champion \
  --min-roc-auc 0.5 --min-f1 0.5
```

A rejected promotion leaves the existing alias unchanged. Inspect `evaluation.json`, `metrics.json`, and MLflow run tags before retrying.

## Serving and health checks

```bash
uv run --frozen mlops serve --config configs/default.yaml --host 127.0.0.1 --port 8000
curl --fail http://127.0.0.1:8000/ready
curl --fail -H "Authorization: Bearer ${MLOPS_API_KEY}" http://127.0.0.1:8000/metrics
curl --fail -H "Authorization: Bearer ${MLOPS_API_KEY}" http://127.0.0.1:8000/model/info
```

For a production-like container, set `MLOPS_ENV=production`, `MLOPS_REQUIRE_AUTH=true`, and a secret-backed `MLOPS_API_KEY`. The baked image sets `MLOPS_MODEL_PATH=/app/model` and requires `SHA256SUMS`. Registry loading is intentionally disabled in production; build and verify the model into the image instead.

Use the health helper with an optional key:

```bash
API_URL=https://mlops.example.com API_KEY="${MLOPS_API_KEY}" \
  ./deploy/scripts/health-check.sh
```

## Drift check

```bash
uv run --frozen mlops drift \
  --reference data/train.csv --current data/test.csv --output drift-report.json
```

Review `features`, `max_psi`, `mean_psi`, and `drift_detected`. A drift result should trigger held-out evaluation, not an automatic unvalidated promotion.

## Release

Install Trivy, then use a new immutable version every time:

```bash
IMAGE_REGISTRY=your-registry.example.com/team \
  ./deploy/scripts/release.sh 0.2.1
```

The script runs frozen tests/lint, builds through `Dockerfile.serving`, generates `dist/VERSION-sbom.cdx.json`, and blocks release on fixable CRITICAL/HIGH OS-package findings. It writes `dist/VERSION-libraries.json` as an informational Python-library audit while MLflow 2.x is supported. It only pushes when `IMAGE_REGISTRY` is set. Without a registry it leaves the image and reports local. The ECR repository must have immutable tags and scan-on-push enabled (the Terraform configuration does both).

## Kubernetes and Helm

Validate before applying:

```bash
helm template mlops-api deploy/helm --namespace mlops
kubeconform -strict -kubernetes-version 1.32.0 \
  -schema-location 'deploy/schemas/{{ .ResourceKind }}{{ .KindSuffix }}.json' \
  deploy/kubernetes/*.yaml
```

Create secrets in the target namespace before deployment:

```bash
kubectl -n mlops create secret generic mlops-api-credentials \
  --from-literal=api-key="$(openssl rand -hex 32)"
kubectl -n mlops create secret tls mlops-api-tls \
  --cert=/path/to/tls.crt --key=/path/to/tls.key
```

Choose one delivery mechanism:

- Standard manifests: `deploy/kubernetes/`.
- Helm: `deploy/helm/` (TLS and production security values are validated by the chart).
- Blue/green: `./deploy/scripts/blue-green.sh 0.2.1 mlops`.
- Argo Rollouts: apply the supporting base resources first, then the Argo bundle; do not apply the base Deployment/HPA:
  ```bash
  kubectl apply -f deploy/kubernetes/serviceaccount.yaml -f deploy/kubernetes/rbac.yaml \
    -f deploy/kubernetes/pdb.yaml -f deploy/kubernetes/networkpolicy.yaml
  kubectl apply -f deploy/argocd/
  ```
  The Argo stable Service/Ingress are `mlops-api`; its canary Service is `mlops-api-canary`. Configure the two authenticated scrape jobs in `deploy/monitoring/prometheus.yml` before enabling analysis.

Set the real image registry/repository and image pull secrets for your cluster. The API credential secret is referenced as `mlops-api-credentials/api-key`; the TLS secret is `mlops-api-tls`.

## Terraform and remote state

Supply `mlflow_db_password`, `redis_auth_token`, `mlflow_client_security_group_ids`, and a unique `mlflow_final_snapshot_identifier` at apply time through your secret manager/CI variables; none is committed. The client security groups are the only sources allowed to reach PostgreSQL/Redis. Private subnets have a dedicated route table and S3 gateway endpoint, so no internet gateway is required. The S3 backend uses encryption and native lockfiles, but its bucket, key, and region must be supplied at initialization because they are account-specific. First create a private, encrypted, versioned state bucket, then run:

```bash
terraform -chdir=infra init \
  -backend-config="bucket=YOUR_STATE_BUCKET" \
  -backend-config="key=mlops-platform/production/terraform.tfstate" \
  -backend-config="region=us-east-1"
terraform -chdir=infra plan \
  -var="mlflow_client_security_group_ids=[\"sg-0123456789abcdef0\"]" \
  -var="mlflow_final_snapshot_identifier=mlops-production-final-20260101"
terraform -chdir=infra apply \
  -var="mlflow_client_security_group_ids=[\"sg-0123456789abcdef0\"]" \
  -var="mlflow_final_snapshot_identifier=mlops-production-final-20260101"
```

Use the same backend configuration for every subsequent command. Do not use `terraform init` without the backend flags for an existing state, and never commit `terraform.tfstate` or credentials.

## Incident response

1. Check `/health` and `/ready`; a 503 means the model is unavailable or integrity verification failed.
2. Inspect `/model/info` with the API key to confirm the concrete model version and alias.
3. Inspect `/metrics` for request rate, 5xx responses, and latency.
4. Check container logs for model loading or prediction errors; client responses intentionally hide internal details.
5. Roll back to the previous immutable image or re-run the previous blue/green color. For Argo Rollouts, use the rollout history/abort commands appropriate to your installation.
6. If registry aliases were changed unexpectedly, promote a previously evaluated version explicitly; do not delete the current champion before a replacement passes gates.
7. If a model manifest is missing or invalid, do not serve the artifact. Rebuild from a trusted training run and verify `SHA256SUMS` before deployment.

## Production registry warning

The default `file:./mlruns` store is for local development and build-time training only. Production serving does not deserialize registry artifacts. Shared production training, when required, must use an authenticated SQL-backed MLflow server with encrypted artifact storage and no writable registry volume mounted into serving pods.
