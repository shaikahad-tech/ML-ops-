# Customer churn prediction

A reproducible MLOps reference project for telecom customer churn prediction. It includes synthetic data generation, training, MLflow tracking, a FastAPI serving API, a baked-model container, Kubernetes/Helm deployment, and Terraform infrastructure.

## Quick start

Use Python 3.12 (the version verified by CI) and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --frozen --extra dev
uv run --frozen mlops train --config configs/default.yaml
uv run --frozen mlops evaluate --config configs/default.yaml --data data/test.csv --source-alias candidate
uv run --frozen mlops promote --config configs/default.yaml --data data/test.csv --source-alias candidate --target-alias champion
uv run --frozen pytest -q
uv run --frozen mlops serve --host 127.0.0.1 --port 8000
```

The equivalent hash-pinned pip installation is:

```bash
python -m pip install --require-hashes -r requirements-dev.txt
python -m pip install --no-deps -e .
```

`requirements.txt` contains runtime dependencies and `requirements-dev.txt` contains runtime plus development dependencies. Both are generated from `uv.lock`; do not edit them manually. Regenerate them with the commands in their headers after updating the lockfile.

## CLI

```bash
uv run --frozen mlops data --config configs/default.yaml
uv run --frozen mlops train --config configs/default.yaml
uv run --frozen mlops evaluate --config configs/default.yaml --data data/test.csv --source-alias candidate
uv run --frozen mlops promote --config configs/default.yaml --data data/test.csv --source-alias candidate --target-alias champion
uv run --frozen mlops export --config configs/default.yaml --source-alias champion --output exported-model
uv run --frozen mlops drift --reference data/train.csv --current data/test.csv
```

Exports include `serving_config.json` (including the decision threshold and model identity) and a complete `SHA256SUMS` manifest. Production serving verifies both before deserializing the model and refuses to start without threshold metadata unless `MLOPS_DECISION_THRESHOLD` is explicitly supplied.

## API

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"tenure_months":3,"monthly_charges":89.5,"total_charges":250.0,"num_support_calls":4,"num_products":1,"contract_type":"Month-to-month","internet_service":"Fiber optic","payment_method":"Electronic check"}'
```

`POST /predict/batch` accepts 1–1000 rows and streamed request bodies are capped at 2 MiB. Production requires `X-API-Key` or `Authorization: Bearer …`; requests are rate-limited by default, interactive docs are disabled, and internal exception details are not returned to clients. `/metrics` is authenticated and is not exposed by the default public Ingress. See [docs/API.md](docs/API.md).

## Containers

Build the self-contained image (training and quality-gated promotion happen during the build):

```bash
docker build -f Dockerfile.serving -t mlops-api:0.2.0 .
```

Both Dockerfiles use a digest-pinned base image, hash-pinned build tooling, a frozen dependency lock, and UID/GID 10001. The serving runtime contains only the application, frozen environment, and verified model—not `.git`, tests, training data, or MLflow run history.

For local development, `docker compose up --build` binds the API to loopback and applies read-only root filesystem, tmpfs, capability-drop, no-new-privileges, memory, CPU, and PID controls.

For a production-style local run, supply an API key explicitly:

```bash
export MLOPS_API_KEY="$(openssl rand -hex 32)"
docker run --rm --read-only --tmpfs /tmp:uid=10001,gid=10001,mode=1777 \
  --user 10001:10001 --cap-drop ALL --security-opt no-new-privileges:true \
  -p 127.0.0.1:8000:8000 -e MLOPS_ENV=production -e MLOPS_REQUIRE_AUTH=true \
  -e MLOPS_API_KEY "mlops-api:0.2.0"
curl -H "X-API-Key: ${MLOPS_API_KEY}" http://127.0.0.1:8000/ready
```

## Kubernetes and Helm

Create the API credential and TLS secrets in the target namespace before applying manifests. Do not commit either secret.

```bash
kubectl create namespace mlops
kubectl -n mlops create secret generic mlops-api-credentials \
  --from-literal=api-key="$(openssl rand -hex 32)"
kubectl -n mlops create secret tls mlops-api-tls \
  --cert=/path/to/tls.crt --key=/path/to/tls.key
kubectl apply -f deploy/kubernetes/
# Or:
helm upgrade --install mlops-api deploy/helm --namespace mlops --create-namespace
```

The manifests use non-root pods, read-only root filesystems, dropped capabilities, seccomp, no service-account token, an empty RBAC role, TLS-only ingress, and ingress/monitoring-plus-DNS-only network policy. Use an immutable image tag or an image digest; the Terraform ECR repository is immutable and scans on push.

## Terraform

The configuration enables S3 encryption, versioning, public-access blocks, bucket-owner ACL enforcement, and TLS-only policies; immutable/scanning ECR; encrypted multi-AZ RDS; and encrypted, authenticated, multi-AZ Redis. State uses an encrypted S3 backend with native locking. See [docs/RUNBOOK.md](docs/RUNBOOK.md) for backend initialization and required secret inputs.

## CI and releases

GitHub Actions uses commit-SHA-pinned actions, read-only workflow permissions, concurrency control, job timeouts, frozen dependencies, tests, lint/format checks, offline strict Helm/Kubernetes validation with vendored schemas, Terraform validation, container smoke tests, Trivy vulnerability scans, and CycloneDX SBOM artifacts.

`deploy/scripts/release.sh VERSION` runs the same checks, builds the baked-model image, generates an SBOM, and blocks release on fixable CRITICAL/HIGH OS-package findings. Python library findings are written to `dist/VERSION-libraries.json` as an informational audit while MLflow 2.x is supported. The script only pushes when `IMAGE_REGISTRY` is set. Trivy must be installed. Use a new immutable version for every release.
