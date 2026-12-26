#!/usr/bin/env bash
# Build, scan, and optionally push an immutable baked-model serving image.
set -euo pipefail

VERSION="${1:-${VERSION:-}}"
if [ -z "${VERSION}" ]; then
  echo "Usage: $0 VERSION   # use a new immutable version for every release" >&2
  exit 2
fi
case "${VERSION}" in
  latest|*[!A-Za-z0-9_.-]*)
    echo "VERSION must be an immutable, DNS-safe image tag" >&2
    exit 2
    ;;
esac

IMAGE_REGISTRY="${IMAGE_REGISTRY:-}"
IMAGE_NAME="${IMAGE_NAME:-mlops-api}"
TRAIN_CONFIG="${TRAIN_CONFIG:-configs/default.yaml}"
if [[ ! "${TRAIN_CONFIG}" =~ ^configs/[A-Za-z0-9_.-]+\\.yaml$ ]]; then
  echo "TRAIN_CONFIG must be a direct YAML file under configs/" >&2
  exit 2
fi
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

if [ -n "${IMAGE_REGISTRY}" ]; then
  IMAGE="${IMAGE_REGISTRY%/}/${IMAGE_NAME}"
else
  IMAGE="${IMAGE_NAME}"
fi
IMAGE_REF="${IMAGE}:${VERSION}"

echo "==> Running frozen tests and lint"
uv sync --frozen --extra dev
uv run --frozen pytest -q
uv run --frozen ruff check .
uv run --frozen ruff format --check .

echo "==> Building validated baked-model image ${IMAGE_REF}"
TRAIN_CONFIG="${TRAIN_CONFIG}" docker build \
  --file Dockerfile.serving \
  --build-arg TRAIN_CONFIG="${TRAIN_CONFIG}" \
  --tag "${IMAGE_REF}" \
  .

command -v trivy >/dev/null 2>&1 || {
  echo "ERROR: trivy is required; install it before releasing" >&2
  exit 1
}
mkdir -p dist

echo "==> Generating CycloneDX SBOM"
trivy image --format cyclonedx --output "dist/${VERSION}-sbom.cdx.json" "${IMAGE_REF}"

echo "==> Scanning OS packages for fixable CRITICAL/HIGH vulnerabilities"
trivy image --exit-code 1 --ignore-unfixed --vuln-type os --severity CRITICAL,HIGH "${IMAGE_REF}"

echo "==> Auditing Python libraries (informational while MLflow 2.x is supported)"
trivy image --scanners vuln --vuln-type library --severity CRITICAL,HIGH \
  --format json --output "dist/${VERSION}-libraries.json" "${IMAGE_REF}"

if [ -n "${IMAGE_REGISTRY}" ]; then
  echo "==> Pushing ${IMAGE_REF}"
  docker push "${IMAGE_REF}"
  echo "==> Image digest: $(docker buildx imagetools inspect "${IMAGE_REF}" | sed -n 's/^Digest:[[:space:]]*//p' | head -n 1)"
else
  echo "==> IMAGE_REGISTRY not set; image and SBOM are available locally only"
fi

echo "==> Release complete: ${IMAGE_REF}"
