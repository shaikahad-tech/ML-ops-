#!/usr/bin/env bash
# Wait until the API liveness and model-readiness checks pass.
set -euo pipefail

API_URL="${API_URL:-http://localhost:8000}"
API_KEY="${API_KEY:-}"
MAX_RETRIES="${MAX_RETRIES:-30}"
RETRY_INTERVAL="${RETRY_INTERVAL:-5}"
CURL_TIMEOUT="${CURL_TIMEOUT:-5}"

case "${API_URL}" in
  *://*@*)
    echo "API_URL must not contain embedded credentials" >&2
    exit 2
    ;;
esac
for value in "${MAX_RETRIES}" "${RETRY_INTERVAL}" "${CURL_TIMEOUT}"; do
  case "${value}" in
    *[!0-9]*)
      echo "Retry and timeout values must be non-negative integers" >&2
      exit 2
      ;;
  esac
done
if [ "${MAX_RETRIES}" -lt 1 ] || [ "${CURL_TIMEOUT}" -lt 1 ]; then
  echo "MAX_RETRIES and CURL_TIMEOUT must be at least 1" >&2
  exit 2
fi

CURL_ARGS=(--fail --silent --show-error --connect-timeout "${CURL_TIMEOUT}" --max-time "${CURL_TIMEOUT}")
API_KEY_FILE=""
cleanup() {
  if [ -n "${API_KEY_FILE}" ]; then
    rm -f "${API_KEY_FILE}"
  fi
}
trap cleanup EXIT
if [ -n "${API_KEY}" ]; then
  # curl reads the header from a mode-600 file, keeping the secret out of ps
  # output and shell command arguments.
  API_KEY_FILE="$(mktemp)"
  chmod 600 "${API_KEY_FILE}"
  printf 'X-API-Key: %s\n' "${API_KEY}" >"${API_KEY_FILE}"
  CURL_ARGS+=(--header "@${API_KEY_FILE}")
fi

echo "Checking API health at ${API_URL} (curl timeout ${CURL_TIMEOUT}s)..."
for i in $(seq 1 "${MAX_RETRIES}"); do
  if curl "${CURL_ARGS[@]}" "${API_URL}/health" >/dev/null 2>&1; then
    echo "API is healthy"
    if curl "${CURL_ARGS[@]}" "${API_URL}/ready" >/dev/null 2>&1; then
      echo "API is ready"
      exit 0
    fi
    echo "API not ready (model not loaded or integrity verification failed)"
  else
    echo "Attempt ${i}/${MAX_RETRIES}: API not responding..."
  fi
  sleep "${RETRY_INTERVAL}"
done

echo "API health check failed after ${MAX_RETRIES} retries" >&2
exit 1
