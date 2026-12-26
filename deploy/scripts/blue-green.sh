#!/usr/bin/env bash
# Blue-green deployment for the mlops-api service.
#
# Usage:
#   ./blue-green.sh [VERSION] [NAMESPACE]
#
# Environment:
#   IMAGE           Image repository (default: mlops-api).
#   REPLICAS        Replicas for the new color deployment (default: 3).
#   ROLLOUT_TIMEOUT kubectl rollout timeout for the new deployment (default: 300s).
#   DRAIN_TIMEOUT   Seconds to wait for old-color pods to drain (default: 120).
#   ENDPOINT_TIMEOUT Seconds to wait for ready endpoints after cutover (default: 30).
#
# The Service "mlops-api" is patched to select {app: mlops-api, color: blue|green}.
# Each color gets its own Deployment (mlops-api-blue / mlops-api-green). The
# original uncolored Deployment is treated as a legacy color during the first
# migration. Traffic is never switched until the new Deployment is healthy.
set -euo pipefail

NEW_VERSION="${1:-${VERSION:-}}"
if [ -z "${NEW_VERSION}" ]; then
  echo "Usage: $0 VERSION [NAMESPACE]" >&2
  exit 2
fi
NAMESPACE="${2:-default}"
SERVICE_NAME="mlops-api"
IMAGE="${IMAGE:-mlops-api}"
REPLICAS="${REPLICAS:-3}"
ROLLOUT_TIMEOUT="${ROLLOUT_TIMEOUT:-300s}"
DRAIN_TIMEOUT="${DRAIN_TIMEOUT:-120}"
ENDPOINT_TIMEOUT="${ENDPOINT_TIMEOUT:-30}"

# Prevent mutable tags and shell/YAML injection into generated manifests.
case "${NEW_VERSION}" in
  latest|*[!A-Za-z0-9_.-]*)
    echo "VERSION must be an immutable, DNS-safe image tag" >&2
    exit 2
    ;;
esac
case "${NAMESPACE}" in
  *[!a-z0-9.-]*)
    echo "NAMESPACE must be a valid lowercase Kubernetes namespace" >&2
    exit 2
    ;;
esac
case "${IMAGE}" in
  *[!A-Za-z0-9._/:@-]*)
    echo "IMAGE contains unsupported characters" >&2
    exit 2
    ;;
esac
case "${REPLICAS}" in
  *[!0-9]*)
    echo "REPLICAS must be a positive integer" >&2
    exit 2
    ;;
esac
if [ "${REPLICAS}" -lt 1 ]; then
  echo "REPLICAS must be at least 1" >&2
  exit 2
fi
for timeout_value in "${DRAIN_TIMEOUT}" "${ENDPOINT_TIMEOUT}"; do
  case "${timeout_value}" in
    *[!0-9]*)
      echo "DRAIN_TIMEOUT and ENDPOINT_TIMEOUT must be non-negative integers" >&2
      exit 2
      ;;
  esac
done

NEW_DEPLOYMENT="${SERVICE_NAME}-BLUE"
OLD_MODE="none"
OLD_COLOR=""
OLD_DEPLOYMENT=""
OLD_REPLICAS="${REPLICAS}"
SWITCHED=false
OLD_SCALED=false
OLD_DRAINED=false
HPA_SUSPENDED=false
HPA_BACKUP_DIR=""

patch_color_selector() {
  local color="$1"
  kubectl patch service "${SERVICE_NAME}" -n "${NAMESPACE}" --type merge \
    -p "{\"spec\":{\"selector\":{\"app\":\"${SERVICE_NAME}\",\"color\":\"${color}\"}}}"
}

restore_old_selector() {
  if ! kubectl get service "${SERVICE_NAME}" -n "${NAMESPACE}" >/dev/null 2>&1; then
    return 0
  fi
  if [ "${OLD_MODE}" = "color" ]; then
    patch_color_selector "${OLD_COLOR}" || true
  else
    # Legacy pods have no color label. The new deployment is scaled to zero by
    # the EXIT trap before this selector is restored, preventing mixed traffic.
    # JSON merge patch retains absent keys. Explicitly null the color so a
    # legacy rollback does not leave the selector pinned to the new color.
    kubectl patch service "${SERVICE_NAME}" -n "${NAMESPACE}" --type merge \
      -p "{\"spec\":{\"selector\":{\"app\":\"${SERVICE_NAME}\",\"color\":null}}}" || true
  fi
}

endpoint_count() {
  kubectl get endpoints "${SERVICE_NAME}" -n "${NAMESPACE}" \
    -o jsonpath='{.subsets[*].addresses[*].ip}' 2>/dev/null | wc -w | tr -d ' '
}

wait_for_endpoints() {
  local deadline=$((SECONDS + ENDPOINT_TIMEOUT))
  while true; do
    if [ "$(endpoint_count)" -gt 0 ]; then
      return 0
    fi
    if [ "${SECONDS}" -ge "${deadline}" ]; then
      return 1
    fi
    sleep 2
  done
}

old_pod_selector() {
  if [ "${OLD_MODE}" = "color" ]; then
    printf 'app=%s,color=%s' "${SERVICE_NAME}" "${OLD_COLOR}"
  else
    # Select legacy pods without the color label; new color pods are excluded.
    printf 'app=%s,!color' "${SERVICE_NAME}"
  fi
}

suspend_hpas_for() {
  local deployment="$1"
  local hpa_list hpa target target_kind api_version kind spec backup
  if ! hpa_list="$(kubectl get hpa -n "${NAMESPACE}" -o name 2>/dev/null)"; then
    echo "ERROR: could not inspect HPAs before draining ${deployment}" >&2
    return 1
  fi
  while IFS= read -r hpa; do
    [ -z "${hpa}" ] && continue
    target="$(kubectl get "${hpa}" -n "${NAMESPACE}" -o jsonpath='{.spec.scaleTargetRef.name}')"
    target_kind="$(kubectl get "${hpa}" -n "${NAMESPACE}" -o jsonpath='{.spec.scaleTargetRef.kind}')"
    if [ "${target}" != "${deployment}" ] || [ "${target_kind}" != "Deployment" ]; then
      continue
    fi
    if [ -z "${HPA_BACKUP_DIR}" ]; then
      HPA_BACKUP_DIR="$(mktemp -d)"
    fi
    api_version="$(kubectl get "${hpa}" -n "${NAMESPACE}" -o jsonpath='{.apiVersion}')"
    kind="$(kubectl get "${hpa}" -n "${NAMESPACE}" -o jsonpath='{.kind}')"
    spec="$(kubectl get "${hpa}" -n "${NAMESPACE}" -o jsonpath='{.spec}')"
    # Back up only desired configuration. Status, resourceVersion, and
    # managedFields must never be replayed into a restored HPA.
    backup="${HPA_BACKUP_DIR}/${hpa##*/}.json"
    printf '{"apiVersion":"%s","kind":"%s","metadata":{"name":"%s"},"spec":%s}\n' \
      "${api_version}" "${kind}" "${hpa##*/}" "${spec}" >"${backup}"
    printf '%s\n' "${hpa}" >>"${HPA_BACKUP_DIR}/suspended"
    HPA_SUSPENDED=true
    echo "==> Temporarily removing HPA ${hpa} targeting ${deployment}"
    kubectl delete "${hpa}" -n "${NAMESPACE}" --wait=true
  done <<<"${hpa_list}"
}

restore_suspended_hpas() {
  [ "${HPA_SUSPENDED}" = true ] || return 0
  [ -n "${HPA_BACKUP_DIR}" ] || return 1
  local hpa restore_failed=false
  if [ ! -f "${HPA_BACKUP_DIR}/suspended" ]; then
    echo "ERROR: HPA backup manifest list is missing" >&2
    return 1
  fi
  while IFS= read -r hpa; do
    [ -z "${hpa}" ] && continue
    if ! kubectl apply -f "${HPA_BACKUP_DIR}/${hpa##*/}.json" -n "${NAMESPACE}"; then
      echo "ERROR: failed to restore HPA ${hpa}" >&2
      restore_failed=true
    fi
  done <"${HPA_BACKUP_DIR}/suspended"
  if [ "${restore_failed}" = true ]; then
    return 1
  fi
  HPA_SUSPENDED=false
}

wait_for_old_drain() {
  local deadline=$((SECONDS + DRAIN_TIMEOUT))
  local selector pod_output remaining
  selector="$(old_pod_selector)"
  while true; do
    if ! pod_output="$(kubectl get pods -n "${NAMESPACE}" -l "${selector}" --no-headers 2>/dev/null)"; then
      echo "ERROR: could not inspect old pods while draining" >&2
      return 1
    fi
    remaining="$(printf '%s\n' "${pod_output}" | grep -c . || true)"
    if [ "${remaining}" = "0" ]; then
      return 0
    fi
    if [ "${SECONDS}" -ge "${deadline}" ]; then
      return 1
    fi
    sleep 5
  done
}

on_exit() {
  status=$?
  trap - EXIT
  if [ "${status}" -ne 0 ] && [ "${OLD_DRAINED}" = true ] && [ -n "${OLD_DEPLOYMENT}" ]; then
    if ! kubectl get deployment "${OLD_DEPLOYMENT}" -n "${NAMESPACE}" >/dev/null 2>&1; then
      # The old Deployment is already gone; keep the verified new traffic and
      # do not try to recreate an HPA for a deleted workload.
      SWITCHED=false
      OLD_SCALED=false
      HPA_SUSPENDED=false
      echo "==> Old Deployment is already absent; keeping verified new traffic" >&2
    fi
  fi
  if [ "${status}" -ne 0 ] && [ "${SWITCHED}" = true ]; then
    echo "==> Deployment failed; restoring previous traffic" >&2
    if [ "${OLD_MODE}" != "color" ]; then
      kubectl scale deployment "${NEW_DEPLOYMENT}" --replicas=0 -n "${NAMESPACE}" >/dev/null 2>&1 || true
    fi
    restore_old_selector
    if [ "${OLD_SCALED}" = true ] && [ -n "${OLD_DEPLOYMENT}" ]; then
      kubectl scale deployment "${OLD_DEPLOYMENT}" --replicas="${OLD_REPLICAS}" \
        -n "${NAMESPACE}" >/dev/null 2>&1 || true
    fi
  fi
  if [ "${status}" -ne 0 ]; then
    restore_suspended_hpas || echo "ERROR: one or more HPAs could not be restored" >&2
  fi
  if [ -n "${HPA_BACKUP_DIR}" ]; then
    rm -rf "${HPA_BACKUP_DIR}"
  fi
  exit "${status}"
}
trap on_exit EXIT

echo "==> Blue-green deployment: ${IMAGE}:${NEW_VERSION} in namespace ${NAMESPACE}"

CURRENT_COLOR=""
if kubectl get service "${SERVICE_NAME}" -n "${NAMESPACE}" >/dev/null 2>&1; then
  CURRENT_COLOR="$(kubectl get service "${SERVICE_NAME}" -n "${NAMESPACE}" \
    -o jsonpath='{.spec.selector.color}' 2>/dev/null || true)"
fi

case "${CURRENT_COLOR}" in
  blue|green)
    OLD_MODE="color"
    OLD_COLOR="${CURRENT_COLOR}"
    if [ "${OLD_COLOR}" = "blue" ]; then
      NEW_COLOR="green"
    else
      NEW_COLOR="blue"
    fi
    OLD_DEPLOYMENT="${SERVICE_NAME}-${OLD_COLOR}"
    ;;
  "")
    NEW_COLOR="blue"
    if kubectl get deployment "${SERVICE_NAME}" -n "${NAMESPACE}" >/dev/null 2>&1; then
      OLD_MODE="legacy"
      OLD_DEPLOYMENT="${SERVICE_NAME}"
    fi
    ;;
  *)
    echo "Service has unsupported color selector: ${CURRENT_COLOR}" >&2
    exit 2
    ;;
esac
NEW_DEPLOYMENT="${SERVICE_NAME}-${NEW_COLOR}"

if [ "${OLD_MODE}" != "none" ]; then
  if ! kubectl get deployment "${OLD_DEPLOYMENT}" -n "${NAMESPACE}" >/dev/null 2>&1; then
    echo "ERROR: previous ${OLD_MODE} Deployment ${OLD_DEPLOYMENT} does not exist" >&2
    exit 1
  fi
  OLD_REPLICAS="$(kubectl get deployment "${OLD_DEPLOYMENT}" -n "${NAMESPACE}" \
    -o jsonpath='{.spec.replicas}')"
  case "${OLD_REPLICAS}" in
    *[!0-9]*|"")
      echo "ERROR: could not determine previous replica count" >&2
      exit 1
      ;;
  esac
fi

echo "==> Current color: ${CURRENT_COLOR:-legacy/none}; deploying ${NEW_COLOR} (old: ${OLD_MODE})"

# Create/update the new color before changing any Service selector.
kubectl apply -f - -n "${NAMESPACE}" <<EOF
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ${NEW_DEPLOYMENT}
  labels:
    app: ${SERVICE_NAME}
    color: ${NEW_COLOR}
spec:
  replicas: ${REPLICAS}
  selector:
    matchLabels:
      app: ${SERVICE_NAME}
      color: ${NEW_COLOR}
  strategy:
    type: RollingUpdate
    rollingUpdate:
      maxSurge: 1
      maxUnavailable: 0
  template:
    metadata:
      labels:
        app: ${SERVICE_NAME}
        color: ${NEW_COLOR}
    spec:
      serviceAccountName: ${SERVICE_NAME}
      automountServiceAccountToken: false
      terminationGracePeriodSeconds: 30
      securityContext:
        runAsNonRoot: true
        runAsUser: 10001
        runAsGroup: 10001
        fsGroup: 10001
        seccompProfile:
          type: RuntimeDefault
      containers:
        - name: api
          image: ${IMAGE}:${NEW_VERSION}
          imagePullPolicy: Always
          ports:
            - name: http
              containerPort: 8000
              protocol: TCP
          env:
            - name: MLOPS_ENV
              value: production
            - name: MLOPS_MODEL_PATH
              value: /app/model
            - name: MLOPS_REQUIRE_MODEL_MANIFEST
              value: "true"
            - name: MLOPS_REQUIRE_AUTH
              value: "true"
            - name: MLOPS_API_KEY
              valueFrom:
                secretKeyRef:
                  name: mlops-api-credentials
                  key: api-key
            - name: MLOPS_DISABLE_DOCS
              value: "true"
            - name: MLOPS_RATE_LIMIT_PER_MINUTE
              value: "60"
          resources:
            requests:
              cpu: 500m
              memory: 512Mi
            limits:
              cpu: "1"
              memory: 1Gi
          livenessProbe:
            httpGet:
              path: /health
              port: http
            initialDelaySeconds: 30
            periodSeconds: 10
            timeoutSeconds: 5
            failureThreshold: 3
          readinessProbe:
            httpGet:
              path: /ready
              port: http
            initialDelaySeconds: 10
            periodSeconds: 5
            timeoutSeconds: 5
            failureThreshold: 3
          securityContext:
            allowPrivilegeEscalation: false
            readOnlyRootFilesystem: true
            capabilities:
              drop:
                - ALL
          volumeMounts:
            - name: tmp
              mountPath: /tmp
      volumes:
        - name: tmp
          emptyDir: {}
EOF

echo "==> Waiting for ${NEW_COLOR} rollout (timeout ${ROLLOUT_TIMEOUT})"
kubectl rollout status "deployment/${NEW_DEPLOYMENT}" \
  -n "${NAMESPACE}" --timeout="${ROLLOUT_TIMEOUT}"

# A fresh install gets its Service only after the new Deployment is healthy.
# Existing Services are patched only after that same health check.
SWITCHED=true
if ! kubectl get service "${SERVICE_NAME}" -n "${NAMESPACE}" >/dev/null 2>&1; then
  echo "==> Creating Service ${SERVICE_NAME} for ${NEW_COLOR}"
  kubectl apply -f - -n "${NAMESPACE}" <<EOF
apiVersion: v1
kind: Service
metadata:
  name: ${SERVICE_NAME}
  labels:
    app: ${SERVICE_NAME}
spec:
  type: ClusterIP
  selector:
    app: ${SERVICE_NAME}
    color: ${NEW_COLOR}
  ports:
    - name: http
      port: 80
      targetPort: http
      protocol: TCP
EOF
else
  echo "==> Switching traffic to ${NEW_COLOR}"
  patch_color_selector "${NEW_COLOR}"
fi

if ! wait_for_endpoints; then
  echo "ERROR: no ready endpoints after Service cutover" >&2
  exit 1
fi

if [ "${OLD_MODE}" = "none" ]; then
  SWITCHED=false
  echo "==> Blue-green deployment complete: traffic on ${NEW_COLOR}"
  exit 0
fi

# Scaling the old color is the drain operation, but it starts only after the
# new endpoints are verified. If draining fails, the EXIT trap restores the
# old selector and replica count instead of deleting the only healthy version.
echo "==> Draining old ${OLD_MODE} color ${OLD_COLOR:-legacy} (timeout ${DRAIN_TIMEOUT}s)"
suspend_hpas_for "${OLD_DEPLOYMENT}"
kubectl scale deployment "${OLD_DEPLOYMENT}" --replicas=0 -n "${NAMESPACE}"
OLD_SCALED=true
if ! wait_for_old_drain; then
  echo "ERROR: timed out waiting for old pods to drain" >&2
  exit 1
fi
OLD_DRAINED=true

# Keep rollback state until the old Deployment is actually deleted. If cleanup
# fails while it still exists, the EXIT trap restores its selector, replicas,
# and HPA instead of leaving an unmanaged scaled-to-zero old color.
if ! kubectl delete deployment "${OLD_DEPLOYMENT}" -n "${NAMESPACE}" --wait=true; then
  echo "ERROR: old Deployment ${OLD_DEPLOYMENT} could not be deleted; restoring previous color" >&2
  exit 1
fi
HPA_SUSPENDED=false
SWITCHED=false
OLD_SCALED=false
OLD_DRAINED=false
echo "==> Blue-green deployment complete: traffic on ${NEW_COLOR}, old color removed"
