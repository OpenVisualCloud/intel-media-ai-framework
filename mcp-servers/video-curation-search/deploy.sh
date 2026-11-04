#!/usr/bin/env bash
# =============================================================================
# deploy.sh — Standalone deployer for the video-curation Search MCP Server
#
# Independently deployable: builds its own image from this directory, applies
# the DB schema, and installs its own Helm release (video-curation-search-mcp).
# Touches no other release: the media-processing server, if deployed, is deployed separately.
#
# Prerequisites:
#   • Postgres with the pgvector extension, in the `pgvector` namespace, with a Secret
#     `pgvector-credentials` holding POSTGRES_PASSWORD.
#   • A LiteLLM gateway, in the `genai-gateway` namespace as Deployment `genai-gateway-deployment`
#     (or set LITELLM_BASE_URL and LITELLM_API_KEY to use another). Namespace names are overridable below.
#   • kubectl configured and pointing at your cluster; helm installed.
#   • podman (daemonless container builds + containerd import) — falls back to
#     nerdctl/docker if podman isn't available.
#
# Usage:
#   ./deploy.sh
#
# Environment variables (all optional — sensible defaults for this stack):
#   NAMESPACE                Kubernetes namespace (default: video-curation)
#   PGVECTOR_NAMESPACE       Namespace of the existing pgvector deployment (default: pgvector)
#   GATEWAY_NAMESPACE        Namespace of the existing genai-gateway deployment (default: genai-gateway)
#   IMAGE                    Image ref (default: video-curation-search-mcp:1.0.0)
#   SKIP_BUILD               Set to "true" to skip building the image (use a pre-built one)
#   CONTAINER_TOOL           Override image builder: "podman", "nerdctl", or "docker" (auto-detected)
#   SERVICE_TYPE             Service type: "ClusterIP" (default; reached only through the gateway)
#                            or "NodePort" (local testing only)
#   NODE_PORT                NodePort when SERVICE_TYPE=NodePort (default: 30820)
#   LITELLM_BASE_URL         Text-embedding/rerank gateway, no trailing /v1 (default: the
#                            in-cluster genai-gateway). Set to point at an external/staging
#                            LiteLLM instead, e.g. https://litellm.example.com
#   LITELLM_API_KEY          API key for the above (required if LITELLM_BASE_URL is overridden;
#                            never hardcode this — export it in your shell before running).
#                            Falls back to the in-cluster genai-gateway's own key otherwise.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHART_DIR="${SCRIPT_DIR}/helm-chart"

NAMESPACE="${NAMESPACE:-video-curation}"
PGVECTOR_NAMESPACE="${PGVECTOR_NAMESPACE:-pgvector}"
GATEWAY_NAMESPACE="${GATEWAY_NAMESPACE:-genai-gateway}"
IMAGE="${IMAGE:-video-curation-search-mcp:1.0.0}"
SERVICE_TYPE="${SERVICE_TYPE:-ClusterIP}"
NODE_PORT="${NODE_PORT:-30820}"
LITELLM_BASE_URL="${LITELLM_BASE_URL:-}"
LITELLM_API_KEY="${LITELLM_API_KEY:-}"

# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
info()    { echo -e "${CYAN}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
die()     { echo -e "${RED}[ERROR]${NC} $*" >&2; exit 1; }

case "${SERVICE_TYPE}" in
  ClusterIP|NodePort) ;;
  *) die "SERVICE_TYPE must be ClusterIP or NodePort; got '${SERVICE_TYPE}'." ;;
esac

# ---------------------------------------------------------------------------
# Dependency check
# ---------------------------------------------------------------------------
for cmd in kubectl helm; do
  command -v "$cmd" &>/dev/null || die "Required tool '${cmd}' not found. Install it and re-run."
done

kubectl get namespace "${PGVECTOR_NAMESPACE}" &>/dev/null \
  || die "'${PGVECTOR_NAMESPACE}' namespace not found. Deploy pgvector first."
kubectl get namespace "${GATEWAY_NAMESPACE}" &>/dev/null \
  || die "'${GATEWAY_NAMESPACE}' namespace not found. Deploy the LiteLLM gateway first."

# ---------------------------------------------------------------------------
# Image build — build context is this directory (self-contained package).
# ---------------------------------------------------------------------------
build_image() {
  if [[ "${SKIP_BUILD:-false}" == "true" ]]; then
    info "SKIP_BUILD=true — skipping image build."
    return
  fi

  local tool="${CONTAINER_TOOL:-}"
  if [[ -z "${tool}" ]] && ! command -v podman &>/dev/null; then
    info "podman not found — installing it (it's the only builder below wired to import" \
         "the built image into containerd's k8s.io namespace, which is what kubelet reads from)..."
    sudo apt-get update -qq && sudo apt-get install -y -qq podman \
      || warn "podman install failed — falling back to nerdctl/docker, but you'll need to import" \
              "'${IMAGE}' into containerd's k8s.io namespace yourself (see the podman branch below" \
              "for the equivalent 'ctr -n k8s.io images import' command), or the Helm deploy will" \
              "ImagePullBackOff."
  fi
  if [[ -z "${tool}" ]]; then
    if command -v podman &>/dev/null; then
      tool="podman"
    elif command -v nerdctl &>/dev/null; then
      tool="nerdctl"
    elif command -v docker &>/dev/null; then
      tool="docker"
    else
      die "No container builder found. Install podman (or nerdctl/docker), or set SKIP_BUILD=true."
    fi
  fi

  info "Building image '${IMAGE}' with ${tool}..."
  (cd "${SCRIPT_DIR}" && "${tool}" build -f deploy/Dockerfile -t "${IMAGE}" .)

  if [[ "${tool}" == "podman" ]]; then
    info "Importing '${IMAGE}' into containerd's k8s.io namespace..."
    local tmp_tar
    tmp_tar="$(mktemp /tmp/video-curation-search-mcp.XXXXXX.tar)"
    podman save --format oci-archive -o "${tmp_tar}" "${IMAGE}"
    sudo ctr -n k8s.io images import "${tmp_tar}"
    rm -f "${tmp_tar}"
  fi

  success "Built and imported image '${IMAGE}'."
}

build_image

# ---------------------------------------------------------------------------
# Namespace
# ---------------------------------------------------------------------------
info "Ensuring namespace '${NAMESPACE}' exists..."
kubectl create namespace "${NAMESPACE}" --dry-run=client -o yaml | kubectl apply -f - >/dev/null

# ---------------------------------------------------------------------------
# Secrets — read real credentials out of the existing pgvector/genai-gateway
# deployments and wire them into a Secret this chart's envFrom references.
# ---------------------------------------------------------------------------
info "Wiring credentials from '${PGVECTOR_NAMESPACE}' and '${GATEWAY_NAMESPACE}'..."
pg_pw="$(kubectl get secret pgvector-credentials -n "${PGVECTOR_NAMESPACE}" -o jsonpath='{.data.POSTGRES_PASSWORD}' | base64 -d)"
if [[ -n "${LITELLM_API_KEY}" ]]; then
  litellm_key="${LITELLM_API_KEY}"
else
  litellm_key="$(kubectl get deploy genai-gateway-deployment -n "${GATEWAY_NAMESPACE}" \
      -o jsonpath='{.spec.template.spec.containers[0].env[?(@.name=="LITELLM_MASTER_KEY")].value}')"
fi
if [[ -n "${LITELLM_BASE_URL}" && -z "${LITELLM_API_KEY}" ]]; then
  warn "LITELLM_BASE_URL is overridden but LITELLM_API_KEY is not set — falling back to the in-cluster genai-gateway's key, which will likely NOT authenticate against an external gateway."
fi
kubectl create secret generic video-curation-secrets -n "${NAMESPACE}" \
    --from-literal=PGVECTOR_PASSWORD="${pg_pw}" \
    --from-literal=LITELLM_MASTER_KEY="${litellm_key}" \
    --dry-run=client -o yaml | kubectl apply -f -
unset pg_pw litellm_key

# Proxy sanity check: an overridden LITELLM_BASE_URL that also matches a
# no_proxy pattern (e.g. a host under a broad suffix such as *.corp.example reachable ONLY through the proxy)
# would get bypassed and fail to connect — no_proxy below is forwarded as-is.
if [[ -n "${LITELLM_BASE_URL}" ]]; then
  litellm_host="${LITELLM_BASE_URL#*://}"; litellm_host="${litellm_host%%/*}"; litellm_host="${litellm_host%%:*}"
  IFS=',' read -ra _np_entries <<< "${no_proxy:-}${NO_PROXY:+,${NO_PROXY}}"
  for _entry in "${_np_entries[@]}"; do
    _entry="$(echo "${_entry}" | xargs)"
    [[ -z "${_entry}" ]] && continue
    if [[ "${litellm_host}" == "${_entry}" || "${litellm_host}" == *".${_entry#.}" ]]; then
      warn "LITELLM_BASE_URL host '${litellm_host}' matches your shell's no_proxy entry '${_entry}' — it's forwarded verbatim into the pod, so the pod will bypass the proxy for it too. If this host is only reachable THROUGH the proxy, remove/narrow that no_proxy entry before running deploy.sh."
      break
    fi
  done
  unset litellm_host _np_entries _entry
fi

# ---------------------------------------------------------------------------
# DB schema - sql/schema.sql is a clean baseline for an empty database. sql/apply_schema.sh, run in
# the database pod, applies it and records its checksum in one transaction, skips a database whose
# recorded checksum matches, and refuses one that differs or already holds the schema without a
# recorded checksum. Any refusal stops the deploy before the release below.
# ---------------------------------------------------------------------------
info "Applying DB schema..."
pg_pod="$(kubectl get pod -n "${PGVECTOR_NAMESPACE}" -l app.kubernetes.io/name=pgvector \
    -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || echo "")"
if [[ -n "${pg_pod}" ]]; then
  kubectl cp "${SCRIPT_DIR}/sql/schema.sql" "${PGVECTOR_NAMESPACE}/${pg_pod}:/tmp/video-curation-search-schema.sql"
  kubectl cp "${SCRIPT_DIR}/sql/apply_schema.sh" "${PGVECTOR_NAMESPACE}/${pg_pod}:/tmp/video-curation-search-apply-schema.sh"
  kubectl exec -n "${PGVECTOR_NAMESPACE}" "${pg_pod}" -- \
    bash /tmp/video-curation-search-apply-schema.sh /tmp/video-curation-search-schema.sql -U agentuser -d agentdb \
    || die "Applying the schema in pod '${pg_pod}' failed (see above); nothing was deployed."
else
  die "No pgvector pod found in namespace '${PGVECTOR_NAMESPACE}' (label app.kubernetes.io/name=pgvector), so the schema cannot be applied. Start pgvector or set PGVECTOR_NAMESPACE, then re-run."
fi

# ---------------------------------------------------------------------------
# Helm deploy — non-secret settings go into values.config (rendered to a
# ConfigMap, mounted over the image's baked-in config.yaml). Only PGHOST and
# LITELLM_BASE_URL vary by namespace here.
# ---------------------------------------------------------------------------
IMAGE_REPO="${IMAGE%:*}"; IMAGE_TAG="${IMAGE##*:}"
[[ "${IMAGE}" == *:* ]] || IMAGE_TAG="latest"

tmp_values="$(mktemp /tmp/video-curation-search-values.XXXXXX.yaml)"
trap 'rm -f "${tmp_values}"' EXIT
cat > "${tmp_values}" <<EOF
config:
  PGHOST: "pgvector.${PGVECTOR_NAMESPACE}.svc.cluster.local"
  LITELLM_BASE_URL: "${LITELLM_BASE_URL:-http://genai-gateway-service.${GATEWAY_NAMESPACE}.svc.cluster.local:4000}"
env:
  - name: http_proxy
    value: "${http_proxy:-}"
  - name: https_proxy
    value: "${https_proxy:-}"
  - name: no_proxy
    value: "${no_proxy:-},localhost,127.0.0.1,.svc.cluster.local"
EOF

info "Deploying via Helm (namespace: ${NAMESPACE})..."
# podAnnotations.deployedAt forces a rollout even when IMAGE_TAG is unchanged
# (imagePullPolicy: IfNotPresent won't otherwise notice a rebuilt same-tag image).
deployed_at="$(date +%s)"
service_args=(--set service.type="${SERVICE_TYPE}")
if [[ "${SERVICE_TYPE}" == "NodePort" ]]; then
  service_args+=(--set service.nodePort="${NODE_PORT}")
fi
helm upgrade --install video-curation-search-mcp "${CHART_DIR}" \
  --namespace "${NAMESPACE}" \
  --set image.repository="localhost/${IMAGE_REPO}" \
  --set image.tag="${IMAGE_TAG}" \
  "${service_args[@]}" \
  --set-string podAnnotations.deployedAt="${deployed_at}" \
  -f "${CHART_DIR}/values.yaml" -f "${tmp_values}" \
  --wait --timeout 5m

node_port="" node_ip=""
if [[ "${SERVICE_TYPE}" == "NodePort" ]]; then
  node_port="$(kubectl get svc -n "${NAMESPACE}" video-curation-search-mcp -o jsonpath='{.spec.ports[0].nodePort}' 2>/dev/null)"
  node_ip="$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}' 2>/dev/null)"
fi

echo ""
echo -e "${GREEN}============================================================${NC}"
echo -e "${GREEN}  video-curation Search MCP Server deployed successfully!${NC}"
echo -e "${GREEN}  Namespace     : ${NAMESPACE}${NC}"
echo -e "${GREEN}  In-cluster    : http://video-curation-search-mcp.${NAMESPACE}.svc.cluster.local:8000/mcp${NC}"
if [[ -n "${node_port}" && -n "${node_ip}" ]]; then
  echo -e "${GREEN}  NodePort      : http://${node_ip}:${node_port}/mcp  (health: /health, local testing only)${NC}"
  echo -e "${GREEN}  (NodePort traffic to non-localhost IPs may hit a corporate proxy — add${NC}"
  echo -e "${GREEN}   ${node_ip} to no_proxy/NO_PROXY if clients see proxy auth errors)${NC}"
fi
echo -e "${GREEN}============================================================${NC}"
