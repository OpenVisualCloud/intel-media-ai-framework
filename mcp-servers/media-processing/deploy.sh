#!/usr/bin/env bash
# =============================================================================
# deploy.sh — One-click deployer for the media-processing-mcp server
#
# Deploys the media-processing-mcp server (GStreamer/DL Streamer media tools
# exposed over MCP Streamable HTTP) as its own Deployment and Service. The
# workspace (video inputs + derived artifacts) is a hostPath volume, not a PVC,
# so video files can be copied straight into WORKSPACE_HOST_PATH on the node
# (single-node cluster) without needing kubectl cp/exec auth.
#
# Prerequisites:
#   • A single-node cluster with kubectl and helm pointing at it. k3s and a
#     kubespray/kubeadm cluster both work. If you have neither, run
#     `./deploy.sh --install-cluster` and this installs k3s and helm first.
#   • Any one of podman, nerdctl, or docker. The image is built locally and then
#     imported into the cluster's own containerd, because nothing here pushes to
#     a registry — see publish_image_to_cluster below for why the builder alone
#     is not enough.
#   • Network access on every build, not only the first: the wheelhouse is
#     re-downloaded each time, and the base image is re-pulled. The download goes
#     to `.wheels.staging` and replaces `.wheels` only once it has finished, so a
#     failed run leaves the wheelhouse it already had rather than an empty one
#     that every later run mistakes for prepared. What runs offline is the `build`
#     itself (--network none), because the Dockerfile installs from the .wheels/
#     wheelhouse with --no-index. SKIP_BUILD=true is the only path that needs no
#     network at all, and it reuses the image already in your builder's store.
#   • (Optional) A hosted OpenAI-compatible endpoint, if you want `caption_image`
#     and `transcribe_audio`. Without one this deploys and serves every tool that
#     needs no hosted model, and those two are absent from `tools/list` rather
#     than present and failing.
#
# Usage:
#   ./deploy.sh                    # build, publish into the cluster, install, verify
#   ./deploy.sh --install-cluster  # install k3s and helm first, then all of the above
#   ./deploy.sh --help
#
# Environment variables (all optional — sensible defaults for this stack):
#   NAMESPACE          Kubernetes namespace (default: media-ai-framework). An install
#                       made under the earlier defaults updates in place with
#                       NAMESPACE=video-curation and
#                       WORKSPACE_HOST_PATH=/tmp/video-curation-media-processing-workspace.
#                       Run with the new defaults while it exists and the Service fails
#                       (NodePort 30822 is taken cluster-wide); remove the failed release
#                       with `helm uninstall media-processing-mcp -n media-ai-framework`
#                       and `kubectl delete namespace media-ai-framework`.
#   GATEWAY_NAMESPACE   Namespace of the existing genai-gateway deployment (default: genai-gateway)
#   IMAGE               Image ref (default: media-processing-mcp:1.0.0)
#   SKIP_BUILD          Set to "true" to skip building the image (use a pre-built one)
#   SKIP_PUBLISH        Set to "true" to skip importing the image into the cluster (it is
#                       already where the kubelet can find it)
#   CONTAINER_TOOL      Override image builder: "podman", "nerdctl", or "docker" (auto-detected)
#   NODE_PORT           NodePort for the media-processing-mcp Service (default: 30822)
#   NODE_IP             Node IP clients dial the NodePort on (default: auto-detected from `kubectl
#                       get nodes`) — added to MEDIA_MCP_HTTP_ALLOWED_HOSTS alongside the in-cluster
#                       service DNS name, since the Host header is matched exactly.
#   INFERENCE_API_KEY   API key for the hosted endpoint (default: read from genai-gateway's
#                       LITELLM_MASTER_KEY when that deployment exists)
#   INFERENCE_BASE_URL  OpenAI-compatible endpoint serving the models below (default: the
#                       genai-gateway service in GATEWAY_NAMESPACE, when it exists). Both this and
#                       INFERENCE_VISION_MODEL are needed before either hosted-model tool is
#                       registered — the server refuses to start with one and not the other.
#   INFERENCE_VISION_MODEL     Model id for `caption_image`, exactly as the endpoint registers it.
#                       No default: a name the endpoint does not serve registers the tool and then
#                       fails every call, so this is asked for rather than guessed. Check a candidate
#                       with `make probe-inference` before deploying.
#   INFERENCE_TRANSCRIBE_MODEL Model id for `transcribe_audio`. Optional beside the two above.
#   MEDIA_MCP_CAPTION_CONCURRENCY Images of one `caption_image` call sent to the endpoint at once
#                       (default: 32, as in the IMF compose file; set 1 for an endpoint that serves
#                       one request at a time).
#   SKIP_VERIFY         Set to "true" to skip the post-install `tools/list` check.
#   WORKSPACE_HOST_PATH Host directory backing the workspace hostPath volume (default:
#                       /tmp/media-ai-framework-media-processing-workspace) — copy video files
#                       into <this>/inputs/ directly on the node to make them visible to the pod.
#                       NOTE: under /tmp, so it does not survive a node reboot (tmpfs/cleanup
#                       policies vary by OS) — re-run this script (and repopulate models, see
#                       below) after a reboot if using the default.
# =============================================================================
set -euo pipefail

INSTALL_CLUSTER="false"
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      # The header comment block, up to its closing rule. awk rather than sed: a `sed` range ending in
      # `/^# ={10,}$/` never matches, because POSIX basic regular expressions read `{10,}` as literal
      # characters, and an unmatched end address makes the range run to end of file, which printed the
      # whole script, shell and all, as if it were the option list.
      awk 'NR >= 3 { if (/^# =+$/) exit; sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"
      exit 0 ;;
    --install-cluster) INSTALL_CLUSTER="true"; shift ;;
    *) echo "Unknown option '$1'. Try --help." >&2; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHART_DIR="${SCRIPT_DIR}/chart"
SRC_DIR="${SCRIPT_DIR}"

NAMESPACE="${NAMESPACE:-media-ai-framework}"
GATEWAY_NAMESPACE="${GATEWAY_NAMESPACE:-genai-gateway}"
IMAGE="${IMAGE:-media-processing-mcp:1.0.0}"
NODE_PORT="${NODE_PORT:-30822}"
INFERENCE_API_KEY="${INFERENCE_API_KEY:-}"
INFERENCE_BASE_URL="${INFERENCE_BASE_URL:-}"
INFERENCE_VISION_MODEL="${INFERENCE_VISION_MODEL:-}"
INFERENCE_TRANSCRIBE_MODEL="${INFERENCE_TRANSCRIBE_MODEL:-}"
MEDIA_MCP_CAPTION_CONCURRENCY="${MEDIA_MCP_CAPTION_CONCURRENCY:-32}"
WORKSPACE_HOST_PATH="${WORKSPACE_HOST_PATH:-/tmp/media-ai-framework-media-processing-workspace}"

# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------
# Every temp file this run creates, removed on any exit — success, `die`, `set -e` failure, or Ctrl-C.
# One list and one trap, because a per-function trap cannot cover the paths that do not return.
TEMP_FILES=()
cleanup_temp_files() { [[ ${#TEMP_FILES[@]} -eq 0 ]] || rm -f "${TEMP_FILES[@]}"; }
trap cleanup_temp_files EXIT INT TERM

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
info()    { echo -e "${CYAN}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
die()     { echo -e "${RED}[ERROR]${NC} $*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# Optional cluster install (--install-cluster)
#
# Only for a machine that has no cluster yet. k3s is the smallest thing this chart runs on, and the four
# steps it replaces (install k3s, install helm, publish a kubeconfig, wait for the node) are the whole
# reason deploying used to take a page of instructions rather than one command.
#
# Nothing here is clever, and it stops at the first sign that the machine is already set up: an existing
# cluster is left alone. It does change the machine, so it is opt-in.
# ---------------------------------------------------------------------------
install_helm_if_missing() {
  command -v helm &>/dev/null && return

  info "Installing helm..."
  local helm_installer
  helm_installer="$(mktemp /tmp/get-helm-3.XXXXXX.sh)"
  TEMP_FILES+=("${helm_installer}")
  curl -sfL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 -o "${helm_installer}" \
    || die "Could not download the helm installer."
  chmod +x "${helm_installer}"
  sudo env HTTPS_PROXY="${https_proxy:-}" PATH="${PATH}" "${helm_installer}" >/dev/null \
    || die "helm install failed."
  hash -r
}

install_k3s() {
  local node_address proxy_bypass
  node_address="$(hostname -I | awk '{print $1}')"
  # The cluster's own CIDRs and DNS suffixes must bypass a corporate proxy, or pod-to-service traffic is
  # sent to the proxy and fails in ways that read like a broken cluster. 10.42/10.43 are k3s defaults.
  proxy_bypass="${no_proxy:+${no_proxy},}localhost,127.0.0.1,${node_address},10.42.0.0/16,10.43.0.0/16,.svc,.cluster.local"

  info "Installing k3s (single node, no traefik, no servicelb)..."
  local installer
  installer="$(mktemp /tmp/k3s-install.XXXXXX.sh)"
  TEMP_FILES+=("${installer}")
  curl -sfL https://get.k3s.io -o "${installer}" \
    || die "Could not download the k3s installer. This step needs network access."
  sudo env \
    HTTP_PROXY="${http_proxy:-}" HTTPS_PROXY="${https_proxy:-}" NO_PROXY="${proxy_bypass}" \
    INSTALL_K3S_EXEC="--write-kubeconfig-mode 644 --disable traefik --disable servicelb" \
    sh "${installer}" \
    || die "k3s install failed. 'sudo journalctl -u k3s -n 50' says why."

  # A kubeconfig of the operator's own, so nothing after this needs sudo to talk to the cluster.
  mkdir -p "${HOME}/.kube"
  cp /etc/rancher/k3s/k3s.yaml "${HOME}/.kube/config"
  chmod 600 "${HOME}/.kube/config"

  # k3s and helm landed in /usr/local/bin during this run; clear the shell's command lookup cache so the
  # failed `kubectl` lookup from a moment ago is not remembered.
  hash -r

  info "Waiting for the node to become Ready..."
  local waited=0
  until kubectl get nodes --no-headers 2>/dev/null | grep -qE '\sReady\s'; do
    [[ "${waited}" -ge 180 ]] && die "The node did not become Ready within 3 minutes.
        'sudo journalctl -u k3s -n 50' says why."
    sleep 5
    waited=$((waited + 5))
  done

  success "Cluster ready. Remove it later with /usr/local/bin/k3s-uninstall.sh."
}

if [[ "${INSTALL_CLUSTER}" == "true" ]]; then
  # The two halves are independent. A machine can have a cluster and no helm, and reporting that as
  # "nothing to do" then failed in the preflight one screen later.
  if kubectl version &>/dev/null; then
    info "kubectl already reaches a cluster; leaving it alone."
  else
    install_k3s
  fi
  install_helm_if_missing
fi

# ---------------------------------------------------------------------------
# Dependency and cluster preflight
#
# Every failure below is one a later step would report as something else — a Helm timeout, an
# ImagePullBackOff, a pod that never becomes ready — so each is checked here where the message can name
# the actual cause.
# ---------------------------------------------------------------------------
for cmd in kubectl helm python3; do
  command -v "$cmd" &>/dev/null \
    || die "Required tool '${cmd}' not found. See chart/README.md for how to install it."
done

kubectl version &>/dev/null \
  || die "kubectl cannot reach a cluster. Check KUBECONFIG, or build one — chart/README.md has the
        procedure."

# The workspace is a hostPath, so the pod can only see files on the node it is scheduled onto, and the
# image is imported into one node's containerd. Neither survives a second node, and both fail in ways
# that read as something else, so the count is checked rather than assumed.
# Guarded and reported rather than captured bare: under `pipefail` a failing `kubectl` makes the
# assignment fail, `set -e` ends the script, and `2>/dev/null` has already thrown away the reason — so
# a namespace-scoped RBAC user, whose `kubectl version` succeeds and whose `get nodes` is forbidden,
# got a silent exit 1 from the block whose whole purpose is naming the cause. This script needs `get
# nodes` twice more, for runtime detection and for the node address, so it is a hard requirement.
node_count="$(kubectl get nodes --no-headers 2>/dev/null | wc -l || echo 0)"
if [[ "${node_count}" -eq 0 ]]; then
  die "Cannot list nodes. This script needs 'kubectl get nodes' for the container runtime and the
        node address; a namespace-scoped credential is not enough."
fi
if [[ "${node_count}" -gt 1 ]]; then
  warn "This cluster has ${node_count} nodes. The workspace hostPath and the imported image are both"
  warn "node-local, so pin the pod to the node you prepare (nodeSelector in chart/values.yaml) or"
  warn "switch the workspace to shared storage — see chart/README.md."
fi

# ---------------------------------------------------------------------------
# Host workspace dir — backs the workspace hostPath volume (chart/values.yaml). The pod runs as
# uid/gid 1000 (the image's `dlstreamer` user), and it creates `artifacts/` under the root itself, so
# the root and the two directories this script owns have to be reachable and writable by that uid.
#
# The ownership change is deliberately narrow. It used to be `chown -R 1000:1000` on the whole of
# WORKSPACE_HOST_PATH, which is an operator-supplied path: pointing it at an existing tree silently
# re-owned everything under it, and pointing it at `/` or a home directory re-owned the host. Now the
# root is chowned on its own, the two directories the deployment creates are chowned recursively, and
# anything else already living under the path is left alone.
# ---------------------------------------------------------------------------
case "${WORKSPACE_HOST_PATH}" in
  /|"${HOME}"|"${HOME}/"|/root|/etc*|/usr*|/var|/boot*|/bin*|/lib*|/sbin*|/dev*|/proc*|/sys*)
    die "Refusing to use '${WORKSPACE_HOST_PATH}' as the workspace: this script creates directories
        there and changes their ownership to uid 1000. Choose a dedicated directory." ;;
esac

info "Ensuring host workspace dir exists: ${WORKSPACE_HOST_PATH} (owned by uid/gid 1000)..."
sudo mkdir -p "${WORKSPACE_HOST_PATH}/inputs" "${WORKSPACE_HOST_PATH}/.model-cache"
sudo chown 1000:1000 "${WORKSPACE_HOST_PATH}"
sudo chown -R 1000:1000 "${WORKSPACE_HOST_PATH}/inputs" "${WORKSPACE_HOST_PATH}/.model-cache"
if [[ -z "$(ls -A "${WORKSPACE_HOST_PATH}/.model-cache" 2>/dev/null)" ]]; then
  warn "${WORKSPACE_HOST_PATH}/.model-cache is empty, so detect_objects will be absent from" \
       "tools/list rather than failing when called. To register it, provision the profile bytes —" \
       "the cache is a hostPath, so this runs here rather than through kubectl exec:" \
       "sudo make prepare-models MODEL_CACHE=${WORKSPACE_HOST_PATH}/.model-cache"
fi

# ---------------------------------------------------------------------------
# Image reference
#
# Two names for one image. The build produces `${IMAGE}` locally; the cluster pulls
# `${CLUSTER_IMAGE}`, whose `localhost/` prefix is what the chart is set to below. containerd matches
# the reference exactly, so an image imported under any other name is one the kubelet will not find.
# ---------------------------------------------------------------------------
IMAGE_REPO="${IMAGE%:*}"; IMAGE_TAG="${IMAGE##*:}"
[[ "${IMAGE}" == *:* ]] || IMAGE_TAG="latest"
CLUSTER_IMAGE="localhost/${IMAGE_REPO}:${IMAGE_TAG}"

# ---------------------------------------------------------------------------
# Container tool
# ---------------------------------------------------------------------------
container_tool() {
  local tool="${CONTAINER_TOOL:-}"
  if [[ -z "${tool}" ]]; then
    if command -v podman &>/dev/null; then
      tool="podman"
    elif command -v nerdctl &>/dev/null; then
      tool="nerdctl"
    elif command -v docker &>/dev/null; then
      tool="docker"
    else
      die "No container builder found. Install podman, nerdctl, or docker."
    fi
  fi
  echo "${tool}"
}

# ---------------------------------------------------------------------------
# Image build
#
# The Dockerfile installs from a pre-populated `.wheels/` wheelhouse with
# `pip install --no-index`, so the build itself runs fully offline
# (--network none); the only network use is the one-time wheel download and
# base-image pull below. Skip all of it with SKIP_BUILD=true.
# ---------------------------------------------------------------------------
build_image() {
  if [[ "${SKIP_BUILD:-false}" == "true" ]]; then
    info "SKIP_BUILD=true — skipping image build."
    return
  fi

  local tool
  tool="$(container_tool)"

  # Staged and renamed, never downloaded into `.wheels` directly, and the flags match the Makefile's
  # WHEEL_RESOLUTION and publish step because `tests/unit/test_python_dependency_policy.py` holds
  # the two copies to one policy. Three programs write this one directory — this script, both Makefile
  # targets — and every consumer treats a wheelhouse that exists as a download that finished:
  # the image build installs from it with `--no-index`, and a launcher may prepare one only when it is
  # absent or its stamp disagrees with the manifests.
  # A `rm -rf` before the download broke that for everyone, since a failed pip then left an empty or
  # partial wheelhouse that no later run repaired, and the build's `No matching distribution found for annotated-types` named none of it.
  info "Preparing wheelhouse (.wheels/) from requirements-deploy.txt + requirements-build.txt..."
  rm -rf "${SRC_DIR}/.wheels.staging" "${SRC_DIR}/.wheels.previous"
  mkdir -p "${SRC_DIR}/.wheels.staging"
  python3 -m pip download --require-hashes --no-deps --only-binary=:all: \
    --platform manylinux_2_34_x86_64 --platform manylinux2014_x86_64 \
    --python-version 3.12 --implementation cp \
    --abi cp312 --abi abi3 --abi none \
    --dest "${SRC_DIR}/.wheels.staging" \
    --requirement "${SRC_DIR}/requirements-deploy.txt" \
    --requirement "${SRC_DIR}/requirements-build.txt"
  cat "${SRC_DIR}/requirements-deploy.txt" "${SRC_DIR}/requirements-build.txt" | sha256sum \
    > "${SRC_DIR}/.wheels.staging/.manifest-digest"
  [[ ! -e "${SRC_DIR}/.wheels" ]] || mv -T "${SRC_DIR}/.wheels" "${SRC_DIR}/.wheels.previous"
  mv -T "${SRC_DIR}/.wheels.staging" "${SRC_DIR}/.wheels"
  rm -rf "${SRC_DIR}/.wheels.previous"

  # Read out of the Dockerfile rather than repeated here. tests/unit/test_runtime_image_pin.py holds
  # every copy of that digest in the repository to one string, and a copy in this script would sit
  # outside the gate: a re-pin would update the Dockerfile and leave this pulling the old image, which
  # an offline build then reports as an unresolvable name rather than as a stale pin.
  local base_image
  base_image="$(sed -n 's/^FROM //p' "${SRC_DIR}/deploy/Dockerfile" | head -1)"
  [[ -n "${base_image}" ]] || die "Could not read the base image from deploy/Dockerfile."

  info "Pulling base image docker.io/${base_image} (this requires network access)..."
  "${tool}" pull "docker.io/${base_image}"

  info "Building image '${IMAGE}' with ${tool} (--network none)..."
  (cd "${SRC_DIR}" && "${tool}" build --network none -t "${IMAGE}" -f ./deploy/Dockerfile .)

  success "Built image '${IMAGE}'."
}

# ---------------------------------------------------------------------------
# Publish the image into the cluster's container runtime
#
# Nothing here pushes to a registry, so the built image has to be placed in the containerd the kubelet
# reads — and that is not the containerd the builder writes to. Docker and podman keep images in their
# own store; a k3s cluster runs a *second* containerd at /run/k3s/containerd, so even `ctr -n k8s.io`
# against the system socket publishes somewhere the cluster never looks.
#
# This used to run for podman only, which meant a docker host built the image, silently published it
# nowhere, and failed five minutes later as an ImagePullBackOff behind a Helm timeout. Every builder is
# handled now, the target runtime is read from the node rather than guessed, and the result is verified
# through the kubelet's own view instead of being assumed.
# ---------------------------------------------------------------------------
cluster_runtime() {
  local runtime
  runtime="$(kubectl get nodes -o jsonpath='{.items[0].status.nodeInfo.containerRuntimeVersion}' 2>/dev/null || echo "")"
  case "${runtime}" in
    *k3s*)       echo "k3s" ;;
    containerd*) echo "containerd" ;;
    *)           echo "unsupported:${runtime}" ;;
  esac
}

publish_image_to_cluster() {
  if [[ "${SKIP_PUBLISH:-false}" == "true" ]]; then
    info "SKIP_PUBLISH=true — assuming '${CLUSTER_IMAGE}' is already where the kubelet can find it."
    return
  fi

  local runtime tool tmp_tar
  runtime="$(cluster_runtime)"
  tool="$(container_tool)"

  case "${runtime}" in
    unsupported:*)
      die "Unsupported container runtime '${runtime#unsupported:}'. This script can only import a
        locally built image into containerd. Either publish the image yourself and re-run with
        SKIP_PUBLISH=true, or push it to a registry the cluster can pull from and set the chart's
        image.repository and image.pullSecrets values." ;;
  esac

  # The reference the cluster resolves. Tagging before saving is what puts that exact name in the
  # archive, since containerd records the names the archive carries rather than the one being imported.
  info "Tagging '${IMAGE}' as '${CLUSTER_IMAGE}' for the cluster..."
  "${tool}" tag "${IMAGE}" "${CLUSTER_IMAGE}" \
    || die "'${IMAGE}' is not in ${tool}'s image store. Build it (unset SKIP_BUILD) or set IMAGE to one that is."

  # Cleaned up from the script-wide EXIT trap rather than a RETURN trap. A RETURN trap fires only when
  # the function returns: neither `die` (which exits) nor a `set -e` failure inside the function runs
  # it, so every abort after this point leaked the ~1 GB archive, and the natural fix-and-re-run leaked
  # another.
  tmp_tar="$(mktemp /tmp/media-processing-mcp.XXXXXX.tar)"
  TEMP_FILES+=("${tmp_tar}")

  info "Exporting '${CLUSTER_IMAGE}' (this writes ~1 GB to /tmp)..."
  if [[ "${tool}" == "podman" ]]; then
    podman save --format oci-archive -o "${tmp_tar}" "${CLUSTER_IMAGE}"
  else
    "${tool}" save "${CLUSTER_IMAGE}" -o "${tmp_tar}"
  fi

  info "Importing into the cluster's containerd (${runtime})..."
  if [[ "${runtime}" == "k3s" ]]; then
    sudo k3s ctr images import "${tmp_tar}" >/dev/null
  else
    sudo ctr -n k8s.io images import "${tmp_tar}" >/dev/null
  fi

  # The one check that matters: crictl is the kubelet's own view of what it can start, and a successful
  # import into the wrong containerd still looks like success to the import command itself.
  #
  # Two things this gets wrong if written casually. Matching on the repository name alone passes on a
  # stale image from an earlier run under a different tag, so the exact reference is what is asked for.
  # And discarding crictl's stderr makes "crictl is not installed" indistinguishable from "the image is
  # not there", which turned a working deploy on a node without crictl into a confident false diagnosis
  # — so an unusable crictl is reported as unverified rather than as failure.
  local crictl=(sudo crictl)
  [[ "${runtime}" == "k3s" ]] && crictl=(sudo k3s crictl)
  local crictl_error
  if ! crictl_error="$("${crictl[@]}" inspecti "${CLUSTER_IMAGE}" 2>&1 >/dev/null)"; then
    if [[ "${crictl_error}" == *"not found"* || "${crictl_error}" == *"does not exist"* ]]; then
      die "'${CLUSTER_IMAGE}' was imported but the kubelet cannot see it. The cluster's runtime is not
        the containerd this host imported into; check 'kubectl get nodes -o wide'."
    fi
    warn "Could not confirm the image through crictl, so the import is unverified: ${crictl_error}"
    warn "If the pod comes up ImagePullBackOff, this is where to look."
    return
  fi

  success "Published '${CLUSTER_IMAGE}' into the cluster's containerd."
}

build_image
publish_image_to_cluster

# ---------------------------------------------------------------------------
# Namespace
# ---------------------------------------------------------------------------
info "Ensuring namespace '${NAMESPACE}' exists..."
kubectl create namespace "${NAMESPACE}" --dry-run=client -o yaml | kubectl apply -f - >/dev/null

# ---------------------------------------------------------------------------
# The hosted endpoint, or no hosted endpoint
#
# `caption_image` and `transcribe_audio` are the only tools that need this, and the server registers
# them only when the endpoint and its vision model are both configured — it refuses to start with one
# and not the other. So this resolves both or neither, and says which.
#
# Configuring an endpoint the deployment cannot actually serve from is worse than configuring none: the
# tools are then advertised and fail on the first call, which reads to a caller like our request being
# wrong. That is why the vision model has no default and is never derived — only the operator knows
# which model id their endpoint registers.
# ---------------------------------------------------------------------------
if [[ -z "${INFERENCE_BASE_URL}" ]] && kubectl get svc genai-gateway-service -n "${GATEWAY_NAMESPACE}" &>/dev/null; then
  gateway_port="$(kubectl get svc genai-gateway-service -n "${GATEWAY_NAMESPACE}" \
      -o jsonpath='{.spec.ports[0].port}' 2>/dev/null || echo "4000")"
  INFERENCE_BASE_URL="http://genai-gateway-service.${GATEWAY_NAMESPACE}.svc.cluster.local:${gateway_port}"
  info "Found genai-gateway in '${GATEWAY_NAMESPACE}' at ${INFERENCE_BASE_URL}."
fi

inference_configured="false"
if [[ -n "${INFERENCE_BASE_URL}" && -n "${INFERENCE_VISION_MODEL}" ]]; then
  inference_configured="true"
elif [[ -n "${INFERENCE_BASE_URL}" ]]; then
  warn "An endpoint is available at ${INFERENCE_BASE_URL} but INFERENCE_VISION_MODEL is unset, so"
  warn "caption_image and transcribe_audio will be absent from tools/list. Set it to a model id that"
  warn "endpoint serves — check one with 'make probe-inference' — and re-run to enable them."
elif [[ -n "${INFERENCE_VISION_MODEL}" ]]; then
  warn "INFERENCE_VISION_MODEL is set but no endpoint was found or given. Set INFERENCE_BASE_URL too,"
  warn "or unset both; the server requires them together."
else
  info "No hosted endpoint configured — serving the media tools that need no model. caption_image and"
  info "transcribe_audio will be absent from tools/list rather than present and failing."
fi

# ---------------------------------------------------------------------------
# Credential — the endpoint's API key, reused from genai-gateway's own master key when that is where
# the endpoint came from. The Secret is created only when there is something to put in it; the chart
# marks the reference optional, so its absence is a deployment without a credential rather than a pod
# that cannot start.
# ---------------------------------------------------------------------------
if [[ "${inference_configured}" == "true" ]]; then
  litellm_key="${INFERENCE_API_KEY}"
  if [[ -z "${litellm_key}" ]]; then
    litellm_key="$(kubectl get deploy genai-gateway-deployment -n "${GATEWAY_NAMESPACE}" \
        -o jsonpath='{.spec.template.spec.containers[0].env[?(@.name=="LITELLM_MASTER_KEY")].value}' 2>/dev/null || echo "")"
  fi
  if [[ -n "${litellm_key}" ]]; then
    info "Storing the endpoint credential in secret 'media-processing-mcp-secrets'..."
    # Passed on stdin, never as an argument. `--from-literal=KEY=<value>` puts the live credential in
    # this process's command line, where any local user can read it out of `ps` or /proc for as long as
    # the call runs, and `unset` afterwards does not undo that.
    printf '%s' "${litellm_key}" | kubectl create secret generic media-processing-mcp-secrets \
        -n "${NAMESPACE}" --from-file=MEDIA_MCP_INFERENCE_API_KEY=/dev/stdin \
        --dry-run=client -o yaml | kubectl apply -f - >/dev/null
  else
    # A Secret left over from an earlier run would still be injected through envFrom, which would make
    # the warning below a lie and would silently keep using a credential that has since been rotated
    # away. So the claim "without one" is made true before it is printed.
    if kubectl get secret media-processing-mcp-secrets -n "${NAMESPACE}" &>/dev/null; then
      warn "Removing the credential Secret from an earlier run; no key is available now, and leaving"
      warn "it would silently keep injecting the old one."
      kubectl delete secret media-processing-mcp-secrets -n "${NAMESPACE}" >/dev/null
    fi
    warn "No API key found or given, so the endpoint is called without one. Set INFERENCE_API_KEY if"
    warn "it needs a Bearer credential — otherwise every caption_image and transcribe_audio call will"
    warn "fail at the endpoint with an authorization error rather than here."
  fi
  unset litellm_key
fi

# ---------------------------------------------------------------------------
# Helm deploy
# ---------------------------------------------------------------------------
node_ip="${NODE_IP:-$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}' 2>/dev/null || echo "")}"
# Every address a caller can actually arrive on. The Host header is matched exactly, port included, and
# anything unlisted is answered 421 before the request is dispatched — so a name missing from this list
# is not a warning, it is an endpoint that refuses that caller. Four families, and the in-cluster ones
# matter most: Kubernetes DNS resolves a Service under four progressively shorter names, and the short
# form is the one another workload in the same namespace will use.
node_hostname="$(kubectl get nodes -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || echo "")"
allowed_hosts="127.0.0.1:8765,localhost:8765"
for form in \
    "media-processing-mcp" \
    "media-processing-mcp.${NAMESPACE}" \
    "media-processing-mcp.${NAMESPACE}.svc" \
    "media-processing-mcp.${NAMESPACE}.svc.cluster.local"; do
  allowed_hosts="${allowed_hosts},${form}:8765"
done
# The published port, dialed from the node itself as well as from elsewhere.
allowed_hosts="${allowed_hosts},127.0.0.1:${NODE_PORT},localhost:${NODE_PORT}"
if [[ -n "${node_ip}" ]]; then
  allowed_hosts="${allowed_hosts},${node_ip}:${NODE_PORT}"
fi
if [[ -n "${node_hostname}" ]]; then
  allowed_hosts="${allowed_hosts},${node_hostname}:${NODE_PORT}"
fi

# The pod's own no_proxy: the invoking shell's list plus the in-cluster destinations that must never go
# through a proxy, de-duplicated so the Deployment does not carry the same entry three times.
pod_no_proxy="$(
  printf '%s' "${no_proxy:+${no_proxy},}localhost,127.0.0.1,.svc,.svc.cluster.local" \
    | tr ',' '\n' | awk 'NF && !seen[$0]++' | paste -sd,
)"

# Full env list override (Helm --set replaces whole arrays, so partial index
# overrides would blank out the untouched entries).
# Registered with the one cleanup list rather than its own EXIT trap. A second `trap … EXIT` replaces
# the first rather than adding to it, so the trap installed here used to silently disable the one that
# removes the ~1 GB image archive — which is how a successful run still leaked it.
tmp_values="$(mktemp /tmp/media-processing-mcp-values.XXXXXX.yaml)"
TEMP_FILES+=("${tmp_values}")
cat > "${tmp_values}" <<EOF
env:
  - name: MEDIA_MCP_WORKSPACE_ROOT
    value: "/workspace"
  - name: MEDIA_MCP_TRANSPORT
    value: "http"
  - name: MEDIA_MCP_HTTP_HOST
    value: "0.0.0.0"
  - name: MEDIA_MCP_HTTP_PORT
    value: "8765"
  - name: MEDIA_MCP_HTTP_ALLOWED_HOSTS
    value: "${allowed_hosts}"
  - name: MEDIA_MCP_MODEL_CACHE_ROOT
    value: "/workspace/.model-cache"
  - name: MEDIA_MCP_SOURCE_STAGING_ROOT
    value: "/staging"
  - name: http_proxy
    value: "${http_proxy:-}"
  - name: https_proxy
    value: "${https_proxy:-}"
  - name: no_proxy
    value: "${pod_no_proxy}"
EOF

# Appended rather than embedded, because these lines are present or absent together and an
# unconfigured endpoint must leave no MEDIA_MCP_INFERENCE_* variable behind at all.
if [[ "${inference_configured}" == "true" ]]; then
  cat >> "${tmp_values}" <<EOF
  - name: MEDIA_MCP_INFERENCE_BASE_URL
    value: "${INFERENCE_BASE_URL}"
  - name: MEDIA_MCP_INFERENCE_VISION_MODEL
    value: "${INFERENCE_VISION_MODEL}"
  - name: MEDIA_MCP_CAPTION_CONCURRENCY
    value: "${MEDIA_MCP_CAPTION_CONCURRENCY}"
EOF
  if [[ -n "${INFERENCE_TRANSCRIBE_MODEL}" ]]; then
    cat >> "${tmp_values}" <<EOF
  - name: MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL
    value: "${INFERENCE_TRANSCRIBE_MODEL}"
EOF
  fi
fi

info "Deploying via Helm (namespace: ${NAMESPACE})..."
# podAnnotations.deployedAt forces a rollout even when IMAGE_TAG is unchanged
# (imagePullPolicy: IfNotPresent won't otherwise notice a rebuilt same-tag image).
deployed_at="$(date +%s)"
helm upgrade --install media-processing-mcp "${CHART_DIR}" \
  --namespace "${NAMESPACE}" \
  --set image.repository="localhost/${IMAGE_REPO}" \
  --set image.tag="${IMAGE_TAG}" \
  --set service.nodePort="${NODE_PORT}" \
  --set workspace.hostPath="${WORKSPACE_HOST_PATH}" \
  --set-string podAnnotations.deployedAt="${deployed_at}" \
  -f "${tmp_values}" \
  --wait --timeout 5m

node_port="$(kubectl get svc -n "${NAMESPACE}" media-processing-mcp -o jsonpath='{.spec.ports[0].nodePort}' 2>/dev/null)"

# ---------------------------------------------------------------------------
# Verify — one real `tools/list` over the published port
#
# `helm --wait` proves a pod became ready, and readiness here is a TCP connect, which a process that
# accepted the socket and then failed to serve would also pass. The only evidence that this deployment
# works is a tool call it answers, so the deploy makes one and prints what it got. Proxies are disabled
# explicitly: a corporate http_proxy in the invoking shell would otherwise intercept a request to the
# node's own address and report a proxy error as if the server were broken.
# ---------------------------------------------------------------------------
verify_tools_list() {
  MCP_URL="http://${node_ip}:${node_port}/mcp" python3 <<'PY'
import json, os, sys, urllib.request

REVISION = "2026-07-28"
body = json.dumps({
    "jsonrpc": "2.0", "id": 1, "method": "tools/list",
    "params": {"_meta": {
        "io.modelcontextprotocol/protocolVersion": REVISION,
        "io.modelcontextprotocol/clientCapabilities": {},
    }},
}).encode()
request = urllib.request.Request(os.environ["MCP_URL"], data=body, headers={
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
    "MCP-Protocol-Version": REVISION,
    "Mcp-Method": "tools/list",
})
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
try:
    with opener.open(request, timeout=30) as response:
        payload = response.read().decode()
except Exception as error:                                  # noqa: BLE001 — any failure is the answer
    print(f"  could not reach {os.environ['MCP_URL']}: {error}", file=sys.stderr)
    sys.exit(1)

frame = next(
    (json.loads(line.removeprefix("data:").strip())
     for line in payload.splitlines() if line.startswith("data:")),
    None,
) or json.loads(payload)
if "error" in frame:
    print(f"  the server refused the call: {frame['error']}", file=sys.stderr)
    sys.exit(1)
names = [tool["name"] for tool in frame["result"]["tools"]]
print("  tools served: " + ", ".join(names))
PY
}

# Retried, because a rolling replacement can leave one request routed to the pod that is going away
# even though the new one is already serving. A single attempt reported that as a broken deployment.
verified="skipped"
if [[ "${SKIP_VERIFY:-false}" == "true" ]]; then
  warn "SKIP_VERIFY=true — the deployment is installed but nothing has confirmed it serves."
elif [[ -z "${node_port}" || -z "${node_ip}" ]]; then
  warn "No node address resolved (node_ip='${node_ip}', node_port='${node_port}'), so the deployment"
  warn "is installed but unverified. Reach it in-cluster, or set NODE_IP and re-run."
else
  info "Verifying the deployment with a real tools/list call..."
  verify_log="$(mktemp /tmp/media-processing-mcp-verify.XXXXXX.log)"
  TEMP_FILES+=("${verify_log}")
  verified="false"
  for attempt in 1 2 3; do
    if verify_tools_list 2>"${verify_log}"; then
      verified="true"
      break
    fi
    if [[ "${attempt}" -lt 3 ]]; then
      sleep 5
    fi
  done
fi

# A check that ran and failed is not a success, and this script used to print the green banner and exit
# 0 regardless — which is the one thing an operator or a CI job reads. So the failure path reports the
# failure, names where to look, and exits non-zero; nothing claims the deployment serves.
if [[ "${verified}" == "false" ]]; then
  cat "${verify_log}" >&2
  echo ""
  echo -e "${RED}============================================================${NC}"
  echo -e "${RED}  media-processing-mcp INSTALLED BUT NOT SERVING${NC}"
  echo -e "${RED}  The chart installed and a pod became ready, but three tools/list${NC}"
  echo -e "${RED}  calls to http://${node_ip}:${node_port}/mcp failed. Readiness here is a${NC}"
  echo -e "${RED}  TCP connect, which a process that serves nothing also passes.${NC}"
  echo -e "${RED}${NC}"
  echo -e "${RED}  What the server says:${NC}"
  echo -e "${RED}    kubectl logs -n ${NAMESPACE} deploy/media-processing-mcp${NC}"
  echo -e "${RED}    kubectl describe pod -n ${NAMESPACE} -l app.kubernetes.io/name=media-processing-mcp${NC}"
  echo -e "${RED}============================================================${NC}"
  exit 1
fi

echo ""
echo -e "${GREEN}============================================================${NC}"
if [[ "${verified}" == "true" ]]; then
  echo -e "${GREEN}  media-processing-mcp deployed and serving!${NC}"
else
  echo -e "${YELLOW}  media-processing-mcp installed — NOT verified (see the warning above)${NC}"
fi
echo -e "${GREEN}  Namespace     : ${NAMESPACE}${NC}"
echo -e "${GREEN}  Workspace dir : ${WORKSPACE_HOST_PATH} (copy videos into <this>/inputs/ directly)${NC}"
echo -e "${GREEN}  In-cluster    : http://media-processing-mcp.${NAMESPACE}.svc.cluster.local:8765/mcp${NC}"
if [[ -n "${node_port}" && -n "${node_ip}" ]]; then
  echo -e "${GREEN}  NodePort      : http://${node_ip}:${node_port}/mcp${NC}"
  echo -e "${GREEN}  (No dedicated /health route exists yet — probes use a TCP check on the http${NC}"
  echo -e "${GREEN}   port. NodePort traffic to non-localhost IPs may hit a corporate proxy — add${NC}"
  echo -e "${GREEN}   ${node_ip} to no_proxy/NO_PROXY if clients see proxy auth errors)${NC}"
fi
echo -e "${GREEN}============================================================${NC}"
