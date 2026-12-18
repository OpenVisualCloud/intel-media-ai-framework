#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Intel Media AI Framework one-stop installer: toolkit (LiteLLM + vLLM + Postgres) -> Florence-2 -> MCP servers -> Langflow, pgAdmin -> control plane -> demo UI.
# Re-runnable: every step checks before acting. Guide: docs/installation.md. --uninstall removes it all again.
set -euo pipefail
# Compose names each project after its directory (the toolkit's docker/, mcp-servers/) or the name in its compose.yaml:
# the volume, container and port checks below rely on those names, which COMPOSE_PROJECT_NAME would override.
unset COMPOSE_PROJECT_NAME

# --- Pins and placeholders ---------------------------------------------------
TK_URL=https://github.com/intel/enterprise-agent-toolkit.git
TK_REF=10823d3   # v2.0.1
# One or more models per category (5 to 10 in all); the first option (throughput-oriented) is the default, and the
# first picked in a category is the one the MCP servers use by default (a caller may choose another ASR or VLM pick).
# The model servers publish no port: they are reached through LiteLLM.
CATS=(Reasoning Embedding Reranker ASR VLM)
OPTS=("RedHatAI/Qwen3.5-9B-quantized.w8a8 Qwen/Qwen3-30B-A3B"
      "BAAI/bge-m3"
      "BAAI/bge-reranker-base BAAI/bge-reranker-v2-m3"
      "openai/whisper-small openai/whisper-large-v3-turbo openai/whisper-large-v3"
      "microsoft/Florence-2-base Qwen/Qwen3-VL-30B-A3B-Instruct")
# Shown next to each option in the menus.
declare -A TIER=(
  [Qwen/Qwen3-30B-A3B]="quality"
  [RedHatAI/Qwen3.5-9B-quantized.w8a8]="throughput"
  [BAAI/bge-m3]="throughput and quality"
  [BAAI/bge-reranker-base]="throughput"
  [BAAI/bge-reranker-v2-m3]="quality"
  [openai/whisper-small]="throughput"
  [openai/whisper-large-v3-turbo]="throughput: faster than large-v3"
  [openai/whisper-large-v3]="quality"
  [microsoft/Florence-2-base]="throughput"
  [Qwen/Qwen3-VL-30B-A3B-Instruct]="quality")
# GB, measured on a 251 GB host and rounded up. MEM_BASE: peak memory without the KV cache (step 4 adds each model's
# VLLM_CPU_KVCACHE_SPACE from model-configs.yaml). DISK: one download of the weights.
declare -A MEM_BASE=(
  [Qwen/Qwen3-30B-A3B]=64 [RedHatAI/Qwen3.5-9B-quantized.w8a8]=27 [BAAI/bge-m3]=7 [BAAI/bge-reranker-base]=5
  [BAAI/bge-reranker-v2-m3]=6 [openai/whisper-small]=4 [openai/whisper-large-v3-turbo]=6 [openai/whisper-large-v3]=9
  [microsoft/Florence-2-base]=21 [Qwen/Qwen3-VL-30B-A3B-Instruct]=64)
declare -A DISK=(
  [Qwen/Qwen3-30B-A3B]=62 [RedHatAI/Qwen3.5-9B-quantized.w8a8]=15 [BAAI/bge-m3]=3 [BAAI/bge-reranker-base]=2
  [BAAI/bge-reranker-v2-m3]=3 [openai/whisper-small]=1 [openai/whisper-large-v3-turbo]=2 [openai/whisper-large-v3]=10
  [microsoft/Florence-2-base]=1 [Qwen/Qwen3-VL-30B-A3B-Instruct]=63)
# The rest of the stack (idle) and its images, and the memory recommended on top for workloads.
STACK_MEM=4 STACK_DISK=25 RUNWAY_MEM=32
# The name a caller chooses each speech (ASR) and vision (VLM) model by: media-processing's options.model_profile.
# Reused from an existing name wherever there is one: the toolkit's served_name, or Florence-2's container. Every
# picked ASR and VLM model is offered, the first picked as the default, and a model without a name here stops the
# install before anything is downloaded: add a line when adding a model to the ASR or VLM options.
declare -A PROFILE_NAMES=(
  [openai/whisper-large-v3]=whisper-large-v3
  [openai/whisper-large-v3-turbo]=whisper-large-v3-turbo
  [openai/whisper-small]=whisper-small
  [microsoft/Florence-2-base]=florence2-base
  [Qwen/Qwen3-VL-30B-A3B-Instruct]=qwen3-vl-30b-a3b-instruct
)
YQ_VERSION=v4.44.1
# SHA-256 of yq_linux_amd64 at YQ_VERSION, from the release's `checksums` file (field 19, SHA-256 in checksums_hashes_order).
YQ_SHA256=6dc2d0cd4e0caca5aeffd0d784a48263591080e4a0895abe69f3a76eb50d1ba3
# The repo's one uv pin; the MCP projects' [tool.uv] required-version (>=0.13.4) is a floor below it.
UV_VERSION=$(sed -n 's/^uv==\([^ ;]*\).*/\1/p' "$(dirname "${BASH_SOURCE[0]}")/mcp-servers/media-processing/.github/bootstrap/requirements-uv.txt")
WAIT_SET=${WAIT_SECS:+yes}
WAIT_SECS=${WAIT_SECS:-5400}   # first run downloads every model
WAIT_POLL_SECS=${WAIT_POLL_SECS:-15}
MAX_RESTARTS=${MAX_RESTARTS:-3}   # restarts of a container without becoming healthy before the install stops
NUMA_SYSFS=${NUMA_SYSFS:-/sys/devices/system/node}
NUMA_RESERVE_PCT=6   # of each NUMA node's memory, kept from the engines (numa_memory_check)
SYSTEMD_SYSTEM_DIR=/etc/systemd/system   # the system daemon's unit drop-ins (step 1: its proxy)
declare -A WAIT_BASE=()

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TK=$ROOT/enterprise-agent-toolkit
TK_PATCH=$ROOT/plugins/enterprise-agentic-toolkit.patch
MCP=$ROOT/mcp-servers
CP=$ROOT/ui/control-plane
# Model weights, downloaded on the host and bind-mounted into the vLLM cache volumes (step 5).
HF_CACHE_ROOT=${IMF_HF_CACHE:-$HOME/.cache/imf-models}
export PATH=$HOME/.local/bin:$PATH

say()  { printf '\033[0;36m[Intel Media AI Framework]\033[0m %s\n' "$*"; }
ok()   { printf '\033[0;32m[Intel Media AI Framework] ✔\033[0m %s\n' "$*"; }
WARNS=()   # repeated in the summary; warnings from subshells are not collected
warn() { printf '\033[1;33m[Intel Media AI Framework] ⚠ %s\033[0m\n' "$*"; WARNS+=("$*"); }
die()  { printf '\033[0;31m[Intel Media AI Framework] ✘\033[0m %s\n' "$*" >&2; exit 1; }
step() { printf '\n\033[1;34m== %s ==\033[0m\n' "$*"; }
ask()  { local a; read -r -p "$1 " a || true; [[ $a =~ ^[Yy] ]]; }
# $1 .env file, $2 key: adds a random password unless the key has one; prints the value. Kept across runs,
# since Langflow and pgAdmin store the first one in their volumes.
ui_password() {
  local v; v=$(sed -n "s/^$2=//p" "$1" 2>/dev/null | tail -1 || true)   # no file yet: no value
  if [[ -z $v ]]; then
    v=$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')
    [[ -f $1 ]] || install -m 600 /dev/null "$1"
    sed -i "/^$2=/d" "$1" && echo "$2=$v" >>"$1"
  fi
  echo "$v"
}
# The uid:gid of the containers that read or write host-owned files (Redis's acl.conf, the vLLM model caches):
# this user on a rootful daemon, 0:0 under rootless Docker, where container uid 0 is this user on the host.
docker_rootless() { docker info --format '{{range .SecurityOptions}}{{println .}}{{end}}' 2>/dev/null | grep -q '^name=rootless$'; }
container_uid_gid() {
  if docker_rootless; then
    echo "0 0"
  else
    echo "$(id -u) $(id -g)"
  fi
}
# Docker from the snap store: its confinement keeps it out of hidden directories in a home (the model caches are in
# ~/.cache) and out of most of the file system, and its daemon does not read docker.service's drop-ins (the proxy).
docker_snap() {
  [[ $(command -v docker) == /snap/* || $(docker info -f '{{.DockerRootDir}}' 2>/dev/null) == /var/snap/docker/* ]]
}
# $1 escaped for a double-quoted EnvironmentFile value: systemd reads \\ and \" there, and expands nothing.
env_quoted() { local v=${1//\\/\\\\}; printf '%s' "${v//\"/\\\"}"; }
# A proxy URL as `docker info` shows it: the scheme in lower case, and any user and password replaced with xxxxx.
proxy_masked() { sed -E 's#^([A-Za-z][A-Za-z0-9+.-]*://)#\L\1#; s#^([a-z][a-z0-9+.-]*://)[^/]*@#\1xxxxx:xxxxx@#' <<<"$1"; }
# shortcut: http(s)://[user:pass@]host[:port] only, so socks5:// and IPv6 [::1] proxies are refused; widen if one is needed.
proxy_ok() {
  local re='^https?://([^@/[:space:]]+@)?[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?(:([0-9]{1,5}))?/?$'
  [[ $1 =~ $re ]] && ((10#${BASH_REMATCH[4]:-1} >= 1 && 10#${BASH_REMATCH[4]:-1} <= 65535))
}
# Comma-separated hosts, domains (.example.com), IPs and CIDRs; no spaces, nor | or & (kv_set's sed would break them).
no_proxy_ok() { local re='^[][A-Za-z0-9.*:/_-]+(,[][A-Za-z0-9.*:/_-]+)*$'; [[ $1 =~ $re ]]; }
PROXY_HINT="expected http://host:port or http://user:password@host:port (e.g. http://proxy.example.com:912)"
# Daemon proxy (image pulls): for the system daemon (sudo), or under rootless Docker this user's own (systemctl --user,
# with its drop-ins in ~/.config/systemd/user). Its own drop-in, so an admin's http-proxy.conf is not overwritten, and
# the values in an EnvironmentFile only its owner reads: Environment= lines are shown to every local user (systemctl
# show), with any proxy password in them. Docker restarts only when these files change. A proxy an admin set on the
# daemon is left alone. A changed proxy password alone is not seen (docker info masks it): delete imf-proxy.env and
# re-run to write it again.
daemon_proxy() {
  local dir run=(sudo) ctl=(sudo systemctl) env conf have want i
  if docker_rootless; then
    dir=$HOME/.config/systemd/user/docker.service.d run=() ctl=(systemctl --user)
    # Earlier installs wrote the system daemon's drop-in even under rootless Docker, with the values in Environment=.
    ! grep -qs '^Environment=' "$SYSTEMD_SYSTEM_DIR/docker.service.d/imf-proxy.conf" ||
      warn "$SYSTEMD_SYSTEM_DIR/docker.service.d/imf-proxy.conf, from an earlier install, shows the proxy to every local user (systemctl show docker), and Docker here is rootless: remove it (sudo rm $SYSTEMD_SYSTEM_DIR/docker.service.d/imf-proxy.conf && sudo systemctl daemon-reload)."
  else
    dir=$SYSTEMD_SYSTEM_DIR/docker.service.d
  fi
  env=$(printf 'HTTP_PROXY="%s"\nHTTPS_PROXY="%s"\nNO_PROXY="%s"' \
    "$(env_quoted "$http_proxy")" "$(env_quoted "$https_proxy")" "$(env_quoted "$no_proxy")")
  conf=$(printf '[Service]\nEnvironmentFile=%s' "$dir/imf-proxy.env")
  # What the daemon uses, credentials masked as docker info masks them; read without sudo.
  have=$(docker info -f '{{.HTTPProxy}}|{{.HTTPSProxy}}|{{.NoProxy}}' 2>/dev/null || true)
  want="$(proxy_masked "$http_proxy")|$(proxy_masked "$https_proxy")|$no_proxy"
  if [[ ! -f $dir/imf-proxy.conf ]]; then
    [[ $have != "$want" ]] || return 0
    if [[ -n ${have//|/} ]]; then ok "Docker daemon already has a proxy; leaving it"; return 0; fi
  elif [[ $(<"$dir/imf-proxy.conf") == "$conf" && -e $dir/imf-proxy.env ]]; then
    [[ $have != "$want" ]] || return 0
    # The files hold this proxy, yet Docker reports another: rewriting them and restarting would not change that.
    if printf '%s\n' "$env" | "${run[@]}" cmp -s - "$dir/imf-proxy.env"; then
      proxy_differs "$dir"
      return 0
    fi
  fi
  if ((${#run[@]} == 0)) && ! systemctl --user cat docker.service >/dev/null 2>&1; then
    warn "rootless Docker does not run as a systemd user service (systemctl --user cat docker.service), so its proxy is not set here: give its daemon HTTP_PROXY, HTTPS_PROXY and NO_PROXY yourself (https://docs.docker.com/engine/daemon/proxy/)."
    return 0
  fi
  say "configuring Docker's proxy in $dir${run:+ (sudo)}; restarts Docker (containers with a restart policy come back)"
  "${run[@]}" mkdir -p "$dir"
  # shellcheck disable=SC2016  # $1 is the inner shell's: the file to write
  printf '%s\n' "$env" |
    "${run[@]}" sh -c 'umask 077 && cat >"$1.tmp" && chmod 600 "$1.tmp" && mv -f "$1.tmp" "$1"' sh "$dir/imf-proxy.env"
  # shellcheck disable=SC2016  # as above
  printf '%s\n' "$conf" | "${run[@]}" sh -c 'cat >"$1.tmp" && chmod 644 "$1.tmp" && mv -f "$1.tmp" "$1"' sh "$dir/imf-proxy.conf"
  { "${ctl[@]}" daemon-reload && "${ctl[@]}" restart docker; } ||
    die "Docker's proxy is written to $dir, but restarting Docker failed. Check: ${ctl[*]} status docker"
  # A rootless daemon is a simple service: it answers a moment after systemctl returns.
  for i in $(seq 30); do docker info >/dev/null 2>&1 && break; sleep 2; done
  docker info >/dev/null 2>&1 || die "Docker did not come back after its proxy was set. Check: ${ctl[*]} status docker"
  [[ $(docker info -f '{{.HTTPProxy}}|{{.HTTPSProxy}}|{{.NoProxy}}' 2>/dev/null) == "$want" ]] || proxy_differs "$dir"
}
proxy_differs() {
  warn "Docker reports another proxy than $1/imf-proxy.env sets, for example from a \"proxies\" entry in its daemon.json, which takes precedence; left as it is. Check: docker info | grep -i proxy"
}
# Prints a new LiteLLM virtual key named $1, limited to the models picked in categories $3... (0 Reasoning ...
# 4 VLM; "all": every model LiteLLM serves, added later ones too) and, when $2 is not empty, to the routes in $2
# (a JSON list). It replaces the key of that name from an earlier run, so each component holds the narrowest key
# that works for it, never the master key.
litellm_key() {
  local i models=() a
  for i in "${@:3}"; do
    if [[ $i == all ]]; then models+=(all-proxy-models); else read -ra a <<<"${sel[i]}"; models+=("${a[@]}"); fi
  done
  LL_KEY=$KEY LL_ALIAS=$1 LL_ROUTES=$2 python3 - "${models[@]}" <<'PY' || die "LiteLLM did not create the $1 key"
import json, os, sys, urllib.error, urllib.parse, urllib.request
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
alias = os.environ["LL_ALIAS"]
def call(path, body=None):
    req = urllib.request.Request("http://127.0.0.1:4000" + path, body and json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["LL_KEY"]})
    with http.open(req, timeout=30) as r:
        return json.load(r)
if not sys.argv[1:]:
    sys.exit(f"no models picked for {alias}: LiteLLM would allow it every model")  # models: [] means all of them
try:
    call("/key/delete", {"key_aliases": [alias]})
except urllib.error.HTTPError as e:
    if e.code not in (400, 404):  # no key of that name yet
        raise
body = {"key_alias": alias, "models": sys.argv[1:]}
if os.environ["LL_ROUTES"]:
    body["allowed_routes"] = json.loads(os.environ["LL_ROUTES"])
key = call("/key/generate", body)["key"]
# The delete above must have worked: an older key of this name would stay valid next to the new one.
if (n := call("/key/list?key_alias=" + urllib.parse.quote(alias))["total_count"]) != 1:
    sys.exit(f"{n} LiteLLM keys named {alias}; delete the older ones in LiteLLM's UI")
print(key)
PY
}

# Records each container's RestartCount before it is started or recreated, so crashes during earlier steps still count
# toward MAX_RESTARTS when step 8 waits for it. Missing containers start at 0.
snapshot_restarts() {
  local n
  for n in "$@"; do
    WAIT_BASE[$n]=$(docker inspect -f '{{.RestartCount}}' "$n" 2>/dev/null || echo 0)
  done
}
# Prints a memory-failure reason from a container's recent logs or exit code (137 = SIGKILL/OOM), or nothing.
# Catches NUMA/host OOM kills and vLLM's per-node KV-cache memory errors, neither of which sets .State.OOMKilled.
container_oom_reason() {
  local n=$1 code log hit
  code=$(docker inspect -f '{{.State.ExitCode}}' "$n" 2>/dev/null || echo 0)
  log=$(docker logs --tail 50 "$n" 2>&1 || true)
  hit=$(grep -E -m1 'Available memory on node [0-9]+.*is less than|MemoryError|OutOfMemoryError|std::bad_alloc|Cannot allocate memory|SIGKILL|(^|[^[:alpha:]])Killed([^[:alpha:]]|$)' <<<"$log" || true)
  if [[ -n $hit ]]; then
    echo "$hit"
  elif [[ $code == 137 ]]; then
    echo "exit code 137 (SIGKILL / OOM)"
  fi
}
# Fails early when any container stops, runs out of memory (cgroup OOM, NUMA/vLLM memory error, or SIGKILL), or
# restarts MAX_RESTARTS times: its restart policy (unless-stopped) would otherwise keep it in a restart loop, never
# healthy, until WAIT_SECS runs out. Polls all given containers together and prints periodic progress.
wait_healthy() {
  local start=$SECONDS deadline=$((SECONDS + WAIT_SECS)) poll=0 n st rc oom hl reason
  local pending=("$@") next=() summary=()
  local -A base=()
  for n in "${pending[@]}"; do
    docker inspect "$n" >/dev/null 2>&1 || die "container $n does not exist"
    rc=$(docker inspect -f '{{.RestartCount}}' "$n")
    if [[ -v WAIT_BASE[$n] ]]; then
      base[$n]=${WAIT_BASE[$n]}
      if ((rc < base[$n])); then base[$n]=0; fi   # container was recreated since the snapshot
    else
      base[$n]=$rc   # a container kept from an earlier run keeps its count
    fi
  done
  while ((${#pending[@]})); do
    next=() summary=()
    for n in "${pending[@]}"; do
      read -r st rc oom hl <<<"$(docker inspect -f '{{.State.Status}} {{.RestartCount}} {{.State.OOMKilled}} {{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' "$n")"
      if [[ $hl == healthy ]]; then
        ok "$n healthy"
        continue
      fi
      [[ $oom != true ]] ||
        die "$n was killed for lack of memory (OOM). Free up memory, check NUMA placement (IMF_CPUS=auto), or pick fewer or smaller models. Check: docker logs $n"
      if ((rc > base[$n])) || [[ $st == restarting || $st == exited || $st == dead || $hl == unhealthy ]]; then
        reason=$(container_oom_reason "$n")
        [[ -z $reason ]] ||
          die "$n failed for lack of memory ($reason). Free up memory, check NUMA placement (IMF_CPUS=auto), or pick fewer or smaller models. Check: docker logs $n"
      fi
      ((rc - base[$n] < MAX_RESTARTS)) ||
        die "$n restarted $((rc - base[$n])) times without becoming healthy (MAX_RESTARTS=$MAX_RESTARTS). Check: docker logs $n"
      [[ $st != exited && $st != dead ]] || die "$n stopped ($st). Check: docker logs $n"
      ((SECONDS < deadline)) || die "$n is not healthy. Check: docker logs $n"
      next+=("$n")
      summary+=("$n ($hl, restarts=$((rc - base[$n])))")
    done
    pending=("${next[@]}")
    ((${#pending[@]})) || break
    poll=$((poll + 1))
    if ((poll % 4 == 0)); then
      say "still waiting ($((SECONDS - start))s): ${summary[*]}"
    fi
    if ((WAIT_POLL_SECS > 0)); then sleep "$WAIT_POLL_SECS"; fi
  done
}
wait_http() {
  local _
  for _ in $(seq 60); do curl -fs -o /dev/null --max-time 5 "$1" && return 0; sleep 5; done
  die "$1 did not answer"
}
# Same naming rule as deploy.sh get_vllm_container_names: served_name override, else derived from the id.
vllm_name() {
  local s
  s=$(yq ".models[\"$1\"].served_name" "$TK/docker/model-configs.yaml")
  [[ $s != null && $s != auto-generated ]] ||
    s=$(echo "${1//\//-}" | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9-]/-/g')
  echo "agentic-vllm-$s"
}
# GB the running engines use (agentic-vllm-*, Florence-2).
engines_mem() {
  docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' | awk '/^agentic-(vllm-|florence2)/ {
    v = $2 + 0; if ($2 ~ /MiB/) v /= 1024; else if ($2 ~ /KiB/) v /= 1048576; s += v } END { printf "%.0f", s }'
}
# Prints what the picked models need against what this host has ($1 GB memory, $2 GB disk free for Docker, $3 GB free
# for the model weights in HF_CACHE_ROOT when that is another file system); warns, never stops.
# A model already in the host cache (Florence-2: in its cache volume) needs no disk.
# shortcut: the images always count STACK_DISK, even when pulled already; check each image if that false-warns.
resource_check() {
  local m kv mem disk have note need_mem=$STACK_MEM need_disk=$STACK_DISK row='  %-40s %9s %8s  %11s%s\n'
  printf '\033[1;34m  %-40s %9s %8s  %16s\033[0m\n' Model "KV cache" Memory "Disk needed"
  for m in "${picks[@]}"; do
    kv=$(yq ".models[\"$m\"].environment.VLLM_CPU_KVCACHE_SPACE // 0" "$TK/docker/model-configs.yaml")
    mem=$((MEM_BASE[$m] + kv)) disk=${DISK[$m]} note=
    if [[ $m == microsoft/Florence-2-base ]]; then
      docker volume inspect docker_florence2-model-cache >/dev/null 2>&1 && disk=0 note=" (cached)"
    # The vLLM weights are on the host (step 5 only bind-mounts them), so their directory decides.
    elif have=$(du -sBG "$HF_CACHE_ROOT/${m//\//--}" 2>/dev/null | cut -f1 | tr -dc 0-9) && ((have)); then
      disk=0 note=" (cached, $have GB)"
    fi
    # shellcheck disable=SC2059  # $row is the format
    printf "$row" "$m" "$( ((kv)) && echo "$kv GB" || echo -)" "$mem GB" "$disk GB" "$note"
    need_mem=$((need_mem + mem)) need_disk=$((need_disk + disk))
  done
  printf '  %s\n' "$(printf '%.0s-' {1..78})"
  # shellcheck disable=SC2059
  printf "$row" "Rest of the stack and its images" "" "$STACK_MEM GB" "$STACK_DISK GB" "" \
    "Total for the models and the stack" "" "$need_mem GB" "$need_disk GB" "" \
    "Workload Runway (recommended)" "" "$RUNWAY_MEM GB" - "" \
    "Total recommended" "" "$((need_mem + RUNWAY_MEM)) GB" "$need_disk GB" "" \
    "Available on this host" "" "$1 GB" "$( [[ -n ${3:-} ]] && echo - || echo "${2:-?} GB")" ""
  # shellcheck disable=SC2059
  [[ -z ${3:-} ]] || printf "$row" "  in Docker's data root (images)" "" "" "${2:-?} GB" "" \
    "  in the model cache (weights)" "" "" "$3 GB" " ($HF_CACHE_ROOT)"
  if (($1 < need_mem)); then
    warn "Not enough memory to start the picked models: they need $need_mem GB without the Workload Runway; $1 GB available. Free up memory or pick fewer models, or IMF will fail to start."
  elif (($1 < need_mem + RUNWAY_MEM)); then
    warn "Models fit, but recommend about $RUNWAY_MEM GB more memory for workloads: $need_mem GB + $RUNWAY_MEM GB Workload Runway = $((need_mem + RUNWAY_MEM)) GB; $1 GB available. Workloads may run out of memory."
  fi
  if [[ -z ${3:-} ]]; then
    [[ -z $2 ]] || (($2 >= need_disk)) ||
      warn "Not enough disk for the picked models: they need $need_disk GB; $2 GB free for Docker. Free up disk or pick fewer models, or the downloads will fail."
  else
    # The weights go to HF_CACHE_ROOT, the images to Docker's data root: two file systems, each checked for its share.
    (($3 >= need_disk - STACK_DISK)) ||
      warn "Not enough disk for the model weights: they need $((need_disk - STACK_DISK)) GB in $HF_CACHE_ROOT; $3 GB free there. Free up disk, pick fewer models, or set IMF_HF_CACHE to a larger disk, or the downloads will fail."
    [[ -z $2 ]] || (($2 >= STACK_DISK)) ||
      warn "Not enough disk for the images: they need $STACK_DISK GB in Docker's data root; $2 GB free there. Free up disk, or the image pulls will fail."
  fi
}
# GB free on the file system of $1, or of its nearest existing parent (HF_CACHE_ROOT may not exist yet); empty if
# unknown. With $2, prints nothing when both are on one file system.
disk_free_gb() {
  local d=$1
  [[ -n $d ]] || return 0
  while [[ ! -e $d && $d != / ]]; do d=$(dirname "$d"); done
  [[ -z ${2:-} || $(stat -L -c %d "$d" 2>/dev/null) != "$(stat -L -c %d "$2" 2>/dev/null)" ]] || return 0
  df -BG --output=avail "$d" 2>/dev/null | tail -1 | tr -dc 0-9 || true
}
# Whether TCP port $1 can be bound on 127.0.0.1, where the stack publishes it (with SO_REUSEADDR, as Docker binds).
port_bindable() {
  python3 -c 'import socket, sys
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", int(sys.argv[1])))' "$1" 2>/dev/null
}
# The program listening on TCP port $1 on this host, or nothing. ss names it only to its owner and to root.
port_owner() {
  local l
  l=$(ss -ltnpH "sport = :$1" 2>/dev/null | head -1) || true
  [[ -n $l ]] || return 0
  if [[ $l == *users:* ]]; then echo "program ${l##*users:}"; else echo "another user's program (sudo ss -ltnp 'sport = :$1' names it)"; fi
}
# Stops before the downloads when a port the stack publishes on this host is taken: Compose finds it only when it
# starts that service, after the downloads. Each argument is "port|project/service|hint": the Compose service that
# publishes the port. A container of that service (a re-run) holds it for Compose to reuse; anything else is in the way.
ports_check() {
  local spec p svc hint name owns ports t owner bad=()
  local -A pub=() pub_svc=()
  while IFS=$'\t' read -r name owns ports; do
    for t in $(grep -oE ':[0-9]+->' <<<"$ports" || true); do t=${t#:} t=${t%->}; pub[$t]=$name pub_svc[$t]=$owns; done
  done < <(docker ps --format '{{.Names}}\t{{.Label "com.docker.compose.project"}}/{{.Label "com.docker.compose.service"}}\t{{.Ports}}' 2>/dev/null || true)
  for spec in "$@"; do
    IFS='|' read -r p svc hint <<<"$spec"
    [[ -n $p ]] || continue
    if [[ -n ${pub[$p]:-} ]]; then
      [[ ${pub_svc[$p]} != "$svc" ]] || continue
      owner="container ${pub[$p]}"
    else
      ! port_bindable "$p" || continue
      owner=$(port_owner "$p")
      owner=${owner:-a program on this host}
    fi
    bad+=("port $p (${svc#*/}) is in use by $owner. ${hint:-Stop it, then re-run $0.}")
  done
  ((${#bad[@]} == 0)) || die "Ports the install publishes on this host are taken:$(printf '\n    %s' "${bad[@]}")"
}
# One NUMA node's memory the engines may use (GB): MemTotal less its reserved huge pages (no engine uses them) and less
# NUMA_RESERVE_PCT (the kernel's own share, the OS and the rest of the stack). Empty when $NUMA_SYSFS/node$1 is unreadable.
numa_node_room() {
  local d=$NUMA_SYSFS/node$1 f tot huge=0 n
  [[ -r $d/meminfo ]] || return 1
  tot=$(awk '$3 == "MemTotal:" && $4 > 0 { print $4 }' "$d/meminfo")   # kB
  [[ -n $tot ]] || return 1
  for f in "$d"/hugepages/hugepages-*kB/nr_hugepages; do
    [[ -r $f ]] || continue
    n=${f%kB/nr_hugepages}; n=${n##*hugepages-}
    huge=$((huge + $(<"$f") * n))
  done
  echo "$(((tot - huge) * (100 - NUMA_RESERVE_PCT) / 100 / 1048576)) $((tot / 1048576))"
}
# A cpulist (0-3,8,10-11; | separates the ranks of one engine) as one CPU id per line.
cpulist_ids() {
  local part
  for part in ${1//[,|]/ }; do
    if [[ $part == *-* ]]; then seq "${part%-*}" "${part#*-}"; else echo "$part"; fi
  done
}
# Checks the memory of the NUMA nodes the pinned vLLM engines bind to, from the lscpu -p=CPU,CORE,SOCKET,NODE topology
# on stdin. vLLM binds an engine's memory to one node, that of its first CPU (vllm/v1/worker/cpu_worker.py,
# MPOL_BIND with SYS_NICE), even when its CPUs span several nodes (the VLM with Sub-NUMA Clustering). Florence-2 runs
# unbound on the VLM's CPUs: its memory is counted spread over their nodes, and it has no binding to drop. Where a
# node's engines do not fit, strict binding is turned off for them (resources.numa_membind = false: no SYS_NICE) so
# Linux may spill to other nodes instead of swap-thrashing or OOM-killing. A node's room (numa_node_room) is fixed,
# not what is free now: a re-run with the engines up decides the same, where a changed decision would recreate them.
# resource_check compares the whole host with what is free.
numa_memory_check() {
  local c nd m bind mem n room tot nodes=()
  local -A cpu_node=() need=() names=() bound=()
  while IFS=, read -r c _ _ nd; do
    [[ $c =~ ^[0-9]+$ && $nd =~ ^[0-9]+$ ]] && cpu_node[$c]=$nd
  done
  (($(printf '%s\n' "${cpu_node[@]}" | sort -u | wc -l) > 1)) || return 0
  for m in "${picks[@]}"; do
    if [[ $m == microsoft/Florence-2-base ]]; then
      bind=$(yq '.services["florence2-base"].environment.FLORENCE_CPUS // ""' "$TK/docker/docker-compose.florence2.yml" 2>/dev/null || true)
      [[ $bind =~ ^[0-9] ]] || continue
      mapfile -t nodes < <(for c in $(cpulist_ids "$bind"); do [[ -z ${cpu_node[$c]:-} ]] || echo "${cpu_node[$c]}"; done | sort -un)
      for nd in "${nodes[@]}"; do
        need[$nd]=$((${need[$nd]:-0} + (MEM_BASE[$m] + ${#nodes[@]} - 1) / ${#nodes[@]}))
        names[$nd]="${names[$nd]:-}${names[$nd]:+, }$m"
      done
      continue
    fi
    bind=$(yq ".models[\"$m\"].environment.VLLM_CPU_OMP_THREADS_BIND // \"\"" "$TK/docker/model-configs.yaml")
    [[ $bind =~ ^[0-9] ]] || continue   # auto, or a placeholder left unreplaced: no binding
    nd=${cpu_node[$(cpulist_ids "$bind" | sort -n | head -1)]:-}
    [[ -n $nd ]] || continue
    mem=$((MEM_BASE[$m] + $(yq ".models[\"$m\"].environment.VLLM_CPU_KVCACHE_SPACE // 0" "$TK/docker/model-configs.yaml")))
    need[$nd]=$((${need[$nd]:-0} + mem))
    names[$nd]="${names[$nd]:-}${names[$nd]:+, }$m"
    bound[$nd]="${bound[$nd]:-} $m"
  done
  for n in $(printf '%s\n' "${!bound[@]}" | sort -n); do
    read -r room tot <<<"$(numa_node_room "$n" || true)"
    [[ -n ${room:-} ]] || continue
    ((need[$n] > room)) || continue
    for m in ${bound[$n]}; do yq -i ".models[\"$m\"].resources.numa_membind = false" "$TK/docker/model-configs.yaml"; done
    warn "NUMA node $n has $room GB for the engines ($tot GB total), but the engines placed on it (${names[$n]}) need ${need[$n]} GB: strict NUMA memory binding (SYS_NICE) disabled for its vLLM engines, so their memory may spill to other nodes (vLLM still wants their KV cache free on node $n). If startup still fails, disable Sub-NUMA Clustering in the BIOS or pick smaller models."
  done
}
cfg_written() { [[ -f $TK/docker/config.cfg ]] && ! git -C "$TK" diff --quiet -- docker/config.cfg; }
tk_compose() {
  # Compose prefers shell variables over .env; the toolkit's .env NO_PROXY also lists the vLLM containers.
  (cd "$TK/docker" && unset http_proxy https_proxy no_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY &&
    docker compose -f docker-compose.yml -f docker-compose.vllm.yml \
    -f docker-compose.florence2.yml --env-file .env "$@")
}
vaultval() { grep "^$1:" "$TK/docker/vault.yml" | awk -F'"' '{print $2}'; }
# Checkbox menu on the terminal: $1 title, $2 options, $3 the checked ones (both space-separated).
# Enter needs at least one checked. Sets $pick to the checked options, space-separated.
choose() {
  local opts on=() key i n cur=0 box
  read -ra opts <<<"$2"; n=${#opts[@]}
  for ((i = 0; i < n; i++)); do on[i]=0; [[ " $3 " == *" ${opts[i]} "* ]] && on[i]=1; done
  printf '\033[1m%s\033[0m  (↑/↓ move, Space check, Enter done; at least one)\n' "$1" >/dev/tty
  while :; do
    for ((i = 0; i < n; i++)); do
      box='[ ]'; ((on[i])) && box='[x]'
      if ((i == cur)); then printf '\033[2K  \033[0;36m❯ %s %s\033[0m' "$box" "${opts[i]}"; else printf '\033[2K    %s %s' "$box" "${opts[i]}"; fi
      printf ' \033[2m[%s]\033[0m' "${TIER[${opts[i]}]}"
      ((i)) && echo || echo " (default)"
    done >/dev/tty
    IFS= read -rsn1 key </dev/tty
    if [[ $key == $'\e' ]]; then
      read -rsn2 -t 0.1 key </dev/tty || true
      case $key in '[A') cur=$(((cur + n - 1) % n)) ;; '[B') cur=$(((cur + 1) % n)) ;; esac
    elif [[ $key == ' ' ]]; then
      on[cur]=$((1 - on[cur]))
    elif [[ -z $key ]]; then
      pick=""; for ((i = 0; i < n; i++)); do ((on[i])) && pick+=" ${opts[i]}"; done
      [[ -n $pick ]] && { pick=${pick# }; return; }
      printf '\a' >/dev/tty
    fi
    printf '\033[%dA' "$n" >/dev/tty
  done
}
# Sets sel[i] to the listed models of category i (space-separated); a category not listed gets its default.
# An unknown model is fatal.
set_picks() {
  local m i
  sel=()
  for m in ${1//,/ }; do
    for i in "${!OPTS[@]}"; do
      [[ " ${OPTS[i]} " == *" $m "* ]] || continue
      [[ " ${sel[i]:-} " == *" $m "* ]] || sel[i]="${sel[i]:-}${sel[i]:+ }$m"
      continue 2
    done
    die "$2: unknown model $m. Choose from: ${OPTS[*]}"
  done
  for i in "${!OPTS[@]}"; do [[ -n ${sel[i]:-} ]] || sel[i]=${OPTS[i]%% *}; done
}
cfgval() { sed -n "s/^$1=//p" "$TK/docker/config.cfg" | tail -1; }
# Sets key $2 to $3 in the key=value file $1, adding the line when it has none (after a missing final newline).
kv_set() {
  if grep -q "^$2=" "$1"; then sed -i "s|^$2=.*|$2=$3|" "$1"; return; fi
  [[ ! -s $1 || -z $(tail -c1 "$1") ]] || echo >>"$1"
  echo "$2=$3" >>"$1"
}
# Stops on the first given model without a profile name, before anything is downloaded.
require_profile_names() {
  local m
  for m in "$@"; do [[ -n ${PROFILE_NAMES[$m]:-} ]] || die "$m has no model profile name: add it to PROFILE_NAMES in installation.sh"; done
}
# media-processing's selectable models: name=model, comma-separated, in pick order (the first is the default).
profiles_of() { local m out=(); for m in $1; do out+=("${PROFILE_NAMES[$m]}=$m"); done; (IFS=,; echo "${out[*]}"); }
# An option kept across runs: IMF_<NAME>=1 or 0 when set, else imf_<name>= in config.cfg, else 0. Prints 1 or 0.
saved_flag() {
  local v=${!1:-}
  [[ -n $v ]] || ! cfg_written || v=$(cfgval "${1,,}")
  [[ ${v:-0} == [01] ]] || die "$1=$v: use 1 (on) or 0 (off)"
  echo "${v:-0}"
}
YOLO_LICENSE_URL=https://ultralytics.com/license
# The profiles of media-processing's ultralytics bundle (AGPL-3.0); test-installer-options.sh checks them against its
# recipes. Each one installs into the model cache directory of its own name (its document in src/media_mcp/profiles/).
YOLO_PROFILES=(coco-detection-v1 person-pose-v1)
# Whether to install the Ultralytics YOLO models. They are AGPL-3.0, so the user decides: IMF_YOLO=1 or 0 when set,
# else the question when there is no saved answer or --models asks again, else imf_yolo= in config.cfg. Without a
# terminal there is no question: the saved answer, else no. Sets YOLO to 1 or 0.
yolo_choice() {
  local saved=""
  YOLO=${IMF_YOLO:-}
  [[ ${YOLO:-0} == [01] ]] || die "IMF_YOLO=$YOLO: use 1 (install the Ultralytics YOLO models) or 0 (do not)"
  [[ -n $YOLO ]] || ! cfg_written || saved=$(cfgval imf_yolo)
  [[ ${saved:-0} == [01] ]] ||
    die "imf_yolo=$saved in $TK/docker/config.cfg: use 1 or 0, or delete the line to answer the question again"
  if [[ -z $YOLO && ( -z $saved || ${REPICK:-no} == yes ) && -t 0 && -t 1 ]]; then
    echo
    echo "Object detection and tracking use the Ultralytics YOLO models, licensed under AGPL-3.0: $YOLO_LICENSE_URL"
    echo "For internal evaluation only (see mcp-servers/media-processing/THIRD-PARTY-PROGRAMS)."
    echo "Without them, everything else works, but no objects are detected or tracked."
    YOLO=0
    if ask "Install the Ultralytics YOLO models and accept the AGPL-3.0 license? (y/N)"; then YOLO=1; fi
  fi
  YOLO=${YOLO:-${saved:-0}}
}
# The answers config.cfg keeps up to date (step 4); deploy.sh reads models= and no_proxy=.
save_cfg() {
  local kv
  for kv in models="$MODELS" imf_models="$ALL_MODELS" no_proxy="$no_proxy" imf_yolo="$YOLO" \
            imf_deterministic="$DETERMINISTIC" imf_call_log="$CALL_LOG" imf_cpus="${CPUS-}"; do
    kv_set "$TK/docker/config.cfg" "${kv%%=*}" "${kv#*=}"
  done
}
# The engines' CPU sets (plugins/engine-cpus.sh) from the lscpu -p=CPU,CORE,SOCKET,NODE on stdin, for $1: IMF_CPUS
# as given by $2, or empty for the CPUs this script may run on (they apply to this run only). Dies when a given
# IMF_CPUS cannot be used, so that step 4 does not save it.
engine_binding() {
  local binding fix="Fix: set IMF_CPUS to a cpulist of online CPUs (lscpu -p=CPU,NODE lists them), IMF_CPUS=auto for vLLM's own binding, or IMF_CPUS= for every CPU."
  if [[ -z $1 ]]; then
    bash "$ROOT/plugins/engine-cpus.sh" --inherited "$(sed -n 's/^Cpus_allowed_list:[[:space:]]*//p' /proc/self/status 2>/dev/null || true)"
    return
  fi
  binding=$(bash "$ROOT/plugins/engine-cpus.sh" "$1")
  case $binding in
    invalid*) die "$2=$1: ${binding#invalid }. $fix" ;;
    "auto CPU topology not readable")
      die "$2=$1 cannot be checked: lscpu -p=CPU,CORE,SOCKET,NODE printed no CPU topology (is util-linux installed?). $fix" ;;
  esac
  echo "$binding"
}
# Postgres sets its passwords only when it initialises an empty docker_postgres-data volume: the roles' from
# init.sql, postgres' from POSTGRES_ADMIN_PASSWORD. A volume kept from an install with another vault.yml (from
# another checkout, or one deleted since) keeps the old passwords, and Postgres refuses every service.
PG_ROLES="postgres:postgres:postgres_admin_password litellm:litellm:litellm_db_password agentuser:agentdb:pgvector_password"
pg_volume_note() {
  echo "Its data volume docker_postgres-data (created $(docker volume inspect -f '{{.CreatedAt}}' docker_postgres-data 2>/dev/null || echo '?')) belongs to an earlier install, with other passwords: from another checkout, or from before vault.yml was deleted. To keep its data, copy that install's enterprise-agent-toolkit/docker/vault.yml to $TK/docker/ and run again. To start afresh (this deletes the databases): $0 --uninstall, then run again."
}
# A new vault.yml has new random passwords, which an existing database refuses.
new_vault() {
  docker volume inspect docker_postgres-data >/dev/null 2>&1 &&
    die "$TK/docker/vault.yml is missing, and a new one would not match agentic-postgres's passwords. $(pg_volume_note)"
  bash "$TK/docker/scripts/generate-vault-secrets.sh"
}
# Checked over TCP on the container network: the image trusts loopback connections whatever the password.
# PGPASSWORD goes through the environment, so it is not on any command line.
pg_check_passwords() {
  local r role db key out bad=()
  for r in $PG_ROLES; do
    IFS=: read -r role db key <<<"$r"
    out=$(PGPASSWORD=$(vaultval "$key") docker exec -e PGPASSWORD agentic-postgres \
      psql -h agentic-postgres -U "$role" -d "$db" -tAc 'SELECT 1' 2>&1) && continue
    [[ $out == *"password authentication failed"* ]] || die "cannot connect to agentic-postgres as $role: $out"
    bad+=("$role")
  done
  ((${#bad[@]} == 0)) || die "agentic-postgres refuses the vault.yml password of ${bad[*]}. $(pg_volume_note)"
  ok "agentic-postgres accepts the vault.yml passwords"
}

# Where toolkit_to_ref keeps the saved answers while it moves the checkout; --purge deletes a copy an interrupted
# move left behind.
tk_cfg_keep() { git -C "$TK" rev-parse --path-format=absolute --git-path imf-config.cfg; }
# The saved answers toolkit_to_ref set aside, back in config.cfg. Also before step 1, for a run that stopped between
# its checkout and the end of the move: steps 1 and 2 then read the answers instead of asking again.
tk_cfg_restore() {
  local keep
  [[ -d $TK/.git ]] && keep=$(tk_cfg_keep) && [[ -f $keep ]] || return 0
  mkdir -p "$TK/docker" && mv "$keep" "$TK/docker/config.cfg"
}
# Step 3, for an install from an earlier pin: move its toolkit checkout forward to $TK_REF. The tracked files it changed
# are the patch's (step 4 applies it again), the generated LiteLLM config and config.cfg. config.cfg is kept when step 4
# wrote it (the saved answers); one it never wrote is the earlier pin's template and is replaced by $TK_REF's. The
# secrets (vault.yml, .env) are untracked and stay as they are. A first clone that stopped before its checkout (no
# docker/) is finished. A checkout at any other commit, including a later pin, was changed by hand: stop.
toolkit_to_ref() {
  local keep head unfinished=no
  keep=$(tk_cfg_keep)
  head=$(git -C "$TK" rev-parse HEAD)
  [[ -d $TK/docker ]] || unfinished=yes
  if [[ $unfinished == yes || $head != $(git -C "$TK" rev-parse -q --verify "$TK_REF^{commit}" || true) ]]; then
    git -C "$TK" rev-parse -q --verify "$TK_REF^{commit}" >/dev/null || git -C "$TK" fetch -q --tags "$TK_URL" ||
      die "Cannot fetch the toolkit's $TK_REF from $TK_URL into $TK (network or proxy?); re-run when it is reachable."
    if [[ $unfinished == yes ]]; then
      say "Finishing the toolkit checkout at $TK_REF, which an earlier run did not complete."
    else
      git -C "$TK" merge-base --is-ancestor "$head" "$TK_REF" ||
        die "The toolkit checkout $TK is at ${head:0:7}, which is not an earlier pin of $TK_REF: it was changed by hand,
  or comes from a later Intel Media AI Framework release. To put it at $TK_REF, keeping the saved answers (vault.yml
  and .env are untracked and stay):
    cp -p $TK/docker/config.cfg /tmp/imf-config.cfg
    git -C $TK checkout -f $TK_REF
    cp -p /tmp/imf-config.cfg $TK/docker/config.cfg
  then re-run. From a later release, run $0 --uninstall first (it deletes the databases): its LiteLLM may have
  migrated its database, and LiteLLM cannot go back."
      say "Moving the toolkit checkout from ${head:0:7} to $TK_REF; these tracked files go back to it, and step 4 patches"
      say "them again (config.cfg keeps the saved answers):"
      git -C "$TK" diff --name-only HEAD -- . ':(exclude)docker/config.cfg' | sed 's/^/  /'
    fi
    # Never over a copy an interrupted move left: this config.cfg may be the checkout's half-written one.
    [[ -f $keep ]] || ! cfg_written || cp -p "$TK/docker/config.cfg" "$keep"
    git -C "$TK" sparse-checkout set docker
    git -C "$TK" checkout -q -f "$TK_REF"
  fi
  tk_cfg_restore
}

# --- Uninstall -------------------------------------------------------------------
# By name, so an install from any checkout goes: the container names are fixed, and the volume and network names
# come from the Compose project names, which do not depend on the checkout.
UNINSTALL_CONTAINERS='^(agentic-|mcp-servers-|imf-)'
UNINSTALL_NETWORKS="docker_agentic-net docker_db-net docker_db-host docker_model-net mcp-servers_mcp-net"
DATA_VOLUMES="docker_postgres-data docker_redis-data docker_flowise-data docker_clickhouse-data docker_minio-data
              mcp-servers_pgvector-data imf-langflow_langflow-data imf-pgadmin_pgadmin-data"
MODEL_VOLUMES='^docker_(vllm-models|vllm-model-cache-.+|florence2-model-cache)$'
# $1 yes: the model caches go too. $2 yes: no question asked.
uninstall() {
  local purge=$1 yes=$2 v containers=() networks=() volumes=() dirs=() settings=() del_settings=no
  command -v docker >/dev/null || die "Docker is not installed: there is nothing to uninstall"
  mapfile -t containers < <(docker ps -a --format '{{.Names}}' | grep -E "$UNINSTALL_CONTAINERS" | sort)
  for v in $UNINSTALL_NETWORKS; do docker network inspect "$v" >/dev/null 2>&1 && networks+=("$v"); done
  for v in $DATA_VOLUMES; do docker volume inspect "$v" >/dev/null 2>&1 && volumes+=("$v"); done
  [[ $purge != yes ]] || mapfile -t -O "${#volumes[@]}" volumes < <(docker volume ls -q | grep -E "$MODEL_VOLUMES" | sort)
  # The cache volumes only point at the host download; the weights themselves are here.
  [[ $purge != yes || ! -d $HF_CACHE_ROOT ]] || dirs=("$HF_CACHE_ROOT")
  # The saved answers and secrets: passwords and keys, the Hugging Face token, proxy and no_proxy, the model picks.
  if [[ $purge == yes ]]; then
    for v in "$TK/docker/vault.yml" "$TK/docker/config.cfg" "$TK/docker/.env" "$MCP/.env" "$CP/.env" \
      "$ROOT/ui/demo/.env" "$ROOT/ui/langflow/.env" "$ROOT/ui/pgadmin/.env" "$(tk_cfg_keep 2>/dev/null || true)"; do
      [[ ! -f $v ]] || settings+=("$v")
    done
  fi
  # The Docker client proxy the install saved; the rest of config.json (registry logins) stays.
  local dcfg=$HOME/.docker/config.json dproxy=0 del_dproxy=no
  if [[ $purge == yes && -f $dcfg ]] && python3 -c 'import json, sys
sys.exit("default" not in json.load(open(sys.argv[1])).get("proxies", {}))' "$dcfg" 2>/dev/null; then dproxy=1; fi
  [[ $yes != yes ]] || del_settings=yes del_dproxy=yes
  if ((${#containers[@]} + ${#networks[@]} + ${#volumes[@]} + ${#dirs[@]} + ${#settings[@]} + dproxy == 0)); then
    ok "nothing to uninstall"; return
  fi
  say "This removes:"
  ((${#containers[@]})) && printf '  container  %s\n' "${containers[@]}"
  ((${#networks[@]})) && printf '  network    %s\n' "${networks[@]}"
  ((${#volumes[@]})) && printf '  volume     %s\n' "${volumes[@]}"
  ((${#dirs[@]})) && printf '  folder     %s\n' "${dirs[@]}"
  [[ $del_settings != yes ]] || ((${#settings[@]} == 0)) || printf '  file       %s\n' "${settings[@]}"
  [[ $del_dproxy != yes ]] || ((dproxy == 0)) || printf '  proxy      proxies.default in %s\n' "$dcfg"
  [[ $purge == yes ]] || say "The model caches stay (a reinstall does not download the models again); --purge removes them too."
  [[ $yes == yes ]] || ask "Delete all of this? The databases, Langflow flows and pgAdmin settings cannot be recovered. [y/N]" ||
    die "Uninstall cancelled; nothing removed. (Without a terminal, add --yes.)"
  if [[ $del_settings != yes ]] && ((${#settings[@]})); then
    say "Saved settings and secrets in this checkout (passwords and keys, Hugging Face token, proxy and no_proxy, model picks):"
    printf '  file       %s\n' "${settings[@]}"
    if ask "Delete these too, for a fresh start? The next install asks every question again and makes new passwords. [y/N]"; then
      del_settings=yes
    fi
  fi
  if [[ $del_dproxy != yes ]] && ((dproxy)) &&
    ask "Remove the Docker client proxy (proxies.default) from $dcfg too? Its registry logins stay. [y/N]"; then
    del_dproxy=yes
  fi
  # -v: also the anonymous volumes the containers own.
  ((${#containers[@]} == 0)) || docker rm -f -v "${containers[@]}" >/dev/null
  ((${#networks[@]} == 0)) || docker network rm "${networks[@]}" >/dev/null
  ((${#volumes[@]} == 0)) || docker volume rm "${volumes[@]}" >/dev/null
  # vLLM may write root-owned files into the bind mount.
  ((${#dirs[@]} == 0)) || rm -rf "${dirs[@]}" 2>/dev/null || sudo rm -rf "${dirs[@]}"
  if [[ $del_settings == yes ]] && ((${#settings[@]})); then
    rm -f "${settings[@]}"
    ok "removed ${#containers[@]} containers, ${#networks[@]} networks, ${#volumes[@]} volumes, ${#dirs[@]} folders and ${#settings[@]} settings files"
    say "Kept: the images (docker image prune -a frees them)."
  else
    ok "removed ${#containers[@]} containers, ${#networks[@]} networks, ${#volumes[@]} volumes and ${#dirs[@]} folders"
    say "Kept: the images (docker image prune -a frees them) and the settings and secrets in this checkout (vault.yml, config.cfg, .env files), which a reinstall reuses."
  fi
  if ((dproxy)) && [[ $del_dproxy == yes ]]; then
    python3 - "$dcfg" <<'PY'
import json, sys
p = sys.argv[1]
c = json.load(open(p))
del c["proxies"]["default"]
if not c["proxies"]:
    del c["proxies"]
json.dump(c, open(p, "w"), indent=2)
PY
    ok "removed proxies.default from $dcfg"
  fi
}
# Sourced by plugins/tests/test-installer-options.sh: the functions only.
[[ ${BASH_SOURCE[0]} == "$0" ]] || return 0

USAGE="Usage: $0 [--models | --uninstall [--purge] [--yes] | --help]
  (none)       install, or update an install: asks only what is not saved yet
  --models     choose the models again
  --uninstall  remove every container, network and data volume of the install; the model caches stay
  --purge      with --uninstall: the model caches go too, and it asks whether the saved settings and secrets
               (vault.yml, config.cfg, .env files: passwords, Hugging Face token, proxy) go as well, and
               whether the Docker client proxy (proxies.default in ~/.docker/config.json) goes
  --yes        with --uninstall: do not ask first (with --purge: the settings, secrets and client proxy go too)
  -h, --help   show this help"
REPICK=no UNINSTALL=no PURGE=no YES=no
for a in "$@"; do
  case $a in
    --models) REPICK=yes ;;
    --uninstall) UNINSTALL=yes ;;
    --purge) PURGE=yes ;;
    --yes) YES=yes ;;
    -h | --help)
      cat <<EOF
$USAGE

Environment (see docs/installation.md):
  IMF_MODELS=a,b      the models to deploy, without the menu
  IMF_CPUS=0-63       the CPUs for the engines (saved); auto: vLLM's own placement; empty: clear
  IMF_HF_CACHE=DIR    where the models download on the host (default ~/.cache/imf-models)
  IMF_DETERMINISTIC=1 decode at temperature 0 (saved; 0 clears)
  IMF_CALL_LOG=1      media-curation logs one JSON line per upstream call (saved; 0 clears)
  IMF_YOLO=1          install the Ultralytics YOLO models (AGPL-3.0) for object detection and tracking,
                      without the question (saved; 0: do not install them)
  WAIT_SECS=5400      how long to wait for the engines to come up
  MAX_RESTARTS=3      restarts of an engine (e.g. out of memory) before the install stops
EOF
      exit 0
      ;;
    *) die "$USAGE" ;;
  esac
done
[[ $UNINSTALL == yes || $PURGE$YES == nono ]] || die "--purge and --yes go with --uninstall. $USAGE"
[[ $UNINSTALL$REPICK != yesyes ]] || die "--models and --uninstall do not go together. $USAGE"
if [[ $UNINSTALL == yes ]]; then
  uninstall "$PURGE" "$YES"
  exit 0
fi

# A run that stopped while it moved the toolkit checkout left the saved answers aside (toolkit_to_ref).
tk_cfg_restore

# --- 1. Prerequisites ----------------------------------------------------------
step "1/13 Prerequisites"
# A TLS-inspecting proxy re-signs HTTPS with its own root CA, which is added to the system store only: point uv and
# Python (certifi, built-in roots) at that store too. A value the caller set is kept.
ca=/etc/ssl/certs/ca-certificates.crt
[[ ! -f $ca ]] || export UV_SYSTEM_CERTS=1 SSL_CERT_FILE=${SSL_CERT_FILE:-$ca} REQUESTS_CA_BUNDLE=${REQUESTS_CA_BUNDLE:-$ca}
# Proxy: the toolkit's config.cfg is the only source. Asked once on the first run, saved there in step 4.
# Set = corporate network; empty = public network.
if cfg_written; then
  http_proxy=$(cfgval http_proxy) https_proxy=$(cfgval https_proxy) no_proxy=$(cfgval no_proxy)
  for v in "$http_proxy" "$https_proxy"; do
    [[ -z $v ]] || proxy_ok "$v" || die "The proxy saved in $TK/docker/config.cfg is not valid ($PROXY_HINT): fix it, or delete the file and re-run to answer again."
  done
  [[ -z $no_proxy ]] || no_proxy_ok "$no_proxy" || die "The no_proxy saved in $TK/docker/config.cfg is not valid (comma-separated hosts, no spaces): fix it, or delete the file and re-run to answer again."
else
  # The login environment (e.g. /etc/environment) is offered as the default.
  env_proxy=${https_proxy:-${HTTPS_PROXY:-${http_proxy:-${HTTP_PROXY:-}}}} env_np=${no_proxy:-${NO_PROXY:-}}
  # Asked again until valid; without a terminal there is no one to ask, so it stops instead of looping.
  while :; do
    if [[ -n $env_proxy ]]; then
      read -r -p "Corporate proxy URL [$env_proxy] (Enter to accept, 'none' for no proxy): " http_proxy || true
      http_proxy=${http_proxy:-$env_proxy}; [[ $http_proxy == none ]] && http_proxy=""
    else
      read -r -p "Corporate proxy URL (e.g. http://proxy.example.com:912; Enter if none): " http_proxy || true
    fi
    [[ -z $http_proxy ]] || proxy_ok "$http_proxy" && break
    [[ -t 0 ]] || die "Not a valid proxy URL: $PROXY_HINT."
    say "Not a valid proxy URL: $PROXY_HINT. Try again."
  done
  https_proxy=$http_proxy no_proxy=""
  if [[ -n $http_proxy ]]; then
    while :; do
      read -r -p "no_proxy hosts, comma-separated [${env_np:-none}]: " no_proxy || true
      no_proxy=${no_proxy:-$env_np}
      [[ -z $no_proxy ]] || no_proxy_ok "$no_proxy" && break
      [[ -t 0 ]] || die "Not a valid no_proxy list: comma-separated hosts, no spaces."
      say "Not a valid no_proxy list: comma-separated hosts, no spaces (e.g. localhost,.example.com,10.0.0.0/8). Try again."
    done
  fi
fi
unset HTTP_PROXY HTTPS_PROXY NO_PROXY
# Containers reach each other by name; those names must bypass the proxy.
for h in localhost 127.0.0.1 ::1 agentic-litellm agentic-florence2-base agentic-postgres agentic-redis \
         video-curation-search media-processing media-curation imf-langflow imf-pgadmin host.docker.internal; do
  [[ ",$no_proxy," == *",$h,"* ]] || no_proxy=${no_proxy:+$no_proxy,}$h
done
if [[ -n $http_proxy$https_proxy ]]; then
  export http_proxy https_proxy no_proxy HTTP_PROXY=$http_proxy HTTPS_PROXY=$https_proxy NO_PROXY=$no_proxy
  ok "proxy: ${http_proxy/\/\/*@/\/\/***@}"
else
  http_proxy="" https_proxy=""
  ok "no proxy (public network)"
fi

S=(sudo "--preserve-env=http_proxy,https_proxy,no_proxy")
missing=()
for c in git curl make python3 openssl; do command -v "$c" >/dev/null || missing+=("$c"); done
if ((${#missing[@]})); then
  [[ $(. /etc/os-release && echo "$ID") == ubuntu ]] ||
    die "Missing: ${missing[*]}. Install them with your package manager, then re-run $0."
  ask "Missing: ${missing[*]}. Install them now with sudo apt-get? (y/N)" ||
    die "Missing: ${missing[*]}. Run: sudo -E apt-get install -y ${missing[*]}"
  "${S[@]}" apt-get update
  "${S[@]}" apt-get install -y "${missing[@]}"
fi

if ! command -v docker >/dev/null; then
  warn "Docker is not installed. Every Intel Media AI Framework component runs in Docker."
  [[ $(. /etc/os-release && echo "$ID") == ubuntu ]] ||
    die "Automatic Docker install supports Ubuntu only. Install Docker Engine (https://docs.docker.com/engine/install/), then re-run $0."
  ask "Install Docker Engine now with sudo (Docker's official apt repository)? (y/N)" ||
    die "Install Docker Engine (https://docs.docker.com/engine/install/ubuntu/), run: sudo usermod -aG docker \"\$USER\", then re-run $0."
  # Steps from https://docs.docker.com/engine/install/ubuntu/#install-using-the-repository
  # Conflicting packages are not removed here: standalone containerd/runc may be running other containers.
  # Check actual install status; selection state can say "install" for packages that are not installed.
  conflicts=$(dpkg-query -W -f='${Package} ${db:Status-Status}\n' docker.io docker-compose docker-compose-v2 \
    docker-doc docker-buildx podman-docker containerd runc 2>/dev/null |
    awk '$2 == "installed" {print $1}' | paste -sd' ' || true)
  [[ -z $conflicts ]] || die "Packages conflicting with Docker Engine are installed: $conflicts
    Check nothing depends on them, remove them, then re-run $0:
    sudo apt-get remove $conflicts"
  "${S[@]}" apt-get update
  "${S[@]}" apt-get install -y ca-certificates curl
  sudo install -m 0755 -d /etc/apt/keyrings
  "${S[@]}" curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  sudo chmod a+r /etc/apt/keyrings/docker.asc
  sudo tee /etc/apt/sources.list.d/docker.sources >/dev/null <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF
  "${S[@]}" apt-get update
  "${S[@]}" apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
  sudo systemctl enable --now docker
  # Post-install: https://docs.docker.com/engine/install/linux-postinstall/
  sudo usermod -aG docker "$USER"
  # This shell predates the group; sg runs the rest of the install in it. Later shells need a fresh login.
  say "Docker installed; continuing as group docker (log out and back in before using docker yourself)"
  exec sg docker -c "$(printf '%q ' "$0" "$@")"
fi
! docker_snap || die "Docker here is the snap package ($(command -v docker)). Its confinement keeps it from the model caches
    ($HF_CACHE_ROOT) and its daemon ignores the proxy settings this install writes. Use Docker Engine instead
    (https://docs.docker.com/engine/install/); removing the snap deletes its containers, images and volumes, so keep
    what you need first. Then re-run $0."
docker info >/dev/null 2>&1 || die "Cannot talk to Docker. Start it (sudo systemctl start docker) or join the group:
    sudo usermod -aG docker \"\$USER\"   # then log out and back in"
docker compose version >/dev/null 2>&1 || die "Docker Compose v2 is missing (package docker-compose-plugin)."
# The oldest Compose the stack supports (docs/software-bill-of-materials.md).
cv=$(docker compose version --short); cv=${cv#v}; cv=${cv%%[+-]*}
printf '2.24.4\n%s\n' "$cv" | sort -V -C || die "Docker Compose $cv is too old; 2.24.4 or newer is needed (upgrade docker-compose-plugin)."

if [[ -n $http_proxy$https_proxy ]]; then
  daemon_proxy
  # Client proxy (builds, and injected into new containers). Merged so registry logins are kept;
  # an existing proxies.default is left alone.
  python3 - "$HOME/.docker/config.json" <<'PY'
import json, os, sys
p = sys.argv[1]
c = json.load(open(p)) if os.path.exists(p) else {}
want = {"httpProxy": os.environ["http_proxy"], "httpsProxy": os.environ["https_proxy"],
        "noProxy": os.environ["no_proxy"]}
if "default" not in c.get("proxies", {}):
    c.setdefault("proxies", {})["default"] = want
    os.makedirs(os.path.dirname(p), exist_ok=True)
    os.umask(0o077)
    json.dump(c, open(p, "w"), indent=2)
    print("[Intel Media AI Framework] Docker client proxy written to " + p)
PY
fi

mkdir -p "$HOME/.local/bin"
if ! yq --version 2>/dev/null | grep -q 'version v4'; then
  say "installing yq $YQ_VERSION into ~/.local/bin"
  yq_tmp=$(mktemp "$HOME/.local/bin/.yq.XXXXXX")
  curl -fsSL -o "$yq_tmp" "https://github.com/mikefarah/yq/releases/download/$YQ_VERSION/yq_linux_amd64" ||
    { rm -f "$yq_tmp"; die "yq $YQ_VERSION download failed"; }
  echo "$YQ_SHA256  $yq_tmp" | sha256sum --check --quiet --strict ||
    { rm -f "$yq_tmp"; die "yq $YQ_VERSION does not match its pinned SHA-256; not installed"; }
  chmod 755 "$yq_tmp" && mv -f "$yq_tmp" "$HOME/.local/bin/yq"
fi
[[ -n $UV_VERSION ]] || die "no uv==<version> pin in mcp-servers/media-processing/.github/bootstrap/requirements-uv.txt"
have_uv=$(uv --version 2>/dev/null | cut -d' ' -f2 || true)
if [[ -z $have_uv || $(printf '%s\n' "$UV_VERSION" "$have_uv" | sort -V | head -1) != "$UV_VERSION" ]]; then
  say "installing uv $UV_VERSION into ~/.local/bin${have_uv:+ (found $have_uv, older)}"
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | UV_NO_MODIFY_PATH=1 sh
fi

mem_gb=$(awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo)
# shortcut: fixed list of the hosts the install downloads from; add any new download host here.
# ghcr.io serves the LiteLLM image; its layers come from pkg-containers.githubusercontent.com.
for u in https://huggingface.co https://registry-1.docker.io/v2/ https://ghcr.io/v2/ https://pkg-containers.githubusercontent.com \
  https://github.com https://pypi.org https://files.pythonhosted.org https://registry.npmjs.org https://astral.sh \
  https://storage.openvinotoolkit.org; do
  rc=0; curl -4 -sS -I --proto =https -o /dev/null --max-time 15 "$u" || rc=$?
  # 60: the certificate is not trusted, 77: the CA file is unreadable; no retry or proxy setting fixes either.
  ((rc != 60 && rc != 77)) || die "TLS verification to $u failed (curl exit $rc).
  Your network appears to inspect HTTPS traffic with a certificate this system does not trust.
  Ask your IT team to add your organisation's root CA to the system trust store, then re-run.
  Do not disable certificate checks. See $ROOT/docs/troubleshooting.md (Proxy That Inspects TLS)."
  ((rc == 0)) || if cfg_written; then
    die "Cannot reach $u over IPv4 (curl exit $rc). Allow it through your firewall or proxy, then re-run; the proxy
  saved in $TK/docker/config.cfg is https_proxy=$(proxy_masked "${https_proxy:-none}")."
  else
    die "Cannot reach $u over IPv4 (proxy? delete $TK/docker/config.cfg and re-run to answer again)."
  fi
done
# Docker pulls go through the daemon, not this shell: test that before installing anything.
docker image inspect python:3.11-slim >/dev/null 2>&1 || docker pull -q python:3.11-slim >/dev/null ||
  die "Docker cannot pull images (daemon proxy? check: docker info | grep -i proxy)"
ok "prerequisites"

# --- 2. Ask (only what is not already on disk) --------------------------------
step "2/13 Questions"
HF_TOKEN=""
if cfg_written; then
  ok "toolkit config.cfg exists; keeping it (delete it to re-enter the HF token)"
else
  read -r -s -p "Hugging Face token (optional, Enter to skip): " HF_TOKEN || true
  echo
fi
if [[ -f $CP/.env ]]; then
  LANGFLOW=no; grep -q '^IMF_LANGFLOW_URL=.\+' "$CP/.env" && LANGFLOW=yes
  PGADMIN=no; grep -q '^IMF_PGADMIN_URL=.\+' "$CP/.env" && PGADMIN=yes
  ok "control-plane .env exists; Langflow: $LANGFLOW, pgAdmin: $PGADMIN"
else
  LANGFLOW=no; ask "Install Langflow? (y/N)" && LANGFLOW=yes
  PGADMIN=no; ask "Install pgAdmin (superuser access to every database; 127.0.0.1 only)? (y/N)" && PGADMIN=yes
fi

sel=(); for o in "${OPTS[@]}"; do sel+=("${o%% *}"); done
# imf_models= lists every pick; configs from before it existed only have models= (no Florence).
saved_models() { local s; s=$(cfgval imf_models); echo "${s:-$(cfgval models)}"; }
if [[ -n ${IMF_MODELS:-} ]]; then
  set_picks "$IMF_MODELS" IMF_MODELS
elif cfg_written && [[ $REPICK == no ]]; then
  set_picks "$(saved_models)" "config.cfg imf_models="
  ok "keeping the saved models (re-pick: $0 --models)"
elif [[ -t 0 && -t 1 ]]; then
  if cfg_written; then   # the menus start from the saved picks; models no longer offered are dropped
    keep=()
    for m in $(saved_models | tr , ' '); do
      [[ " ${OPTS[*]} " != *" $m "* ]] || keep+=("$m")
    done
    set_picks "$(IFS=,; echo "${keep[*]}")" "config.cfg imf_models="
  fi
  echo
  echo "Throughput-oriented models prioritize processing speed and system capacity, processing more work per unit time."
  echo "Quality-oriented models prioritize output accuracy and quality, potentially at the cost of lower throughput or higher latency."
  echo
  echo "*Throughput-oriented options are checked by default. Check more than one to serve several."
  while :; do
    for i in 1 2 3 4 0; do echo; choose "${CATS[i]}" "${OPTS[i]}" "${sel[i]}"; sel[i]=$pick; done
    echo; for i in 1 2 3 4 0; do printf '  %-10s %s\n' "${CATS[i]}" "${sel[i]}"; done
    echo; read -r -p "Proceed with these models? (Y/n) " a || true
    [[ $a =~ ^[Nn] ]] || { echo; break; }
  done
else
  ok "no terminal: default models (set IMF_MODELS=a,b,... to choose)"
fi
yolo_choice
if [[ $YOLO == 1 ]]; then
  ok "Ultralytics YOLO models: will be installed (AGPL-3.0, $YOLO_LICENSE_URL; IMF_YOLO=0 or --models stops installing them)"
else
  ok "Ultralytics YOLO models: will not be installed (IMF_YOLO=1 or --models to change)"
fi
# picks: every picked model, in category order. prim[i]: the one the MCP servers use for category i.
picks=() prim=()
for i in "${!CATS[@]}"; do read -ra a <<<"${sel[i]}"; picks+=("${a[@]}"); prim[i]=${a[0]}; done
ALL_MODELS=$(IFS=,; echo "${picks[*]}")
# shellcheck disable=SC2086  # each category's picks are space-separated model ids
require_profile_names ${sel[3]} ${sel[4]}
TRANSCRIBE_PROFILES=$(profiles_of "${sel[3]}") VISION_PROFILES=$(profiles_of "${sel[4]}")
MODELS=$(printf '%s\n' "${picks[@]}" | grep -vx microsoft/Florence-2-base | paste -sd,)
FLORENCE=no; [[ " ${sel[4]} " == *" microsoft/Florence-2-base "* ]] && FLORENCE=yes
if [[ $MODELS == *30B* ]]; then
  [[ -n $WAIT_SET ]] || WAIT_SECS=43200
fi
ok "models: ${picks[*]}"
# Kept in config.cfg (=0 clears). IMF_DETERMINISTIC=1: the chat, vision and Whisper engines decode at
# temperature 0. IMF_CALL_LOG=1: media-curation logs one JSON line per upstream call (CURATION_CALL_LOG).
DETERMINISTIC=$(saved_flag IMF_DETERMINISTIC)
CALL_LOG=$(saved_flag IMF_CALL_LOG)   # one per line: set -e sees only the last substitution of a line
ok "IMF_DETERMINISTIC=$DETERMINISTIC IMF_CALL_LOG=$CALL_LOG (kept in config.cfg)"

# --- 3. Fetch -------------------------------------------------------------------
step "3/13 Fetch sources"
if [[ ! -d $TK/.git ]]; then
  git clone --filter=blob:none --no-checkout "$TK_URL" "$TK"
  git -C "$TK" sparse-checkout set docker
  git -C "$TK" checkout -q "$TK_REF"
else
  toolkit_to_ref
fi
# A guard: toolkit_to_ref reaches $TK_REF or stops.
[[ $(git -C "$TK" rev-parse HEAD) == $(git -C "$TK" rev-parse "$TK_REF^{commit}") ]] ||
  die "toolkit is not at $TK_REF; $(basename "$TK_PATCH") was made for $TK_REF"
ok "toolkit at $TK_REF"

# The MCP servers ship in this repo; their compose file wires them to the toolkit.
[[ -f $MCP/docker-compose.yaml ]] || die "$MCP/docker-compose.yaml is missing; run $0 from a complete checkout."
ok "MCP servers present"

# --- 4. Patch the toolkit ----------------------------------------------------------
step "4/13 Patch toolkit"
# The toolkit is pinned, so the patched files differ from it only by an Intel Media AI Framework patch (this one with
# the CPU sets of an earlier run, or an older one): reset them, then apply it and put in this host's CPU sets.
mapfile -t patched < <(git -C "$TK" apply --numstat "$TK_PATCH" | cut -f3)
git -C "$TK" checkout -q -- "${patched[@]}"
git -C "$TK" apply "$TK_PATCH" || die "$(basename "$TK_PATCH") does not apply to $TK at $TK_REF"
ok "$(basename "$TK_PATCH") applied"
# Each engine category gets its own CPUs (plugins/engine-cpus.sh), or vLLM's automatic binding. Only the CPUs the Media
# AI Framework may use are split: IMF_CPUS (kept in config.cfg; auto: no binding), or else the CPUs this script may run on.
CPUS=${IMF_CPUS-$(cfg_written && cfgval imf_cpus || true)}
cpus_from=IMF_CPUS; [[ -v IMF_CPUS ]] || cpus_from="config.cfg imf_cpus"
topo=$(lscpu -p=CPU,CORE,SOCKET,NODE 2>/dev/null || true)
binding=$(engine_binding "$CPUS" "$cpus_from" <<<"$topo")
if [[ $binding == auto* ]]; then
  sed -i '/VLLM_CPU_OMP_THREADS_BIND: "@IMF_CPUS_[A-Z]*@"/d' "$TK/docker/model-configs.yaml"
  if [[ $binding == "auto requested" ]]; then
    ok "engine CPUs: vLLM's automatic binding (IMF_CPUS=auto)"
  else
    warn "engine CPUs: not split, vLLM's automatic binding: ${binding#auto }"
  fi
else
  share=; [[ $binding != share* ]] || { share=${binding%%$'\n'*}; binding=${binding#*$'\n'}; }
  while read -r role cpus; do
    sed -i "s|\"@IMF_CPUS_${role}@\"|\"${cpus}\"|" "$TK/docker/model-configs.yaml"
  done <<<"$binding"
  sets=${binding// /=}
  if [[ -n $share ]]; then
    warn "engine CPUs: not split, every engine shares $(sed -n 's/^LLM //p' <<<"$binding"): ${share#share } (give both threads of 16 cores or more to split them)"
  else
    ok "engine CPUs: ${sets//$'\n'/ }"
  fi
fi
! grep -q '@IMF_CPUS_' "$TK/docker/model-configs.yaml" || die "engine CPU placeholders left in model-configs.yaml: $binding"
mkdir -p "$TK/docker/florence2"
cp "$ROOT"/plugins/florence2/{Dockerfile,app.py,images.py,metrics.py,pool.py,requirements.txt} "$TK/docker/florence2/"
cp "$ROOT/plugins/florence2/docker-compose.florence2.yml" "$TK/docker/"
# Florence-2 runs on the VLM's CPUs, or wherever Docker puts it when the engines keep vLLM's automatic binding.
if vlm_cpus=$(sed -n 's/^VLM //p' <<<"$binding") && [[ -n $vlm_cpus ]]; then
  sed -i "s|\"@IMF_CPUS_VLM@\"|\"$vlm_cpus\"|" "$TK/docker/docker-compose.florence2.yml"
else
  sed -i '/FLORENCE_CPUS: "@IMF_CPUS_VLM@"/d' "$TK/docker/docker-compose.florence2.yml"
fi
# Before any download: the engines running now are replaced, so their memory counts as available.
say "memory and disk for the picked models (a warning only; the install goes on):"
eng_mem=$(engines_mem)
mem_free=$(($(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) + eng_mem))
docker_root=$(docker info -f '{{.DockerRootDir}}' 2>/dev/null || true)
disk_free=$(disk_free_gb "$docker_root")
# The weights download to HF_CACHE_ROOT on the host, which may be another file system than Docker's data root.
cache_free=$(disk_free_gb "$HF_CACHE_ROOT" "$docker_root")
resource_check "$mem_free" "$disk_free" "$cache_free"
numa_memory_check <<<"$topo"
# Fixed ports, and the MCP servers' from a kept mcp-servers/.env (a new one gets free ports from up.sh).
env_port() { sed -n "s/^$2=//p" "$1" 2>/dev/null | tail -1 | tr -d "\"' "; }
# The Compose projects are named after their directories (the toolkit's docker/, mcp-servers/) or in their compose.yaml.
ports=("5432|docker/postgres|" "4000|docker/litellm|")
p=$(env_port "$CP/.env" IMF_CP_PORT || true)
ports+=("${p:-8080}|imf-control-plane/control-plane|Set IMF_CP_PORT in $CP/.env to a free port, or stop it.")
if [[ $LANGFLOW == yes ]]; then
  ports+=("7860|imf-langflow/langflow|")
  p=$(env_port "$ROOT/ui/demo/.env" DEMO_PORT || true)
  ports+=("${p:-5173}|imf-demo-ui/demo-ui|Set DEMO_PORT in $ROOT/ui/demo/.env to a free port, or stop it.")
fi
[[ $PGADMIN == no ]] || ports+=("5050|imf-pgadmin/pgadmin|")
for kv in VIDEO_SEARCH_PORT=video-curation-search MEDIA_PROCESSING_PORT=media-processing MEDIA_CURATION_PORT=media-curation; do
  p=$(env_port "$MCP/.env" "${kv%%=*}" || true)
  [[ -z $p ]] || ports+=("$p|mcp-servers/${kv#*=}|Set ${kv%%=*} in $MCP/.env to a free port, or stop it.")
done
ports_check "${ports[@]}"
ok "the ports the install publishes are free"

# Download on the host: the model servers have no route out (model-net is internal). Step 5 binds each model's cache
# volume to its directory, Florence-2's included.
dl_token=$HF_TOKEN; cfg_written && dl_token=$(cfgval hugging_face_token)
FLORENCE_ID=$(yq '.services["florence2-base"].environment.MODEL_ID' "$ROOT/plugins/florence2/docker-compose.florence2.yml")
dl_models=$MODELS; [[ $FLORENCE == no ]] || dl_models+=,$FLORENCE_ID
# Total size from the Hub, speed from a 10 s single-connection sample (hf_transfer is usually faster).
HF_TOKEN=$dl_token IMF_DL_MODELS=$dl_models uv run -q --no-project --with 'huggingface_hub<1' python - <<'PY' || warn "could not estimate the download time"
import os, time
from huggingface_hub import HfApi, hf_hub_url
from huggingface_hub.utils import build_hf_headers, get_session
total, big = 0, (0, None, None)
for m in os.environ["IMF_DL_MODELS"].split(","):
    for s in HfApi().model_info(m, files_metadata=True).siblings:
        total += s.size or 0
        big = max(big, (s.size or 0, m, s.rfilename))
r = get_session().get(hf_hub_url(big[1], big[2]), headers={**build_hf_headers(), "Range": "bytes=0-1073741823"},
                      stream=True, timeout=30)
r.raise_for_status()
n, t0 = 0, time.monotonic()
for chunk in r.iter_content(1 << 20):
    n += len(chunk)
    if time.monotonic() - t0 > 10:
        break
r.close()
speed = n / max(time.monotonic() - t0, 1e-3)
eta = total / speed
print(f"  models total {total / 1e9:.1f} GB at about {speed / 1e6:.1f} MB/s: "
      f"about {int(eta // 3600)} h {int(eta % 3600 // 60)} min if nothing is cached yet")
PY
for m in ${dl_models//,/ }; do
  dir=$HF_CACHE_ROOT/${m//\//--}
  mkdir -p "$dir"
  say "downloading $m to $dir"
  HF_HOME=$dir HF_TOKEN=$dl_token HF_HUB_ENABLE_HF_TRANSFER=1 \
    uv tool run --from 'huggingface_hub[cli,hf_transfer]<1' huggingface-cli download "$m" >/dev/null ||
    die "download of $m failed"
done
unset dl_token

if ! cfg_written; then
  install -m 600 /dev/null "$TK/docker/config.cfg"
  cat > "$TK/docker/config.cfg" <<EOF
hugging_face_token=$HF_TOKEN
models=$MODELS
imf_models=$ALL_MODELS
deploy_docker_fresh=off
deploy_observability=off
http_proxy=$http_proxy
https_proxy=$https_proxy
no_proxy=$no_proxy
EOF
  ok "config.cfg written"
fi
unset HF_TOKEN
# no_proxy too: deploy.sh reads it from here, and step 1 may have added container names since it was saved.
save_cfg
IFS=, read -ra models <<<"$MODELS"

[[ -f $TK/docker/vault.yml ]] || new_vault
KEY=$(vaultval litellm_master_key) PGPW=$(vaultval pgvector_password)
[[ -n $KEY && -n $PGPW ]] || die "litellm_master_key or pgvector_password missing from $TK/docker/vault.yml"

# --- 5. Toolkit ----------------------------------------------------------------
step "5/13 Toolkit (LiteLLM + vLLM)"
vllm=(); for m in "${models[@]}"; do vllm+=("$(vllm_name "$m")"); done
for n in $(docker ps -a --format '{{.Names}}' | grep '^agentic-vllm-' || true); do
  [[ " ${vllm[*]} " == *" $n "* ]] || { docker rm -f "$n" >/dev/null && say "removed stale $n"; }
done
# deploy.sh never recreates a running container (--no-recreate): remove those whose cache volume or CPUs changed.
for i in "${!vllm[@]}"; do
  n=${vllm[i]}
  docker inspect "$n" >/dev/null 2>&1 || continue
  mounts=" $(docker inspect -f '{{range .Mounts}}{{.Name}} {{end}}' "$n")"
  bind=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$n" | sed -n 's/^VLLM_CPU_OMP_THREADS_BIND=//p')
  [[ $mounts == *" docker_vllm-model-cache-${n#agentic-vllm-} "* ]] &&
    [[ $bind == "$(yq ".models[\"${models[i]}\"].environment.VLLM_CPU_OMP_THREADS_BIND // \"\"" "$TK/docker/model-configs.yaml")" ]] &&
    continue
  docker rm -f "$n" >/dev/null && say "removed $n to recreate it (cache or CPUs changed)"
done
# Caches were named by list position before the toolkit patch named them by model.
old_caches=$(docker volume ls -q | grep -E '^docker_vllm-model-cache-[0-9]+$' | paste -sd' ' || true)
[[ -z $old_caches ]] || warn "Old model caches are no longer used (each model has its own now). To free the disk: docker volume rm $old_caches"
for n in agentic-langfuse-web agentic-langfuse-worker agentic-clickhouse agentic-minio; do
  docker inspect "$n" >/dev/null 2>&1 || continue
  docker rm -f "$n" >/dev/null && say "removed $n (observability is off; volumes kept)"
done
# Bind the model caches to the host downloads; an existing cache volume is kept as it is.
bind_cache() {
  docker volume inspect "$1" >/dev/null 2>&1 ||
    docker volume create --driver local --opt type=none --opt o=bind --opt device="$HF_CACHE_ROOT/${2//\//--}" "$1" >/dev/null
}
for i in "${!vllm[@]}"; do bind_cache "docker_vllm-model-cache-${vllm[i]#agentic-vllm-}" "${models[i]}"; done
[[ $FLORENCE == no ]] || bind_cache docker_florence2-model-cache "$FLORENCE_ID"
read -r IMF_UID IMF_GID < <(container_uid_gid)
export IMF_UID IMF_GID   # deploy.sh starts the containers too, before its .env has them
snapshot_restarts agentic-postgres agentic-redis agentic-litellm "${vllm[@]}"
(cd "$TK/docker" && bash deploy.sh --skip-confirmation)
kv_set "$TK/docker/.env" IMF_UID "$IMF_UID" && kv_set "$TK/docker/.env" IMF_GID "$IMF_GID"
chmod 600 "$TK/docker/.env" "$TK/docker/config.cfg"   # deploy.sh writes .env world-readable; it holds every secret
# deploy.sh uses --no-recreate, which keeps an engine started with older flags (after a switch of branch, or of
# IMF_DETERMINISTIC). Here compose recreates exactly the containers whose configuration changed; current ones stay.
tk_compose up -d postgres redis litellm "${vllm[@]#agentic-}"
wait_healthy agentic-postgres
# deploy.sh rewrites postgres/init.sql world-readable on every run; it holds the cleartext database passwords.
# Postgres reads it once, as its own uid, while it initialises an empty data volume. The image runs that on a
# temporary server that listens on the Unix socket only (so the pg_isready healthcheck already passes), so
# restrict the file once the server answers on TCP. A later re-initialisation goes through deploy.sh, which
# writes the file readable again first.
deadline=$((SECONDS + 600))
until docker exec agentic-postgres pg_isready -q -h 127.0.0.1 -U postgres -d postgres; do
  ((SECONDS < deadline)) || die "agentic-postgres did not finish initialising. Check: docker logs agentic-postgres"
  sleep 5
done
chmod 600 "$TK/docker/postgres/init.sql" && ok "postgres/init.sql restricted to mode 600"
# Before anything else needs the database: a kept volume may hold other passwords.
pg_check_passwords

# deploy.sh regenerates litellm/config.yaml: drop the Langfuse callbacks, add Florence.
LCFG=$TK/docker/litellm/config.yaml
sed -i '/^litellm_settings:/,/^$/d' "$LCFG"
[[ $FLORENCE == no ]] || grep -q 'agentic-florence2-base' "$LCFG" || cat >> "$LCFG" <<'EOF'
  # Intel Media AI Framework: added by installation.sh (served by docker-compose.florence2.yml).
  - model_name: microsoft/Florence-2-base
    litellm_params:
      model: openai/microsoft/Florence-2-base
      api_base: http://agentic-florence2-base:8000/v1
      api_key: dummy
EOF
docker restart agentic-litellm >/dev/null && ok "LiteLLM config updated and restarted"

# --- 6. Florence-2 ----------------------------------------------------------------
step "6/13 Florence-2"
if [[ $FLORENCE == yes ]]; then
  docker build -q -t agentic-florence2-base:local "$TK/docker/florence2"
  snapshot_restarts agentic-florence2-base
  tk_compose up -d --no-build florence2-base
else
  docker rm -f agentic-florence2-base >/dev/null 2>&1 || true
  ok "Florence-2 not picked (VLM: ${sel[4]})"
fi

# --- 7. MCP servers -------------------------------------------------------------
step "7/13 MCP servers"
# Same as `make prepare-models`, minus media-processing's 1 h export cap (too short behind slow proxies), without editing it,
# and skipping the profiles a previous run installed. The default bundle leaves out the Ultralytics YOLO models
# (AGPL-3.0); the ultralytics bundle adds them when the user accepted their license in step 2.
bundles=default; [[ $YOLO == 0 ]] || bundles=default,ultralytics
(cd "$MCP/media-processing" && uv sync --locked --all-groups --inexact -q &&
  .venv/bin/python -c 'import runpy, sys; sys.path.insert(0, "."); import acquisition.containers as c; c.EXPORT_TIMEOUT_SECONDS = None; runpy.run_path("scripts/prepare_models.py", run_name="__main__")' \
    --skip-installed --models "$bundles" --output-root "$PWD/.models" --build-root "$PWD/.model-build")
# A run that declined them can still find them, from an earlier run or a manual `make prepare-models`: it removes
# nothing, and says how to.
YOLO_FOUND=()
for p in "${YOLO_PROFILES[@]}"; do [[ ! -d $MCP/media-processing/.models/$p ]] || YOLO_FOUND+=("$p"); done
if ((${#YOLO_FOUND[@]})) && [[ $YOLO == 0 ]]; then
  warn "The Ultralytics YOLO models (AGPL-3.0) are still installed from an earlier run, and media-processing uses them: IMF_YOLO=0 removes nothing. To remove them: (cd $MCP/media-processing/.models && rm -rf ${YOLO_FOUND[*]}) && docker compose -f $MCP/docker-compose.yaml restart media-processing"
fi
((${#YOLO_FOUND[@]} == ${#YOLO_PROFILES[@]})) || say "No object detection or tracking: the Ultralytics YOLO models are not installed. To add them: IMF_YOLO=1 $0"
# Each server's own LiteLLM key, limited to the models it calls: search embeds and reranks, media-processing
# captions and transcribes. media-curation calls no model.
wait_http http://127.0.0.1:4000/health/liveliness
# One assignment per line: set -e stops on a failed $(...) only there.
SEARCH_KEY=$(litellm_key imf-video-curation-search "" 1 2)
MEDIA_KEY=$(litellm_key imf-media-processing "" 4 3)
export LITELLM_BASE_URL=http://agentic-litellm:4000 LITELLM_API_KEY=$SEARCH_KEY
export MEDIA_MCP_INFERENCE_BASE_URL=http://agentic-litellm:4000/v1 MEDIA_MCP_INFERENCE_API_KEY=$MEDIA_KEY
export MEDIA_MCP_INFERENCE_VISION_MODEL=${prim[4]}
export MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL=${prim[3]}
export MEDIA_MCP_INFERENCE_VISION_PROFILES=$VISION_PROFILES MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILES=$TRANSCRIBE_PROFILES
# The MCP servers use the toolkit's agentdb as agentuser (mcp-servers/docker-compose.yaml). up.sh writes this
# password into a new .env, and Compose takes the exported value over a kept .env's.
export POSTGRES_PASSWORD=$PGPW
old_emb=$(sed -n 's/^EMBEDDING_MODEL=//p' "$MCP/.env" 2>/dev/null | tail -1 || true)
bash "$MCP/up.sh"
envval() { sed -n "s/^$1=//p" "$MCP/.env" | tail -1; }
# up.sh seeds a new .env from .env.example and keeps an existing one: point both at the toolkit gateway and the picked models.
sed -i "s|^POSTGRES_PASSWORD=.*|POSTGRES_PASSWORD=$PGPW|" "$MCP/.env"
for kv in LITELLM_BASE_URL=http://agentic-litellm:4000 LITELLM_API_KEY="$SEARCH_KEY" \
          MEDIA_MCP_INFERENCE_BASE_URL=http://agentic-litellm:4000/v1 MEDIA_MCP_INFERENCE_API_KEY="$MEDIA_KEY" \
          EMBEDDING_MODEL="${prim[1]}" RERANK_MODEL="${prim[2]}" \
          MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL="${prim[3]}" MEDIA_MCP_INFERENCE_VISION_MODEL="${prim[4]}"; do
  [[ $(envval "${kv%%=*}") == "${kv#*=}" ]] || sed -i "s|^${kv%%=*}=.*|$kv|" "$MCP/.env"
done
kv_set "$MCP/.env" CURATION_CALL_LOG "$CALL_LOG"   # .env.example has it commented out
# Set by name, because a .env kept from an install before these lists existed has no line to substitute.
kv_set "$MCP/.env" MEDIA_MCP_INFERENCE_VISION_PROFILES "$VISION_PROFILES"
kv_set "$MCP/.env" MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILES "$TRANSCRIBE_PROFILES"
# Each picked model is measured once when media-processing starts, so its first call's deadline fits this machine.
kv_set "$MCP/.env" MEDIA_MCP_INFERENCE_WARMUP 1
# env_file hands the MCP containers the kept .env's proxy settings, not this shell's: the gateway must bypass the proxy.
for v in no_proxy NO_PROXY; do
  cur=$(envval "$v"); [[ -n $cur ]] || continue
  for h in agentic-litellm media-curation; do [[ ",$cur," == *",$h,"* ]] || cur=$cur,$h; done
  sed -i "s|^$v=.*|$v=$cur|" "$MCP/.env"
done
[[ -z $old_emb || $old_emb == "${prim[1]}" ]] || warn "Embedding model changed from $old_emb: an existing index needs the MCP reindex tool (mcp-servers/video-curation-search/docs/api-reference.md)."
# up.sh does not rebuild, so updated mcp-servers/ code would run from a stale image; a no-op when nothing changed.
(cd "$MCP" && docker compose up -d --build --wait) && ok "MCP servers up to date"
# media-processing finds its models only when it starts, and compose recreates it only when its image or settings
# change. So when an installed YOLO model is not among those it loaded (this run added it, or an earlier run or a
# manual `make prepare-models` did and stopped before a restart), it is restarted once, and checked again.
yolo_not_loaded() {
  local loaded p
  # The line it prints when it starts; the last start is the last line.
  loaded=$(cd "$MCP" && docker compose logs --no-log-prefix media-processing 2>/dev/null | grep 'model profiles installed:' | tail -1) || true
  for p in "${YOLO_FOUND[@]}"; do [[ $loaded == *" $p@"* ]] || echo "$p"; done
}
if [[ -n $(yolo_not_loaded) ]]; then
  (cd "$MCP" && docker compose up -d --wait --no-deps --force-recreate media-processing) &&
    ok "media-processing restarted, to load the Ultralytics YOLO models"
  for p in $(yolo_not_loaded); do
    warn "media-processing has not loaded $p, which is installed: check docker compose -f $MCP/docker-compose.yaml logs media-processing"
  done
fi
SEARCH_PORT=$(envval VIDEO_SEARCH_PORT) MEDIA_PORT=$(envval MEDIA_PROCESSING_PORT) CURATION_PORT=$(envval MEDIA_CURATION_PORT)

# --- 8. Wait and validate models ---------------------------------------------------
step "8/13 Wait for models (first run downloads them)"
fl=(); [[ $FLORENCE == yes ]] && fl=(agentic-florence2-base)
wait_healthy agentic-postgres agentic-redis agentic-litellm "${vllm[@]}" "${fl[@]}"
wait_http http://localhost:4000/health/liveliness
llm() { curl -fsS --max-time 300 -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' "$@"; }
listed=$(llm http://localhost:4000/v1/models)
for m in "${picks[@]}"; do
  grep -qF "\"$m\"" <<<"$listed" || die "LiteLLM does not list $m"
done
ok "LiteLLM lists all ${#picks[@]} models"
for m in ${sel[1]}; do
  dims=$(llm -d "{\"model\":\"$m\",\"input\":\"hello\"}" http://localhost:4000/v1/embeddings |
    python3 -c 'import json,sys; print(len(json.load(sys.stdin)["data"][0]["embedding"]))')
  [[ $dims == 1024 ]] || die "embedding has $dims dimensions; $m should give 1024"
  ok "embedding: $m gives 1024 dims"
done
for m in ${sel[2]}; do
  llm -d "{\"model\":\"$m\",\"query\":\"cat\",\"documents\":[\"a cat\",\"a car\"]}" \
    http://localhost:4000/v1/rerank | grep -q '"results"' || die "rerank call to $m failed"
  ok "rerank: $m answers"
done
for m in ${sel[0]}; do
  llm -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"Say OK\"}],\"max_tokens\":5}" \
    http://localhost:4000/v1/chat/completions | grep -q '"choices"' || die "chat call to $m failed"
  ok "chat: $m answers"
done
wav=$(mktemp --suffix=.wav)   # 1 s of silence: checks the endpoint, not the transcript
python3 -c 'import sys, wave; w = wave.open(sys.argv[1], "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(bytes(32000)); w.close()' "$wav"
for m in ${sel[3]}; do
  curl -fsS --max-time 300 -H "Authorization: Bearer $KEY" -F "model=$m" -F "file=@$wav" \
    http://localhost:4000/v1/audio/transcriptions | grep -q '"text"' || { rm -f "$wav"; die "transcription call to $m failed"; }
  ok "transcription: $m answers"
done
rm -f "$wav"

# --- 9. MCP probe ------------------------------------------------------------------
step "9/13 MCP probe"
for p in "$SEARCH_PORT" "$MEDIA_PORT"; do wait_http "http://127.0.0.1:$p/health"; done
# The probe runs on the host, where agentic-litellm does not resolve. No --call-model: its 1x1 PNG breaks Florence.
# shellcheck source=/dev/null
(cd "$MCP/media-processing" && set -a && . ../.env && set +a &&
  MEDIA_MCP_INFERENCE_BASE_URL=http://localhost:4000/v1 make -s probe-inference >/dev/null) ||
  die "make probe-inference failed (run it in $MCP/media-processing to see why)"
ok "MCP servers healthy; inference gateway reachable"
# LiteLLM proxies the MCP servers at http://127.0.0.1:4000/<name>/mcp (tools become <name>-<tool>); it reaches
# them over agentic-net. Created if missing, URL fixed if changed; other servers in LiteLLM are left alone.
LL_KEY=$KEY python3 - <<'PY'
import json, os, urllib.error, urllib.request
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def call(method, path, body=None):
    req = urllib.request.Request("http://127.0.0.1:4000" + path, method=method,
                                 data=None if body is None else json.dumps(body).encode())
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + os.environ["LL_KEY"])
    try:
        with http.open(req, timeout=60) as r:
            return json.loads(r.read() or "null")
    except urllib.error.HTTPError as e:
        raise SystemExit(f"[Intel Media AI Framework] LiteLLM {method} {path} failed: {e.code} {e.read()[:300]!r}")
have = {s["server_name"]: s for s in call("GET", "/v1/mcp/server")}
for name, url in (("media_processing", "http://media-processing:8765/mcp"),
                  ("video_curation_search", "http://video-curation-search:8000/mcp"),
                  ("media_curation", "http://media-curation:8000/mcp")):
    want = {"server_name": name, "alias": name, "url": url, "transport": "http", "auth_type": "none"}
    if name not in have:
        call("POST", "/v1/mcp/server", want); print(f"[Intel Media AI Framework] LiteLLM: MCP server {name} added ({url})")
    elif have[name]["url"] != url:
        call("PUT", "/v1/mcp/server", {**want, "server_id": have[name]["server_id"]}); print(f"[Intel Media AI Framework] LiteLLM: MCP server {name} now {url}")
PY
ok "LiteLLM proxies the 3 MCP servers"

# --- 10. Langflow --------------------------------------------------------------------
step "10/13 Langflow and pgAdmin"
if [[ $LANGFLOW == yes ]]; then
  LF_PW=$(ui_password "$ROOT/ui/langflow/.env" LANGFLOW_SUPERUSER_PASSWORD)
  # The MAIF Model Selector's choices: the picked models, named as each MCP server's allow-list accepts them.
  # Written before Langflow starts (compose bind-mounts it) and in place, so a running mount keeps the file.
  rr_allow=$(envval RERANK_MODELS)
  [[ -n $rr_allow ]] || rr_allow=$(sed -n 's/^RERANK_MODELS: *//p' "$MCP/video-curation-search/src/search/config.yaml")
  IFS=, read -ra allow <<<"${rr_allow// /}"
  allow=("${allow[@]%%@*}" "${prim[2]}")   # entries are model[@revision]; RERANK_MODEL is always accepted
  rerankers=()
  for m in ${sel[2]}; do [[ " ${allow[*]} " == *" $m "* ]] && rerankers+=("$m"); done
  yaml_list() { sed 's/=[^,]*//g; s/,/, /g' <<<"$1"; }   # name=model,... -> name, ...
  cat >"$ROOT/ui/control-plane/model_list.yaml" <<EOF
# Generated by installation.sh from the picked models; edit in place (no mv) and refresh the dropdown in Langflow.
# models: names the MCP server accepts (media-processing profile names, search model ids); first = server default.
# tools:  <tool>.<argument>[.<nested argument>] the role fills. Tool names match without LiteLLM's "<server>-" prefix.
roles:
  vlm:
    models: [$(yaml_list "$VISION_PROFILES")]
    tools: [caption_image.options.model_profile, start_curation.vision_model]
  asr:
    models: [$(yaml_list "$TRANSCRIBE_PROFILES")]
    tools: [transcribe_audio.options.model_profile, start_curation.speech_model]
  reranker:
    models: [$(yaml_list "$(IFS=,; echo "${rerankers[*]}")")]
    tools: [search.model_id]
EOF
  docker compose -f "$ROOT/ui/langflow/compose.yaml" up -d
  wait_healthy imf-langflow
  # Defaults: the MCP servers and gateway variables are set every run; the flow is imported once (users may edit it).
  # Every model, so ones added to LiteLLM later show in the Agent's dropdown; model calls only, no admin routes.
  LANGFLOW_KEY=$(litellm_key imf-langflow '["llm_api_routes"]' all)
  # Ticked in Langflow's model list: the Reasoning picks; the other picks are unticked (not chat models).
  LF_TICK=${sel[0]} LF_PICKS=${picks[*]} \
  LF_MCP="mcp-search=http://video-curation-search:8000/mcp mcp-media=http://media-processing:8765/mcp media-curation=http://media-curation:8000/mcp" \
  LF_PW=$LF_PW LF_KEY=$LANGFLOW_KEY LF_MODEL=${prim[0]} LF_FLOW=$ROOT/ui/langflow/flows/Default_Media_Curation_Flow.json \
  LF_SELECTOR=$ROOT/ui/langflow/maif_model_selector.py python3 - <<'PY'
import copy, gzip, json, os, subprocess, urllib.error, urllib.parse, urllib.request
PROJECT = "Intel Media AI Framework"
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
token = None
def call(method, path, body=None):
    req = urllib.request.Request("http://127.0.0.1:7860" + path, method=method,
                                 data=None if body is None else json.dumps(body).encode())
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    try:
        with http.open(req, timeout=60) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        raise SystemExit(f"[Intel Media AI Framework] Langflow {method} {path} failed: {e.code} {e.read()[:300]!r}")
    raw = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    return json.loads(raw) if raw else None
def say(msg):
    print("[Intel Media AI Framework] Langflow: " + msg)

req = urllib.request.Request("http://127.0.0.1:7860/api/v1/login", method="POST", data=urllib.parse.urlencode(
    {"username": "admin", "password": os.environ["LF_PW"]}).encode())
with http.open(req, timeout=60) as r:
    token = json.load(r)["access_token"]

have = {s["name"] for s in call("GET", "/api/v2/mcp/servers")}
for name, url in (kv.split("=", 1) for kv in os.environ["LF_MCP"].split()):
    want = {"url": url}
    if name.endswith("-litellm"):
        want["headers"] = {"x-litellm-api-key": "Bearer " + os.environ["LF_KEY"]}
    if name not in have:
        call("POST", f"/api/v2/mcp/servers/{name}", want); say(f"MCP server {name} added ({url})")
    else:
        cur = call("GET", f"/api/v2/mcp/servers/{name}")
        if any(cur.get(k) != v for k, v in want.items()):
            call("PATCH", f"/api/v2/mcp/servers/{name}", want); say(f"MCP server {name} now {url}")

# Model provider: Langflow enables vLLM once both variables exist, and lists LiteLLM's models live.
have = {v["name"]: v["id"] for v in call("GET", "/api/v1/variables/")}
for name, value, kind in (("VLLM_API_BASE", "http://agentic-litellm:4000/v1", "Generic"),
                          ("VLLM_API_KEY", os.environ["LF_KEY"], "Credential")):
    if name in have:
        call("PATCH", f"/api/v1/variables/{have[name]}", {"id": have[name], "name": name, "value": value})
    else:
        call("POST", "/api/v1/variables/", {"name": name, "value": value, "type": kind, "default_fields": []})
# The key lists every LiteLLM model and Langflow ticks new ones: tick the Reasoning picks, untick the other picks
# (not chat models). Models added to LiteLLM later stay as Langflow shows them.
tick = os.environ["LF_TICK"].split()
call("POST", "/api/v1/models/enabled_models", [{"provider": "vLLM", "model_id": m, "enabled": m in tick}
                                               for m in dict.fromkeys(tick + os.environ["LF_PICKS"].split())])
# Default model for new components: the first Reasoning pick, unless the user already chose one.
if not call("GET", "/api/v1/models/default_model?model_type=language").get("default_model"):
    call("POST", "/api/v1/models/default_model",
         {"model_name": os.environ["LF_MODEL"], "provider": "vLLM", "model_type": "language"})
    say(f"default model {os.environ['LF_MODEL']}")

pid = next((p["id"] for p in call("GET", "/api/v1/projects/") if p["name"] == PROJECT), None)
if not pid:
    pid = call("POST", "/api/v1/projects/", {"name": PROJECT, "description": "Intel Media AI Framework defaults, created by installation.sh."})["id"]
flow = json.load(open(os.environ["LF_FLOW"]))
if any(f["name"] == flow["name"] and f.get("folder_id") == pid
       for f in call("GET", "/api/v1/flows/?get_all=true&header_flows=true")):
    say(f"flow {flow['name']} exists in {PROJECT}; kept (delete it to get the default again)")
else:
    # Tools the agent gets per server, and the Selector roles each server takes (none: no Selector).
    WANT_TOOLS = {"mcp-search": {"search", "retrieve_evidence"}, "mcp-media": {"list_workspace_inputs", "probe_video"},
                  "media-curation": {"start_curation", "get_curation_job"}}
    ROLES = {"mcp-search": {"reranker"}, "media-curation": {"vlm", "asr"}}
    urls = dict(kv.split("=", 1) for kv in os.environ["LF_MCP"].split())
    # Ask from inside imf-langflow: container names resolve only there, and it is the path Langflow uses.
    PROBE = """import json, sys, urllib.request as u
req = u.Request(sys.argv[1], method="POST", data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode(),
                headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"})
print(u.build_opener(u.ProxyHandler({})).open(req, timeout=60).read().decode())"""
    def mcp_tools(url):
        raw = subprocess.run(["docker", "exec", "imf-langflow", "python", "-c", PROBE, url],
                             check=True, capture_output=True, text=True).stdout
        raw = raw if raw.lstrip().startswith("{") else next(l[6:] for l in raw.splitlines() if l.startswith("data: "))
        return json.loads(raw)["result"]["tools"]
    for node in flow["data"]["nodes"]:
        model = node["data"].get("node", {}).get("template", {}).get("model", {})
        if model.get("type") == "model":
            for m in model["value"]:
                m["name"] = os.environ["LF_MODEL"]
        tpl = node["data"].get("node", {}).get("template", {})
        if "mcp_server" in tpl:
            tpl["mcp_server"]["value"]["name"] = tpl["mcp_server"]["value"]["name"].removesuffix("-litellm")
            # The server's full tool list: Langflow re-enables every tool when the stored list differs from it.
            server = tpl["mcp_server"]["value"]["name"]
            tpl["tools_metadata"]["value"] = [
                {"name": t["name"], "display_name": t["name"], "description": t.get("description", ""),
                 "display_description": t.get("description", ""), "tags": [t["name"]],
                 "status": t["name"] in WANT_TOOLS.get(server, ()), "approval_actions": [], "readonly": False,
                 "args": t.get("inputSchema", {}).get("properties", {})}
                for t in mcp_tools(urls[server])]
    # A MAIF Model Selector between an MCP Tools node and the Agent (MCP -> Selector -> Agent) for each server
    # with model roles, showing only those roles; the others wire straight to the Agent.
    selector = call("POST", "/api/v1/custom_component", {"code": open(os.environ["LF_SELECTOR"]).read()})
    def handle(d):
        return json.dumps(d, sort_keys=True, separators=(",", ":")).replace('"', "œ")
    def edge(src, src_handle, dst, dst_handle):
        s, t = handle(src_handle), handle(dst_handle)
        return {"id": f"xy-edge__{src}{s}-{dst}{t}", "source": src, "sourceHandle": s, "target": dst,
                "targetHandle": t, "data": {"sourceHandle": src_handle, "targetHandle": dst_handle},
                "animated": False, "className": "", "selected": False}
    nodes = {n["id"]: n for n in flow["data"]["nodes"]}
    edges = []
    for e in flow["data"]["edges"]:
        src = nodes[e["source"]]
        server = src["data"]["node"]["template"].get("mcp_server", {}).get("value", {}).get("name")
        if src["data"]["type"] != "MCP" or e["data"]["targetHandle"]["fieldName"] != "tools" or server not in ROLES:
            edges.append(e)
            continue
        sid = "MAIFModelSelector-" + e["source"].split("-", 1)[1]
        # The Selector takes the MCP node's place; the MCP node moves one column left.
        pos = dict(src["position"])
        src["position"] = {"x": pos["x"] - 400, "y": pos["y"]}
        node = copy.deepcopy(selector["data"])
        for key, field in node["template"].items():
            if key.endswith("_model") and isinstance(field, dict):
                field["show"] = key.removesuffix("_model") in ROLES[server]
        flow["data"]["nodes"].append({"id": sid, "type": "genericNode", "position": pos, "data": {
            "id": sid, "type": selector["type"], "node": node, "showNode": True}})
        edges.append(edge(e["source"], e["data"]["sourceHandle"], sid,
                          {"fieldName": "tools", "id": sid, "inputTypes": ["Tool"], "type": "other"}))
        edges.append(edge(sid, {"dataType": selector["type"], "id": sid, "name": "bound_tools", "output_types": ["Tool"]},
                          e["target"], e["data"]["targetHandle"]))
    flow["data"]["edges"] = edges
    flow.pop("id", None)   # Langflow assigns a new one; an older import may hold this id
    call("POST", "/api/v1/flows/", {**flow, "folder_id": pid})
    say(f"flow {flow['name']} imported into {PROJECT} (model {os.environ['LF_MODEL']})")
PY
  ok "Langflow defaults: 3 MCP servers (direct), vLLM model provider (LiteLLM), Default_Media_Curation_Flow with MAIF Model Selectors (mcp-search, media-curation)"
else
  ok "Langflow skipped"
fi
if [[ $PGADMIN == yes ]]; then
  ui_password "$ROOT/ui/pgadmin/.env" PGADMIN_PASSWORD >/dev/null
  docker compose -f "$ROOT/ui/pgadmin/compose.yaml" up -d
  # Saved login for servers.json, kept in pgAdmin's volume (not on the host); rewritten each run from vault.yml.
  # Server mode resolves PassFile inside the user's storage directory (email with @ as _).
  printf 'agentic-postgres:5432:*:postgres:%s\n' "$(vaultval postgres_admin_password)" |
    # As pgAdmin's own user (5050), which owns the volume: cap_drop ALL leaves root no DAC_OVERRIDE to write there.
    docker exec -i imf-pgadmin sh -c 'd=/var/lib/pgadmin/storage/admin_example.com && mkdir -p "$d" &&
      umask 077 && cat > "$d/pgpass"'
  wait_healthy imf-pgadmin
  # servers.json is imported only into a new pgAdmin database: an install from before the network split keeps its
  # server at 127.0.0.1, which is now pgAdmin itself. Move only that server; servers the user added are left as they are.
  moved=$(docker exec imf-pgadmin python3 -c 'import sqlite3
db = sqlite3.connect("file:/var/lib/pgadmin/pgadmin4.db?mode=rw", uri=True)
with db:
    print(db.execute("UPDATE server SET host = ? WHERE name = ? AND host = ?",
                     ("agentic-postgres", "agentic-postgres", "127.0.0.1")).rowcount)') ||
    warn "pgAdmin: could not check the agentic-postgres server's host"
  [[ ${moved:-0} == 0 ]] || ok "pgAdmin: server agentic-postgres moved from 127.0.0.1 to agentic-postgres"
else
  ok "pgAdmin skipped"
fi

# --- 11. Control plane ----------------------------------------------------------------
step "11/13 Control plane"
# A new .env gets every value below. An existing one is the user's: only keys it lacks
# (added in later releases) are appended, existing values are never changed.
fresh=no
[[ -f $CP/.env ]] || { install -m 600 "$CP/.env.example" "$CP/.env"; fresh=yes; }
lf_url=""; [[ $LANGFLOW == yes ]] && lf_url=http://localhost:7860
pga_url=""; [[ $PGADMIN == yes ]] && pga_url=http://localhost:5050
added=()
for kv in IMF_PLATFORM_PROFILE=docker IMF_DATA_SOURCE_MODE=live IMF_LITELLM_URL=http://localhost:4000 \
  "IMF_LITELLM_API_KEY=$KEY" "IMF_MCP_SEARCH_URL=http://localhost:$SEARCH_PORT" \
  "IMF_MCP_MEDIA_URL=http://localhost:$MEDIA_PORT" "IMF_MCP_CURATION_URL=http://localhost:$CURATION_PORT" \
  "IMF_LANGFLOW_URL=$lf_url" "IMF_PGADMIN_URL=$pga_url" IMF_LANGFUSE_URL= \
  "IMF_CP_PASSWORD=$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')"; do
  k=${kv%%=*}
  if ! grep -q "^$k=" "$CP/.env"; then
    echo "$kv" >>"$CP/.env"; added+=("$k")
  elif [[ $fresh == yes ]]; then
    sed -i "s|^$k=.*|$kv|" "$CP/.env"
  fi
done
if [[ $fresh == yes ]]; then ok "control-plane .env written"
elif ((${#added[@]})); then ok "control-plane .env: added ${added[*]}"
else ok "control-plane .env up to date; existing values kept"; fi
(cd "$CP" && docker compose -f compose.yaml -f compose.stack.yaml up -d --build --quiet-pull)
wait_http http://127.0.0.1:8080/

# --- 12. Demo UI -----------------------------------------------------------------------
step "12/13 Demo UI"
DEMO=$ROOT/ui/demo
if [[ $LANGFLOW == yes ]]; then
  # The installer owns the keys below and rewrites them each run (the flow can be re-imported, a
  # Langflow reset voids the API key); any other key in .env is the user's.
  [[ -f $DEMO/.env ]] || install -m 600 "$DEMO/.env.example" "$DEMO/.env"
  ids=$(LF_PW=$LF_PW LF_KEY=$(sed -n 's/^LANGFLOW_API_KEY=//p' "$DEMO/.env" | tail -1) \
    LF_FLOW=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["name"])' "$ROOT/ui/langflow/flows/Default_Media_Curation_Flow.json") \
    python3 - <<'PY'
import gzip, json, os, urllib.error, urllib.parse, urllib.request
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def call(method, path, body=None, **headers):
    req = urllib.request.Request("http://127.0.0.1:7860" + path, method=method, headers=headers,
                                 data=None if body is None else json.dumps(body).encode())
    req.add_header("Content-Type", "application/json")
    with http.open(req, timeout=60) as r:
        raw = r.read()
    raw = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    return json.loads(raw) if raw else None
req = urllib.request.Request("http://127.0.0.1:7860/api/v1/login", method="POST", data=urllib.parse.urlencode(
    {"username": "admin", "password": os.environ["LF_PW"]}).encode())
with http.open(req, timeout=60) as r:
    auth = {"Authorization": "Bearer " + json.load(r)["access_token"]}
pid = next(p["id"] for p in call("GET", "/api/v1/projects/", **auth) if p["name"] == "Intel Media AI Framework")
flow = next(f["id"] for f in call("GET", "/api/v1/flows/?get_all=true&header_flows=true", **auth)
            if f["name"] == os.environ["LF_FLOW"] and f.get("folder_id") == pid)
key = os.environ["LF_KEY"]
try:
    call("GET", f"/api/v1/flows/{flow}", **{"x-api-key": key}) if key else None
except urllib.error.HTTPError:
    key = ""
if not key:   # Langflow shows a key's value only when it is created
    key = call("POST", "/api/v1/api_key/", {"name": "imf-demo-ui"}, **auth)["api_key"]
print(flow, key)
PY
  ) || die "Langflow: cannot find the default flow or create the demo API key"
  tenant=$(envval MEDIA_MCP_TENANT_ID)
  DEMO_KEY=$(litellm_key imf-demo-ui '["/v1/model/info"]' 0 1 2 3 4)   # the Models panel only lists them
  for kv in "LANGFLOW_FLOW_ID=${ids% *}" "LANGFLOW_API_KEY=${ids#* }" "LITELLM_API_KEY=$DEMO_KEY" \
    "PGPASSWORD=$PGPW" "DEMO_TENANT=${tenant:-local}" "SEARCH_MCP_URL=http://127.0.0.1:${SEARCH_PORT:-8000}/mcp"; do
    k=${kv%%=*}
    if grep -q "^$k=" "$DEMO/.env"; then sed -i "s|^$k=.*|$kv|" "$DEMO/.env"; else echo "$kv" >>"$DEMO/.env"; fi
  done
  ui_password "$DEMO/.env" IMF_DEMO_PASSWORD >/dev/null
  # The workspace media-processing mounts (as Compose resolves it) and the user the containers run as, kept in the
  # demo's .env, so it mounts the same folder as the same user, also when started by hand later.
  ws=$(cd "$MCP" && python3 -I lib/host_setup.py --tag "Intel Media AI Framework" prepare-workspace \
    --demo-env "$DEMO/.env") || die "the media workspace is not ready for the demo UI (the reason is above)."
  (cd "$DEMO" && docker compose up -d --build --quiet-pull)
  wait_http http://127.0.0.1:5173/login
  ok "demo UI: flow ${ids% *}, workspace $ws"
else
  ok "Demo UI skipped (needs Langflow)"
fi

# --- 13. Summary -----------------------------------------------------------------------
step "13/13 Done"
# Sign-in names as actually set: a container's env (else $3), or the Vite auth code's fixed user.
cenv() { docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$1" 2>/dev/null | sed -n "s/^$2=//p" | grep . || echo "${3-}"; }
src_user() { sed -n 's/.*same(username, "\([^"]*\)").*/\1/p' "$1" | head -1; }
llm_pw=LITELLM_MASTER_KEY; [[ -z $(cenv agentic-litellm UI_PASSWORD) ]] || llm_pw=UI_PASSWORD
cat <<EOF
  Control plane   http://127.0.0.1:8080      (username: $(src_user "$CP/vite.proxy.ts"), password: IMF_CP_PASSWORD in $CP/.env)
$( [[ $LANGFLOW == yes ]] && echo "  Demo UI         http://127.0.0.1:5173      (username: $(src_user "$DEMO/vite-demo-auth.ts"), password: IMF_DEMO_PASSWORD in $DEMO/.env)" )
  LiteLLM         http://127.0.0.1:4000/ui   (username: $(cenv agentic-litellm UI_USERNAME admin), password: $llm_pw in $TK/docker/.env)
  MCP search      http://127.0.0.1:$SEARCH_PORT/mcp
  MCP media       http://127.0.0.1:$MEDIA_PORT/mcp
  MCP curation    http://127.0.0.1:$CURATION_PORT/mcp
$( [[ $LANGFLOW == yes ]] && echo "  Langflow        http://127.0.0.1:7860      (username: $(cenv imf-langflow LANGFLOW_SUPERUSER), password: LANGFLOW_SUPERUSER_PASSWORD in $ROOT/ui/langflow/.env)" )
$( [[ $PGADMIN == yes ]] && echo "  pgAdmin         http://127.0.0.1:5050      (username: $(cenv imf-pgadmin PGADMIN_DEFAULT_EMAIL), password: PGADMIN_PASSWORD in $ROOT/ui/pgadmin/.env; server agentic-postgres pre-registered)" )
$(for i in 0 1 2 3 4; do for m in ${sel[i]}; do printf '  %-15s %s\n' "${CATS[i]}" "$m"; done; done)
  (served through LiteLLM; the model servers publish no port)
$( if ((${#YOLO_FOUND[@]} == ${#YOLO_PROFILES[@]})); then echo "  Detection       Ultralytics YOLO models, AGPL-3.0 ($YOLO_LICENSE_URL)"
   else echo "  Detection       not installed (add: IMF_YOLO=1 $0)"; fi )

  Keys (not printed)
    LiteLLM master key: LITELLM_MASTER_KEY in $TK/docker/.env and $CP/.env
    Component keys: each in $MCP/.env, $ROOT/ui/demo/.env and Langflow
    HF token: hugging_face_token in $TK/docker/config.cfg
EOF
mem=$(engines_mem)
weights=$(docker system df -v --format '{{json .Volumes}}' | python3 -c 'import json, sys
units = {"kB": 1e-6, "MB": 1e-3, "GB": 1, "TB": 1e3}
print(round(sum(float(v["Size"].rstrip("kMGTB")) * units.get(v["Size"][-2:], 1e-9)
                for v in json.load(sys.stdin) if "model-cache" in v["Name"])))')
cat <<EOF2

  Time            $((SECONDS / 3600))h $((SECONDS % 3600 / 60))m $((SECONDS % 60))s
  Memory          models use ${mem} GB of ${mem_gb} GB RAM
  Disk            model weights: ${weights} GB in Docker volumes (*model-cache*, kept for models not picked)

  Next steps
    Change models   $0 --models
    Check health    docker ps --format 'table {{.Names}}\t{{.Status}}'
    Logs            docker logs -f <container>   (e.g. agentic-litellm, ${vllm[0]})
    Start again     $0   (guide: $ROOT/docs/installation.md)
    Uninstall       $0 --uninstall   (add --purge for the model caches too)
EOF2
# The UIs listen on 127.0.0.1 only; an SSH tunnel with the same ports makes the links above work on a laptop.
ui_ports=(8080 4000); [[ $LANGFLOW == yes ]] && ui_ports+=(7860 5173); [[ $PGADMIN == yes ]] && ui_ports+=(5050)
host_ip=$(awk '{print $3}' <<<"${SSH_CONNECTION:-}")
[[ -n $host_ip ]] || host_ip=$(ip route get 1.1.1.1 2>/dev/null | sed -n 's/.* src \([^ ]*\).*/\1/p')
[[ -n $host_ip ]] || host_ip=$(hostname -I | awk '{print $1}')
laptop_ip=$(awk '{print $1}' <<<"${SSH_CLIENT:-}")
ssh_port=$(awk 'NF && $4 != 22 {print " -p " $4}' <<<"${SSH_CONNECTION:-}")
fwd() { local p; for p in "${ui_ports[@]}"; do printf ' %s %s:127.0.0.1:%s' "$1" "$p" "$p"; done; }
hi=$'\033[0;36m' hi_off=$'\033[0m'
cat <<EOF3

  Open the UIs from your laptop (keep the command running, e.g. in tmux/psmux; then use the links above)
    SSH connection from laptop (PowerShell, cmd or a terminal):
        ${hi}ssh -N$ssh_port$(fwd -L) ${SUDO_USER:-$USER}@$host_ip${hi_off}
    SSH connection from server (run here; needs an SSH server on the laptop):
        ${hi}ssh -N$(fwd -R) <laptop-user>@${laptop_ip:-<laptop-ip>}${hi_off}
    Logins: as listed above
    Port in use on the laptop: change its first number (e.g. 18080:127.0.0.1:8080)
EOF3
if ((${#WARNS[@]})); then
  printf '\n\033[1;33m  Warnings during this run\033[0m\n'
  printf '    - %s\n' "${WARNS[@]}"
fi
