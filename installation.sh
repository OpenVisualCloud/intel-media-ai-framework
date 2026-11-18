#!/usr/bin/env bash
# IMF one-stop installer: toolkit (LiteLLM + vLLM + Postgres) -> Florence-2 -> MCP servers -> Langflow, pgAdmin -> control plane.
# Re-runnable: every step checks before acting. Guide: docs/installation.md.
set -euo pipefail

# --- Pins and placeholders ---------------------------------------------------
TK_URL=https://github.com/intel/enterprise-agent-toolkit.git
TK_REF=aca53c2
# One or more models per category (5 to 10 in all); the first option is the default, and the first picked
# in a category is the one the MCP servers use. vLLM models serve on 2080+ in this order; Florence (not vLLM) on 2089.
CATS=(Reasoning Embedding Reranker ASR VLM)
OPTS=("Qwen/Qwen3.5-9B Qwen/Qwen3-30B-A3B"
      "BAAI/bge-m3 BAAI/bge-large-en-v1.5"
      "BAAI/bge-reranker-v2-m3 BAAI/bge-reranker-base"
      "openai/whisper-large-v3 openai/whisper-small"
      "microsoft/Florence-2-base Qwen/Qwen3-VL-30B-A3B-Instruct")
YQ_VERSION=v4.44.1
UV_VERSION=0.12.3
WAIT_SET=${WAIT_SECS:+yes}
WAIT_SECS=${WAIT_SECS:-5400}   # first run downloads every model

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TK=$ROOT/enterprise-agent-toolkit
TK_PATCH=$ROOT/plugins/enterprise-agentic-toolkit.patch
MCP=$ROOT/mcp-servers
CP=$ROOT/ui/control-plane
export PATH=$HOME/.local/bin:$PATH

say()  { printf '\033[0;36m[imf]\033[0m %s\n' "$*"; }
ok()   { printf '\033[0;32m[imf] ✔\033[0m %s\n' "$*"; }
WARNS=()   # repeated in the summary; warnings from subshells are not collected
warn() { printf '\033[1;33m[imf] ⚠\033[0m %s\n' "$*"; WARNS+=("$*"); }
die()  { printf '\033[0;31m[imf] ✘\033[0m %s\n' "$*" >&2; exit 1; }
step() { printf '\n\033[1;34m== %s ==\033[0m\n' "$*"; }
ask()  { local a; read -r -p "$1 " a || true; [[ $a =~ ^[Yy] ]]; }

wait_healthy() {
  local deadline=$((SECONDS + WAIT_SECS)) n
  for n in "$@"; do
    docker inspect "$n" >/dev/null 2>&1 || die "container $n does not exist"
    until [[ $(docker inspect -f '{{.State.Health.Status}}' "$n" 2>/dev/null) == healthy ]]; do
      ((SECONDS < deadline)) || die "$n is not healthy. Check: docker logs $n"
      sleep 15
    done
    ok "$n healthy"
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

REPICK=no
case ${1:-} in
  "") ;;
  --models) REPICK=yes ;;
  *) die "Usage: $0 [--models]   (--models: choose the models again)" ;;
esac

# --- 1. Prerequisites ----------------------------------------------------------
step "1/12 Prerequisites"
# Proxy: the toolkit's config.cfg is the only source. Asked once on the first run, saved there in step 4.
# Set = corporate network; empty = public network.
cfgval() { sed -n "s/^$1=//p" "$TK/docker/config.cfg" | tail -1; }
if cfg_written; then
  http_proxy=$(cfgval http_proxy) https_proxy=$(cfgval https_proxy) no_proxy=$(cfgval no_proxy)
else
  # The login environment (e.g. /etc/environment) is offered as the default.
  env_proxy=${https_proxy:-${HTTPS_PROXY:-${http_proxy:-${HTTP_PROXY:-}}}} env_np=${no_proxy:-${NO_PROXY:-}}
  if [[ -n $env_proxy ]]; then
    read -r -p "Corporate proxy URL [$env_proxy] (Enter to accept, 'none' for no proxy): " http_proxy || true
    http_proxy=${http_proxy:-$env_proxy}; [[ $http_proxy == none ]] && http_proxy=""
  else
    read -r -p "Corporate proxy URL (e.g. http://proxy.example.com:912; Enter if none): " http_proxy || true
  fi
  https_proxy=$http_proxy no_proxy=""
  if [[ -n $http_proxy ]]; then
    read -r -p "no_proxy hosts, comma-separated [${env_np:-none}]: " no_proxy || true
    no_proxy=${no_proxy:-$env_np}
  fi
fi
unset HTTP_PROXY HTTPS_PROXY NO_PROXY
# Containers reach each other by name; those names must bypass the proxy.
for h in localhost 127.0.0.1 ::1 agentic-litellm agentic-florence2-base agentic-postgres agentic-redis \
         pgvector-db video-curation-search media-processing media-curation imf-langflow host.docker.internal; do
  [[ ",$no_proxy," == *",$h,"* ]] || no_proxy=${no_proxy:+$no_proxy,}$h
done
if [[ -n $http_proxy$https_proxy ]]; then
  export http_proxy https_proxy no_proxy HTTP_PROXY=$http_proxy HTTPS_PROXY=$https_proxy NO_PROXY=$no_proxy
  ok "proxy: ${http_proxy/\/\/*@/\/\/***@}"
else
  http_proxy="" https_proxy=""
  ok "no proxy (public network)"
fi

if ! command -v docker >/dev/null; then
  warn "Docker is not installed. Every IMF component runs in Docker."
  if ask "Install Docker now with sudo (get.docker.com)? (y/N)"; then
    curl -fsSL https://get.docker.com | sudo --preserve-env=http_proxy,https_proxy,no_proxy sh
    sudo usermod -aG docker "$USER"
    die "Docker installed. Log out and back in (or run: newgrp docker), then re-run $0."
  fi
  die "Install Docker, then re-run:
    curl -fsSL https://get.docker.com | sudo sh
    sudo usermod -aG docker \"\$USER\""
fi
docker info >/dev/null 2>&1 || die "Cannot talk to Docker. Start it (sudo systemctl start docker) or join the group:
    sudo usermod -aG docker \"\$USER\"   # then log out and back in"
docker compose version >/dev/null 2>&1 || die "Docker Compose v2 is missing (package docker-compose-plugin)."
# mcp-servers/docker-compose.override.yaml uses !reset and !override.
cv=$(docker compose version --short); cv=${cv#v}; cv=${cv%%[+-]*}
printf '2.24.4\n%s\n' "$cv" | sort -V -C || die "Docker Compose $cv is too old; 2.24.4 or newer is needed (upgrade docker-compose-plugin)."

missing=()
for c in git curl make python3 openssl; do command -v "$c" >/dev/null || missing+=("$c"); done
((${#missing[@]} == 0)) || die "Missing: ${missing[*]}. Run: sudo -E apt-get install -y ${missing[*]}"

if [[ -n $http_proxy$https_proxy ]]; then
  # Daemon proxy (image pulls). Own drop-in file, so an admin's http-proxy.conf is not overwritten.
  # A daemon proxy set by an admin is left alone.
  dropin=/etc/systemd/system/docker.service.d/imf-proxy.conf
  want=$(printf '[Service]\nEnvironment="HTTP_PROXY=%s" "HTTPS_PROXY=%s" "NO_PROXY=%s"' \
    "${http_proxy//%/%%}" "${https_proxy//%/%%}" "${no_proxy//%/%%}")
  if [[ ! -f $dropin && -n $(docker info -f '{{.HTTPProxy}}{{.HTTPSProxy}}' 2>/dev/null) ]]; then
    ok "Docker daemon already has a proxy; leaving it"
  elif [[ $(cat "$dropin" 2>/dev/null) != "$want" ]]; then
    say "configuring Docker's proxy in $dropin (sudo; restarts Docker, containers come back)"
    sudo mkdir -p "${dropin%/*}" && printf '%s\n' "$want" | sudo tee "$dropin" >/dev/null
    sudo systemctl daemon-reload && sudo systemctl restart docker
  fi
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
    print("[imf] Docker client proxy written to " + p)
PY
fi

mkdir -p "$HOME/.local/bin"
if ! yq --version 2>/dev/null | grep -q 'version v4'; then
  say "installing yq $YQ_VERSION into ~/.local/bin"
  curl -fsSL -o "$HOME/.local/bin/yq" "https://github.com/mikefarah/yq/releases/download/$YQ_VERSION/yq_linux_amd64"
  chmod +x "$HOME/.local/bin/yq"
fi
if ! command -v uv >/dev/null; then
  say "installing uv $UV_VERSION into ~/.local/bin"
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | UV_NO_MODIFY_PATH=1 sh
fi

mem_gb=$(awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo)
((mem_gb >= 200)) || warn "Only ${mem_gb} GB RAM; the stack is sized for about 250 GB."
disk_gb=$(df -BG --output=avail "$(docker info -f '{{.DockerRootDir}}')" 2>/dev/null | tail -1 | tr -dc 0-9) || true
((${disk_gb:-999} >= 150)) || warn "Only ${disk_gb} GB free for Docker; images and models need about 150 GB."
for u in https://huggingface.co https://registry-1.docker.io/v2/; do
  curl -4 -sS -o /dev/null --max-time 15 "$u" || die "Cannot reach $u over IPv4 (proxy? delete $TK/docker/config.cfg and re-run to answer again)."
done
# Docker pulls go through the daemon, not this shell: test that before installing anything.
docker image inspect python:3.11-slim >/dev/null 2>&1 || docker pull -q python:3.11-slim >/dev/null ||
  die "Docker cannot pull images (daemon proxy? see: systemctl show docker -p Environment)"
ok "prerequisites"

# --- 2. Ask (only what is not already on disk) --------------------------------
step "2/12 Questions"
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
  PGADMIN=no; ask "Install pgAdmin (no login, superuser access to every database; 127.0.0.1 only)? (y/N)" && PGADMIN=yes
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
  ! cfg_written || set_picks "$(saved_models)" "config.cfg imf_models="   # the menus start from the saved picks
  while :; do
    for i in 1 2 3 4 0; do choose "${CATS[i]}" "${OPTS[i]}" "${sel[i]}"; sel[i]=$pick; done
    echo; for i in 1 2 3 4 0; do printf '  %-10s %s\n' "${CATS[i]}" "${sel[i]}"; done
    read -r -p "Proceed with these models? (Y/n) " a || true
    [[ $a =~ ^[Nn] ]] || break
  done
else
  ok "no terminal: default models (set IMF_MODELS=a,b,... to choose)"
fi
# picks: every picked model, in category order. prim[i]: the one the MCP servers use for category i.
picks=() prim=()
for i in "${!CATS[@]}"; do read -ra a <<<"${sel[i]}"; picks+=("${a[@]}"); prim[i]=${a[0]}; done
ALL_MODELS=$(IFS=,; echo "${picks[*]}")
MODELS=$(printf '%s\n' "${picks[@]}" | grep -vx microsoft/Florence-2-base | paste -sd,)
FLORENCE=no; [[ " ${sel[4]} " == *" microsoft/Florence-2-base "* ]] && FLORENCE=yes
if [[ $MODELS == *30B* ]]; then
  [[ $MODELS == *Qwen3-30B* && $MODELS == *Qwen3-VL-30B* ]] &&
    warn "Both 30B models picked: they need about 200 GB RAM between them."
  say "A 30B model is about 60 GB to download; the wait for models is raised to 12 h."
  [[ -n $WAIT_SET ]] || WAIT_SECS=43200
fi
ok "models: ${picks[*]}"

# --- 3. Fetch -------------------------------------------------------------------
step "3/12 Fetch sources"
if [[ ! -d $TK/.git ]]; then
  git clone --filter=blob:none --no-checkout "$TK_URL" "$TK"
  git -C "$TK" sparse-checkout set docker core/helm-charts/vllm/files
  git -C "$TK" checkout -q "$TK_REF"
fi
[[ $(git -C "$TK" rev-parse HEAD) == $(git -C "$TK" rev-parse "$TK_REF^{commit}") ]] ||
  warn "toolkit is not at $TK_REF; $(basename "$TK_PATCH") was made for $TK_REF"
ok "toolkit at $TK_REF"

# The MCP servers ship in this repo; the override wires them to the toolkit.
[[ -f $MCP/docker-compose.override.yaml ]] || die "$MCP/docker-compose.override.yaml is missing; run $0 from a complete checkout."
ok "MCP servers present"

# --- 4. Patch the toolkit ----------------------------------------------------------
step "4/12 Patch toolkit"
if git -C "$TK" apply --reverse --check "$TK_PATCH" 2>/dev/null; then
  ok "$(basename "$TK_PATCH") already applied"
else
  # The toolkit is pinned, so the patched files differ from it only by an older IMF patch: reset them.
  mapfile -t patched < <(git -C "$TK" apply --numstat "$TK_PATCH" | cut -f3)
  git -C "$TK" checkout -q -- "${patched[@]}"
  git -C "$TK" apply "$TK_PATCH" && ok "$(basename "$TK_PATCH") applied"
fi
mkdir -p "$TK/docker/florence2"
cp "$ROOT"/plugins/florence2/{Dockerfile,app.py,requirements.txt} "$TK/docker/florence2/"
cp "$ROOT/plugins/florence2/docker-compose.florence2.yml" "$TK/docker/"

if ! cfg_written; then
  install -m 600 /dev/null "$TK/docker/config.cfg"
  cat > "$TK/docker/config.cfg" <<EOF
hugging_face_token=$HF_TOKEN
models=$MODELS
imf_models=$ALL_MODELS
deploy_docker_fresh=off
deploy_agenticai_plugin=off
deploy_observability=off
http_proxy=$http_proxy
https_proxy=$https_proxy
no_proxy=$no_proxy
EOF
  ok "config.cfg written"
fi
unset HF_TOKEN
grep -q "^imf_models=" "$TK/docker/config.cfg" || echo "imf_models=" >> "$TK/docker/config.cfg"
sed -i -e "s|^models=.*|models=$MODELS|" -e "s|^imf_models=.*|imf_models=$ALL_MODELS|" "$TK/docker/config.cfg"
IFS=, read -ra models <<<"$MODELS"

[[ -f $TK/docker/vault.yml ]] || bash "$TK/docker/scripts/generate-vault-secrets.sh"
KEY=$(vaultval litellm_master_key) PGPW=$(vaultval pgvector_password)
[[ -n $KEY && -n $PGPW ]] || die "litellm_master_key or pgvector_password missing from $TK/docker/vault.yml"

# --- 5. Toolkit ----------------------------------------------------------------
step "5/12 Toolkit (LiteLLM + vLLM)"
vllm=(); for m in "${models[@]}"; do vllm+=("$(vllm_name "$m")"); done
for n in $(docker ps -a --format '{{.Names}}' | grep '^agentic-vllm-' || true); do
  [[ " ${vllm[*]} " == *" $n "* ]] || { docker rm -f "$n" >/dev/null && say "removed stale $n"; }
done
# deploy.sh never recreates a running container (--no-recreate): remove those whose port or cache volume changed.
port_is() { [[ $(docker port "$1" 8000/tcp 2>/dev/null | head -1) == *":$2" ]]; }
for i in "${!vllm[@]}"; do
  n=${vllm[i]}
  docker inspect "$n" >/dev/null 2>&1 || continue
  mounts=" $(docker inspect -f '{{range .Mounts}}{{.Name}} {{end}}' "$n")"
  port_is "$n" $((2080 + i)) && [[ $mounts == *" docker_vllm-model-cache-${n#agentic-vllm-} "* ]] && continue
  docker rm -f "$n" >/dev/null && say "removed $n to recreate it (port or cache changed)"
done
if docker inspect agentic-florence2-base >/dev/null 2>&1 && ! port_is agentic-florence2-base 2089; then
  docker rm -f agentic-florence2-base >/dev/null && say "removed agentic-florence2-base to recreate it on port 2089"
fi
# Caches were named by list position before the toolkit patch named them by model.
old_caches=$(docker volume ls -q | grep -E '^docker_vllm-model-cache-[0-9]+$' | paste -sd' ' || true)
[[ -z $old_caches ]] || warn "Old model caches are no longer used (each model has its own now). To free the disk: docker volume rm $old_caches"
for n in agentic-langfuse-web agentic-langfuse-worker agentic-clickhouse agentic-minio; do
  docker inspect "$n" >/dev/null 2>&1 || continue
  docker rm -f "$n" >/dev/null && say "removed $n (observability is off; volumes kept)"
done
(cd "$TK/docker" && bash deploy.sh --skip-confirmation)
# deploy.sh uses --no-recreate; this applies the toolkit patch's changes to existing containers (no-op when current).
tk_compose up -d postgres litellm
chmod 600 "$TK/docker/.env" "$TK/docker/config.cfg"   # deploy.sh writes .env world-readable; it holds every secret

# deploy.sh regenerates litellm/config.yaml: drop the Langfuse callbacks, add Florence.
LCFG=$TK/docker/litellm/config.yaml
sed -i '/^litellm_settings:/,/^$/d' "$LCFG"
[[ $FLORENCE == no ]] || grep -q 'agentic-florence2-base' "$LCFG" || cat >> "$LCFG" <<'EOF'
  # IMF: added by installation.sh (served by docker-compose.florence2.yml).
  - model_name: microsoft/Florence-2-base
    litellm_params:
      model: openai/microsoft/Florence-2-base
      api_base: http://agentic-florence2-base:8000/v1
      api_key: dummy
EOF
docker restart agentic-litellm >/dev/null && ok "LiteLLM config updated and restarted"

# --- 6. Florence-2 ----------------------------------------------------------------
step "6/12 Florence-2"
if [[ $FLORENCE == yes ]]; then
  # Classic builder + base pulled in step 1: BuildKit's fetch tried IPv6 and failed on the reference host.
  # Always build (layer cache makes it a no-op); compose recreates only if plugins/florence2/ changed.
  DOCKER_BUILDKIT=0 docker build -q -t agentic-florence2-base:local "$TK/docker/florence2"
  tk_compose up -d --no-build florence2-base
else
  docker rm -f agentic-florence2-base >/dev/null 2>&1 || true
  ok "Florence-2 not picked (VLM: ${sel[4]})"
fi

# --- 7. MCP servers -------------------------------------------------------------
step "7/12 MCP servers"
# Same as `make prepare-models`, minus media-processing's 1 h export cap (too short behind slow proxies), without editing it.
(cd "$MCP/media-processing" && uv sync --locked --all-groups --inexact -q && { make -s verify-models >/dev/null 2>&1 ||
  .venv/bin/python -c 'import runpy, sys; sys.path.insert(0, "."); import acquisition.containers as c; c.EXPORT_TIMEOUT_SECONDS = None; runpy.run_path("scripts/prepare_models.py", run_name="__main__")' \
    --output-root "$PWD/.models" --build-root "$PWD/.model-build"; })
export LITELLM_BASE_URL=http://agentic-litellm:4000 LITELLM_API_KEY=$KEY
export MEDIA_MCP_INFERENCE_BASE_URL=http://agentic-litellm:4000/v1 MEDIA_MCP_INFERENCE_API_KEY=$KEY
export MEDIA_MCP_INFERENCE_VISION_MODEL=${prim[4]}
export MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL=${prim[3]}
# The search server uses the toolkit's agentdb as agentuser (docker-compose.override.yaml). Compose takes
# this exported value over .env, so it holds even while up.sh's new .env has a random one.
export POSTGRES_PASSWORD=$PGPW
wait_healthy agentic-postgres
old_emb=$(sed -n 's/^EMBEDDING_MODEL=//p' "$MCP/.env" 2>/dev/null | tail -1 || true)
bash "$MCP/up.sh"
envval() { sed -n "s/^$1=//p" "$MCP/.env" | tail -1; }
# up.sh seeds a new .env from .env.example and keeps an existing one: point both at the toolkit gateway and the picked models.
sed -i "s|^POSTGRES_PASSWORD=.*|POSTGRES_PASSWORD=$PGPW|" "$MCP/.env"
for kv in LITELLM_BASE_URL=http://agentic-litellm:4000 LITELLM_API_KEY="$KEY" \
          MEDIA_MCP_INFERENCE_BASE_URL=http://agentic-litellm:4000/v1 MEDIA_MCP_INFERENCE_API_KEY="$KEY" \
          EMBEDDING_MODEL="${prim[1]}" RERANK_MODEL="${prim[2]}" \
          MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL="${prim[3]}" MEDIA_MCP_INFERENCE_VISION_MODEL="${prim[4]}"; do
  [[ $(envval "${kv%%=*}") == "${kv#*=}" ]] || sed -i "s|^${kv%%=*}=.*|$kv|" "$MCP/.env"
done
# env_file hands the MCP containers the kept .env's proxy settings, not this shell's: the gateway must bypass the proxy.
for v in no_proxy NO_PROXY; do
  cur=$(envval "$v"); [[ -n $cur ]] || continue
  for h in agentic-litellm media-curation; do [[ ",$cur," == *",$h,"* ]] || cur=$cur,$h; done
  sed -i "s|^$v=.*|$v=$cur|" "$MCP/.env"
done
[[ -z $old_emb || $old_emb == "${prim[1]}" ]] || warn "Embedding model changed from $old_emb: an existing index needs the MCP reindex tool (mcp-servers/video-curation-search/docs/api-reference.md)."
# up.sh does not rebuild, so updated mcp-servers/ code would run from a stale image; a no-op when nothing changed.
(cd "$MCP" && docker compose up -d --build --wait) && ok "MCP servers up to date"
SEARCH_PORT=$(envval VIDEO_SEARCH_PORT) MEDIA_PORT=$(envval MEDIA_PROCESSING_PORT)

# --- 8. Wait and validate models ---------------------------------------------------
step "8/12 Wait for models (first run downloads them; can take an hour, a 30B model much longer)"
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

# --- 9. MCP probe ------------------------------------------------------------------
step "9/12 MCP probe"
for p in "$SEARCH_PORT" "$MEDIA_PORT"; do wait_http "http://127.0.0.1:$p/health"; done
# The probe runs on the host, where agentic-litellm does not resolve. No --call-model: its 1x1 PNG breaks Florence.
# shellcheck source=/dev/null
(cd "$MCP/media-processing" && set -a && . ../.env && set +a &&
  MEDIA_MCP_INFERENCE_BASE_URL=http://localhost:4000/v1 make -s probe-inference >/dev/null) ||
  die "make probe-inference failed (run it in $MCP/media-processing to see why)"
ok "MCP servers healthy; inference gateway reachable"

# --- 10. Langflow --------------------------------------------------------------------
step "10/12 Langflow and pgAdmin"
if [[ $LANGFLOW == yes ]]; then
  docker compose -f "$ROOT/ui/langflow/compose.yaml" up -d
  wait_healthy imf-langflow
else
  ok "Langflow skipped"
fi
if [[ $PGADMIN == yes ]]; then
  docker compose -f "$ROOT/ui/pgadmin/compose.yaml" up -d
  # Saved login for servers.json, kept in pgAdmin's volume (not on the host); rewritten each run from vault.yml.
  printf '127.0.0.1:5432:*:postgres:%s\n' "$(vaultval postgres_admin_password)" |
    docker exec -i -u 0 imf-pgadmin sh -c 'umask 077 && cat > /var/lib/pgadmin/pgpass && chown 5050 /var/lib/pgadmin/pgpass'
  wait_healthy imf-pgadmin
else
  ok "pgAdmin skipped"
fi

# --- 11. Control plane ----------------------------------------------------------------
step "11/12 Control plane"
if [[ ! -f $CP/.env ]]; then
  install -m 600 "$CP/.env.example" "$CP/.env"
  lf_url=""; [[ $LANGFLOW == yes ]] && lf_url=http://localhost:7860
  pga_url=""; [[ $PGADMIN == yes ]] && pga_url=http://localhost:5050
  sed -i -e "s|^IMF_PLATFORM_PROFILE=.*|IMF_PLATFORM_PROFILE=docker|" \
    -e "s|^IMF_DATA_SOURCE_MODE=.*|IMF_DATA_SOURCE_MODE=live|" \
    -e "s|^IMF_LITELLM_URL=.*|IMF_LITELLM_URL=http://localhost:4000|" \
    -e "s|^IMF_LITELLM_API_KEY=.*|IMF_LITELLM_API_KEY=$KEY|" \
    -e "s|^IMF_MCP_SEARCH_URL=.*|IMF_MCP_SEARCH_URL=http://localhost:$SEARCH_PORT|" \
    -e "s|^IMF_MCP_MEDIA_URL=.*|IMF_MCP_MEDIA_URL=http://localhost:$MEDIA_PORT|" \
    -e "s|^IMF_LANGFLOW_URL=.*|IMF_LANGFLOW_URL=$lf_url|" \
    -e "s|^IMF_PGADMIN_URL=.*|IMF_PGADMIN_URL=$pga_url|" \
    -e "s|^IMF_LANGFUSE_URL=.*|IMF_LANGFUSE_URL=|" "$CP/.env"
  ok "control-plane .env written"
fi
(cd "$CP" && docker compose -f compose.yaml -f compose.host-network.yaml up -d --build --quiet-pull)
wait_http http://127.0.0.1:8080/config.json

# --- 12. Summary -----------------------------------------------------------------------
step "12/12 Done"
cat <<EOF
  Control plane   http://127.0.0.1:8080
  LiteLLM         http://localhost:4000      (UI: /ui)
  MCP search      http://127.0.0.1:$SEARCH_PORT/mcp
  MCP media       http://127.0.0.1:$MEDIA_PORT/mcp
$( [[ $LANGFLOW == yes ]] && echo "  Langflow        http://127.0.0.1:7860" )
$( [[ $PGADMIN == yes ]] && echo "  pgAdmin         http://127.0.0.1:5050      (no login; server agentic-postgres pre-registered)" )
$(p=2080; for i in 0 1 2 3 4; do for m in ${sel[i]}; do
  if [[ $m == microsoft/Florence-2-base ]]; then q=2089; else q=$((p++)); fi
  printf '  %-15s %s (port %s)\n' "${CATS[i]}" "$m" "$q"; done; done)

  Keys (not printed): LiteLLM master key in $TK/docker/.env (LITELLM_MASTER_KEY),
  copied to $MCP/.env and $CP/.env. HF token in $TK/docker/config.cfg.
EOF
mem=$(docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' | awk '/^agentic-(vllm-|florence2)/ {
  v = $2 + 0; if ($2 ~ /MiB/) v /= 1024; else if ($2 ~ /KiB/) v /= 1048576; s += v } END { printf "%.0f", s }')
weights=$(docker system df -v --format '{{json .Volumes}}' | python3 -c 'import json, sys
units = {"kB": 1e-6, "MB": 1e-3, "GB": 1, "TB": 1e3}
print(round(sum(float(v["Size"].rstrip("kMGTB")) * units.get(v["Size"][-2:], 1e-9)
                for v in json.load(sys.stdin) if "model-cache" in v["Name"])))')
cat <<EOF2

  Time            $((SECONDS / 3600))h $((SECONDS % 3600 / 60))m $((SECONDS % 60))s
  Memory          models use ${mem} GB of ${mem_gb} GB RAM
  Disk            model weights: ${weights} GB in Docker volumes (*model-cache*, kept for models not picked)

  Next steps
    Change models   ./installation.sh --models
    Check health    docker ps --format 'table {{.Names}}\t{{.Status}}'
    Logs            docker logs -f <container>   (e.g. agentic-litellm, ${vllm[0]})
    Start again     ./installation.sh   (guide: docs/installation.md)
EOF2
if ((${#WARNS[@]})); then
  printf '\n\033[1;33m  Warnings during this run\033[0m\n'
  printf '    - %s\n' "${WARNS[@]}"
fi
