#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Tests for the installer's kept options: how IMF_<NAME> and config.cfg decide them, what step 4 saves, and the
# docker-compose.vllm.yml the patched toolkit generator writes from that config.cfg.
#
# Runs on a scratch copy of the pinned toolkit (TK_REF) with plugins/enterprise-agentic-toolkit.patch applied, taken
# from IMF_TOOLKIT (default: the installer's clone, enterprise-agent-toolkit/) or cloned when there is none.
# Needs bash, git and yq v4, plus docker-compose and trivy in .tools/bin (./check.sh --test installs them); nothing
# deployed.
#
# Usage: test-installer-options.sh
set -euo pipefail
shopt -s extglob

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=SCRIPTDIR/../../installation.sh
source "$here/../../installation.sh"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
failures=0
cases=0

yq --version 2>/dev/null | grep -q 'version v4' || { echo "FAILED   yq v4 is needed on PATH"; exit 1; }
src=${IMF_TOOLKIT:-$ROOT/enterprise-agent-toolkit}
if [[ ! -d $src/.git ]]; then
  src=$scratch/clone
  git clone -q --filter=blob:none --no-checkout "$TK_URL" "$src"
fi
TK=$scratch/tk
mkdir -p "$TK"
git -C "$src" archive "$TK_REF" docker | tar -x -C "$TK"
git -C "$TK" init -q
git -C "$TK" add -A
git -C "$TK" -c user.name=test -c user.email=test@localhost -c commit.gpgsign=false commit -qm toolkit
git -C "$TK" apply "$TK_PATCH"
cfg=$TK/docker/config.cfg

# expect <name> <expected> <command...>: the command's output (or its exit status and stderr) must match.
expect() {
  local name="$1" expected="$2" output
  shift 2
  cases=$((cases + 1))
  output=$("$@" 2>&1) || output="exit $?: $output"
  output=${output//$'\e'\[+([0-9;])m/}   # die() colours its message
  if [[ $output == "$expected" ]]; then
    echo "ok       $name"
  else
    failures=$((failures + 1))
    echo "FAILED   $name"
    diff <(printf '%s\n' "$expected") <(printf '%s\n' "$output") | sed 's/^/         /' || true
  fi
}
# Generates docker-compose.vllm.yml; prints each engine given --override-generation-config, with its value.
overrides() {
  bash "$TK/docker/scripts/generate-docker-compose.sh" >/dev/null 2>&1
  yq '.services | to_entries | .[] | .key + " " + (.value.command | join(" "))' "$TK/docker/docker-compose.vllm.yml" |
    sed -n 's/^\([^ ]*\) .*--override-generation-config \({[^}]*}\).*/\1 \2/p'
}

unset IMF_DETERMINISTIC IMF_CALL_LOG IMF_YOLO
expect "no config.cfg answers yet: off" 0 saved_flag IMF_DETERMINISTIC
# yolo_choice sets YOLO; without a terminal (as here: expect captures stdout) it asks nothing.
yolo() { yolo_choice; echo "$YOLO"; }
expect "no Ultralytics YOLO answer yet, no terminal: not installed" 0 yolo
IMF_YOLO=1 expect "IMF_YOLO=1: installed" 1 yolo
IMF_YOLO=yes expect "IMF_YOLO=yes: refused" \
  "exit 1: [Intel Media AI Framework] ✘ IMF_YOLO=yes: use 1 (install the Ultralytics YOLO models) or 0 (do not)" yolo
mp=$ROOT/mcp-servers/media-processing
expect "YOLO_PROFILES are the profiles of the ultralytics bundle" \
  "$(grep -l '"bundles": \[[^]]*"ultralytics"' "$mp"/models/recipes/*.json | xargs -n1 basename | sed 's/\.json$//')" \
  printf '%s\n' "${YOLO_PROFILES[@]}"
# Step 7 finds an installed profile by its directory: every file of its document lies in the one of its name.
outside_own_directory() {
  local p
  for p in "$@"; do grep -o '"path": "[^"]*"' "$mp/src/media_mcp/profiles/$p.json" | grep -v "\"$p/" || true; done
}
expect "each YOLO profile installs into the cache directory of its own name" "" \
  outside_own_directory "${YOLO_PROFILES[@]}"
IMF_DETERMINISTIC=1 expect "IMF_DETERMINISTIC=1: on" 1 saved_flag IMF_DETERMINISTIC
IMF_DETERMINISTIC=yes expect "IMF_DETERMINISTIC=yes: refused" \
  "exit 1: [Intel Media AI Framework] ✘ IMF_DETERMINISTIC=yes: use 1 (on) or 0 (off)" saved_flag IMF_DETERMINISTIC

# Step 4 on a first run: config.cfg is the toolkit's template, then save_cfg.
MODELS=RedHatAI/Qwen3.5-9B-quantized.w8a8,BAAI/bge-m3,BAAI/bge-reranker-v2-m3,openai/whisper-large-v3,Qwen/Qwen3-VL-30B-A3B-Instruct
ALL_MODELS=$MODELS,microsoft/Florence-2-base no_proxy=localhost,agentic-litellm
DETERMINISTIC=0 CALL_LOG=0 YOLO=0
save_cfg
expect "saved: every answer, the missing ones added" "models=$MODELS
no_proxy=localhost,agentic-litellm
imf_models=$ALL_MODELS
imf_yolo=0
imf_deterministic=0
imf_call_log=0" grep -E '^(models|imf_models|no_proxy|imf_yolo|imf_deterministic|imf_call_log)=' "$cfg"
expect "off: no engine has the override" "" overrides
cp "$TK/docker/docker-compose.vllm.yml" "$scratch/off.yml"

DETERMINISTIC=1 CALL_LOG=$(IMF_CALL_LOG=1 saved_flag IMF_CALL_LOG)
save_cfg
expect "IMF_CALL_LOG=1 is kept for a later plain run" 1 saved_flag IMF_CALL_LOG
expect "IMF_DETERMINISTIC=1 is kept for a later plain run" 1 saved_flag IMF_DETERMINISTIC
expect "on: the chat, Whisper and vision engines decode at temperature 0" \
  'vllm-qwen3-5-9b-w8a8 {"temperature": 0}
vllm-whisper-large-v3 {"temperature": 0}
vllm-qwen3-vl-30b-a3b-instruct {"temperature": 0}' overrides
expect "on: saved once, not appended again" 1 grep -c '^imf_deterministic=' "$cfg"

IMF_YOLO=1 yolo_choice
save_cfg
expect "IMF_YOLO=1 is kept for a later plain run" 1 yolo
REPICK=yes expect "--models without a terminal keeps the saved answer" 1 yolo
sed -i 's/^imf_yolo=1$/imf_yolo=maybe/' "$cfg"
expect "a bad saved answer is refused, naming config.cfg" \
  "exit 1: [Intel Media AI Framework] ✘ imf_yolo=maybe in $cfg: use 1 or 0, or delete the line to answer the question again" yolo
sed -i '/^imf_yolo=/d' "$cfg"
expect "an earlier install's config.cfg, without imf_yolo=; no terminal: not installed" 0 yolo
IMF_YOLO=0 yolo_choice
save_cfg
expect "IMF_YOLO=0 clears the kept answer" 0 yolo

DETERMINISTIC=$(IMF_DETERMINISTIC=0 saved_flag IMF_DETERMINISTIC)
save_cfg
expect "IMF_DETERMINISTIC=0 clears the kept answer" 0 saved_flag IMF_DETERMINISTIC
expect "off again: the generated file is the one from before" "" overrides
expect "off again: byte for byte" "" diff "$scratch/off.yml" "$TK/docker/docker-compose.vllm.yml"

# Step 4: the CPUs given in IMF_CPUS (or kept in config.cfg) are checked against the host's topology before they are
# saved; a value that cannot be used stops the run.
recorded=$here/fixtures/lscpu-2-nodes-256-threads.txt
fix="Fix: set IMF_CPUS to a cpulist of online CPUs (lscpu -p=CPU,NODE lists them), IMF_CPUS=auto for vLLM's own binding, or IMF_CPUS= for every CPU."
expect "IMF_CPUS of one socket: split" "LLM 0-63
VLM 128-175
ASR 176-183
EMB 184-187
RR 188-191" engine_binding 0-63,128-191 IMF_CPUS <"$recorded"
expect "IMF_CPUS with a space: refused" \
  "exit 1: [Intel Media AI Framework] ✘ IMF_CPUS=0-63, 128-191: allowed CPUs '0-63, 128-191' are not a cpulist. $fix" \
  engine_binding "0-63, 128-191" IMF_CPUS <"$recorded"
expect "IMF_CPUS with sed's delimiter: refused" \
  "exit 1: [Intel Media AI Framework] ✘ IMF_CPUS=0-7|9: allowed CPUs '0-7|9' are not a cpulist. $fix" \
  engine_binding "0-7|9" IMF_CPUS <"$recorded"
expect "IMF_CPUS beyond the host: refused" \
  "exit 1: [Intel Media AI Framework] ✘ IMF_CPUS=0-300: allowed CPU 256 does not exist; the online CPUs are 0-255. $fix" \
  engine_binding 0-300 IMF_CPUS <"$recorded"
expect "a bad value kept in config.cfg: refused, naming config.cfg" \
  "exit 1: [Intel Media AI Framework] ✘ config.cfg imf_cpus=63-0: allowed CPUs '63-0' are not a cpulist. $fix" \
  engine_binding 63-0 "config.cfg imf_cpus" <"$recorded"
expect "IMF_CPUS without lscpu: refused" \
  "exit 1: [Intel Media AI Framework] ✘ IMF_CPUS=0-63 cannot be checked: lscpu -p=CPU,CORE,SOCKET,NODE printed no CPU topology (is util-linux installed?). $fix" \
  engine_binding 0-63 IMF_CPUS </dev/null
expect "IMF_CPUS=auto without lscpu: no binding" "auto requested" engine_binding auto IMF_CPUS </dev/null
expect "no IMF_CPUS and no lscpu: vLLM's binding" "auto CPU topology not readable" engine_binding "" IMF_CPUS </dev/null

# Step 5 recreates changed engines by service name: the container names it knows, without "agentic-".
IFS=, read -ra models <<<"$MODELS"
vllm=(); for m in "${models[@]}"; do vllm+=("$(vllm_name "$m")"); done
expect "step 5's engine services are the generated ones, with those container names" \
  "$(for n in "${vllm[@]}"; do echo "${n#agentic-} $n"; done)" \
  yq '.services | to_entries | .[] | .key + " " + .value.container_name' "$TK/docker/docker-compose.vllm.yml"

# Step 5 deploys these toolkit services: as Compose renders them, they pass the repository's Compose policy
# (.github/linters/policies), the one the trivy hook applies to the Compose files in this repository.
deployed=(postgres redis litellm "${vllm[@]#agentic-}" florence2-base)
rendered=$scratch/rendered
mkdir -p "$rendered"
cp "$ROOT/plugins/florence2/docker-compose.florence2.yml" "$TK/docker/"
render() {
  (cd "$TK/docker" && "$ROOT/.tools/bin/docker-compose" -f docker-compose.yml -f docker-compose.vllm.yml -f docker-compose.florence2.yml \
    config "${deployed[@]}" 2>&1 >"$rendered/compose.yaml" | grep -v 'level=warning') || true
  yq '.services | keys | .[]' "$rendered/compose.yaml" | sort
}
expect "the toolkit services step 5 deploys render as one Compose project" \
  "$(printf '%s\n' "${deployed[@]}" | sort)" render
"$ROOT/.tools/bin/trivy" config --quiet --format json --misconfig-scanners yaml --check-namespaces user \
  --config-check "$ROOT/.github/linters/policies" --cache-dir "$scratch/trivy" "$rendered" >"$scratch/scan.json"
expect "trivy checks the rendered file against the policy" compose.yaml \
  yq -p json -oy '.Results[] | select(.MisconfSummary.Successes > 0) | .Target' "$scratch/scan.json"
expect "they pass the Compose policy" "" \
  yq -p json -oy '.Results[].Misconfigurations[] | select(.Status == "FAIL") | .Message' "$scratch/scan.json"

# Step 7: media-curation's switch in mcp-servers/.env, where .env.example only has it commented out.
env=$scratch/mcp.env
cp "$ROOT/mcp-servers/.env.example" "$env"
kv_set "$env" CURATION_CALL_LOG 1
expect "call log on: the commented example stays, one live line is added" "# CURATION_CALL_LOG=1
CURATION_CALL_LOG=1" grep 'CURATION_CALL_LOG=' "$env"
kv_set "$env" CURATION_CALL_LOG 0
expect "call log off: the same line, switched off" "# CURATION_CALL_LOG=1
CURATION_CALL_LOG=0" grep 'CURATION_CALL_LOG=' "$env"

# Step 4: the memory and disk table. No Docker and an empty host cache here, so no model is downloaded yet.
# shellcheck disable=SC2329  # resource_check calls it
docker() { return 1; }
real_cache=$HF_CACHE_ROOT HF_CACHE_ROOT=$(mktemp -d)
picks=(Qwen/Qwen3-30B-A3B BAAI/bge-m3)
yq -i '.models["Qwen/Qwen3-30B-A3B"].environment.VLLM_CPU_KVCACHE_SPACE = "20"' "$TK/docker/model-configs.yaml"
rc_row() { resource_check 500 500 | sed -n "s|^  $1 *||p" | tr -s ' '; }
expect "memory: the base plus the KV cache in model-configs.yaml" "20 GB 84 GB 62 GB" rc_row Qwen/Qwen3-30B-A3B
# Needs 95 GB of memory (4 + 84 + 7), 127 GB with the Workload Runway, and 90 GB of disk (25 + 62 + 3).
rc_warns() { resource_check "$1" "$2" | sed -n 's/.*⚠ \(Not enough memory\|Models fit\|Not enough disk\).*/\1/p'; }
expect "enough of both: no warning" "" rc_warns 127 90
expect "models fit, short of the Workload Runway" "Models fit" rc_warns 126 90
expect "short of memory and disk: both warnings" "Not enough memory
Not enough disk" rc_warns 94 89
# The weights on another file system than Docker's: 65 GB of weights there, 25 GB of images for Docker.
rc_disk_warns() { resource_check 500 "$1" "$2" | sed -n 's/.*⚠ \(Not enough disk for [a-z ]*\):.*/\1/p'; }
expect "two file systems, both large enough: no warning" "" rc_disk_warns 25 65
expect "two file systems: a small model disk is reported on its own" "Not enough disk for the model weights" \
  rc_disk_warns 500 64
expect "two file systems: a small Docker disk is reported on its own" "Not enough disk for the images" rc_disk_warns 24 500
expect "two file systems: Docker's space is not counted for the weights" "Not enough disk for the model weights" \
  rc_disk_warns 90 10
expect "disk_free_gb: one file system for both prints nothing" "" disk_free_gb "$HF_CACHE_ROOT/not-yet" "$HF_CACHE_ROOT"
expect "disk_free_gb: a directory not created yet is measured on its parent" \
  "$(df -BG --output=avail "$HF_CACHE_ROOT" | tail -1 | tr -dc 0-9)" disk_free_gb "$HF_CACHE_ROOT/a/b"
expect "disk_free_gb: an unknown Docker data root is unknown" "" disk_free_gb ""
# A cache path that is a symlink to another file system is measured where it points, as df measures it.
if [[ $(stat -c %d /dev/shm) != "$(stat -c %d "$HF_CACHE_ROOT")" ]]; then
  ln -s /dev/shm "$HF_CACHE_ROOT/elsewhere"
  expect "disk_free_gb: a symlink to another file system is measured where it points" \
    "$(df -BG --output=avail /dev/shm | tail -1 | tr -dc 0-9)" disk_free_gb "$HF_CACHE_ROOT/elsewhere" "$HF_CACHE_ROOT"
  rm "$HF_CACHE_ROOT/elsewhere"
fi
mkdir "$HF_CACHE_ROOT/BAAI--bge-m3" && head -c 1M /dev/zero >"$HF_CACHE_ROOT/BAAI--bge-m3/w"
expect "a model in the host cache needs no disk" "- 7 GB 0 GB (cached, 1 GB)" rc_row BAAI/bge-m3
rm -rf "$HF_CACHE_ROOT" && HF_CACHE_ROOT=$real_cache
unset -f docker
# Step 7: the models a caller may choose, named in PROFILE_NAMES, first picked = default.
read -ra options <<<"${OPTS[3]} ${OPTS[4]}"
expect "every ASR and VLM option has a name" "" require_profile_names "${options[@]}"
expect "a default pick is offered under its existing name" "whisper-small=openai/whisper-small" \
  profiles_of "${OPTS[3]%% *}"
expect "two picks of a category are both offered, in pick order" \
  "florence2-base=microsoft/Florence-2-base,qwen3-vl-30b-a3b-instruct=Qwen/Qwen3-VL-30B-A3B-Instruct" \
  profiles_of "microsoft/Florence-2-base Qwen/Qwen3-VL-30B-A3B-Instruct"
expect "a picked model without a name stops the install" \
  "exit 1: [Intel Media AI Framework] ✘ some/new-vlm has no model profile name: add it to PROFILE_NAMES in installation.sh" \
  require_profile_names openai/whisper-small some/new-vlm
kv_set "$env" MEDIA_MCP_INFERENCE_VISION_PROFILES "florence2-base=microsoft/Florence-2-base,qwen3-vl-30b-a3b-instruct=Qwen/Qwen3-VL-30B-A3B-Instruct"
expect "the vision list is written as one live line beside the commented example" \
  "MEDIA_MCP_INFERENCE_VISION_PROFILES=florence2-base=microsoft/Florence-2-base,qwen3-vl-30b-a3b-instruct=Qwen/Qwen3-VL-30B-A3B-Instruct" \
  grep '^MEDIA_MCP_INFERENCE_VISION_PROFILES=' "$env"
# A fake Docker for --uninstall and the Postgres password check: these containers, networks and volumes exist,
# Postgres has the passwords in pg_pw, and every removal is logged to $calls instead of run.
calls=$scratch/docker-calls
declare -A pg_pw
# shellcheck disable=SC2086 # the fake lists are word lists
docker() {
  case "$1 $2" in
    "ps -a") [[ -z $fake_containers ]] || printf '%s\n' $fake_containers ;;
    "network inspect") [[ " $fake_networks " == *" $3 "* ]] ;;
    "volume inspect")
      [[ " $fake_volumes " == *" ${*: -1} "* ]] || return 1
      [[ $3 != -f ]] || echo 2026-11-16T14:09:43Z ;;
    "volume ls") [[ -z $fake_volumes ]] || printf '%s\n' $fake_volumes ;;
    "rm -f" | "network rm" | "volume rm") echo "docker $*" >>"$calls" ;;
    "exec -e")   # exec -e PGPASSWORD agentic-postgres psql -h agentic-postgres -U <role> ...
      [[ -z ${pg_down:-} ]] || { echo "psql: error: connection to server at \"agentic-postgres\", port 5432 failed: Connection refused" >&2; return 2; }
      [[ $PGPASSWORD == "${pg_pw[$9]}" ]] && { echo 1; return; }
      echo "psql: error: connection to server at \"agentic-postgres\" (172.18.0.5), port 5432 failed: FATAL:  password authentication failed for user \"$9\"" >&2
      return 2 ;;
    *) echo "unexpected: docker $*" >&2; return 1 ;;
  esac
}
fake_containers="agentic-postgres agentic-vllm-bge-m3 imf-langflow mcp-servers-media-processing-1 my-agentic-app langflow"
fake_networks="docker_agentic-net bridge"
fake_volumes="docker_postgres-data imf-pgadmin_pgadmin-data docker_vllm-model-cache-bge-m3 docker_florence2-model-cache
              docker_vllm-models other_postgres-data"

: >"$calls"
uninstall no yes >/dev/null
expect "--uninstall: the install's containers, networks and data volumes; nothing else, no model cache" \
  "docker rm -f -v agentic-postgres agentic-vllm-bge-m3 imf-langflow mcp-servers-media-processing-1
docker network rm docker_agentic-net
docker volume rm docker_postgres-data imf-pgadmin_pgadmin-data" cat "$calls"
# Under the installer's shell options: a missing .env gets a password, and a second call keeps it.
# A fresh bash: set -e is ignored inside expect's "|| ...", which would hide the exit.
ui_password_twice() {
  bash -c 'source "$1"; ui_password "$2" K >/dev/null; a=$(cat "$2"); ui_password "$2" K >/dev/null
    [[ $(cat "$2") == "$a" && $a == K=?* ]] && echo same' test "$here/../../installation.sh" "$1"
}

expect "ui_password creates a missing .env and keeps its password" "same" ui_password_twice "$scratch/ui.env"
help_ok() { bash "$here/../../installation.sh" --help | sed -n 1p; }
expect "--help prints the usage and exits 0" "Usage: $here/../../installation.sh [--models | --uninstall [--purge] [--yes] | --help]" help_ok
HF_CACHE_ROOT=$scratch/imf-models
mkdir -p "$HF_CACHE_ROOT/BAAI--bge-m3"
# The saved settings and secrets, in a scratch checkout: --purge must never touch this checkout's own.
fresh=$scratch/fresh
seed_settings() {
  rm -rf "$fresh" && mkdir -p "$fresh"/tk/docker "$fresh"/mcp "$fresh"/cp "$fresh"/ui/{demo,langflow,pgadmin}
  touch "$fresh"/tk/docker/{vault.yml,config.cfg,.env} "$fresh"/{mcp,cp}/.env "$fresh"/ui/{demo,langflow,pgadmin}/.env
}
settings_left() { find "$fresh" -type f | wc -l; }
# A scratch HOME too: --purge must never touch this user's ~/.docker/config.json.
dcfg=$scratch/home/.docker/config.json
seed_dcfg() {
  mkdir -p "${dcfg%/*}"
  echo '{"auths": {"r.example.com": {}}, "proxies": {"default": {"httpProxy": "http://p:912"}}}' >"$dcfg"
}
dcfg_keys() { python3 -c 'import json, sys; print(" ".join(json.load(open(sys.argv[1]))))' "$dcfg"; }
in_fresh() { TK=$fresh/tk MCP=$fresh/mcp CP=$fresh/cp ROOT=$fresh HOME=$scratch/home "$@"; }
seed_settings
seed_dcfg
in_fresh uninstall no yes >/dev/null
expect "--uninstall: the host model downloads stay" "yes" sh -c "[ -d '$HF_CACHE_ROOT' ] && echo yes"
expect "--uninstall: the saved settings and secrets stay" "8" settings_left
expect "--uninstall: the Docker client proxy stays" "auths proxies" dcfg_keys
: >"$calls"
in_fresh uninstall yes yes >/dev/null
expect "--uninstall --purge: the model caches too" \
  "docker volume rm docker_postgres-data imf-pgadmin_pgadmin-data docker_florence2-model-cache docker_vllm-model-cache-bge-m3 docker_vllm-models" \
  grep 'volume rm' "$calls"
expect "--uninstall --purge: the host model downloads too" "gone" sh -c "[ -e '$HF_CACHE_ROOT' ] || echo gone"
expect "--uninstall --purge --yes: the saved settings and secrets too" "0" settings_left
expect "--uninstall --purge --yes: the Docker client proxy too, the registry logins stay" "auths" dcfg_keys
seed_settings
seed_dcfg
in_fresh uninstall yes no >/dev/null <<<$'y\nn\nn'
expect "--uninstall --purge, settings answered no: they stay" "8" settings_left
expect "--uninstall --purge, client proxy answered no: it stays" "auths proxies" dcfg_keys
in_fresh uninstall yes no >/dev/null <<<$'y\ny\ny'
expect "--uninstall --purge, settings answered yes: they go" "0" settings_left
expect "--uninstall --purge, client proxy answered yes: it goes" "auths" dcfg_keys
uninstall_unattended() { uninstall no no >/dev/null </dev/null; }
uninstall_answered_y() { uninstall no no >/dev/null <<<y && grep 'volume rm' "$calls"; }
: >"$calls"
expect "--uninstall without a terminal and without --yes: cancelled" \
  "exit 1: [Intel Media AI Framework] ✘ Uninstall cancelled; nothing removed. (Without a terminal, add --yes.)" \
  uninstall_unattended
expect "--uninstall cancelled: nothing removed" "" cat "$calls"
expect "--uninstall answered yes: removed" "docker volume rm docker_postgres-data imf-pgadmin_pgadmin-data" \
  uninstall_answered_y
fake_containers="" fake_networks="" fake_volumes="docker_vllm-models" expect "--uninstall with nothing installed" \
  "[Intel Media AI Framework] ✔ nothing to uninstall" uninstall no yes

fake_volumes="docker_postgres-data"
mkdir -p "$TK/docker"
printf '%s: "%s"\n' postgres_admin_password pw-admin litellm_db_password pw-litellm pgvector_password pw-agent >"$TK/docker/vault.yml"
pg_pw=([postgres]=pw-admin [litellm]=pw-litellm [agentuser]=pw-agent)
expect "Postgres has the vault.yml passwords: on" \
  "[Intel Media AI Framework] ✔ agentic-postgres accepts the vault.yml passwords" pg_check_passwords
pg_pw=([postgres]=pw-admin [litellm]=old-litellm [agentuser]=old-agent)
expect "a kept volume with other passwords: stops, naming the roles and the way out" \
  "exit 1: [Intel Media AI Framework] ✘ agentic-postgres refuses the vault.yml password of litellm agentuser. $(pg_volume_note)" \
  pg_check_passwords
expect "the way out: copy the old vault.yml, or uninstall" \
  "Its data volume docker_postgres-data (created 2026-11-16T14:09:43Z) belongs to an earlier install, with other passwords: from another checkout, or from before vault.yml was deleted. To keep its data, copy that install's enterprise-agent-toolkit/docker/vault.yml to $TK/docker/ and run again. To start afresh (this deletes the databases): $0 --uninstall, then run again." \
  pg_volume_note
pg_down=1 expect "Postgres not answering: stops with psql's reason" \
  "exit 1: [Intel Media AI Framework] ✘ cannot connect to agentic-postgres as postgres: psql: error: connection to server at \"agentic-postgres\", port 5432 failed: Connection refused" \
  pg_check_passwords
expect "no vault.yml next to a kept database volume: no new one" \
  "exit 1: [Intel Media AI Framework] ✘ $TK/docker/vault.yml is missing, and a new one would not match agentic-postgres's passwords. $(pg_volume_note)" \
  new_vault
unset -f docker

# Step 4: per-NUMA-node memory check disables strict MPOL_BIND (SYS_NICE) only for engines whose node cannot fit them.
numa_dir=$scratch/numa
mkdir -p "$numa_dir/node0" "$numa_dir/node1" "$numa_dir/node2" "$numa_dir/node3"
fake_node_meminfo() {
  local node=$1 tot_gb=$2 avail_gb=$3
  cat >"$numa_dir/node$node/meminfo" <<EOF
Node $node MemTotal:       $((tot_gb * 1048576)) kB
Node $node MemFree:        $((avail_gb * 1048576)) kB
Node $node Active(file):            0 kB
Node $node Inactive(file):          0 kB
Node $node SReclaimable:            0 kB
EOF
}
for nd in 0 1 2 3; do fake_node_meminfo "$nd" 63 59; done
snc4_topo=$(
  echo "# CPU,Core,Socket,Node"
  for t in 0 1; do
    for nd in 0 1 2 3; do
      for c in $(seq 0 15); do
        echo "$((t * 64 + nd * 16 + c)),$((nd * 16 + c)),$((nd / 2)),$nd"
      done
    done
  done
)
# Reset model-configs.yaml from the patched toolkit commit and apply the 4-node CPU sets.
git -C "$TK" checkout -q -- docker/model-configs.yaml
git -C "$TK" apply --include=docker/model-configs.yaml "$TK_PATCH"
while read -r role cpus; do
  sed -i "s|\"@IMF_CPUS_${role}@\"|\"${cpus}\"|" "$TK/docker/model-configs.yaml"
done < <(bash "$ROOT/plugins/engine-cpus.sh" <<<"$snc4_topo")

# Default models on 4x63 GB nodes: Qwen3.5-9B (37 GB) on node 3, Whisper+bge-m3+reranker (26 GB) on node 2 -> both fit.
numa_caps() {
  sed -i "s|^models=.*|models=$1|" "$TK/docker/config.cfg"
  bash "$TK/docker/scripts/generate-docker-compose.sh" >/dev/null 2>&1
  yq '.services | to_entries | .[] | .key + " " + ((.value.cap_add // []) | join(","))' "$TK/docker/docker-compose.vllm.yml"
}
numa_fit() {
  local NUMA_SYSFS=$numa_dir
  picks=(RedHatAI/Qwen3.5-9B-quantized.w8a8 BAAI/bge-m3 BAAI/bge-reranker-base openai/whisper-small microsoft/Florence-2-base)
  numa_memory_check <<<"$snc4_topo"
}
expect "NUMA check: default models on 4x63 GB nodes fit with no warning" "" numa_fit
expect "NUMA check: fitting models keep SYS_NICE in generated compose" "vllm-qwen3-5-9b-w8a8 SYS_NICE" \
  numa_caps RedHatAI/Qwen3.5-9B-quantized.w8a8

# 30B model (80 GB) on node 3 (63 GB): exceeds node 3 -> warns and drops SYS_NICE for Qwen3-30B while keeping it on node 2.
picks=(Qwen/Qwen3-30B-A3B BAAI/bge-m3)
numa_over=$(NUMA_SYSFS=$numa_dir numa_memory_check <<<"$snc4_topo" 2>&1)
numa_warn_excerpt() {
  grep -o "NUMA node 3 has 59 GB for the engines (63 GB total), but the engines placed on it (Qwen/Qwen3-30B-A3B) need 80 GB" <<<"$numa_over"
}
expect "NUMA check: 30B model on 63 GB node warns about strict NUMA binding" \
  "NUMA node 3 has 59 GB for the engines (63 GB total), but the engines placed on it (Qwen/Qwen3-30B-A3B) need 80 GB" \
  numa_warn_excerpt
expect "NUMA check: overflowing model drops SYS_NICE, fitting node keeps it" \
  "vllm-qwen3-30b-a3b 
vllm-bge-m3 SYS_NICE" \
  numa_caps Qwen/Qwen3-30B-A3B,BAAI/bge-m3

# vLLM binds an engine's memory to the node of its first CPU, also when its CPUs span nodes: Qwen3-VL (80 GB) over
# nodes 0 and 1 must fit on node 0 (59 GB room) alone, so it loses its binding.
numa_vlm() {
  local NUMA_SYSFS=$numa_dir
  picks=(RedHatAI/Qwen3.5-9B-quantized.w8a8 BAAI/bge-m3 BAAI/bge-reranker-base openai/whisper-small
         Qwen/Qwen3-VL-30B-A3B-Instruct "$@")
  git -C "$TK" checkout -q -- docker/model-configs.yaml
  git -C "$TK" apply --include=docker/model-configs.yaml "$TK_PATCH"
  while read -r role cpus; do
    sed -i "s|\"@IMF_CPUS_${role}@\"|\"${cpus}\"|" "$TK/docker/model-configs.yaml"
  done < <(bash "$ROOT/plugins/engine-cpus.sh" <<<"$snc4_topo")
  numa_memory_check <<<"$snc4_topo" 2>&1 | sed -n 's/.*⚠ \(NUMA node [0-9]* has [0-9]* GB\).*need \([0-9]* GB\).*/\1, need \2/p'
  yq '.models["Qwen/Qwen3-VL-30B-A3B-Instruct"].resources.numa_membind' "$TK/docker/model-configs.yaml"   # null: bound
}
expect "NUMA check: a VLM over two nodes must fit on the node of its first CPU" "NUMA node 0 has 59 GB, need 80 GB
false" numa_vlm
# Engines up on a re-run: the nodes have little free memory, and the verdict is the same as on a fresh host.
for nd in 0 1 2 3; do fake_node_meminfo "$nd" 63 2; done
expect "NUMA check: what is free now does not change the verdict" "" numa_fit
# Reserved huge pages are no engine's: 30 x 1 GB on node 3 leave 31 GB, too little for Qwen3.5-9B (37 GB).
mkdir -p "$numa_dir/node3/hugepages/hugepages-1048576kB" && echo 30 >"$numa_dir/node3/hugepages/hugepages-1048576kB/nr_hugepages"
numa_huge() { numa_fit 2>&1 | sed -n 's/.*⚠ \(NUMA node [0-9]* has [0-9]* GB\).*need \([0-9]* GB\).*/\1, need \2/p'; }
expect "NUMA check: reserved huge pages are not room for the engines" "NUMA node 3 has 31 GB, need 37 GB" numa_huge
rm -rf "$numa_dir/node3/hugepages"
# Florence-2 runs unbound on the VLM's CPUs (nodes 0 and 1): half of its 21 GB counts on node 0. With node 0 at 90 GB
# (84 GB room), Qwen3-VL fits alone (80 GB) but not with Florence-2 (91 GB).
cp "$ROOT/plugins/florence2/docker-compose.florence2.yml" "$TK/docker/"
sed -i "s|\"@IMF_CPUS_VLM@\"|\"$(bash "$ROOT/plugins/engine-cpus.sh" <<<"$snc4_topo" | sed -n 's/^VLM //p')\"|" \
  "$TK/docker/docker-compose.florence2.yml"
fake_node_meminfo 0 90 90
expect "NUMA check: the VLM alone fits a larger first node" "null" numa_vlm
expect "NUMA check: Florence-2's share on the node counts, and only the vLLM engine loses its binding" \
  "NUMA node 0 has 84 GB, need 91 GB
false" numa_vlm microsoft/Florence-2-base
# Florence-2 as the only VLM, on 2 x 10 GB nodes: too little, but no vLLM engine there to unbind. Called bare: under
# set -e a non-zero status would stop the install without a word.
florence_only() {
  local NUMA_SYSFS=$numa_dir
  picks=(RedHatAI/Qwen3.5-9B-quantized.w8a8 BAAI/bge-m3 BAAI/bge-reranker-base openai/whisper-small microsoft/Florence-2-base)
  for nd in 0 1; do fake_node_meminfo "$nd" 10 10; done
  numa_memory_check <<<"$snc4_topo"
  echo "status $?"
  for nd in 0 1; do fake_node_meminfo "$nd" 63 63; done
}
expect "NUMA check: Florence-2 alone on its nodes has no binding to drop" "status 0" florence_only
expect "cpulist_ids: ranges, single CPUs and ranks" "0
1
2
5
8
9" cpulist_ids "0-2,5|8-9"

# Step 8: wait_healthy fails fast on NUMA/vLLM memory errors, SIGKILL (137), pre-step-8 restarts, and sibling crashes.
# shellcheck disable=SC2329 # wait_healthy calls fake docker
wait_case() {
  local mode=$1
  bash -c '
    set -euo pipefail
    source "$1"
    WAIT_POLL_SECS=0
    WAIT_SECS=60
    MAX_RESTARTS=3
    mode=$2
    tick_file=$3
    echo 0 >"$tick_file"
    docker() {
      case "$1 $2" in
        "inspect -f")
          local fmt=$3 name=$4 tick
          case "$mode:$name:$fmt" in
            *:*:"{{.RestartCount}}")
              case "$mode:$name" in
                pre-restarts:qwen) echo 3 ;;
                numa-err:qwen) echo 0 ;;
                sigkill:qwen) echo 0 ;;
                sibling:qwen|sibling:bge) echo 0 ;;
                ok:*) echo 0 ;;
              esac ;;
            *:*:"{{.State.ExitCode}}")
              case "$mode:$name" in
                sigkill:qwen) echo 137 ;;
                *) echo 1 ;;
              esac ;;
            *)
              tick=$(($(cat "$tick_file") + 1))
              echo "$tick" >"$tick_file"
              case "$mode:$name" in
                pre-restarts:qwen) echo "running 3 false starting" ;;
                numa-err:qwen) echo "restarting 1 false starting" ;;
                sigkill:qwen) echo "running 1 false starting" ;;
                sibling:qwen) echo "running 0 false starting" ;;
                sibling:bge) echo "running 1 true starting" ;;
                ok:qwen) ((tick >= 3)) && echo "running 0 false healthy" || echo "running 0 false starting" ;;
                ok:bge) echo "running 0 false healthy" ;;
              esac ;;
          esac ;;
        "inspect "*) return 0 ;;
        "logs --tail")
          case "$mode:$4" in
            numa-err:qwen) echo "ValueError: Available memory on node 3 (2.10/62.94 GiB) on kv cache allocation is less than requested memory for kv (10.00 GiB)." ;;
            *) echo "normal startup" ;;
          esac ;;
        *) echo "unexpected docker $*" >&2; return 1 ;;
      esac
    }
    if [[ $mode == pre-restarts ]]; then
      WAIT_BASE[qwen]=0
      wait_healthy qwen
    elif [[ $mode == sibling || $mode == ok ]]; then
      wait_healthy qwen bge
    else
      wait_healthy qwen
    fi
  ' test "$here/../../installation.sh" "$mode" "$scratch/wait-tick"
}
expect "wait_healthy: vLLM per-node memory error fails on first restart" \
  "exit 1: [Intel Media AI Framework] ✘ qwen failed for lack of memory (ValueError: Available memory on node 3 (2.10/62.94 GiB) on kv cache allocation is less than requested memory for kv (10.00 GiB).). Free up memory, check NUMA placement (IMF_CPUS=auto), or pick fewer or smaller models. Check: docker logs qwen" \
  wait_case numa-err
expect "wait_healthy: exit code 137 (SIGKILL/OOM) fails on first restart even when OOMKilled is false" \
  "exit 1: [Intel Media AI Framework] ✘ qwen failed for lack of memory (exit code 137 (SIGKILL / OOM)). Free up memory, check NUMA placement (IMF_CPUS=auto), or pick fewer or smaller models. Check: docker logs qwen" \
  wait_case sigkill
expect "wait_healthy: restarts recorded since step 5 snapshot count toward MAX_RESTARTS" \
  "exit 1: [Intel Media AI Framework] ✘ qwen restarted 3 times without becoming healthy (MAX_RESTARTS=3). Check: docker logs qwen" \
  wait_case pre-restarts
expect "wait_healthy: sibling container OOM is caught while first container is still starting" \
  "exit 1: [Intel Media AI Framework] ✘ bge was killed for lack of memory (OOM). Free up memory, check NUMA placement (IMF_CPUS=auto), or pick fewer or smaller models. Check: docker logs bge" \
  wait_case sibling
expect "wait_healthy: containers becoming healthy out of order both succeed" \
  "[Intel Media AI Framework] ✔ bge healthy
[Intel Media AI Framework] ✔ qwen healthy" \
  wait_case ok

# Step 1: snap Docker is refused; the daemon proxy goes to the daemon this user talks to, in an owner-only file.
# shellcheck disable=SC2329  # the functions under test call these fakes
docker() {
  case "$*" in
    "info --format {{range .SecurityOptions}}{{println .}}{{end}}") printf 'name=seccomp\n%s' "${fake_rootless:+name=rootless}" ;;
    "info -f {{.DockerRootDir}}") echo "$fake_root" ;;
    "info -f {{.HTTPProxy}}|{{.HTTPSProxy}}|{{.NoProxy}}") echo "$fake_have" ;;
    info) return 0 ;;
    *) echo "unexpected docker $*" >&2; return 1 ;;
  esac
}
# shellcheck disable=SC2329  # daemon_proxy calls it
sudo() { echo "sudo $1" >>"$calls"; "$@"; }
# shellcheck disable=SC2032,SC2329  # daemon_proxy calls it, through the fake sudo above too
systemctl() {
  echo "systemctl $*" >>"$calls"
  [[ $* != "--user cat docker.service" || -n $fake_user_unit ]]
}
fake_rootless='' fake_root=/var/lib/docker
expect "docker_snap: Docker Engine is not the snap" "exit 1: " docker_snap
fake_root=/var/snap/docker/common/var-lib-docker
expect "docker_snap: the snap's data root is recognised" "" docker_snap
expect "proxy_masked: a proxy password is masked like docker info masks it" "http://xxxxx:xxxxx@proxy.example.com:912" \
  proxy_masked "http://me:s3cret@proxy.example.com:912"
expect "proxy_masked: the user info ends at the last @, as Go's url.Parse reads it" \
  "http://xxxxx:xxxxx@proxy.example.com:912" proxy_masked "http://me:p@ss@proxy.example.com:912"
# shellcheck disable=SC2016  # the $ is meant literally
expect "env_quoted: backslash and double quote escaped, single quote and dollar kept" 'a\\b\"c'"'"'d$e' \
  env_quoted 'a\b"c'"'"'d$e'
expect "proxy_masked: the scheme in lower case, as Go's url.String writes it" "http://xxxxx:xxxxx@Proxy:912" \
  proxy_masked "HTTP://me:pw@Proxy:912"
expect "proxy_masked: a proxy without credentials is kept" "http://proxy.example.com:912" proxy_masked "http://proxy.example.com:912"

http_proxy=http://me:s3cret@proxy.example.com:912 https_proxy=http://me:s3cret@proxy.example.com:912 no_proxy=localhost,agentic-litellm
SYSTEMD_SYSTEM_DIR=$scratch/etc-systemd
proxy_run() { : >"$calls"; daemon_proxy >/dev/null; cat "$calls"; }
proxy_files() {
  local d=$1
  stat -c '%a %n' "$d/imf-proxy.env" "$d/imf-proxy.conf" | sed "s|$scratch/||"
  cat "$d/imf-proxy.env" "$d/imf-proxy.conf"
}
fake_have="||"
expect "proxy, rootful: written with sudo, then Docker restarts" "sudo mkdir
sudo sh
sudo sh
sudo systemctl
systemctl daemon-reload
sudo systemctl
systemctl restart docker" proxy_run
expect "proxy, rootful: the values only in an owner-only EnvironmentFile" "600 etc-systemd/docker.service.d/imf-proxy.env
644 etc-systemd/docker.service.d/imf-proxy.conf
HTTP_PROXY=\"$http_proxy\"
HTTPS_PROXY=\"$https_proxy\"
NO_PROXY=\"$no_proxy\"
[Service]
EnvironmentFile=$SYSTEMD_SYSTEM_DIR/docker.service.d/imf-proxy.env" proxy_files "$SYSTEMD_SYSTEM_DIR/docker.service.d"
fake_have="http://xxxxx:xxxxx@proxy.example.com:912|http://xxxxx:xxxxx@proxy.example.com:912|$no_proxy"
expect "proxy, rootful: a daemon that already has it is not restarted" "" proxy_run
# A changed password alone (docker info masks it): deleting imf-proxy.env makes the next run write it again.
rm "$SYSTEMD_SYSTEM_DIR/docker.service.d/imf-proxy.env"
expect "proxy, rootful: a deleted imf-proxy.env is written again" "sudo mkdir
sudo sh
sudo sh
sudo systemctl
systemctl daemon-reload
sudo systemctl
systemctl restart docker" proxy_run
printf '[Service]\nEnvironment="HTTP_PROXY=%s"\n' "$http_proxy" >"$SYSTEMD_SYSTEM_DIR/docker.service.d/imf-proxy.conf"
expect "proxy, rootful: an older imf-proxy.conf with the values in Environment= is rewritten" "sudo mkdir
sudo sh
sudo sh
sudo systemctl
systemctl daemon-reload
sudo systemctl
systemctl restart docker" proxy_run
fake_have="http://old-proxy:3128|http://old-proxy:3128|localhost"
expect "proxy, rootful: Docker reports another proxy than the current files: a warning, no restart" "sudo cmp" proxy_run
http_proxy=http://new-proxy.example.com:912 https_proxy=http://new-proxy.example.com:912
expect "proxy, rootful: a changed proxy rewrites this install's files and restarts Docker" "sudo cmp
sudo mkdir
sudo sh
sudo sh
sudo systemctl
systemctl daemon-reload
sudo systemctl
systemctl restart docker" proxy_run
http_proxy=http://me:s3cret@proxy.example.com:912 https_proxy=http://me:s3cret@proxy.example.com:912
rm -rf "$SYSTEMD_SYSTEM_DIR" && fake_have="||"
# The fake daemon keeps reporting no proxy after the restart: said once, not left to the next run.
proxy_after() { daemon_proxy | sed -n 's/.*⚠ \(Docker reports another proxy than\).*/\1/p'; }
expect "proxy, rootful: a daemon that does not take the proxy after the restart is reported" \
  "Docker reports another proxy than" proxy_after
rm -rf "$SYSTEMD_SYSTEM_DIR"
# shellcheck disable=SC2329  # daemon_proxy calls it
systemctl() { echo "systemctl $*" >>"$calls"; [[ $* != "restart docker" ]]; }
proxy_restart_fails() { daemon_proxy 2>&1 >/dev/null | sed "s|$scratch/||"; }
expect "proxy, rootful: a failed restart is reported" \
  "exit 1: [Intel Media AI Framework] ✘ Docker's proxy is written to etc-systemd/docker.service.d, but restarting Docker failed. Check: sudo systemctl status docker" \
  proxy_restart_fails
# shellcheck disable=SC2329  # daemon_proxy calls it
systemctl() { echo "systemctl $*" >>"$calls"; [[ $* != "--user cat docker.service" || -n $fake_user_unit ]]; }
rm -rf "$SYSTEMD_SYSTEM_DIR"
fake_have="http://admin-proxy:3128|http://admin-proxy:3128|"
expect "proxy, rootful: a proxy an admin set is left alone" "" proxy_run
# Rootless: the user manager's drop-ins are in ~/.config/systemd/user, whatever XDG_CONFIG_HOME this shell has.
fake_rootless=yes fake_have="||" fake_user_unit=yes
proxy_run_rootless() { HOME=$scratch/home XDG_CONFIG_HOME=$scratch/elsewhere proxy_run; }
expect "proxy, rootless: this user's daemon, without sudo" "systemctl --user cat docker.service
systemctl --user daemon-reload
systemctl --user restart docker" proxy_run_rootless
expect "proxy, rootless: in the user's drop-in directory, the values owner-only" "600 home/.config/systemd/user/docker.service.d/imf-proxy.env
644 home/.config/systemd/user/docker.service.d/imf-proxy.conf
HTTP_PROXY=\"$http_proxy\"
HTTPS_PROXY=\"$https_proxy\"
NO_PROXY=\"$no_proxy\"
[Service]
EnvironmentFile=$scratch/home/.config/systemd/user/docker.service.d/imf-proxy.env" proxy_files "$scratch/home/.config/systemd/user/docker.service.d"
rm -rf "${scratch:?}/home" && fake_user_unit=''
# Rootless now, with the system daemon's drop-in an earlier install wrote, values in Environment=: a warning to remove it.
mkdir -p "$SYSTEMD_SYSTEM_DIR/docker.service.d"
printf '[Service]\nEnvironment="HTTP_PROXY=%s"\n' "$http_proxy" >"$SYSTEMD_SYSTEM_DIR/docker.service.d/imf-proxy.conf"
proxy_old_system() { HOME=$scratch/home daemon_proxy | sed -n 's/.*⚠ .*imf-proxy.conf, \(from an earlier install\).*/\1/p'; }
expect "proxy, rootless: the system drop-in an earlier install left is reported" "from an earlier install" proxy_old_system
rm -rf "$SYSTEMD_SYSTEM_DIR" "${scratch:?}/home"
proxy_warn() {
  HOME=$scratch/home daemon_proxy | sed -n 's/.*⚠ \(rootless Docker does not run as a systemd user service\).*/\1/p'
  { ls "$scratch/home" 2>&1 || true; } | sed "s|$scratch/||"
}
expect "proxy, rootless without a user service: a warning, nothing written" "rootless Docker does not run as a systemd user service
ls: cannot access 'home': No such file or directory" proxy_warn
unset -f docker sudo systemctl
unset fake_rootless fake_root fake_have fake_user_unit
http_proxy='' https_proxy='' no_proxy=''

# Step 4: a taken port stops the install before the downloads. The Compose service that publishes a port may hold it
# (a re-run: Compose reuses its container); another container of the same name, or anything else on 127.0.0.1, may not.
# shellcheck disable=SC2329  # ports_check calls it
docker() {
  [[ $* == 'ps --format {{.Names}}\t{{.Label "com.docker.compose.project"}}/{{.Label "com.docker.compose.service"}}\t{{.Ports}}' ]] ||
    { echo "unexpected docker $*" >&2; return 1; }
  printf '%s\n' "agentic-postgres	docker/postgres	127.0.0.1:5432->5432/tcp" \
    "imf-langflow	imf-langflow/langflow	127.0.0.1:7860->7860/tcp, 8080/tcp" \
    "agentic-litellm	other-project/litellm	127.0.0.1:4000->4000/tcp" \
    "someone-elses-db	/	0.0.0.0:15432->5432/tcp, [::]:15432->5432/tcp"
}
# 127.0.0.1 is taken on 5432, 8000 and 8765; 18080 has a listener on [::1] only, which 127.0.0.1 does not clash with.
# shellcheck disable=SC2329  # ports_check calls it
port_bindable() { [[ ! " 5432 8000 8765 " == *" $1 "* ]]; }
# shellcheck disable=SC2329  # port_owner calls it
ss() {
  case "$*" in
    "-ltnpH sport = :18080") echo 'LISTEN 0 5 [::1]:18080 [::]:* users:(("python3",pid=7,fd=3))' ;;
    "-ltnpH sport = :5432") echo 'LISTEN 0 4096 127.0.0.1:5432 0.0.0.0:* users:(("rootlesskit",pid=1,fd=9))' ;;
    "-ltnpH sport = :8000") echo 'LISTEN 0 2048 0.0.0.0:8000 0.0.0.0:* users:(("python3",pid=4242,fd=12))' ;;
    "-ltnpH sport = :8765") echo 'LISTEN 0 128 127.0.0.1:8765 0.0.0.0:*' ;;
  esac
}
expect "ports: free ones, and ones their own Compose service holds, pass" "" \
  ports_check "5432|docker/postgres|" "7860|imf-langflow/langflow|" "8766|mcp-servers/media-curation|" "|empty|" \
    "18080|x/listener-elsewhere|"
expect "ports: a program on the port is named, with the hint" \
  "exit 1: [Intel Media AI Framework] ✘ Ports the install publishes on this host are taken:
    port 8000 (video-curation-search) is in use by program ((\"python3\",pid=4242,fd=12)). Set VIDEO_SEARCH_PORT." \
  ports_check "8000|mcp-servers/video-curation-search|Set VIDEO_SEARCH_PORT." "5432|docker/postgres|"
expect "ports: another user's program, another project's container of the same name, and any other container" \
  "exit 1: [Intel Media AI Framework] ✘ Ports the install publishes on this host are taken:
    port 8765 (media-processing) is in use by another user's program (sudo ss -ltnp 'sport = :8765' names it). Stop it, then re-run $0.
    port 4000 (litellm) is in use by container agentic-litellm. Stop it, then re-run $0.
    port 15432 (test) is in use by container someone-elses-db. Stop it, then re-run $0." \
  ports_check "8765|mcp-servers/media-processing|" "4000|docker/litellm|" "15432|x/test|"
unset -f docker ss port_bindable
# port_bindable itself, on real sockets: a listener on 127.0.0.1 takes the port, one on [::1] only does not.
port_real() {
  local p
  source "$here/../../installation.sh"   # the real port_bindable again
  python3 -c 'import socket, sys, time
s = socket.socket(socket.AF_INET6 if sys.argv[1] == "::1" else socket.AF_INET)
if sys.argv[1] == "::1":
    s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
s.bind((sys.argv[1], 0)); s.listen(); print(s.getsockname()[1], flush=True); time.sleep(5)' "$1" >"$scratch/port" &
  until [[ -s $scratch/port ]]; do kill -0 $! 2>/dev/null || { echo "listener on $1 failed"; return; }; sleep 0.1; done
  p=$(<"$scratch/port"); rm "$scratch/port"
  if port_bindable "$p"; then echo bindable; else echo taken; fi
  kill %1 2>/dev/null; wait 2>/dev/null || true
}
expect "port_bindable: a listener on 127.0.0.1 takes the port" "taken" port_real 127.0.0.1
if python3 -c 'import socket; socket.socket(socket.AF_INET6).bind(("::1", 0))' 2>/dev/null; then
  expect "port_bindable: a listener on [::1] only leaves 127.0.0.1 free" "bindable" port_real ::1
fi

# Step 3: an install from an earlier pin moves its toolkit checkout forward to TK_REF. The upstream has an old and a
# new pin (tagged, as a release is); the install's clone was made at the old one, so it fetches the new one first.
pin_git=(-c user.name=test -c user.email=test@localhost -c commit.gpgsign=false)
pin_up=$scratch/pin-upstream pin_tk=$scratch/pin-tk
old_pin_checkout() {
  rm -rf "$pin_up" "$pin_tk" && mkdir -p "$pin_up/docker" && git -C "$pin_up" init -q
  echo upstream-old >"$pin_up/docker/config.cfg" && echo old >"$pin_up/docker/deploy.sh"
  git -C "$pin_up" add -A && git -C "$pin_up" "${pin_git[@]}" commit -qm old
  git clone -q "$pin_up" "$pin_tk"
  echo upstream-new >"$pin_up/docker/config.cfg" && echo new >"$pin_up/docker/deploy.sh"
  git -C "$pin_up" "${pin_git[@]}" commit -qam new && git -C "$pin_up" tag v-new
  pin_new=$(git -C "$pin_up" rev-parse --short HEAD)
  echo patched-old >"$pin_tk/docker/deploy.sh" && echo secret >"$pin_tk/docker/vault.yml"
}
pin_move() { (TK=$pin_tk TK_REF=$pin_new TK_URL=$pin_up; toolkit_to_ref >/dev/null); }
pin_state() {
  [[ $(git -C "$pin_tk" rev-parse --short HEAD) == "$pin_new" ]] && echo "at TK_REF" || echo "at $(git -C "$pin_tk" rev-parse --short HEAD)"
  stat -c '%a' "$pin_tk/docker/config.cfg"
  cat "$pin_tk/docker/config.cfg" "$pin_tk/docker/deploy.sh" "$pin_tk/docker/vault.yml"
}
answers_kept() {
  old_pin_checkout
  echo saved-answers >"$pin_tk/docker/config.cfg" && chmod 600 "$pin_tk/docker/config.cfg"
  pin_move && pin_move   # a second call has nothing to do
  pin_state
}
expect "toolkit_to_ref: fetched, at TK_REF; saved answers kept owner-only, vault.yml kept, the old patch dropped" "at TK_REF
600
saved-answers
new
secret" answers_kept
template_replaced() {
  old_pin_checkout   # config.cfg as the old pin has it: an earlier run stopped before step 4 wrote it
  pin_move && pin_state
}
expect "toolkit_to_ref: a config.cfg step 4 never wrote is the new pin's template, not the old one's" "at TK_REF
$(stat -c '%a' "$pin_up/docker/config.cfg")
upstream-new
new
secret" template_replaced
interrupted() {
  old_pin_checkout
  git -C "$pin_tk" fetch -q --tags "$pin_up" && git -C "$pin_tk" checkout -q -f "$pin_new"
  echo saved-answers >"$(TK=$pin_tk; tk_cfg_keep)"   # a run that stopped after the checkout
  pin_move && pin_state
  [[ -e $(TK=$pin_tk; tk_cfg_keep) ]] && echo "copy left" || echo "no copy left"
}
expect "toolkit_to_ref: the answers an interrupted move set aside are put back" "at TK_REF
$(stat -c '%a' "$pin_up/docker/config.cfg")
saved-answers
new
secret
no copy left" interrupted
by_hand() {
  local here_now
  old_pin_checkout
  git -C "$pin_tk" "${pin_git[@]}" commit -qam local && here_now=$(git -C "$pin_tk" rev-parse --short HEAD)
  pin_move 2>&1 | sed -n 1p | sed "s|$scratch/||g; s|$here_now|LOCAL|; s|$pin_new|NEW|"
  pin_state | sed -n 1p | sed "s|$here_now|LOCAL|"
}
expect "toolkit_to_ref: a checkout changed by hand is refused and left as it is" \
  "[Intel Media AI Framework] ✘ The toolkit checkout pin-tk is at LOCAL, which is not an earlier pin of NEW: it was changed by hand,
at LOCAL" by_hand
later_pin() {
  old_pin_checkout
  git -C "$pin_tk" fetch -q --tags "$pin_up" && git -C "$pin_tk" checkout -q -f "$pin_new"
  local old; old=$(git -C "$pin_up" rev-parse --short HEAD~1)
  (TK=$pin_tk TK_REF=$old TK_URL=$pin_up; toolkit_to_ref) 2>&1 | sed -n 1,2p | sed "s|$scratch/||g; s|$pin_new|NEW|; s|$old|OLD|"
  pin_state | sed -n 1p | sed "s|$pin_new|NEW|"
}
expect "toolkit_to_ref: a checkout at a later pin (a later release) is refused; going back is not supported" \
  "[Intel Media AI Framework] ✘ The toolkit checkout pin-tk is at NEW, which is not an earlier pin of OLD: it was changed by hand,
  or comes from a later Intel Media AI Framework release. To put it at OLD, keeping the saved answers (vault.yml
at TK_REF" later_pin
unfinished_clone() {
  old_pin_checkout
  rm -rf "$pin_tk" && git clone -q --no-checkout "$pin_up" "$pin_tk"   # a first run that stopped before its checkout
  local old; old=$(git -C "$pin_up" rev-parse --short HEAD~1)
  (TK=$pin_tk TK_REF=$old TK_URL=$pin_up; toolkit_to_ref) 2>&1 | sed "s|$old|OLD|"
  [[ $(git -C "$pin_tk" rev-parse --short HEAD) == "$old" ]] && echo "at TK_REF"
  cat "$pin_tk/docker/deploy.sh"
}
expect "toolkit_to_ref: a first clone that stopped before its checkout is finished, not refused" \
  "[Intel Media AI Framework] Finishing the toolkit checkout at OLD, which an earlier run did not complete.
at TK_REF
old" unfinished_clone
unreachable() {
  old_pin_checkout
  # git says why first; the installer's own line comes last.
  (TK=$pin_tk TK_REF=$pin_new TK_URL=$scratch/no-such-upstream; toolkit_to_ref) 2>&1 | tail -1 | sed "s|$scratch/||g; s|$pin_new|NEW|"
}
expect "toolkit_to_ref: a pin it cannot fetch stops, naming the URL" \
  "exit 1: [Intel Media AI Framework] ✘ Cannot fetch the toolkit's NEW from no-such-upstream into pin-tk (network or proxy?); re-run when it is reachable." \
  unreachable
moved_list() {
  old_pin_checkout
  git -C "$pin_tk" sparse-checkout set docker core/helm-charts/vllm/files   # what an install from aca53c2 set
  echo saved-answers >"$pin_tk/docker/config.cfg"
  (TK=$pin_tk TK_REF=$pin_new TK_URL=$pin_up; toolkit_to_ref) | sed -n '3,$p'
  git -C "$pin_tk" sparse-checkout list
}
expect "toolkit_to_ref: lists the files it resets, not config.cfg; the sparse checkout is narrowed to docker/" \
  "  docker/deploy.sh
docker" moved_list
purge_leftover() {
  local keep
  rm -rf "$scratch/purge" && mkdir -p "$scratch/purge/tk/docker" && git -C "$scratch/purge/tk" init -q
  keep=$(TK=$scratch/purge/tk; tk_cfg_keep) && echo saved-answers >"$keep"
  # shellcheck disable=SC2329  # uninstall calls it
  docker() { case "$1 $2" in "ps -a" | "volume ls") ;; *) return 1 ;; esac; }
  TK=$scratch/purge/tk MCP=$scratch/purge CP=$scratch/purge ROOT=$scratch/purge HOME=$scratch/purge \
    HF_CACHE_ROOT=$scratch/purge/none \
    uninstall yes yes >/dev/null
  unset -f docker
  [[ -e $keep ]] && echo "copy left" || echo "copy deleted"
}
expect "--uninstall --purge --yes: also a copy of the answers an interrupted move left" "copy deleted" purge_leftover

echo "$((cases - failures))/$cases passed"
((failures == 0))
