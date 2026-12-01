#!/usr/bin/env bash
# Tests for the installer's kept options: how IMF_<NAME> and config.cfg decide them, what step 4 saves, and the
# docker-compose.vllm.yml the patched toolkit generator writes from that config.cfg.
#
# Runs on a scratch copy of the pinned toolkit (TK_REF) with plugins/enterprise-agentic-toolkit.patch applied, taken
# from IMF_TOOLKIT (default: the installer's clone, enterprise-agent-toolkit/) or cloned when there is none.
# Needs bash, git and yq v4; no Docker, nothing deployed.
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
git -C "$src" archive "$TK_REF" docker core/helm-charts/vllm/files | tar -x -C "$TK"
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

unset IMF_DETERMINISTIC IMF_CALL_LOG
expect "no config.cfg answers yet: off" 0 saved_flag IMF_DETERMINISTIC
IMF_DETERMINISTIC=1 expect "IMF_DETERMINISTIC=1: on" 1 saved_flag IMF_DETERMINISTIC
IMF_DETERMINISTIC=yes expect "IMF_DETERMINISTIC=yes: refused" \
  "exit 1: [Intel Media AI Framework] ✘ IMF_DETERMINISTIC=yes: use 1 (on) or 0 (off)" saved_flag IMF_DETERMINISTIC

# Step 4 on a first run: config.cfg is the toolkit's template, then save_cfg.
MODELS=RedHatAI/Qwen3.5-9B-quantized.w8a8,BAAI/bge-m3,BAAI/bge-reranker-v2-m3,openai/whisper-large-v3,Qwen/Qwen3-VL-30B-A3B-Instruct
ALL_MODELS=$MODELS,microsoft/Florence-2-base no_proxy=localhost,agentic-litellm
DETERMINISTIC=0 CALL_LOG=0
save_cfg
expect "saved: every answer, the missing ones added" "models=$MODELS
no_proxy=localhost,agentic-litellm
imf_models=$ALL_MODELS
imf_deterministic=0
imf_call_log=0" grep -E '^(models|imf_models|no_proxy|imf_deterministic|imf_call_log)=' "$cfg"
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

# Step 7: media-curation's switch in mcp-servers/.env, where .env.example only has it commented out.
env=$scratch/mcp.env
cp "$ROOT/mcp-servers/.env.example" "$env"
kv_set "$env" CURATION_CALL_LOG 1
expect "call log on: the commented example stays, one live line is added" "# CURATION_CALL_LOG=1
CURATION_CALL_LOG=1" grep 'CURATION_CALL_LOG=' "$env"
kv_set "$env" CURATION_CALL_LOG 0
expect "call log off: the same line, switched off" "# CURATION_CALL_LOG=1
CURATION_CALL_LOG=0" grep 'CURATION_CALL_LOG=' "$env"

# Step 4: the memory and disk table. No Docker here, so no model is downloaded yet.
# shellcheck disable=SC2329  # resource_check calls it
docker() { return 1; }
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

echo "$((cases - failures))/$cases passed"
((failures == 0))
