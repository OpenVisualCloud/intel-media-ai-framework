#!/usr/bin/env bash
# Coverage-guided fuzzing of the MCP servers with Atheris.
#
#   .github/fuzzing/fuzz.sh list                                       every harness, as <service> <target>
#   .github/fuzzing/fuzz.sh run <service> <target> [seconds] [workers] fuzz one harness in collect mode
#   .github/fuzzing/fuzz.sh replay [<service>]                         run every seed once (a quick sanity check)
#
# Harnesses and their seed corpora live with each service's other test layers, in
# mcp-servers/<service>/tests/fuzz/fuzz_<target>.py and .../corpus/<target>/. Everything generated
# goes under .tools/fuzz/ (gitignored):
#   envs/<service>/                the service's locked dev environment plus Atheris (first run only)
#   work/<service>/<target>/       the corpus the fuzzer grows
#   findings/<service>/<target>/   one .txt (signature, traceback) and .bin (input) per distinct bug
#
# Runs are pinned to cores 0-7 with at most 8 workers, and refuse to start while an imf-bench run
# is active, so fuzzing never disturbs a measurement on the shared host.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT="${FUZZ_OUT_DIR:-$ROOT/.tools/fuzz}"
LIB="$ROOT/.github/fuzzing"
SERVICES=(media-processing media-curation video-curation-search)

die() { echo "fuzz.sh: $*" >&2; exit 1; }

service_dir() {
  local service=$1
  [ -d "$ROOT/mcp-servers/$service/tests/fuzz" ] || die "no harnesses for '$service'"
  echo "$ROOT/mcp-servers/$service"
}

# The same import roots as the service's own pytest configuration (`pythonpath` in its pyproject).
service_pythonpath() {
  local dir=$1
  case "$(basename "$dir")" in
    media-processing) echo "$dir:$dir/src" ;;
    media-curation) echo "$dir/src:$ROOT/mcp-servers/media-processing/src:$ROOT/mcp-servers/video-curation-search/src" ;;
    video-curation-search) echo "$dir/src:$ROOT/mcp-servers/media-processing/src" ;;
  esac
}

ensure_env() {
  local service=$1 dir env stamp want
  dir=$(service_dir "$service")
  env="$OUT/envs/$service"
  stamp="$env/.fuzz-stamp"
  want=$(cat "$dir/uv.lock" "$dir/pyproject.toml" "$LIB/requirements-atheris.txt" | sha256sum | cut -c1-16)
  if [ -x "$env/bin/python" ] && [ "$(cat "$stamp" 2>/dev/null)" = "$want" ]; then return 0; fi
  echo "fuzz.sh: creating the fuzz environment for $service (first run only)" >&2
  UV_PROJECT_ENVIRONMENT="$env" uv sync --quiet --project "$dir" --frozen --group dev --python 3.12
  uv pip install --quiet --python "$env/bin/python" --require-hashes --requirement "$LIB/requirements-atheris.txt"
  echo "$want" > "$stamp"
}

python_for() { echo "$OUT/envs/$1/bin/python"; }

harness_env() {
  local service=$1 dir
  dir=$(service_dir "$service")
  echo "PYTHONPATH=$LIB:$(service_pythonpath "$dir")"
}

cmd_list() {
  local service f
  for service in "${SERVICES[@]}"; do
    for f in "$ROOT/mcp-servers/$service"/tests/fuzz/fuzz_*.py; do
      [ -e "$f" ] || continue
      f=$(basename "$f" .py)
      echo "$service ${f#fuzz_}"
    done
  done
}

cmd_run() {
  local service=$1 target=$2 seconds=${3:-300} workers=${4:-1} dir harness seeds work findings
  shift $(( $# < 4 ? $# : 4 ))
  pgrep -f '[i]mf-bench' >/dev/null && die "an imf-bench run is active; not fuzzing now"
  dir=$(service_dir "$service")
  harness="$dir/tests/fuzz/fuzz_${target}.py"
  [ -f "$harness" ] || die "no harness $harness"
  ensure_env "$service"
  seeds="$dir/tests/fuzz/corpus/$target"
  work="$OUT/work/$service/$target"
  findings="$OUT/findings/$service/$target"
  mkdir -p "$seeds" "$work" "$findings"
  [ "$workers" -gt 8 ] && workers=8
  local parallel=()
  [ "$workers" -gt 1 ] && parallel=(-fork="$workers" -ignore_crashes=1 -ignore_timeouts=1 -ignore_ooms=1)
  (cd "$dir" && env FUZZ_FINDINGS="$findings" "$(harness_env "$service")" \
    taskset -c 0-7 "$(python_for "$service")" "$harness" "$work" "$seeds" \
    -max_total_time="$seconds" -timeout=10 -rss_limit_mb=3072 -artifact_prefix="$findings/" \
    ${parallel[@]+"${parallel[@]}"} "$@")
}

cmd_replay() {
  local only=${1:-} service target dir
  while read -r service target; do
    [ -n "$only" ] && [ "$service" != "$only" ] && continue
    ensure_env "$service"
    dir=$(service_dir "$service")
    echo "fuzz.sh: replay $service $target" >&2
    (
      cd "$dir" || exit 1
      env FUZZ_FINDINGS="$OUT/findings/$service/$target" "$(harness_env "$service")" \
        taskset -c 0-7 "$(python_for "$service")" "tests/fuzz/fuzz_${target}.py" -runs=0 "tests/fuzz/corpus/$target"
    ) 2>&1 | grep -E 'NEW FINDING|Done|DONE' || true
  done < <(cmd_list)
}

case "${1:-}" in
  list) cmd_list ;;
  run) shift; [ $# -ge 2 ] || die "usage: fuzz.sh run <service> <target> [seconds] [workers]"; cmd_run "$@" ;;
  replay) shift; cmd_replay "$@" ;;
  *) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
