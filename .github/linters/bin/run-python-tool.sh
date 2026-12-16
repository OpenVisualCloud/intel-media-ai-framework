#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Runs pylint or pyright on the given Python files, inside the lint environment of the uv project that owns
# each file, so imports resolve against that project's locked dependencies (the projects pin different `mcp`
# releases and cannot share one environment). Files outside every uv project use the tools environment.
#
# Read-only runner: relies on .tools/ already deployed by ./check.sh (no installs and no locks).
#
# Usage:
#   run-python-tool.sh <pylint|pyright> [tool arguments...] -- <file>...
#       What the pre-commit hooks in .pre-commit-config.yaml call: their args, `--`, then the file names.
#   run-python-tool.sh pylint [pylint arguments...]
#       Editor mode, used by the VS Code pylint extension (`pylint.path` in .vscode/settings.json): the
#       arguments go to pylint unchanged, standard input included, and the last argument, when it is a file,
#       picks the environment.
#
# Test code (anything under a tests/ directory, and conftest.py) is linted with TEST_DISABLE added, in both
# modes, so the hook and the editor agree.
set -euo pipefail

# shellcheck source=../lib/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/env.sh"

# pytest injects fixtures by parameter name and tests reach into private helpers on purpose.
TEST_DISABLE=--disable=redefined-outer-name,protected-access,unused-argument,too-many-arguments,too-many-positional-arguments

is_test_file() {
  case "/${1#"$ROOT"/}" in
    # tests/src/ is the tests/ harness library: shipped-quality code, linted with the full rule set.
    /tests/src/*) return 1 ;;
    */tests/* | */conftest.py) return 0 ;;
    *) return 1 ;;
  esac
}

# The interpreter of the lint environment for a project directory, or of the tools environment for "-".
env_python() {
  if [ "$1" = "-" ]; then
    echo "$TOOLS_VENV/bin/python"
  else
    echo "$(project_env_dir "$1")/bin/python"
  fi
}

env_label() {
  if [ "$1" = "-" ]; then
    echo "tools Python environment"
  else
    echo "lint environment for ${1#"$ROOT"/}"
  fi
}

if [ "$#" -lt 1 ]; then
  echo "usage: $0 <pylint|pyright> [tool arguments...] -- <file>..." >&2
  exit 2
fi
tool=$1
shift
case "$tool" in
  pylint | pyright) ;;
  *) die "unsupported tool '$tool' (expected pylint or pyright)" ;;
esac

separator=false
for arg in "$@"; do
  if [ "$arg" = "--" ]; then
    separator=true
    break
  fi
done

if [ "$separator" = false ]; then
  [ "$tool" = pylint ] || die "editor mode supports pylint only"
  target="${*: -1}"
  project=-
  extra=()
  if [ "$#" -gt 0 ] && [ -f "$target" ]; then
    project=$(owning_project "$target")
    project=${project:--}
    if is_test_file "$target"; then extra+=("$TEST_DISABLE"); fi
  fi
  python=$(env_python "$project")
  require_executable "$python" "$(env_label "$project")"
  exec "$python" -m pylint "${extra[@]}" "$@"
fi

tool_args=()
while [ "$1" != "--" ]; do
  tool_args+=("$1")
  shift
done
shift
[ "$#" -gt 0 ] || exit 0

# Group the files by owning project ("-" for none) and, for pylint, by whether they are test code.
declare -A groups=()
for file in "$@"; do
  project=$(owning_project "$file")
  kind=src
  if [ "$tool" = pylint ] && is_test_file "$file"; then kind=tests; fi
  groups["${project:--}|$kind"]+="$file"$'\n'
done

if [ "$tool" = pyright ]; then
  require_executable "$TOOLS_VENV/bin/pyright" "pyright"
fi
for key in "${!groups[@]}"; do
  project=${key%|*}
  require_executable "$(env_python "$project")" "$(env_label "$project")"
done

# The groups are independent, so they run concurrently, each on its share of the CPUs (pylint --jobs, pyright
# --threads; pylint's own jobs=0 would start one process per CPU in every group). Each group's output is
# buffered and printed whole, in a fixed order, so the log reads as if they had run one after another.
mapfile -t keys < <(printf '%s\n' "${!groups[@]}" | sort)
cpus=$(nproc 2>/dev/null || echo 1)
share=$((cpus / ${#keys[@]}))
[ "$share" -ge 1 ] || share=1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

pids=()
for index in "${!keys[@]}"; do
  key=${keys[$index]}
  project=${key%|*}
  kind=${key#*|}
  mapfile -t files < <(printf '%s' "${groups[$key]}")
  python=$(env_python "$project")
  label="(no uv project)"
  [ "$project" = "-" ] || label=${project#"$ROOT"/}
  {
    echo "== $tool: $label, $kind (${#files[@]} files)"
    case "$tool" in
      pylint)
        extra=()
        if [ "$kind" = tests ]; then extra+=("$TEST_DISABLE"); fi
        "$python" -m pylint "${tool_args[@]}" --jobs="$share" "${extra[@]}" "${files[@]}"
        ;;
      pyright)
        "$TOOLS_VENV/bin/pyright" --pythonpath "$python" --threads "$share" "${tool_args[@]}" "${files[@]}"
        ;;
    esac
  } >"$work/$index.log" 2>&1 &
  pids+=("$!")
done

status=0
for index in "${!keys[@]}"; do
  wait "${pids[$index]}" || status=1
  cat "$work/$index.log"
done
exit "$status"
