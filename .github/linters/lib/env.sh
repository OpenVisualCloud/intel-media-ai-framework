# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# shellcheck shell=bash
# Read-only runtime helpers shared by ./check.sh (.github/linters/lib/tools.sh) and the pre-commit / editor
# wrappers in .github/linters/bin/. Source it, do not execute it.
#
# Everything here is strictly read-only: no downloads, no installs and no locks. Tool deployment lives
# exclusively in ./check.sh (via .github/linters/lib/tools.sh).

ROOT=$(git rev-parse --show-toplevel)
# shellcheck disable=SC2034 # Used by sourcing scripts (tools.sh, run-trivy.sh).
LINTERS_DIR="$ROOT/.github/linters"
TOOLS_DIR="${CHECK_TOOLS_DIR:-$ROOT/.tools}"
# shellcheck disable=SC2034 # Used by sourcing scripts (tools.sh, run-trivy.sh).
BIN_DIR="$TOOLS_DIR/bin"
TOOLS_VENV="$TOOLS_DIR/venv"
# shellcheck disable=SC2034 # Used by sourcing scripts (tools.sh, run-node-tool.sh).
NODE_TOOLS_DIR="$TOOLS_DIR/node"
PYTHON_VERSION=3.12

log() { echo "[check] $*" >&2; }

die() {
  if [ -n "${CI:-}" ]; then
    echo "::error::$*" >&2
  else
    echo "[check] error: $*" >&2
  fi
  exit 2
}

require_executable() {
  local path=$1 label=$2
  [ -x "$path" ] || die "$label is not installed (${path#"$ROOT"/}); run ./check.sh --install-only"
}

require_file() {
  local path=$1 label=$2
  [ -f "$path" ] || die "$label is not installed (${path#"$ROOT"/}); run ./check.sh --install-only"
}

# Node.js comes from the nodejs-wheel-binaries wheel in the tools environment (pulled in by pyright[nodejs]).
# Unlike the nodejs.org build that pre-commit's node hooks download, it needs no libatomic, which the CI runner
# image lacks.
tools_node_dir() { echo "$TOOLS_VENV/lib/python$PYTHON_VERSION/site-packages/nodejs_wheel"; }
tools_node() { "$(tools_node_dir)/bin/node" "$@"; }

# The lint environment of one uv project lives in .tools/envs/<project>, never in the project's own .venv,
# which stays the developer's.
project_env_dir() { echo "$TOOLS_DIR/envs/$(basename "$1")"; }

# The uv project that owns a path (repository-relative, or absolute inside the repository), or nothing when
# the path belongs to none.
owning_project() {
  local dir
  dir=$(dirname "${1#"$ROOT"/}")
  while [ "$dir" != "." ] && [ "$dir" != "/" ]; do
    if [ -f "$ROOT/$dir/pyproject.toml" ] && [ -f "$ROOT/$dir/uv.lock" ]; then
      echo "$ROOT/$dir"
      return 0
    fi
    dir=$(dirname "$dir")
  done
}

# The TypeScript project that owns a path: the nearest directory holding both package.json and
# tsconfig.json, or nothing when the path belongs to none.
owning_ts_project() {
  local dir
  dir=$(dirname "${1#"$ROOT"/}")
  while [ "$dir" != "." ] && [ "$dir" != "/" ]; do
    if [ -f "$ROOT/$dir/package.json" ] && [ -f "$ROOT/$dir/tsconfig.json" ]; then
      echo "$ROOT/$dir"
      return 0
    fi
    dir=$(dirname "$dir")
  done
}
