#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Type-checks the TypeScript projects that own the given files: for each, `tsc -b` with the project's own
# TypeScript and type packages, run from its node_modules. A project is the nearest directory holding both
# package.json and tsconfig.json; files outside every project are skipped, since tsc has no configuration to
# check them with.
#
# Read-only runner: relies on .tools/ and project node_modules already deployed by ./check.sh (no installs and
# no locks).
#
# tsc checks a whole project, not single files, so every project a change touches is checked in full.
#
# Usage: run-tsc.sh <file>...
set -euo pipefail

# shellcheck source=../lib/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/env.sh"

declare -A projects=()
for file in "$@"; do
  project=$(owning_ts_project "$file")
  if [ -n "$project" ]; then projects["$project"]=1; fi
done
[ "${#projects[@]}" -gt 0 ] || exit 0

require_executable "$(tools_node_dir)/bin/node" "tools Node.js"
for project in "${!projects[@]}"; do
  require_file "$project/node_modules/typescript/bin/tsc" "TypeScript dependencies for ${project#"$ROOT"/}"
done

status=0
for project in "${!projects[@]}"; do
  echo "== tsc -b: ${project#"$ROOT"/}"
  (cd "$project" && tools_node node_modules/typescript/bin/tsc -b --pretty false) || status=1
done
exit "$status"
