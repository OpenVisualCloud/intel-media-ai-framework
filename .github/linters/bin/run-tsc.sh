#!/usr/bin/env bash
# Type-checks the TypeScript projects that own the given files: for each, `tsc -b` with the project's own
# TypeScript and type packages, run from its node_modules (installed from its package-lock.json when
# missing). A project is the nearest directory holding both package.json and tsconfig.json; files outside
# every project are skipped, since tsc has no configuration to check them with.
#
# tsc checks a whole project, not single files, so every project a change touches is checked in full.
#
# Usage: run-tsc.sh <file>...
set -euo pipefail

# shellcheck source=../lib/tools.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/tools.sh"

declare -A projects=()
for file in "$@"; do
  project=$(owning_ts_project "$file")
  if [ -n "$project" ]; then projects["$project"]=1; fi
done
[ "${#projects[@]}" -gt 0 ] || exit 0

lock_tools
for project in "${!projects[@]}"; do
  ensure_ts_project_modules "$project"
done
unlock_tools

status=0
for project in "${!projects[@]}"; do
  echo "== tsc -b: ${project#"$ROOT"/}"
  (cd "$project" && tools_node node_modules/typescript/bin/tsc -b --pretty false) || status=1
done
exit "$status"
