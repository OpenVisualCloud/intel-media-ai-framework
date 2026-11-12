#!/usr/bin/env bash
# Runs a trivy filesystem scan of the whole repository with .github/linters/trivy.yaml and .trivyignore,
# installing the pinned trivy first if needed. Extra arguments are passed to `trivy fs`.
set -euo pipefail

# shellcheck source=../lib/tools.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/tools.sh"

lock_tools
ensure_trivy
unlock_tools

exec "$BIN_DIR/trivy" fs \
  --config "$LINTERS_DIR/trivy.yaml" \
  --ignorefile "$LINTERS_DIR/.trivyignore" \
  --cache-dir "$TOOLS_DIR/cache/trivy" \
  "$@" \
  "$ROOT"
