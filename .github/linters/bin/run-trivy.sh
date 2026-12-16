#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Runs a trivy filesystem scan of the whole repository with .github/linters/trivy.yaml and .trivyignore.
# Extra arguments are passed to `trivy fs`.
#
# Read-only runner: relies on .tools/ already deployed by ./check.sh (no installs and no locks).
set -euo pipefail

# shellcheck source=../lib/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/env.sh"

require_executable "$BIN_DIR/trivy" "trivy"

exec "$BIN_DIR/trivy" fs \
  --config "$LINTERS_DIR/trivy.yaml" \
  --ignorefile "$LINTERS_DIR/.trivyignore" \
  --cache-dir "$TOOLS_DIR/cache/trivy" \
  --config-check "$LINTERS_DIR/policies" \
  "$@" \
  "$ROOT"
