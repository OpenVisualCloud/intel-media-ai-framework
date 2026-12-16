#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Runs one of the hooks' Node.js tools (pinned by .github/linters/node/package-lock.json) on the tools
# environment's Node.js. Arguments after the tool name are passed to it unchanged.
#
# Read-only runner: relies on .tools/ already deployed by ./check.sh (no installs and no locks).
#
# Usage: run-node-tool.sh <markdownlint|oxlint|prettier> [arguments...]
set -euo pipefail

# shellcheck source=../lib/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/env.sh"

if [ "$#" -lt 1 ]; then
  echo "usage: $0 <markdownlint|oxlint|prettier> [arguments...]" >&2
  exit 2
fi
tool=$1
shift
case "$tool" in
  markdownlint | oxlint | prettier) ;;
  *) die "unsupported tool '$tool' (expected markdownlint, oxlint or prettier)" ;;
esac

require_executable "$(tools_node_dir)/bin/node" "tools Node.js"
require_executable "$NODE_TOOLS_DIR/node_modules/.bin/$tool" "$tool"

# The .bin launchers start with `#!/usr/bin/env node`, so the tools Node.js goes first on PATH.
PATH="$(tools_node_dir)/bin:$PATH" exec "$NODE_TOOLS_DIR/node_modules/.bin/$tool" "$@"
