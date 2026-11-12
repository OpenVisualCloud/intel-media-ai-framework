#!/usr/bin/env bash
# Runs one of the hooks' Node.js tools (pinned by .github/linters/node/package-lock.json) on the tools
# environment's Node.js, installing both first if needed. Arguments after the tool name are passed to it
# unchanged.
#
# Usage: run-node-tool.sh <markdownlint|oxlint|prettier> [arguments...]
set -euo pipefail

# shellcheck source=../lib/tools.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/tools.sh"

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

lock_tools
ensure_node_tools
unlock_tools

# The .bin launchers start with `#!/usr/bin/env node`, so the tools Node.js goes first on PATH.
PATH="$(tools_node_dir)/bin:$PATH" exec "$NODE_TOOLS_DIR/node_modules/.bin/$tool" "$@"
