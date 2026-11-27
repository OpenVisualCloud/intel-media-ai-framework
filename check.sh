#!/usr/bin/env bash
# Runs the repository's pre-commit checks without committing, installing everything they need on first use.
#
# The checks and their tools are declared in .pre-commit-config.yaml and configured in .github/linters/. The
# first run installs uv, a Python 3.12 tools environment (pre-commit, pyright, pylint, Node.js, and the ruff
# and shellcheck that editors use), markdownlint-cli, oxlint, prettier, trivy, hadolint and the hook
# environments under .tools/ and ~/.cache/pre-commit, and installs the git pre-commit hook; later runs reuse
# them. Only bash, git, curl or wget, tar and network access are needed (proxy variables are honoured).
#
# By default the files changed relative to the merge base with origin/main are checked: committed, staged,
# unstaged and untracked alike.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./check.sh [options]

Which files to check (default: everything changed since the merge base with origin/main,
including uncommitted and untracked files):
  --all                 every file in the repository
  --dir PATH            all files under PATH, recursively (relative to the repository root)
  --staged              only what `git commit` would check (the staged files)
  --base REF            compare against REF instead of origin/main
  --from-ref REF        files changed between REF and --to-ref (used by CI)
  --to-ref REF          end of the --from-ref range (default: HEAD)
  --files FILE...       exactly these files (must be the last option)

  --coverity            run the Coverity static analysis check
  --test                run the mcp-servers test suites (host tests in parallel, Docker integration serially)
                        and the offline self-tests of the tests/ harness

Other options:
  --hook ID             run only the hook with this id (e.g. pylint, pyright, ruff-format, trivy)
  --install-only        install the tools and the git hook, then stop
  --no-git-hook         do not install the git pre-commit hook
  -h, --help            show this help

The git hook is installed automatically unless CI is set or --no-git-hook is given. Ruff only reports
lint and formatting issues. Hooks that fix files (prettier) leave their changes for you to review.
EOF
}

mode=changed
directory=
base_ref=origin/main
from_ref=
to_ref=HEAD
hook=
install_only=false
git_hook=true
[ -n "${CI:-}" ] && git_hook=false
files=()

while [ "$#" -gt 0 ]; do
  case "$1" in
    --coverity) mode=coverity ;;
    --test) mode=tests ;;
    --all) mode=all ;;
    --dir) mode=dir; directory=${2:?--dir needs a folder}; shift ;;
    --staged) mode=staged ;;
    --base) base_ref=${2:?--base needs a ref}; shift ;;
    --from-ref) mode=range; from_ref=${2:?--from-ref needs a ref}; shift ;;
    --to-ref) to_ref=${2:?--to-ref needs a ref}; shift ;;
    --files) mode=files; shift; files=("$@"); break ;;
    --hook) hook=${2:?--hook needs a hook id}; shift ;;
    --install-only) install_only=true ;;
    --no-git-hook) git_hook=false ;;
    -h | --help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

cd -P "$(git rev-parse --show-toplevel)"

if [ "$mode" = coverity ]; then
  rm -rf .coverity/*
  coverity capture --dir .coverity/build --project-dir . --disable-build-command-inference
  cov-analyze --dir .coverity/build/ --security --enable-default --webapp-security --enable-audit-checkers
  cov-format-errors --dir .coverity/build/ --html-output .coverity/report
  exit 0
fi

# shellcheck source=.github/linters/lib/tools.sh
source .github/linters/lib/tools.sh

if [ "$mode" = dir ]; then
  directory=$(cd -- "$directory" && pwd -P) || die "--dir needs an existing folder"
  case "$directory/" in
    "$PWD/"*) ;;
    *) die "--dir must be inside the repository" ;;
  esac
fi

check_uv_pin

# The tests run in each project's lint environment (.tools/envs/<project>): its locked runtime and dev
# dependencies, pytest-xdist included, so only uv and those environments are installed, not the linters.
# Every suite always runs, so one run reports every failure.
if [ "$mode" = tests ]; then
  lock_tools
  ensure_project_env "$ROOT/mcp-servers/media-processing"
  ensure_project_env "$ROOT/mcp-servers/video-curation-search"
  ensure_project_env "$ROOT/mcp-servers/media-curation"
  ensure_project_env "$ROOT/tests"
  ensure_yq
  unlock_tools
  # The lock tests of video-curation-search and media-curation run the pinned uv from PATH, and skip when
  # they find none.
  PATH="$(dirname "$UV"):$PATH"

  # run_tests <project directory> <default workers> [pytest arguments...]: the project's suite, from its
  # repository-relative directory.
  # Past ~16 workers start-up costs more than it saves.
  run_tests() {
    local project=$1 workers=${TEST_WORKERS:-$2}
    shift 2
    log "$project: pytest${*:+ $*}"
    # shellcheck disable=SC2086 # $workers is a pytest-xdist option list.
    (cd "$project" && "$(project_env_dir "$project")/bin/python" -m pytest "$@" -n $workers)
  }
  status=0
  # media-processing's host-side layers and its lock and manifest checks; integration and fault need the
  # built image. Its tests also run the Makefile's own targets, so make is needed either way.
  make_args=(PYTHON="$(project_env_dir media-processing)/bin/python" UV="$UV")
  [ -z "${TEST_WORKERS:-}" ] || make_args+=(PYTEST_WORKERS="$TEST_WORKERS")
  log "media-processing: make check-fast"
  make -C mcp-servers/media-processing check-fast "${make_args[@]}" || status=1
  run_tests mcp-servers/video-curation-search "auto --maxprocesses=16" tests/unit tests/contract || status=1
  # Concurrent pgvector containers can collide while rootless Docker assigns their host ports. Keep this
  # container-backed suite serial; the unit and contract suites above still use xdist.
  run_tests mcp-servers/video-curation-search 0 tests/integration || status=1
  run_tests mcp-servers/media-curation "auto --maxprocesses=16" tests/unit tests/contract || status=1
  # As above, concurrent integration workers can collide while rootless Docker assigns PostgreSQL host ports.
  run_tests mcp-servers/media-curation 0 tests/integration || status=1
  # The tests/ harness's own offline self-tests; its scenarios need an installed stack and are not run here.
  run_tests tests "auto --maxprocesses=16" selftests || status=1
  # The installer's kept options and the compose file the patched toolkit generates from them (bash, git, yq).
  log "installer: plugins/tests/test-installer-options.sh"
  PATH="$BIN_DIR:$PATH" bash plugins/tests/test-installer-options.sh || status=1
  # Florence-2's /metrics text (standard library only; the server's model is not loaded).
  log "florence2: unittest"
  python3 -I -m unittest discover -s plugins/florence2/tests -t plugins/florence2 || status=1
  exit "$status"
fi

check_hook_pins
lock_tools
ensure_tools_venv
ensure_trivy
ensure_hadolint
ensure_node_tools
while read -r project; do
  ensure_project_env "$project"
done < <(uv_projects)
unlock_tools

pre_commit=("$TOOLS_VENV/bin/pre-commit")
want=$(digest "$ROOT/.pre-commit-config.yaml" "$UV_VERSION")
if ! stamp_matches pre-commit-hooks "$want"; then
  log "installing the pre-commit hook environments"
  "${pre_commit[@]}" install-hooks
  stamp_write pre-commit-hooks "$want"
fi
if [ "$git_hook" = true ]; then
  "${pre_commit[@]}" install >/dev/null
fi
if [ "$install_only" = true ]; then
  log "tools are installed; run ./check.sh to check your changes"
  exit 0
fi

run_args=()
[ -n "$hook" ] && run_args+=("$hook")
if [ -n "${CI:-}" ]; then
  run_args+=(--show-diff-on-failure --color=always)
fi

case "$mode" in
  all) run_args+=(--all-files) ;;
  dir)
    mapfile -d '' -t files < <(
      git -C "$directory" ls-files -z --full-name --cached --others --exclude-standard -- . | sort -zu
    )
    if [ "${#files[@]}" -eq 0 ]; then
      log "no files to check in $directory"
      exit 0
    fi
    log "checking ${#files[@]} file(s) in $directory"
    run_args+=(--files "${files[@]}")
    ;;
  staged) ;;
  range) run_args+=(--from-ref "$from_ref" --to-ref "$to_ref") ;;
  files) run_args+=(--files "${files[@]}") ;;
  changed)
    if ! merge_base=$(git merge-base "$base_ref" HEAD 2>/dev/null); then
      die "cannot find the merge base of $base_ref and HEAD; fetch it, or use --base, --all or --staged"
    fi
    mapfile -t changed < <(
      {
        git diff --name-only --diff-filter=d "$merge_base"
        git ls-files --others --exclude-standard
      } | sort -u
    )
    if [ "${#changed[@]}" -eq 0 ]; then
      log "no files changed since $base_ref; use --all to check everything"
      exit 0
    fi
    log "checking ${#changed[@]} file(s) changed since $base_ref"
    run_args+=(--files "${changed[@]}")
    ;;
esac

exec "${pre_commit[@]}" run "${run_args[@]}"
