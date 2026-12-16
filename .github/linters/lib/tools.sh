# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# shellcheck shell=bash
# Deployment and bootstrap library for ./check.sh. Source it, do not execute it.
#
# Everything the checks need is installed under .tools/ (git-ignored) from pinned, checksum-verified inputs, so
# a fresh clone needs only bash, git, curl or wget, tar and network access (proxy variables are honoured).
# Each ensure_* step is idempotent: it records a digest of its inputs in a stamp file and does nothing while the
# digest is unchanged. The deploy_* entrypoints check all stamps lock-free first and acquire a scoped,
# bounded-timeout lock on .tools/.lock only when an installation or update is actually needed.
#
# The pre-commit and editor wrappers in .github/linters/bin/ source lib/env.sh instead and rely strictly on
# what ./check.sh has deployed (no installs and no locks).

# shellcheck source=env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

STAMP_DIR="$TOOLS_DIR/stamps"

# uv is pinned once, in the media-processing bootstrap requirements file, which developers install from and
# Dependabot bumps. Its version and wheel hashes are read from there; each project's [tool.uv]
# required-version is only a floor, which check_uv_pin holds the pin to.
UV_REQUIREMENT="$ROOT/mcp-servers/media-processing/.github/bootstrap/requirements-uv.txt"
UV_VERSION=$(sed -n 's/^uv==\([^ ;]*\).*/\1/p' "$UV_REQUIREMENT" 2>/dev/null)

# hadolint for editors (the hook itself runs the hadolint-py pre-commit hook of the same version).
HADOLINT_VERSION=2.15.1
declare -A HADOLINT_SHA256=(
  [x86_64]=c7187db94eeeeca956519a6af171adc31453941a1e777961f6e680f697c8c507
  [aarch64]=f6198ef8090f404dbb771abfee086eb8c48ac177f30da7fd3510aca35b344b5d
)
# yq for the installer's option tests (plugins/tests/test-installer-options.sh); the same release installation.sh
# installs (its YQ_VERSION).
YQ_VERSION=4.44.1
declare -A YQ_SHA256=(
  [x86_64]=6dc2d0cd4e0caca5aeffd0d784a48263591080e4a0895abe69f3a76eb50d1ba3
  [aarch64]=8c12fcc10e14774ca6624cc282f092a526568b036fe1192258c3aecbad56d063
)
# docker-compose for the installer's option tests, which render the toolkit services installation.sh deploys. Pinned
# here so the test does not depend on the Compose plugin a host or CI runner happens to have (or lack).
COMPOSE_VERSION=5.1.0
declare -A COMPOSE_SHA256=(
  [x86_64]=5633cb21e06a7c88c7ca48a9334d3d0f7f892e9605ae9e9a45f9a095d4ffceb8
  [aarch64]=da671ae15b4d7c68c38b572a2e9ceba89f09657d2682c2d2e34ad6db828e7442
)
TRIVY_VERSION=0.76.2
declare -A TRIVY_SHA256=(
  [x86_64]=bc0fc726e017b8927a62b2d3531d7a84ee01769daf5c99ed866dced54089fdbf
  [aarch64]=ab9d51f86e6a5fb936f605faff6b593ac51bc378fff4d3e8b9d58358b9c367c3
)

need() {
  command -v "$1" >/dev/null 2>&1 || die "'$1' is required but was not found on PATH"
}

machine_arch() {
  case "$(uname -m)" in
    x86_64 | amd64) echo x86_64 ;;
    aarch64 | arm64) echo aarch64 ;;
    *) die "unsupported architecture $(uname -m); install uv $UV_VERSION, trivy $TRIVY_VERSION and hadolint $HADOLINT_VERSION manually" ;;
  esac
}

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$@" | cut -d' ' -f1
  else
    shasum -a 256 "$@" | cut -d' ' -f1
  fi
}

# A digest over the given strings and the contents of the given files, used as a stamp value.
digest() {
  local item
  for item in "$@"; do
    if [ -f "$item" ]; then
      printf '%s %s\n' "$item" "$(sha256_of "$item")"
    else
      printf '%s\n' "$item"
    fi
  done | sha256_of -
}

stamp_matches() { [ -f "$STAMP_DIR/$1" ] && [ "$(cat "$STAMP_DIR/$1")" = "$2" ]; }

stamp_write() {
  local tmp
  mkdir -p "$STAMP_DIR"
  tmp=$(mktemp "$STAMP_DIR/.$1.XXXXXX")
  printf '%s' "$2" >"$tmp"
  mv -f "$tmp" "$STAMP_DIR/$1"
}

download() {
  local url=$1 dest=$2 timeout=${CHECK_DOWNLOAD_TIMEOUT:-300}
  log "downloading $url"
  if command -v curl >/dev/null 2>&1; then
    curl --fail --silent --show-error --location --retry 3 --connect-timeout 30 --max-time "$timeout" \
      --output "$dest" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget --quiet --tries=3 --timeout="$timeout" --output-document="$dest" "$url"
  else
    die "curl or wget is required to download $url"
  fi
}

# Downloads a release asset into a new temporary directory, as `download`, refusing it unless it matches the
# pinned digest. Prints the directory's path.
fetch_verified() {
  local url=$1 expected=$2 work actual
  work=$(mktemp -d "${TMPDIR:-/tmp}/check-tools.XXXXXX")
  download "$url" "$work/download"
  actual=$(sha256_of "$work/download")
  if [ "$actual" != "$expected" ]; then
    rm -rf "$work"
    die "checksum mismatch for $url: expected $expected, got $actual"
  fi
  echo "$work"
}

# As fetch_verified, for a .tar.gz, which is unpacked into the printed directory.
fetch_verified_tarball() {
  local work
  need tar
  work=$(fetch_verified "$1" "$2")
  tar -xzf "$work/download" -C "$work"
  echo "$work"
}

# Serialises installation across concurrent ./check.sh processes when tools are missing or stale.
# Uses a subshell with FD 9 so the lock is always released and FD 9 is never inherited by subsequent
# processes (pre-commit, pytest, linters).
with_tools_lock() {
  local lock_file="$TOOLS_DIR/.lock" timeout=${CHECK_LOCK_TIMEOUT:-300}
  mkdir -p "$TOOLS_DIR"
  if ! command -v flock >/dev/null 2>&1; then
    "$@"
    return
  fi
  (
    if ! flock -n 9; then
      log "waiting up to ${timeout}s for another ./check.sh installation (lock: ${lock_file#"$ROOT"/})"
      flock -w "$timeout" 9 \
        || die "timed out after ${timeout}s waiting for ${lock_file#"$ROOT"/}; another ./check.sh may be stuck"
    fi
    "$@"
  ) 9>"$lock_file"
}

check_uv_pin() {
  local pyproject floor
  [ -n "$UV_VERSION" ] || die "no uv==<version> pin in ${UV_REQUIREMENT#"$ROOT"/}"
  for pyproject in "$ROOT"/mcp-servers/*/pyproject.toml "$ROOT/tests/pyproject.toml"; do
    [ -f "$pyproject" ] || continue
    floor=$(sed -n 's/^required-version *= *">=\([^",]*\)".*/\1/p' "$pyproject")
    if [ -n "$floor" ] && [ "$(printf '%s\n%s\n' "$floor" "$UV_VERSION" | sort -V | head -1)" != "$floor" ]; then
      die "${UV_REQUIREMENT#"$ROOT"/} pins uv $UV_VERSION, below the >=$floor that ${pyproject#"$ROOT"/} requires"
    fi
  done
  return 0
}

# The tools venv carries the same ruff and shellcheck as the pre-commit hooks, for editors
# (.vscode/settings.json), and tools.sh pins the hadolint binary they use; they must not drift apart. Dependabot
# bumps the hook revisions (the pre-commit ecosystem), so in CI a difference fails the run with the pin to update;
# locally it is a warning.
check_hook_pins() {
  local config="$ROOT/.pre-commit-config.yaml" requirement repo pinned rev drift=0
  for requirement in ruff:astral-sh/ruff-pre-commit shellcheck-py:shellcheck-py/shellcheck-py; do
    repo=${requirement#*:}
    pinned=$(sed -n "s/^${requirement%%:*}==\([^ ]*\).*/\1/p" "$LINTERS_DIR/requirements-tools.in")
    rev=$(grep -A1 "repo: https://github.com/$repo\$" "$config" | sed -n 's/^ *rev: *v\{0,1\}//p')
    if [ -n "$rev" ] && [ "$rev" != "$pinned" ]; then
      log "pin drift: .pre-commit-config.yaml runs $repo $rev, but .github/linters/requirements-tools.in pins" \
        "${requirement%%:*}==$pinned; set it to $rev and recompile requirements-tools.txt (see the file's header)"
      drift=1
    fi
  done
  rev=$(grep -A1 'repo: https://github.com/AleksaC/hadolint-py$' "$config" | sed -n 's/^ *rev: *v\{0,1\}//p')
  if [ -n "$rev" ] && [ "$rev" != "$HADOLINT_VERSION" ]; then
    log "pin drift: .pre-commit-config.yaml runs hadolint $rev, but .github/linters/lib/tools.sh pins" \
      "HADOLINT_VERSION=$HADOLINT_VERSION; update it and HADOLINT_SHA256 from the release's asset digests"
    drift=1
  fi
  if [ "$drift" -ne 0 ] && [ -n "${CI:-}" ]; then
    die "the editor tool pins differ from the pre-commit hook revisions (see above)"
  fi
  return 0
}

# Unpacks one member of a zip archive (a wheel) to a file, with whichever tool the host has.
unzip_member() {
  local archive=$1 member=$2 dest=$3
  if command -v unzip >/dev/null 2>&1; then
    unzip -p "$archive" "$member" >"$dest"
  elif command -v python3 >/dev/null 2>&1; then
    python3 -I -c 'import sys, zipfile; sys.stdout.buffer.write(zipfile.ZipFile(sys.argv[1]).read(sys.argv[2]))' \
      "$archive" "$member" >"$dest"
  else
    die "unzip or python3 is required to unpack the uv wheel"
  fi
}

# The URL of the PyPI wheel of uv UV_VERSION for this machine whose sha256 is one the bootstrap requirements
# file lists, as "<url> <sha256>". Read from PyPI's simple index, which carries each file's sha256.
pinned_uv_wheel() {
  local arch=$1 index line url sha
  index=$(mktemp "${TMPDIR:-/tmp}/check-uv-index.XXXXXX")
  download "https://pypi.org/simple/uv/" "$index"
  while read -r line; do
    url=${line%%#*}
    sha=${line##*#sha256=}
    if grep -q -- "--hash=sha256:$sha" "$UV_REQUIREMENT"; then
      rm -f "$index"
      echo "$url $sha"
      return 0
    fi
  done < <(grep -oE "https://[^\"]*/uv-${UV_VERSION//./\\.}-py3-none-manylinux[^\"#]*_${arch}\.whl#sha256=[0-9a-f]{64}" "$index")
  rm -f "$index"
  die "PyPI has no uv $UV_VERSION manylinux $arch wheel whose sha256 is listed in ${UV_REQUIREMENT#"$ROOT"/}"
}

# Sets UV to an already-installed uv binary of exactly UV_VERSION, or returns 1 if none is installed.
resolve_uv() {
  [ -n "$UV_VERSION" ] || die "no uv==<version> pin in ${UV_REQUIREMENT#"$ROOT"/}"
  if [ -x "$BIN_DIR/uv" ] && [ "$("$BIN_DIR/uv" --version 2>/dev/null | cut -d' ' -f2)" = "$UV_VERSION" ]; then
    UV="$BIN_DIR/uv"
  elif command -v uv >/dev/null 2>&1 && [ "$(uv --version 2>/dev/null | cut -d' ' -f2)" = "$UV_VERSION" ]; then
    UV=$(command -v uv)
  else
    return 1
  fi
  export UV
}

# Sets UV to a uv binary of exactly UV_VERSION: the one already installed when it matches, otherwise the
# binary from the pinned, hash-verified wheel.
ensure_uv() {
  local arch wheel url sha work
  if resolve_uv; then
    return 0
  fi
  arch=$(machine_arch)
  wheel=$(pinned_uv_wheel "$arch")
  url=${wheel% *}
  sha=${wheel#* }
  work=$(fetch_verified "$url" "$sha")
  mkdir -p "$BIN_DIR"
  unzip_member "$work/download" "uv-$UV_VERSION.data/scripts/uv" "$work/uv"
  install -m 0755 "$work/uv" "$BIN_DIR/uv"
  rm -rf "$work"
  UV="$BIN_DIR/uv"
  [ "$("$UV" --version | cut -d' ' -f2)" = "$UV_VERSION" ] || die "the uv $UV_VERSION wheel did not contain uv $UV_VERSION"
  export UV
  log "installed uv $UV_VERSION"
}

# The virtual environment that holds pre-commit, pyright and pylint (for files outside the uv projects). uv
# provisions a managed CPython $PYTHON_VERSION when the host has none, so python3-venv is not required.
tools_venv_digest() { digest "$UV_VERSION" "$PYTHON_VERSION" "$LINTERS_DIR/requirements-tools.txt"; }

tools_venv_ready() {
  [ -x "$TOOLS_VENV/bin/python" ] && stamp_matches tools-venv "$(tools_venv_digest)"
}

ensure_tools_venv() {
  local want
  ensure_uv
  want=$(tools_venv_digest)
  if [ -x "$TOOLS_VENV/bin/python" ] && stamp_matches tools-venv "$want"; then
    return 0
  fi
  log "creating the tools environment in ${TOOLS_VENV#"$ROOT"/}"
  "$UV" venv --quiet --clear --python "$PYTHON_VERSION" "$TOOLS_VENV"
  "$UV" pip install --quiet --python "$TOOLS_VENV/bin/python" --require-hashes \
    --requirement "$LINTERS_DIR/requirements-tools.txt"
  # The pyright wheel fetches the matching npm package on first use; do it now rather than inside a commit.
  "$TOOLS_VENV/bin/pyright" --version >/dev/null
  stamp_write tools-venv "$want"
}

trivy_digest() { digest "$TRIVY_VERSION"; }

trivy_ready() {
  [ -x "$BIN_DIR/trivy" ] && stamp_matches trivy "$(trivy_digest)"
}

ensure_trivy() {
  local arch work want
  want=$(trivy_digest)
  if [ -x "$BIN_DIR/trivy" ] && stamp_matches trivy "$want"; then
    return 0
  fi
  arch=$(machine_arch)
  local asset=64bit
  [ "$arch" = aarch64 ] && asset=ARM64
  work=$(fetch_verified_tarball \
    "https://github.com/aquasecurity/trivy/releases/download/v$TRIVY_VERSION/trivy_${TRIVY_VERSION}_Linux-$asset.tar.gz" \
    "${TRIVY_SHA256[$arch]}")
  mkdir -p "$BIN_DIR"
  install -m 0755 "$work/trivy" "$BIN_DIR/trivy"
  rm -rf "$work"
  stamp_write trivy "$want"
  log "installed trivy $TRIVY_VERSION"
}

hadolint_digest() { digest "$HADOLINT_VERSION"; }

hadolint_ready() {
  [ -x "$BIN_DIR/hadolint" ] && stamp_matches hadolint "$(hadolint_digest)"
}

ensure_hadolint() {
  local arch work want
  want=$(hadolint_digest)
  if [ -x "$BIN_DIR/hadolint" ] && stamp_matches hadolint "$want"; then
    return 0
  fi
  arch=$(machine_arch)
  local asset=$arch
  [ "$arch" = aarch64 ] && asset=arm64
  work=$(fetch_verified \
    "https://github.com/hadolint/hadolint/releases/download/v$HADOLINT_VERSION/hadolint-linux-$asset" \
    "${HADOLINT_SHA256[$arch]}")
  mkdir -p "$BIN_DIR"
  install -m 0755 "$work/download" "$BIN_DIR/hadolint"
  rm -rf "$work"
  stamp_write hadolint "$want"
  log "installed hadolint $HADOLINT_VERSION"
}

yq_digest() { digest "$YQ_VERSION"; }

yq_ready() {
  [ -x "$BIN_DIR/yq" ] && stamp_matches yq "$(yq_digest)"
}

ensure_yq() {
  local arch work want
  want=$(yq_digest)
  if [ -x "$BIN_DIR/yq" ] && stamp_matches yq "$want"; then
    return 0
  fi
  arch=$(machine_arch)
  local asset=amd64
  [ "$arch" = aarch64 ] && asset=arm64
  work=$(fetch_verified "https://github.com/mikefarah/yq/releases/download/v$YQ_VERSION/yq_linux_$asset" \
    "${YQ_SHA256[$arch]}")
  mkdir -p "$BIN_DIR"
  install -m 0755 "$work/download" "$BIN_DIR/yq"
  rm -rf "$work"
  stamp_write yq "$want"
  log "installed yq $YQ_VERSION"
}

compose_digest() { digest "$COMPOSE_VERSION"; }

compose_ready() {
  [ -x "$BIN_DIR/docker-compose" ] && stamp_matches docker-compose "$(compose_digest)"
}

ensure_compose() {
  local arch work want
  want=$(compose_digest)
  if compose_ready; then
    return 0
  fi
  arch=$(machine_arch)
  work=$(fetch_verified "https://github.com/docker/compose/releases/download/v$COMPOSE_VERSION/docker-compose-linux-$arch" \
    "${COMPOSE_SHA256[$arch]}")
  mkdir -p "$BIN_DIR"
  install -m 0755 "$work/download" "$BIN_DIR/docker-compose"
  rm -rf "$work"
  stamp_write docker-compose "$want"
  log "installed docker-compose $COMPOSE_VERSION"
}

# nodejs_wheel's bin/npm launcher is broken as shipped, so npm runs through npm-cli.js.
tools_npm() { tools_node "$(tools_node_dir)/lib/node_modules/npm/bin/npm-cli.js" "$@"; }

# The Node.js tools of the hooks (markdownlint-cli, oxlint, prettier), installed with `npm ci` from
# .github/linters/node/package-lock.json, which pins every package and its integrity hash.
node_tools_digest() {
  local source="$LINTERS_DIR/node"
  digest "$source/package.json" "$source/package-lock.json" "$(tools_node --version)"
}

node_tools_ready() {
  [ -x "$(tools_node_dir)/bin/node" ] \
    && [ -d "$NODE_TOOLS_DIR/node_modules" ] \
    && stamp_matches node-tools "$(node_tools_digest)"
}

ensure_node_tools() {
  local want source="$LINTERS_DIR/node"
  ensure_tools_venv
  want=$(node_tools_digest)
  if [ -d "$NODE_TOOLS_DIR/node_modules" ] && stamp_matches node-tools "$want"; then
    return 0
  fi
  log "installing the Node.js linters (markdownlint-cli, oxlint, prettier)"
  # .tools/markdownlint held markdownlint-cli alone before the Node.js tools shared one install.
  rm -rf "$NODE_TOOLS_DIR" "$TOOLS_DIR/markdownlint" "$STAMP_DIR/markdownlint"
  mkdir -p "$NODE_TOOLS_DIR"
  cp "$source/package.json" "$source/package-lock.json" "$NODE_TOOLS_DIR/"
  PATH="$(tools_node_dir)/bin:$PATH" tools_npm ci --prefix "$NODE_TOOLS_DIR" \
    --ignore-scripts --no-audit --no-fund --loglevel=error >&2
  stamp_write node-tools "$want"
}

# Every TypeScript project in the repository: a directory holding tsconfig.json, package.json and package-lock.json.
ts_projects() {
  git -C "$ROOT" ls-files -- '*tsconfig.json' | while read -r tsconfig; do
    local dir
    dir=$(dirname "$tsconfig")
    if [ -f "$ROOT/$dir/package.json" ] && [ -f "$ROOT/$dir/package-lock.json" ]; then
      echo "$ROOT/$dir"
    fi
  done
}

# A TypeScript project's own dependencies, so tsc type-checks with the project's TypeScript and types. An
# existing node_modules is the developer's and is used as it is; a missing one is installed with `npm ci` from
# the project's lock, which is what its README asks for anyway.
ts_project_modules_ready() { [ -f "$1/node_modules/typescript/bin/tsc" ]; }

ensure_ts_project_modules() {
  local project=$1
  if ts_project_modules_ready "$project"; then
    return 0
  fi
  [ -f "$project/package-lock.json" ] || die "${project#"$ROOT"/} has no package-lock.json to install its dependencies from"
  ensure_tools_venv
  log "installing the dependencies of ${project#"$ROOT"/} (npm ci, first run only)"
  PATH="$(tools_node_dir)/bin:$PATH" tools_npm ci --prefix "$project" \
    --ignore-scripts --no-audit --no-fund --loglevel=error >&2
  [ -f "$project/node_modules/typescript/bin/tsc" ] || die "${project#"$ROOT"/} does not depend on typescript"
}

# The lint environment of one uv project: its locked runtime and dev dependencies plus pylint, so pylint and
# pyright resolve imports exactly as the project's tests do.
project_env_digest() {
  local project=$1
  digest "$UV_VERSION" "$PYTHON_VERSION" "$project/uv.lock" "$project/pyproject.toml" \
    "$LINTERS_DIR/requirements-pylint.txt"
}

project_env_ready() {
  local project=$1 env
  env=$(project_env_dir "$project")
  [ -x "$env/bin/python" ] && stamp_matches "env-$(basename "$project")" "$(project_env_digest "$project")"
}

ensure_project_env() {
  local project=$1 env want
  env=$(project_env_dir "$project")
  ensure_uv
  want=$(project_env_digest "$project")
  if [ -x "$env/bin/python" ] && stamp_matches "env-$(basename "$project")" "$want"; then
    return 0
  fi
  log "creating the lint environment for ${project#"$ROOT"/} (first run only)"
  local groups=(--group dev)
  # An MCP server's fuzz harnesses (tests/fuzz) need its fuzz group, Atheris, which no export carries.
  if grep -q '^fuzz = \[' "$project/pyproject.toml"; then groups+=(--group fuzz); fi
  UV_PROJECT_ENVIRONMENT="$env" "$UV" sync --quiet --project "$project" --frozen "${groups[@]}" \
    --python "$PYTHON_VERSION"
  "$UV" pip install --quiet --python "$env/bin/python" --require-hashes \
    --requirement "$LINTERS_DIR/requirements-pylint.txt"
  stamp_write "env-$(basename "$project")" "$want"
}

# Every uv project in the repository: a directory holding both pyproject.toml and uv.lock.
uv_projects() {
  git -C "$ROOT" ls-files -- '*uv.lock' | while read -r lock; do
    local dir
    dir=$(dirname "$lock")
    [ -f "$ROOT/$dir/pyproject.toml" ] && echo "$ROOT/$dir"
  done
}

pre_commit_hooks_digest() { digest "$ROOT/.pre-commit-config.yaml" "$UV_VERSION"; }

pre_commit_hooks_ready() {
  [ -x "$TOOLS_VENV/bin/pre-commit" ] && stamp_matches pre-commit-hooks "$(pre_commit_hooks_digest)"
}

ensure_pre_commit_hooks() {
  local want
  ensure_tools_venv
  want=$(pre_commit_hooks_digest)
  if stamp_matches pre-commit-hooks "$want"; then
    return 0
  fi
  log "installing the pre-commit hook environments"
  (cd "$ROOT" && "$TOOLS_VENV/bin/pre-commit" install-hooks)
  stamp_write pre-commit-hooks "$want"
}

git_hook_ready() {
  local hook_path
  hook_path=$(git -C "$ROOT" rev-parse --git-path hooks/pre-commit)
  case "$hook_path" in
    /*) ;;
    *) hook_path="$ROOT/$hook_path" ;;
  esac
  [ -x "$hook_path" ] && grep -qF "INSTALL_PYTHON=$TOOLS_VENV/bin/python" "$hook_path"
}

ensure_git_hook() {
  if git_hook_ready; then
    return 0
  fi
  ensure_tools_venv
  (cd "$ROOT" && "$TOOLS_VENV/bin/pre-commit" install >/dev/null)
}

test_envs_ready() {
  local project
  resolve_uv || return 1
  yq_ready || return 1
  compose_ready || return 1
  trivy_ready || return 1
  for project in "$@"; do
    project_env_ready "$project" || return 1
  done
}

ensure_test_envs() {
  local project
  ensure_uv
  for project in "$@"; do
    ensure_project_env "$project"
  done
  ensure_yq
  ensure_compose
  ensure_trivy   # the installer test checks the rendered toolkit services against the Compose policy
}

# Ensures uv, yq, docker-compose, trivy and the listed project environments exist and match their stamps.
# Lock-free when already up to date; acquires a scoped lock only if installation is needed.
deploy_test_envs() {
  if ! test_envs_ready "$@"; then
    with_tools_lock ensure_test_envs "$@"
    resolve_uv || die "uv $UV_VERSION was not installed"
  fi
}

all_tools_ready() {
  local git_hook=$1 project
  resolve_uv || return 1
  tools_venv_ready || return 1
  trivy_ready || return 1
  hadolint_ready || return 1
  node_tools_ready || return 1
  while read -r project; do
    project_env_ready "$project" || return 1
  done < <(uv_projects)
  while read -r project; do
    ts_project_modules_ready "$project" || return 1
  done < <(ts_projects)
  pre_commit_hooks_ready || return 1
  if [ "$git_hook" = true ]; then
    git_hook_ready || return 1
  fi
}

ensure_all_tools() {
  local git_hook=$1 project
  ensure_tools_venv
  ensure_trivy
  ensure_hadolint
  ensure_node_tools
  while read -r project; do
    ensure_project_env "$project"
  done < <(uv_projects)
  while read -r project; do
    ensure_ts_project_modules "$project"
  done < <(ts_projects)
  ensure_pre_commit_hooks
  if [ "$git_hook" = true ]; then
    ensure_git_hook
  fi
}

# Ensures all tools, project environments, TS dependencies and hooks exist and match their stamps.
# Lock-free when already up to date; acquires a scoped lock only if installation is needed.
deploy_all_tools() {
  local git_hook=$1
  if ! all_tools_ready "$git_hook"; then
    with_tools_lock ensure_all_tools "$git_hook"
  fi
}
