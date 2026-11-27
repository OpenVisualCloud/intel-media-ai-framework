# shellcheck shell=bash
# Shared bootstrap for ./check.sh and the pre-commit hook wrappers in .github/linters/bin/. Source it, do not
# execute it.
#
# Everything the checks need is installed under .tools/ (git-ignored) from pinned, checksum-verified inputs, so
# a fresh clone needs only bash, git, curl or wget, tar and network access (proxy variables are honoured).
# Each ensure_* step is idempotent: it records a digest of its inputs in a stamp file and does nothing while the
# digest is unchanged, so the git hook pays the installation cost once and later commits start immediately.

ROOT=$(git rev-parse --show-toplevel)
LINTERS_DIR="$ROOT/.github/linters"
TOOLS_DIR="${CHECK_TOOLS_DIR:-$ROOT/.tools}"
BIN_DIR="$TOOLS_DIR/bin"
TOOLS_VENV="$TOOLS_DIR/venv"
STAMP_DIR="$TOOLS_DIR/stamps"
PYTHON_VERSION=3.12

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
TRIVY_VERSION=0.76.2
declare -A TRIVY_SHA256=(
  [x86_64]=bc0fc726e017b8927a62b2d3531d7a84ee01769daf5c99ed866dced54089fdbf
  [aarch64]=ab9d51f86e6a5fb936f605faff6b593ac51bc378fff4d3e8b9d58358b9c367c3
)

log() { echo "[check] $*" >&2; }

die() {
  if [ -n "${CI:-}" ]; then
    echo "::error::$*" >&2
  else
    echo "[check] error: $*" >&2
  fi
  exit 2
}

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
  mkdir -p "$STAMP_DIR"
  printf '%s' "$2" >"$STAMP_DIR/$1"
}

download() {
  local url=$1 dest=$2
  log "downloading $url"
  if command -v curl >/dev/null 2>&1; then
    curl --fail --silent --show-error --location --retry 3 --output "$dest" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget --quiet --tries=3 --output-document="$dest" "$url"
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

# Serialises installation across concurrent hook processes (pre-commit may run hooks in parallel batches).
lock_tools() {
  mkdir -p "$TOOLS_DIR"
  if command -v flock >/dev/null 2>&1; then
    exec 9>"$TOOLS_DIR/.lock"
    flock 9
  fi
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

# Sets UV to a uv binary of exactly UV_VERSION: the one on PATH when it matches, otherwise the binary from the
# pinned, hash-verified wheel.
ensure_uv() {
  local arch wheel url sha work
  [ -n "$UV_VERSION" ] || die "no uv==<version> pin in ${UV_REQUIREMENT#"$ROOT"/}"
  if [ -x "$BIN_DIR/uv" ] && [ "$("$BIN_DIR/uv" --version 2>/dev/null | cut -d' ' -f2)" = "$UV_VERSION" ]; then
    UV="$BIN_DIR/uv"
  elif command -v uv >/dev/null 2>&1 && [ "$(uv --version 2>/dev/null | cut -d' ' -f2)" = "$UV_VERSION" ]; then
    UV=$(command -v uv)
  else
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
    log "installed uv $UV_VERSION"
  fi
  export UV
}

# The virtual environment that holds pre-commit, pyright and pylint (for files outside the uv projects). uv
# provisions a managed CPython $PYTHON_VERSION when the host has none, so python3-venv is not required.
ensure_tools_venv() {
  local want
  ensure_uv
  want=$(digest "$UV_VERSION" "$PYTHON_VERSION" "$LINTERS_DIR/requirements-tools.txt")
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

ensure_trivy() {
  local arch work want
  want=$(digest "$TRIVY_VERSION")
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

ensure_hadolint() {
  local arch work want
  want=$(digest "$HADOLINT_VERSION")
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

ensure_yq() {
  local arch work want
  want=$(digest "$YQ_VERSION")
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

# Node.js comes from the nodejs-wheel-binaries wheel in the tools environment (pulled in by pyright[nodejs]).
# Unlike the nodejs.org build that pre-commit's node hooks download, it needs no libatomic, which the CI runner
# image lacks. Its bin/npm launcher is broken as shipped, so npm runs through npm-cli.js.
tools_node_dir() { echo "$TOOLS_VENV/lib/python$PYTHON_VERSION/site-packages/nodejs_wheel"; }
tools_node() { "$(tools_node_dir)/bin/node" "$@"; }
tools_npm() { tools_node "$(tools_node_dir)/lib/node_modules/npm/bin/npm-cli.js" "$@"; }

# The Node.js tools of the hooks (markdownlint-cli, oxlint, prettier), installed with `npm ci` from
# .github/linters/node/package-lock.json, which pins every package and its integrity hash.
NODE_TOOLS_DIR="$TOOLS_DIR/node"

ensure_node_tools() {
  local want source="$LINTERS_DIR/node"
  ensure_tools_venv
  want=$(digest "$source/package.json" "$source/package-lock.json" "$(tools_node --version)")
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

# A TypeScript project's own dependencies, so tsc type-checks with the project's TypeScript and types. An
# existing node_modules is the developer's and is used as it is; a missing one is installed with `npm ci` from
# the project's lock, which is what its README asks for anyway.
ensure_ts_project_modules() {
  local project=$1
  if [ -f "$project/node_modules/typescript/bin/tsc" ]; then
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
# pyright resolve imports exactly as the project's tests do. It lives in .tools/envs/<project>, never in the
# project's own .venv, which stays the developer's.
project_env_dir() { echo "$TOOLS_DIR/envs/$(basename "$1")"; }

ensure_project_env() {
  local project=$1 env want
  env=$(project_env_dir "$project")
  ensure_uv
  want=$(digest "$UV_VERSION" "$PYTHON_VERSION" "$project/uv.lock" "$project/pyproject.toml" \
    "$LINTERS_DIR/requirements-pylint.txt")
  if [ -x "$env/bin/python" ] && stamp_matches "env-$(basename "$project")" "$want"; then
    return 0
  fi
  log "creating the lint environment for ${project#"$ROOT"/} (first run only)"
  UV_PROJECT_ENVIRONMENT="$env" "$UV" sync --quiet --project "$project" --frozen --group dev \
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

unlock_tools() {
  if command -v flock >/dev/null 2>&1; then
    flock -u 9 2>/dev/null || true
  fi
}
