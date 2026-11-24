# AGENTS.md — Repository Validation & DevOps Guide

This file defines repository-wide build, installation, testing, code-quality, CI, and commit procedures from a
validator and DevOps perspective. Component-level code and architecture guidance is intentionally omitted here and
belongs in subfolder `AGENTS.md` files.

## 1. Host Prerequisites & Tooling Bootstrap

### Minimum requirements

- **Lint & static checks (`./check.sh`):** `bash`, `git` (>= 2.36 for `--remerge-diff` in sign-off checks), `curl`
  or `wget`, `tar`, and outbound network access. Proxy variables (`http_proxy`, `https_proxy`, `no_proxy` and uppercase
  equivalents) are honoured.
- **Test suites (`./check.sh --test`):** adds `make` and a running Docker daemon (for container-backed integration
  tests).
- **Pre-PR packaging & chart checks (`make check-all`):** adds `helm` and Docker.
- **Full single-host stack install (`./installation.sh`):** Ubuntu with `sudo`, Intel Xeon CPU with AMX (~250 GB RAM
  and ~150 GB free disk on Docker's storage for default models), Docker Engine with Compose v2 >= 2.24.4 (user in the
  `docker` group), `git`, `curl`, `make`, `python3`, and `openssl`.

### Tooling bootstrap

Run once after cloning (or before editor/validation use):

```bash
./check.sh --install-only
```

This installs all pinned, checksum-verified tools into `.tools/` (gitignored) and `~/.cache/pre-commit`, provisions
per-project locked lint virtual environments under `.tools/envs/<project>`, and installs the git `pre-commit` hook.

- The repository uses **one** pinned `uv` version declared in
  `mcp-servers/media-processing/.github/bootstrap/requirements-uv.txt`. Each project's `[tool.uv] required-version` is
  only a minimum floor verified by `check_uv_pin` in `.github/linters/lib/tools.sh`.
- Never commit generated or local operational state: `.tools/`, `.coverity/`, `.env`, `.env.local`, `*.kubeconfig`,
  `enterprise-agent-toolkit/`, `.wheels/`, `.models/`, `.model-build/`, `.venv/`, or `node_modules/`.

## 2. Installing & Deploying

### Full platform stack (single-host Docker)

Run from the repository root as a normal user (never root):

```bash
./installation.sh
```

Operational notes for validators:

- **Non-interactive execution:** without a TTY, the script selects the default model per category. Override specific
  models via `IMF_MODELS=<model>,<model>`. Re-select models on an existing host with `./installation.sh --models`.
- **Timeouts:** first-run model downloads can exceed an hour. Default readiness wait is 90 minutes (12 hours when a
  30B model is selected). Override with `WAIT_SECS=<seconds> ./installation.sh`.
- **Re-runs:** idempotent; re-runs skip prompts and preserve existing `.env` configuration.
- **Health verification:**
  - `docker ps --format 'table {{.Names}}\t{{.Status}}'` must show every long-running service as `(healthy)`.
  - `mcp-servers-video-curation-search-schema-1` is a one-shot job and must show `Exited (0)`.
  - Control plane UI responds at `http://127.0.0.1:8080`.
- **Schema drift recovery (existing host):** if `mcp-servers-video-curation-search-schema-1` exits with code `4`,
  recreate `agentdb` (destructive) and re-run `./installation.sh`:

```bash
docker exec agentic-postgres psql -U postgres -c 'DROP DATABASE agentdb WITH (FORCE)' \
  -c 'CREATE DATABASE agentdb OWNER agentuser' -c 'REVOKE CONNECT ON DATABASE agentdb FROM PUBLIC'
```

### MCP servers stack (Docker Compose)

```bash
cd mcp-servers
./up.sh
```

`up.sh` checks/prepares the offline wheelhouse (`make -C media-processing prepare-python-wheels-container`), generates
`mcp-servers/.env` (mode `0600`, auto-detecting container UID/GID for rootful vs. rootless Docker and resolving port
conflicts), brings up all services via `docker compose up -d --wait`, and probes `tools/list`. To reset database
credentials cleanly: `docker compose down -v && rm .env && ./up.sh`.

### Control Plane UI (standalone)

- **Container:** `cd ui/control-plane && cp .env.example .env && docker compose up -d --build` (bound to
  `127.0.0.1:8080`). Add `-f compose.yaml -f compose.host-network.yaml` when probing services bound to host loopback,
  or `--profile edge` for the nginx reverse proxy on `127.0.0.1:8081`.
- **Local Node.js 22 build:**

```bash
cd ui/control-plane
npm ci
npm run build   # runs `tsc -b && vite build`
npm run lint    # runs `oxlint`
```

### Kubernetes / Helm deployments

- **`mcp-servers/media-processing`:** run `./deploy.sh` from `mcp-servers/media-processing/` (pass `--install-cluster`
  to install single-node k3s and Helm first). Builds offline image, imports into cluster `containerd`, deploys Helm
  chart, and verifies with a live `tools/list` call (exits non-zero if verification fails). Key overrides:
  `SKIP_BUILD=true`, `SKIP_PUBLISH=true`, `SKIP_VERIFY=true`, `NAMESPACE`, `IMAGE`, `NODE_PORT`, `WORKSPACE_HOST_PATH`,
  `CONTAINER_TOOL`.
- **`mcp-servers/video-curation-search`:** run `./deploy.sh` from `mcp-servers/video-curation-search/`. Requires
  existing `pgvector` and `genai-gateway` namespaces; builds image, applies checksummed SQL schema, and deploys Helm
  chart.

## 3. Building & Dependency Management

### `mcp-servers/media-processing` build targets

Run from `mcp-servers/media-processing/`:

```bash
# Local dev virtualenv with pinned uv
python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes --only-binary=:all: --no-deps \
  --requirement .github/bootstrap/requirements-uv.txt
.venv/bin/uv sync --locked --all-groups --inexact
```

| Target | Purpose | Network |
|---|---|---|
| `make check-python-dependencies` | Verify `uv.lock` matches `pyproject.toml` and exported requirements match `uv.lock` | Offline |
| `make prepare-python-wheels` | Download hash-verified Linux x86_64 cp312 wheels into `.wheels/` (staged atomically) | Required |
| `make prepare-python-wheels-container` | Same wheelhouse download via `python:3.12-slim` container (no host Python 3.12/`uv` needed) | Required |
| `make image` | Build Docker image (`deploy/Dockerfile`) with `--network none` from `.wheels/` | Offline (after wheels) |
| `make package` | Build Python wheel offline into `dist/` from `.wheels/` | Offline (after wheels) |
| `make test-python-package` | Install built wheel into a clean venv offline and verify import | Offline |
| `make test-python-image` | Audit built image Python environment against `requirements-deploy.txt` | Offline |
| `make prepare-models` | Download and checksum default model bundle into `.models/` | Required |
| `make verify-models` | Verify all committed model profiles in `.models/` (cannot be scoped with `MODELS=`) | Offline |
| `make check-chart` | Run `helm lint --strict chart` and `helm template` | Offline |
| `make export-schemas` | Regenerate `contracts/media-mcp/` schemas and generated API reference block | Offline |
| `make release-kit IMAGE_REF=<ref>` | Assemble release bundle (add `SAVE_IMAGE=1` for gzipped image tarball) | Offline |

### Lockfiles & generated requirements policy

Every `requirements*.txt` file in the repository is generated and hash-pinned — **never edit them by hand**. Always
use the repository's pinned `uv` (e.g. `.tools/bin/uv` after `./check.sh --install-only`):

- **`mcp-servers/media-processing`:** edit `pyproject.toml`, run `uv lock`, then `make export-python-manifests`
  (regenerates `requirements-deploy.txt` and `requirements-build.txt`).
- **`mcp-servers/video-curation-search` & `mcp-servers/media-curation`:** edit `pyproject.toml`, then run:

```bash
uv lock
uv export --locked --no-dev --no-emit-project --format requirements.txt --output-file requirements.txt
uv export --locked --no-emit-project --format requirements.txt --output-file requirements-dev.txt
```

- **`plugins/florence2`:** edit `pyproject.toml`, then run:

```bash
uv lock
uv export --locked --no-dev --no-emit-project --emit-index-url --format requirements.txt --output-file requirements.txt
```

- **`.github/linters/requirements-tools.txt` & `requirements-pylint.txt`:** edit the corresponding `.in` file and run
  from `.github/linters/`:

```bash
../../.tools/bin/uv pip compile --universal --python-version 3.12 --generate-hashes \
  requirements-tools.in --output-file requirements-tools.txt
```

- **`.github/linters/node/package-lock.json`:** regenerate via the tools Node/npm binary with
  `install --package-lock-only --prefix .github/linters/node`.
- **Dependabot caveat (`.github/dependabot.yml`):** Dependabot opens weekly PRs for `uv.lock` (`lockfile-only`),
  `requirements-uv.txt`, `.github/linters/`, pre-commit revisions, and GitHub Actions, but does **not** regenerate
  project `requirements*.txt` exports. After a lock or `uv` bump, regenerate exports or dependency-lock tests will
  fail.

## 4. Running Tests

### Repository-wide test suite (exact CI command)

```bash
./check.sh --test
```

`./check.sh --test` installs only `uv` and the per-project virtual environments under `.tools/envs/` (skipping linters)
and executes every suite without short-circuiting so all failures are reported in one run:

1. `mcp-servers/media-processing`: `make check-fast` (dependency lock/manifest checks + `tests/unit`,
   `tests/contract`, `tests/protocol`, excluding `-m integration`).
2. `mcp-servers/video-curation-search`: `tests/unit` and `tests/contract` in parallel (`pytest-xdist`, default
   `auto --maxprocesses=16`), followed by `tests/integration` serially (`-n 0`, requires Docker for ephemeral
   `pgvector/pgvector:pg16` containers).
3. `mcp-servers/media-curation`: `tests/unit` and `tests/contract` in parallel, followed by `tests/integration` serially
   (`-n 0`, requires Docker).

Override parallelism with `TEST_WORKERS=0 ./check.sh --test` for serial runs. Integration suites run serially by
default to avoid rootless Docker host-port collisions.

### Extended validation NOT run in GitHub CI

Run these locally from `mcp-servers/media-processing/` before opening or approving a PR:

```bash
make check-all          # lint-python, check-fast, test-python-package, check-chart, image, check-sign-off
make prepare-models     # once, or after model profile changes
make test-integration   # verify-models + check-recipes + image + containerised tests/integration & tests/fault
make test-fault         # containerised tests/fault only
```

Notes:

- `test-integration` and `test-fault` run inside the built image with `--network none --read-only` and faulthandler
  enabled. Use `CONTAINER_PYTEST_WORKERS=0` to isolate a hanging test's thread dump.
- Single test execution: `make -C mcp-servers/media-processing test-one TEST=<pytest-node-id>`.
- Sign-off gate self-tests: `bash .github/scripts/test-check-sign-off.sh`.
- `ui/control-plane` currently has no automated test runner; validate with `npm run build`, `npm run lint`, and Docker
  build/startup.

## 5. Code Quality & Checks Enforced on GitHub

### Local check commands

```bash
./check.sh                       # all files changed since merge-base with origin/main (default)
./check.sh --staged              # exact set checked by `git commit`
./check.sh --all                 # entire repository
./check.sh --dir <path>          # all tracked/unignored files under <path>
./check.sh --files <file>...     # explicit file list (must be last option)
./check.sh --base <ref>          # compare against <ref> instead of origin/main
./check.sh --hook <id> --all     # run a single hook (e.g. pyright, pylint, ruff-check, trivy)
./check.sh --coverity            # Coverity CLI security & audit analysis (report in .coverity/report)
```

### Pre-commit hooks & configurations

Declared in `.pre-commit-config.yaml`, configured in `.github/linters/`. Only touched files are checked on commits and
PRs (except `tsc`, which checks the whole owning TypeScript project, and `trivy`, which scans the whole repository when
triggered).

| Hook ID | Scope | Config | Enforcement Notes |
|---|---|---|---|
| `ruff-check` | Python | `.github/linters/ruff.toml` | `E, W, F, C90 (max-complexity 15), I`; py312; line length 120; `--no-fix` |
| `ruff-format` | Python | `.github/linters/ruff.toml` | Double quotes, spaces, line length 120; `--check` only |
| `bandit` | Python (non-test) | `.github/linters/bandit.config` | IPAS-required security checks (`B301`–`B413` set); excludes `(^\|/)tests/`; never drop IPAS rules |
| `pylint` | Python | `.github/linters/.pylintrc` | Runs in owning `uv` project lint env; ignores `gi,gstgva`; relaxes fixture/test checks under `tests/` and `conftest.py` |
| `pyright` | Python / `.pyi` | `.github/linters/pyrightconfig.json` | `standard` mode, py312, runs per owning `uv` project; uses `.github/linters/stubs/` |
| `shellcheck` | Shell scripts | `.github/linters/.shellcheckrc` | Follows `source` via `external-sources=true` and `source-path=SCRIPTDIR` |
| `hadolint` | Dockerfiles | `.github/linters/.hadolint.yaml` | Fails on `warning` and above |
| `markdownlint` | Markdown | `.github/linters/.markdownlint.yaml` | Line length 120 (tables & code blocks exempt), `MD024` off, `MD060` consistent tables |
| `oxlint` | TS/TSX/JS/JSX | `.github/linters/.oxlintrc.json` | `react`, `typescript`, `oxc` plugins (`react/rules-of-hooks: error`) |
| `prettier` | TS/TSX/JS/JSX | `.github/linters/.prettierrc.json` | `printWidth: 120`; runs with `--write` — modifies files and fails so changes are reviewed |
| `tsc` | TS/TSX projects | `tsconfig.json` per project | Runs `tsc -b --pretty false` for the full owning project (`package.json` + `tsconfig.json`) |
| `trivy` | Repo filesystem | `.github/linters/trivy.yaml` | `HIGH`/`CRITICAL` `vuln`, `secret`, `misconfig` (`ignore-unfixed: true`); triggers on lock, `requirements*.txt`, Dockerfile, Compose, Helm, K8s, or Trivy config changes |

Additional quality rules:

- **Trivy suppressions:** accept a finding only by adding its ID (`CVE-...`, `AVD-...`, or secret rule ID) to
  `.github/linters/.trivyignore` with a comment stating why it is accepted and when to revisit it.
- **Tool pin parity:** `check_hook_pins` in `.github/linters/lib/tools.sh` checks that `ruff`, `shellcheck-py`, and
  `hadolint` versions in `.pre-commit-config.yaml` match `.github/linters/requirements-tools.in` and
  `HADOLINT_VERSION` in `tools.sh`. Any mismatch is a warning locally and a **hard error in CI**.
- **Coverity (`./check.sh --coverity`):** uses root `coverity.yaml` (excludes `tests/`, `.venv/`, `.coverity/`) and
  runs security, webapp-security, default, and audit checkers locally when Coverity CLI is available.

### GitHub Actions CI workflow (`.github/workflows/ci.yml`)

- **Triggers:** `pull_request` and `push` to `main` (cancels in-progress runs on the same ref; 30-minute timeout).
- **Runner:** self-hosted `innersource.prod.amr.dind` (required by the organization IP allowlist).
- **Enforced steps:**
  1. Full-history checkout (`fetch-depth: 0`).
  2. Cache restore/save for `.tools` (excluding Trivy DB), `~/.cache/{pre-commit,uv,pyright-python}`,
     `~/.local/share/uv/python`, `~/.npm`, and a daily cache for `.tools/cache/trivy`. Caches save even when checks
     fail.
  3. Changed-file lint & security checks: `./check.sh --from-ref "origin/$BASE_REF" --to-ref HEAD` on PRs (or
     `BEFORE..HEAD` / `HEAD^..HEAD` on push to `main`).
  4. Installs `make` if absent on the runner.
  5. Full test run: `./check.sh --test` (runs even if the lint step failed, unless cancelled).
- **Not enforced by `.github/workflows/ci.yml`:** `make check-all` packaging/chart/image checks, `test-integration`,
  `test-fault`, `check-sign-off.sh` (must be run locally before PR), and Coverity.

## 6. Committing Changes & PR Hygiene

### Mandatory DCO sign-off

Every commit must carry a `Signed-off-by:` trailer certifying the Developer Certificate of Origin (DCO) matching the
commit's exact author name and email (`%an <%ae>`):

```bash
git commit -s -m "type(scope): concise summary"
```

Validation gate (`.github/scripts/check-sign-off.sh <base> <head>`, also run by
`make -C mcp-servers/media-processing check-sign-off` against `SIGN_OFF_BASE=origin/main`):

- Every non-merge commit in `<base>..<head>` must have `Signed-off-by: <author name> <author email>`. Another person's
  sign-off or a mismatched email fails.
- Clean merge commits (`git show --remerge-diff` empty) are skipped. Merge commits that resolve conflicts or introduce
  changes **must** be signed off by their author.
- **Remediation:**
  - Latest commit (regular or merge): `git commit --amend -s`
  - Linear range authored solely by you with no merges: `git rebase --signoff <base>` (do **not** rebase over merge
    commits).
  - Earlier merge commit: redo with `git merge --signoff` (never `git merge -s`, which selects a merge strategy).

### Commit, hook & review rules

- **Commit message format:** follow Conventional Commits (`feat(<scope>): ...`, `fix(<scope>): ...`,
  `ci(<scope>): ...`, `build(deps): ...`, `test: ...`, `chore: ...`).
- **Pre-commit enforcement:** never bypass hooks with `--no-verify`. Run `./check.sh --staged` (or `./check.sh`) and
  `./check.sh --test` before committing/pushing. Re-stage any files auto-formatted by `prettier`.
- **Ownership & licensing:** `CODEOWNERS` assigns review accountability; repository license is Apache-2.0 (`LICENSE`;
  third-party notices in `mcp-servers/media-processing/THIRD-PARTY-PROGRAMS`).
