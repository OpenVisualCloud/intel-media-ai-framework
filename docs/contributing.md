# Contributing

## Commits and sign-off

Sign off every commit with `git commit -s` to certify the
[Developer Certificate of Origin](https://developercertificate.org/). The `Signed-off-by:` trailer must match the
commit's exact author name and email (`%an <%ae>`); another person's sign-off or a mismatched email fails the sign-off
check. Follow Conventional Commits for commit messages (for example `feat(<scope>): ...`, `fix(<scope>): ...`,
`docs: ...`, `test: ...`, `ci: ...`, `chore: ...`). Branch names, `main`'s protection rules and the release steps are in
[Branching and releases](branching-and-releases.md).

`.github/scripts/check-sign-off.sh <base> <head>` (also run by `make -C mcp-servers/media-processing check-sign-off`)
verifies every commit in `<base>..<head>` (requires `git >= 2.36` for `--remerge-diff`). Clean merge commits are
skipped, while merge commits that resolve conflicts or introduce changes must be signed off by their author. To fix
unsigned commits:

- Latest commit (regular or merge): `git commit --amend -s`
- Linear range authored solely by you with no merges: `git rebase --signoff <base>` (do not rebase over merges)
- Earlier merge commit: redo with `git merge --signoff` (not `git merge -s`, which selects a merge strategy)

Do not bypass pre-commit hooks with `--no-verify`, and never commit local or generated state (`.tools/`, `.coverity/`,
`.env`, `enterprise-agent-toolkit/`, `.wheels/`, `.models/`, `.venv/`, or `node_modules/`).

## Lint and security checks

Every commit is checked by [pre-commit](https://pre-commit.com/) hooks:

| Language | Tools |
|---|---|
| Python | ruff (format, flake8 and isort rules), pylint, pyright, bandit (the IPAS-required test set) |
| TypeScript, JavaScript | oxlint, prettier (format), tsc (type check, per project with its own dependencies) |
| Shell | shellcheck |
| Dockerfile | hadolint |
| Markdown | markdownlint |
| Dependencies, deployment files | trivy (vulnerabilities, secrets, misconfigurations) |
| Tests and requirements | requirements: every test module is listed in [requirements.md](requirements.md) |
| Third-party notice | third-party: [THIRD-PARTY-PROGRAMS](../THIRD-PARTY-PROGRAMS) lists the images, models and toolkit commit the repository pins |

The hooks are declared in `.pre-commit-config.yaml` and every tool is configured in `.github/linters/`.
Run them from the repository root without committing:

```bash
./check.sh             # files changed since the merge base with origin/main, committed or not
./check.sh --staged    # exactly what `git commit` checks
./check.sh --all       # the whole repository
./check.sh --hook pyright --all   # one hook; ./check.sh --help lists every option
./check.sh --test      # mcp-server host tests in parallel; Docker integration tests serially; needs Docker
                       # also the tests/ harness's offline self-tests, and that every uv.lock,
                       # uv-generated requirements*.txt and package-lock.json matches its source
./check.sh --coverity  # Coverity CLI static analysis using root coverity.yaml (report in .coverity/report)
```

Pass `TEST_WORKERS=0 ./check.sh --test` to run host suites serially.

The first run installs everything under `.tools/` (git-ignored) and `~/.cache/pre-commit`. That covers uv,
Python 3.12, the linters, trivy, per-project lint and TypeScript environments, and the git hook, so later
`git commit`s and editors run the same checks directly from `.tools/` without installing or locking on their
own. After pulling dependency updates, run `./check.sh` or `./check.sh --install-only` to refresh `.tools/`.
It needs only bash, git, curl or wget and network access, and it honours the proxy variables (set
`CHECK_DOWNLOAD_TIMEOUT` in seconds, default `300`, on slow links).

Only the files a change touches are checked: existing code is brought up to these rules as it is edited.
Never drop IPAS-required rules from `.github/linters/bandit.config`. trivy scans the whole repository, but only
when a lock, requirements, Dockerfile or Compose file changes. Accept a trivy finding by adding its ID, with a
reason and when to revisit it, to `.github/linters/.trivyignore`.

Tool pin parity (`check_hook_pins` in `.github/linters/lib/tools.sh`) verifies that the `ruff`, `shellcheck-py`
and `hadolint` versions in `.pre-commit-config.yaml` match `.github/linters/requirements-tools.in` and
`HADOLINT_VERSION` in `.github/linters/lib/tools.sh`. Any mismatch is a warning locally and a hard error in CI.

VS Code picks up the same tools and configuration from `.vscode/settings.json`. It formats Python (ruff),
TypeScript (prettier) and Markdown (markdownlint) on save, and reports ruff, pylint, Pylance (pyright),
oxlint, markdownlint, shellcheck and hadolint findings as you type. Run `./check.sh --install-only` once and
install the recommended extensions (`.vscode/extensions.json`). bandit and trivy run only in the hooks.

Never edit generated `requirements*.txt` files by hand: edit `pyproject.toml` (or the `.in` file under
`.github/linters/`) and regenerate with the repository's pinned `uv` (`.tools/bin/uv`) as described at the top
of each generated file. Dependabot (`.github/dependabot.yml`) opens weekly update pull requests for the projects'
`uv.lock` files (the three MCP servers, `plugins/florence2` and `tests`), the web UIs' `package-lock.json` files
(`ui/demo` and `ui/control-plane`), the repository's one uv pin
(`mcp-servers/media-processing/.github/bootstrap/requirements-uv.txt`), the linters' requirements and Node.js tools, the
pre-commit hook revisions, the GitHub Actions, and the image tags in the Dockerfiles and Compose files (not
media-processing's base, which is re-pinned by hand, Langflow's or the toolkit's). It does not regenerate the projects'
exported `requirements*.txt` files: regenerate them on the update's branch as described at the top of that file.
`./check.sh --test` (`.github/linters/bin/check_dependency_sync.py`) fails while any of them, a `uv.lock` or a
`package-lock.json` is out of date with the file it is generated from.

The same checks run in CI (`.github/workflows/ci.yml`) on the files a pull request changes, and then
`./check.sh --test` runs both projects' test suites in full: media-processing's unit, contract and
protocol layers and all of video-curation-search, its pgvector integration tests included. They use the
self-hosted `innersource.prod.amr.dind` runner, because the organization's IP allow list keeps
GitHub-hosted runners from reaching this repository.

## Image vulnerability scans

The trivy hook reads the repository's files, not the images they build or pull, so base images and OS packages
go unscanned there. `.github/scripts/scan-images.sh` scans the images themselves, with the same pinned trivy, and
writes the Software Composition Analysis evidence (SDL441) to a dated folder outside the repository, zipped to
attach to the task by hand:

```bash
.github/scripts/scan-images.sh           # build our images from HEAD, pull the external ones, scan everything
.github/scripts/scan-images.sh --bdba    # also save media-processing as a tar, to upload to BDBA
.github/scripts/scan-images.sh --help    # rescan a few images (--only), reuse earlier builds (--no-build), ...
```

`.github/scripts/scan-images.yaml` lists which images it builds, pulls or skips, and why. A self-test
(`tests/selftests/test_scan_images.py`) fails when a Dockerfile, or an image that a Compose file, the toolkit
patch or the benchmark names, is missing from that list. The images the Enterprise Agent Toolkit ships unchanged
are skipped: its release scans cover them. The run also scans the repository's dependency files and exports the
open Dependabot alerts (with the gh CLI). Unlike the lint gate, it reports every severity, unfixed findings
included, and applies no `.trivyignore`. Findings never fail it, only a build, pull or scan that cannot complete.

Run it from a clean checkout of the commit the evidence is for. A scan is valid evidence for 90 days, and
critical CVEs need a rescan at least every 30 days, so run it again before either runs out. BDBA is the
approved scanner for C and C++ binaries. trivy matches OS packages against the distribution's security data,
and media-processing's DL Streamer, OpenVINO and GStreamer come from Intel's own apt repository, which that data
does not cover. That is why `--bdba` saves media-processing for BDBA.

The builds use the Docker CLI's current builder, so `BUILDX_BUILDER` picks another one, for example one capped
in CPU and memory on a shared host. A `docker-container` builder does not inherit the daemon's proxy, so give it
the proxy variables when you create it (`--driver-opt env.http_proxy=...`, quoted as `"env.no_proxy=a,b"` for a
list), and `default-load=true` so the images reach the daemon that trivy reads.

## Server checks

Packaging, the image and media-processing's integration and fault layers are not in CI.
Before opening a pull request, run them yourself from `mcp-servers/media-processing/`:

```bash
make check-all    # lint, unit/contract/protocol tests, lock and package, image, sign-off
```

It needs `uv` (see the server README), and Docker for the image. The sign-off
check compares your branch with `origin/main`; set `SIGN_OFF_BASE` to compare with another ref.
The integration and fault layers run separately, `make test-integration` and `make test-fault`,
and need the pinned image (`make image`) and a verified model cache (`make prepare-models MODELS=default,ultralytics`;
the Ultralytics YOLO models are AGPL-3.0 and not in the default bundle).
Pass `CONTAINER_PYTEST_WORKERS=0` to run containerised tests serially when debugging a hang, or run a single
test with `make test-one TEST=<pytest-node-id>`.

## End-to-end scenarios

`tests/scenarios/` checks an installed stack (`./installation.sh`) the way a user drives it, and is not in CI.
Run it on a host with the stack before opening a pull request that changes how the services behave together:

```bash
.tools/envs/tests/bin/pytest tests/scenarios/e2e            # everything; -m smoke for the quick checks
```

A service a scenario needs that is down fails the scenario with the fix; it is not skipped. See
[`tests/README.md`](../tests/README.md).

## Fuzzing

Each MCP server's `tests/fuzz/` holds coverage-guided [Atheris](https://github.com/google/atheris) harnesses for its
trust boundaries: workspace paths, the HTTP transport and every tool's arguments. The servers' ordinary test runs,
and so `./check.sh --test`, replay their committed seeds. CI then fuzzes every harness for 10 s
(`./check.sh --fuzz 10`). That is a quick check, so run a longer session before opening a pull request that changes
how a server parses or validates what callers send:

```bash
./check.sh --fuzz 60                  # every server's harnesses, 60 s each
```

A failing test names each new bug with its input. See [`mcp-servers/fuzzing/README.md`](../mcp-servers/fuzzing/README.md).

## License

Apache-2.0, in [`LICENSE`](../LICENSE). The third-party software, models and media the framework uses are listed in
[`THIRD-PARTY-PROGRAMS`](../THIRD-PARTY-PROGRAMS), and the media-processing server's model and test-media terms in
`mcp-servers/media-processing/THIRD-PARTY-PROGRAMS`.
