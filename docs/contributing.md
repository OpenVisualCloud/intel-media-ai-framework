# Contributing

Sign off every commit with `git commit -s`. The sign-off certifies the
[Developer Certificate of Origin](https://developercertificate.org/).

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
```

The first run installs everything under `.tools/` (git-ignored) and `~/.cache/pre-commit`. That covers uv,
Python 3.12, the linters, trivy, per-project lint and TypeScript environments, and the git hook, so later
`git commit`s and editors run the same checks directly from `.tools/` without installing or locking on their
own. After pulling dependency updates, run `./check.sh` or `./check.sh --install-only` to refresh `.tools/`.
It needs only bash, git, curl or wget and network access, and it honours the proxy variables.

Only the files a change touches are checked: existing code is brought up to these rules as it is edited.
trivy scans the whole repository, but only when a lock, requirements, Dockerfile or Compose file
changes. Accept a trivy finding by adding its ID, with a reason, to
`.github/linters/.trivyignore`.

VS Code picks up the same tools and configuration from `.vscode/settings.json`. It formats Python (ruff),
TypeScript (prettier) and Markdown (markdownlint) on save, and reports ruff, pylint, Pylance (pyright),
oxlint, markdownlint, shellcheck and hadolint findings as you type. Run `./check.sh --install-only` once and
install the recommended extensions (`.vscode/extensions.json`). bandit and trivy run only in the hooks.

Dependabot (`.github/dependabot.yml`) opens weekly update pull requests for the projects' `uv.lock` files
(the three MCP servers, `plugins/florence2` and `tests`), the web UIs' `package-lock.json` files (`ui/demo`
and `ui/control-plane`), the repository's one uv pin
(`mcp-servers/media-processing/.github/bootstrap/requirements-uv.txt`), the linters' requirements and Node.js
tools, the pre-commit hook revisions and the GitHub Actions. It does not regenerate the projects' exported
`requirements*.txt` files: regenerate them on the update's branch as described at the top of that file.
`./check.sh --test` (`.github/linters/bin/check_dependency_sync.py`) fails while any of them, a `uv.lock` or a
`package-lock.json` is out of date with the file it is generated from.

The same checks run in CI (`.github/workflows/ci.yml`) on the files a pull request changes, and then
`./check.sh --test` runs both projects' test suites in full: media-processing's unit, contract and
protocol layers and all of video-curation-search, its pgvector integration tests included. They use the
self-hosted `innersource.prod.amr.dind` runner, because the organization's IP allow list keeps
GitHub-hosted runners from reaching this repository.

## Server checks

Packaging, the image and media-processing's integration and fault layers are not in CI.
Before opening a pull request, run them yourself from `mcp-servers/media-processing/`:

```bash
make check-all    # lint, unit/contract/protocol tests, lock and package, image, sign-off
```

It needs `uv` (see the server README), and Docker for the image. The sign-off
check compares your branch with `origin/main`; set `SIGN_OFF_BASE` to compare with another ref.
The integration and fault layers run separately, `make test-integration` and `make test-fault`,
and need the pinned image (`make image`) and a verified model cache (`make prepare-models`).

## End-to-end scenarios

`tests/scenarios/` checks an installed stack (`./installation.sh`) the way a user drives it, and is not in CI.
Run it on a host with the stack before opening a pull request that changes how the services behave together:

```bash
.tools/envs/tests/bin/pytest tests/scenarios/e2e            # everything; -m smoke for the quick checks
```

A service a scenario needs that is down fails the scenario with the fix; it is not skipped. See
[`tests/README.md`](../tests/README.md).

## Fuzzing

`.github/fuzzing/fuzz.sh` runs coverage-guided [Atheris](https://github.com/google/atheris) harnesses against the MCP
servers' trust boundaries: workspace paths, the HTTP transport and every tool's arguments. It is not in CI.

```bash
.github/fuzzing/fuzz.sh list                                    # every harness, as <service> <target>
.github/fuzzing/fuzz.sh run media-processing workspace_uri 600   # fuzz one harness for 600 s
.github/fuzzing/fuzz.sh replay                                  # run every committed seed once
```

Each harness is `mcp-servers/<service>/tests/fuzz/fuzz_<target>.py`, and its seeds are in
`tests/fuzz/corpus/<target>/` beside it. A run records each distinct bug once, as a signature, traceback and
input, in `.tools/fuzz/findings/<service>/<target>/`, and keeps going. The first run creates the service's
fuzz environment in `.tools/fuzz/envs/`. Runs use cores 0-7 only and do not start while an `imf-bench` run
is active. When you fix a finding, copy its `.bin` input into the harness's corpus, so `replay` keeps
checking it.

## License

Apache-2.0, in [`LICENSE`](LICENSE). Third-party terms for the server are in
`mcp-servers/media-processing/THIRD-PARTY-PROGRAMS`.
