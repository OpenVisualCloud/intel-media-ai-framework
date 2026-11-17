# Media AI Framework

This repository holds MCP tools that take media as input, or that call a model to interpret media.
Today it contains one server and the contracts that server publishes.

| Path | What it is |
|---|---|
| [`mcp-servers/media-processing/`](mcp-servers/media-processing/README.md) | The Media Processing MCP Server. It exposes deterministic media inspection, transformation and model-assisted analysis as typed [Model Context Protocol](https://modelcontextprotocol.io/) tools, built on GStreamer and DL Streamer. |
| [`contracts/media-mcp/`](contracts/media-mcp/README.md) | The JSON Schema documents for the shapes that server returns. The server generates them, and its contract tests fail when a document and its models disagree. |
| [`installation.sh`](installation.sh) | The Media AI Framework software stack installer. It runs the MCP servers on one host with a LiteLLM model gateway, local CPU models, the [`ui/control-plane/`](ui/control-plane/README.md), and optionally [`ui/langflow/`](ui/langflow/compose.yaml) and [`ui/pgadmin/`](ui/pgadmin/compose.yaml). It also uses `plugins/florence2/` and `plugins/enterprise-agentic-toolkit.patch`. Guide: [`docs/installation.md`](docs/installation.md). |

## Where to start

Read [`mcp-servers/media-processing/README.md`](mcp-servers/media-processing/README.md) first. It has
the quick start, the `make` targets, and links to the guides in `mcp-servers/media-processing/docs/`.
If you are calling the tools from your own code, start with `docs/using/` in that directory.

Every command in the server's documentation runs from `mcp-servers/media-processing/`, not from the
repository root.

To install the whole Media AI Framework software stack on one host, follow
[`docs/installation.md`](docs/installation.md).

## Contributing

Sign off every commit with `git commit -s`. The sign-off certifies the
[Developer Certificate of Origin](https://developercertificate.org/).

### Lint and security checks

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
./check.sh --test      # the mcp-servers test suites, in parallel (pytest-xdist); needs Docker
```

The first run installs everything under `.tools/` (git-ignored) and `~/.cache/pre-commit`. That covers uv,
Python 3.12, the linters, trivy and a lint environment per uv project, so pylint and pyright see each
project's locked dependencies. It also installs the git hook, so later `git commit`s run the same checks.
It needs only bash, git, curl or wget and network access, and it honours the proxy variables.

Only the files a change touches are checked: existing code is brought up to these rules as it is edited.
trivy scans the whole repository, but only when a lock, requirements, Dockerfile, chart, Kubernetes
manifest or Compose file changes. Accept a trivy finding by adding its ID, with a reason, to
`.github/linters/.trivyignore`.

VS Code picks up the same tools and configuration from `.vscode/settings.json`. It formats Python (ruff),
TypeScript (prettier) and Markdown (markdownlint) on save, and reports ruff, pylint, Pylance (pyright),
oxlint, markdownlint, shellcheck and hadolint findings as you type. Run `./check.sh --install-only` once and
install the recommended extensions (`.vscode/extensions.json`). bandit and trivy run only in the hooks.

Dependabot (`.github/dependabot.yml`) opens weekly update pull requests for the projects' `uv.lock` files, the
repository's one uv pin (`mcp-servers/media-processing/.github/bootstrap/requirements-uv.txt`), the linters'
requirements, markdownlint-cli, the pre-commit hook revisions and the GitHub Actions. It does not
regenerate the projects' exported `requirements*.txt` files: after merging a lock update, regenerate them as
described at the top of that file.

The same checks run in CI (`.github/workflows/ci.yml`) on the files a pull request changes, and then
`./check.sh --test` runs both projects' test suites in full: media-processing's unit, contract and
protocol layers and all of video-curation-search, its pgvector integration tests included. They use the
self-hosted `innersource.prod.amr.dind` runner, because the organization's IP allow list keeps
GitHub-hosted runners from reaching this repository.

### Server checks

Packaging, the chart, the image and media-processing's integration and fault layers are not in CI.
Before opening a pull request, run them yourself from `mcp-servers/media-processing/`:

```bash
make check-all    # lint, unit/contract/protocol tests, lock and package, chart, image, sign-off
```

It needs `uv` (see the server README), Docker for the image, and `helm` for the chart. The sign-off
check compares your branch with `origin/main`; set `SIGN_OFF_BASE` to compare with another ref.
The integration and fault layers run separately, `make test-integration` and `make test-fault`,
and need the pinned image (`make image`) and a verified model cache (`make prepare-models`).

## License

Apache-2.0, in [`LICENSE`](LICENSE). Third-party terms for the server are in
`mcp-servers/media-processing/THIRD-PARTY-PROGRAMS`.
