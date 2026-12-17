# Media AI Framework — test plan

## Introduction

Media AI Framework provides video understanding for AI agents, running on Intel® Xeon® servers.

This document aims to provide a high-level description of a validation approach and an overall framework that will drive
the testing of the Media AI Framework. The content is a list of areas/features to be tested, areas/features not to be tested,
the reference environment, risks, and scope of test plans.

## References

- [Requirements and traceability](requirements.md): every requirement and the tests that verify it
- [Threat model](threat_model.md) and [security guide](security.md)
- [Contributing](contributing.md): how to run the checks and the test suites

## Glossary

## Test environments

### Hardware

- Intel Xeon Platform with AMX
- HDD - free ~100GB
- RAM - 128GB

### Software

- Linux Ubuntu 24.04 or 26.04
- Python 3.12
- Docker
- Docker Compose, Bash, Git, Make, curl or wget, tar, uv, Node.js/npm, yq

### Network

Only a single connection to Internet is required.
A proxy may be necessary for for OS package updates, AI modelrs and Docker images.
All work is done on a server, but SSH port forwarding may be necessary to view the webpages.

## Features overview

- **Media tools:** probe, sample frames, clip, chunk, extract audio, detect and track objects, OCR, captioning and
  speech transcription, built on GStreamer, Intel® DL Streamer and OpenVINO™.
- **One-call indexing:** a background job does the whole video for the agent, so frames, captions and transcripts
  never fill up the agent's context window.
- **Hybrid search:** vector similarity and keyword search with reranking, plus the evidence behind every match.
- **Local models:** vision, speech, embedding, reranking and reasoning models served on CPU behind a LiteLLM
  gateway.
- **Traceable results:** every answer points back to the exact source file (by SHA-256) and to the nanosecond.
- **Easy to deploy:** a one-command installer for a single host, deployed with Docker Compose.

## Requirement traceability

[Requirements and traceability](requirements.md) takes the features above and the security objectives of the
[threat model](threat_model.md) as the requirements, and lists every test module with the requirements it verifies.
The `requirements` check keeps it in step with the test suites.

## Areas not covered

- Quality tests

## Risks and mitigation factors

Risks are described in [threat model](threat_model.md) (attack vectors section).
Many of risks can be mitigated by proper [OS configuration](security.md).

## Validation strategy

All tests are automated. QA is assessed by several layers:

- CI tests on every commit:

  - static analysis
  - unit tests
  - subset of integration and system tests
  - short fuzzing sessions

- on demand tests:

  - performance
  - end-2-end tests
  - integration and system tests

## Testing tools

### Static analysis

Ruff, Bandit, Pylint, Pyright, ShellCheck, Hadolint, markdownlint-cli, oxlint, Prettier, TypeScript (`tsc`), Trivy.

### Tests

Pytest framework is main framework. Most of them uses xdist to distribute load across CPUs.
Testcontainers (PostgreSQL/pgvector), unittest, Bash, awk; optional Linux perf for benchmarks.

## Test types

- Static analysis and dependency consistency
- Unit
- Contract and protocol
- Integration and system
- Fault injection and security
- Packaging and installation
- Smoke and end-to-end
- Performance and resource usage

## Test suites

### CI tests

Each commit to a PR (pull request) is tested by:

- `ruff-check`
- `ruff-format`
- `bandit`
- `pylint`
- `pyright`
- `shellcheck`
- `hadolint`
- `markdownlint`
- `oxlint`
- `prettier`
- `tsc`
- `trivy`
- `requirements`
- `third-party`

CI also runs `./check.sh --test`, then fuzzes every MCP server's harnesses for 10 s each (`./check.sh --fuzz 10`).

### Independent suites

Commands run from the repository root; Python suites require their locked development environments.
`./check.sh --test` prepares its environments automatically.

| Suite | CI | Command |
| --- | --- | --- |
| All CI test suites | ✓ | `./check.sh --test` |
| Fuzzing, every MCP server (10 s per harness in CI) | ✓ | `./check.sh --fuzz 10` |
| Dependency consistency | ✓ | `python3 -I .github/linters/bin/check_dependency_sync.py` |
| Media-processing unit, contract and protocol | ✓ | `cd mcp-servers/media-processing && uv run pytest tests/unit tests/contract tests/protocol --tb=short -m "not integration" -n auto --maxprocesses=16` |
| Media-processing protocol | ✓ | `cd mcp-servers/media-processing && uv run pytest tests/protocol --tb=short -m "not integration"` |
| Media-processing integration and fault (Docker, prepared models) | - | `cd mcp-servers/media-processing && uv run make test-integration PYTHON=python UV=uv` |
| Media-processing fault (Docker, prepared models) | - | `cd mcp-servers/media-processing && uv run make test-fault PYTHON=python UV=uv` |
| Media-processing packaging (prepared wheels) | - | `cd mcp-servers/media-processing && uv run make test-python-package PYTHON=python UV=uv` |
| Media-processing image packaging | - | `cd mcp-servers/media-processing && uv run make test-python-image PYTHON=python UV=uv` |
| Video-curation-search unit and contract | ✓ | `cd mcp-servers/video-curation-search && uv run pytest tests/unit tests/contract -n auto --maxprocesses=16` |
| Video-curation-search integration (Docker) | ✓ | `cd mcp-servers/video-curation-search && uv run pytest tests/integration -n 0` |
| Media-curation unit and contract | ✓ | `cd mcp-servers/media-curation && uv run pytest tests/unit tests/contract -n auto --maxprocesses=16` |
| Media-curation integration (Docker) | ✓ | `cd mcp-servers/media-curation && uv run pytest tests/integration -n 0` |
| Test-harness self-tests | ✓ | `cd tests && uv run pytest selftests -n auto --maxprocesses=16` |
| Installer options (yq required) | ✓ | `PATH="$PWD/.tools/bin:$PATH" bash plugins/tests/test-installer-options.sh` |
| Installer CPU allocation | ✓ | `bash plugins/tests/test-engine-cpus.sh` |
| Florence2 metrics and worker pool | ✓ | `python3 -I -m unittest discover -s plugins/florence2/tests -t plugins/florence2` |
| Workspace ownership (Docker, media-processing image; once per daemon mode) | - | `cd tests && uv run pytest scenarios/ownership`, then again with `DOCKER_HOST` naming the other daemon |
| Smoke (installed stack) | - | `cd tests && uv run pytest scenarios/e2e -m smoke` |
| Benchmarks (installed stack) | - | `cd tests && uv sync --extra bench && uv run pytest scenarios/bench -q` |
