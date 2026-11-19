# Media Processing MCP Server

Deterministic media inspection, transformation, and model-assisted analysis, exposed as typed
[Model Context Protocol](https://modelcontextprotocol.io/) tools over GStreamer and DL Streamer.

Give it an authorized video and it answers precise questions about it: what streams it contains, what
the audio says, what a frame at an exact source timestamp shows. It returns integer-nanosecond
timestamps, checksummed artifact references, and the lineage needed to reproduce every answer. It never
embeds media bytes in a response, never accepts a pipeline string or a model URL from a caller, and
never guesses a timestamp it does not know.

## Quick start

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes --only-binary=:all: --no-deps \
   --requirement .github/bootstrap/requirements-uv.txt
.venv/bin/uv sync --locked --all-groups --inexact

make check-fast                       # host suites, around 30 seconds, decodes no media
make image                            # build the server image; needs network once
make prepare-models                   # download and checksum the default model bundle
make serve-http WORKSPACE=/path/to/workspace    # http://127.0.0.1:8765/mcp
```

The workspace directory must hold an `inputs/` folder with your videos, and must be writable: tools
that produce media publish artifacts beneath it. Nothing is uploaded and nothing is downloaded.

Two things to know before the first call. **Run the server from the container image, never from a
checkout**: every media tool needs GStreamer and DL Streamer from the pinned base, so a checkout alone
gives you a package that imports and cannot decode a frame. And **call `list_workspace_inputs` first**:
it returns each source with the `expected_sha256` that every media call requires, and a digest you
computed yourself is refused.

## Deploying to a cluster

`make serve-http` is the development path. When something other than you has to call these tools, there is
a Helm chart in `chart/` and a deployer that does the whole job:

```bash
./deploy.sh --install-cluster   # no cluster yet: installs k3s and helm first
./deploy.sh                     # build, publish into the cluster, install, verify
./deploy.sh --help              # every option
```

It finishes by making a real `tools/list` call against what it just installed and printing the tools that
came back. If that call does not answer it exits non-zero, because the readiness probe is only a TCP
connect and cannot tell a serving process from a broken one.

**[Running the media tools on Kubernetes](chart/README.md)** is the guide. It covers what the chart
deploys, why getting the image into the cluster is the step that bites, which settings turn on which
tools, the five limits of this deployment, and what to check when a pod misbehaves.

## Documentation

- **[docs/using/setup.md](docs/using/setup.md)** — the local setup procedure, how to launch the
  server over either transport with the tool set you need, the configuration variables, and
  first-run troubleshooting.
- **[docs/using/first-tool-call.md](docs/using/first-tool-call.md)** — one end-to-end worked example
  of calling an implemented tool.
- **[docs/using/tool-api.md](docs/using/tool-api.md)** — what each implemented tool is for, what you
  must pass it, what it gives back, and how it can fail, in terms a newcomer can follow.
- **[docs/using/contract-semantics.md](docs/using/contract-semantics.md)** — every rule a tool call
  obeys — sources and artifacts, identifiers and idempotency, the media envelope, time, space, the
  result and error truth table, and what a model-backed result promises.
- **[docs/using/transport.md](docs/using/transport.md)** — the transport contract a client meets —
  the protocol revision served, both transports, every status the HTTP endpoint answers, how
  cancellation is signalled and what a caller may rely on, and the two constraints a client cannot
  work around.
- **[docs/using/model-profiles.md](docs/using/model-profiles.md)** — how model bytes reach a cache
  these tools can use — what a committed profile and a recipe each decide, the two commands and
  their opposite network postures, how a proposal is resolved, and what offline verification does
  and does not prove.
- **[docs/using/analysis-profiles.md](docs/using/analysis-profiles.md)** — what an analysis profile
  package is, the port it must satisfy, how a reducer is expected to behave, and how a composition
  root installs one.
- **[docs/using/error-codes.md](docs/using/error-codes.md)** — the registry of stable P0 failure
  codes, the `error.category` vocabulary, and the rules for using them.
- **[docs/using/glossary.md](docs/using/glossary.md)** — what a protocol, media, or contract term
  means to a caller of these tools.

## The demonstrations

The Langflow flows and the basketball demonstration that drive these tools are not in this repository;
they are planned for a separate demo repository. `examples/cooccurrence/` is the analysis profile you
can run here: `make serve-example-http` installs it over a detection profile `make prepare-models`
fetches.

## Every command

Each one is a target in the `Makefile`. `PYTHON` defaults to `.venv/bin/python` and `IMAGE` to
`media-processing-mcp-server:test`; override either on the command line.

### Set up and build

| Command | What it does |
|---|---|
| `make check-python-lock` | verify `uv.lock` matches `pyproject.toml` |
| `make check-python-manifests` | verify the exported requirements match the lock |
| `make check-python-dependencies` | both of the above, and what the build steps depend on |
| `make export-python-manifests` | regenerate the exported requirements from the lock |
| `make prepare-python-wheels` | download the pinned wheels into `.wheels/`. **Needs network** |
| `make image` | build the server image offline from those wheels |
| `make prepare-models` | download and checksum the default model bundle, every profile the container suites need. **Needs network** |
| `make verify-models` | re-verify that cache without downloading |
| `make describe-model` | write a profile document for a model of your own that you put in the cache, so `detect_objects` serves it without a rebuild. Offline: [Operator Models](docs/using/model-profiles.md#operator-models) |
| `make package` | build the wheel offline. Needs `prepare-python-wheels` first, for the build backend |

### Run

| Command | What it does |
|---|---|
| `make serve-http` | serve Streamable HTTP from the image. `WORKSPACE=<dir holding inputs/>` |
| `make serve-example-http` | the same, plus `detect_video_events` backed by the worked example profile in `examples/cooccurrence/`. `LABELS=person,car` chooses the two classes it looks for |
| `make export-frames` | copy frames a run published into a directory you can open. Runs as the image's own user, so under rootless Docker a workspace your host account owns refuses it |
| `make probe-inference` | one diagnostic call against a configured hosted-model endpoint |

### Test

| Command | What it does |
|---|---|
| `make check-fast` | the host suites: unit, contract, protocol. Around 30 seconds, decodes no media |
| `make test-protocol` | the protocol layer alone, including the stdio and HTTP transports |
| `make check-recipes` | prove every committed recipe's argv resolves and its interpreter can import what it needs, in the pinned image. Needs `image`, and runs as a prerequisite of `test-integration` |
| `make test-integration` | real media in the pinned image, offline. Needs `image` and `prepare-models` |
| `make test-fault` | cancellation, timeout, and teardown, in the same image. Both containerised suites run under pytest-xdist; `CONTAINER_PYTEST_WORKERS=0` runs them serially |
| `make test-one` | one node. `TEST=tests/unit/test_frame_sampling.py::test_interval_selection_names_its_targets_and_reports_a_cut_list` |
| `make test-python-package` | install the built wheel into a clean virtualenv and import it |
| `make test-python-image` | audit the built image's Python environment against the manifest |
| `make lint-python` | Ruff's required correctness rules |

### Maintain

| Command | What it does |
|---|---|
| `make export-schemas` | regenerate the repository's `contracts/media-mcp/` and the generated block in `tool-api.md` |
| `make release-kit` | assemble the calling kit for a team of your own: the run script, the advertised tool schemas read from a live server, two reference documents, the sealed contract schemas, and the licences. `IMAGE_REF=<the reference they pull>` |

## Licensing

Apache-2.0, in `LICENSE`. Third-party terms are in `THIRD-PARTY-PROGRAMS`. **No model weights are
distributed here**: `make prepare-models` fetches them from their published source and verifies every
checksum against the manifests in `models/`.
