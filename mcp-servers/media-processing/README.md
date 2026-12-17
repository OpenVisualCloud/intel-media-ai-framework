# Media Processing MCP Server

This server gives AI agents tools for working with video and audio files. It can tell you what is
in a file, cut clips, take still frames and pull out the audio. It can also run models that
transcribe speech, describe images, and find objects or text. It is one of the three MCP servers in
the Media AI Framework: `media-curation` uses it to index videos, and an agent can also call it
directly.

The tools are built on GStreamer and Intel DL Streamer. They are served over the
[Model Context Protocol](https://modelcontextprotocol.io/), on stdio or HTTP. This README covers
building, running and testing the server. To learn what each tool takes and returns, go to
[Documentation](#documentation).

## What a call looks like

Say an agent wants to know when someone walks into a warehouse video, and to cut that moment out.
It chains four tools:

```text
list_workspace_inputs()                              → warehouse.mp4 and its SHA-256
sample_frames(warehouse.mp4, 0–60 s, every 2 s)      → 30 JPEGs, each with its exact time in the video
detect_objects(the 30 frames, coco-detection-v1)     → "person" in the frames from 12 s to 18 s
clip_video(warehouse.mp4, 11–20 s)                   → clip.mp4, starting at 10.4 s
```

*An illustration: the tool names are real, the arguments are shortened, and the video and numbers
are made up.*

The agent never sees the video itself, only file references and times. The last line shows something
the whole server does: when the result differs from the request, the reply says by how much. Here
the clip was cut at the keyframe before 11 s, so it starts at 10.4 s, and the reply reports the
0.6 s difference. One full request and reply, field by field, is in
[Your first tool call](docs/using/first-tool-call.md).

These rules apply to every tool:

- It works only on files that are already in its workspace. It never uploads or downloads anything.
- Times are whole nanoseconds on the source's own timeline. When the server can't know a time
  exactly, it says so instead of guessing.
- Clips, frames and audio are written to the workspace, and the reply refers to them by path and
  SHA-256. Media bytes are never sent in a reply.
- Callers pick from fixed options. They can't pass in a GStreamer pipeline or a model URL.

Six of the 13 tools run a model. Their accuracy hasn't been measured yet, so don't quote a number
for it. A tool that needs a model or an endpoint only appears when the server is configured for it,
so ask your client for the tool list instead of assuming all 13 are there.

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

Put your videos in an `inputs/` folder inside the workspace. The server must be able to write to
the workspace, because that is where it puts the clips, frames and audio it makes.

Two things catch people out on the first call:

- **Run the server from the image, not from the checkout.** The media tools need the GStreamer and
  DL Streamer builds inside the image. Without them the package imports fine, but it can't decode a
  single frame.
- **Call `list_workspace_inputs` first.** Every media tool needs the file's `expected_sha256`, and
  the call is refused if it doesn't match the file. `list_workspace_inputs` gives you each file with
  its hash, ready to copy.

## Running it as a service

`make serve-http` is for development. In a full installation the server runs from the Docker
Compose stack in [`../docker-compose.yaml`](../docker-compose.yaml), which the top-level
`installation.sh` starts together with the other MCP servers. Its settings are in `mcp-servers/.env`
(start from `.env.example`). To run only this server on your machine, follow
[docs/using/setup.md](docs/using/setup.md).

## Documentation

Start here:

- [Setup](docs/using/setup.md): run the server on stdio or HTTP, choose which tools it offers, set
  the configuration variables, and fix first-run problems.
- [Your first tool call](docs/using/first-tool-call.md): one complete request and reply, step by
  step.
- [Tool reference](docs/using/tool-api.md): what each tool does, what to pass and what you get back.

Go deeper when you need to:

- [Contract rules](docs/using/contract-semantics.md): the rules every call follows, such as how
  sources, artifacts, retries, time and errors work.
- [Transport](docs/using/transport.md): what a client must handle over stdio and HTTP, including
  status codes and cancellation.
- [Model profiles](docs/using/model-profiles.md): how model files get into the cache, and how to
  check them offline.
- [Analysis profiles](docs/using/analysis-profiles.md): how to write and install the package behind
  `detect_video_events`.
- [Error codes](docs/using/error-codes.md): every failure code a tool can return.
- [Glossary](docs/using/glossary.md): the terms used in these documents.

## Every command

Each one is a target in the `Makefile`. `PYTHON` defaults to `.venv/bin/python` and `IMAGE` to
`media-processing-mcp-server:test`; override either on the command line.

### Set up and build

| Command | What it does |
|---|---|
| `make check-python-lock` | check that `uv.lock` matches `pyproject.toml` |
| `make check-python-manifests` | check that the exported requirements files match the lock |
| `make check-python-dependencies` | both checks above, plus the build-step dependencies |
| `make export-python-manifests` | regenerate the exported requirements files from the lock |
| `make prepare-python-wheels` | download the pinned wheels into `.wheels/`. **Needs network** |
| `make image` | build the server image offline from those wheels |
| `make prepare-models` | download the default models and check their checksums; `MODELS=default,ultralytics` adds the Ultralytics YOLO models (AGPL-3.0) that `detect_objects`, `track_objects` and the container tests need. **Needs network** |
| `make verify-models` | check the model cache again, without downloading |
| `make describe-model` | add a model of your own to the cache so `detect_objects` can use it without a rebuild. Offline. See [Operator models](docs/using/model-profiles.md#operator-models) |
| `make package` | build the wheel offline. Run `prepare-python-wheels` first |

### Run

| Command | What it does |
|---|---|
| `make serve-http` | serve the tools over HTTP from the image. `WORKSPACE=<folder that holds inputs/>` |
| `make serve-example-http` | the same, plus `detect_video_events` using the example in `examples/cooccurrence/`. `LABELS=person,car` picks the two object classes it looks for |
| `make export-frames` | copy the frames a run made into a folder you can open. It runs as the image's user, so with rootless Docker it can't write to a workspace your own account owns |
| `make probe-inference` | send one test call to the configured hosted-model endpoint |

### Test

| Command | What it does |
|---|---|
| `make check-fast` | the host suites: unit, contract and protocol tests, plus a replay of the fuzz seeds. About 30 seconds, decodes no media |
| `make test-fuzz` | fuzz each harness in `tests/fuzz` for `FUZZ_SECONDS` (default 60). The report goes to `.tools/fuzz/media-processing/`. See [../fuzzing/README.md](../fuzzing/README.md) |
| `make test-protocol` | only the protocol tests, over stdio and HTTP |
| `make check-recipes` | check that every model recipe's command runs in the image. Needs `image`. `test-integration` runs it first |
| `make test-integration` | real media in the image, offline. Needs `image` and `prepare-models MODELS=default,ultralytics` |
| `make test-fault` | cancellation, timeouts and cleanup, in the same image. Both container suites run in parallel; `CONTAINER_PYTEST_WORKERS=0` runs them one at a time |
| `make test-one` | run one test. `TEST=tests/unit/test_frame_sampling.py::test_interval_selection_names_its_targets_and_reports_a_cut_list` |
| `make test-python-package` | install the built wheel in a clean virtualenv and import it |
| `make test-python-image` | check the image's Python packages against the manifest |
| `make lint-python` | run Ruff's required rules |

### Maintain

| Command | What it does |
|---|---|
| `make export-schemas` | regenerate `contracts/media-mcp/` and the generated part of `tool-api.md` |
| `make release-kit` | build a kit another team can use to call the server: the run script, the tool schemas read from a running server, two reference documents, the contract schemas and the licences. `IMAGE_REF=<image they will pull>` |

## Licensing

Apache-2.0, in `LICENSE`. Third-party terms are in `THIRD-PARTY-PROGRAMS`. **No model weights are
included in this repository.** `make prepare-models` downloads them from where they are published
and checks every file against the checksums in `models/`.
