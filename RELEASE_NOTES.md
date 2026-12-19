# Release notes

The notes for each tagged release of the Intel® Media AI Framework, newest first. How releases are made and named is
in [Branching and releases](docs/branching-and-releases.md).

## Intel® Media AI Framework 26.12-prerelease

> [!CAUTION]
> **This pre-release is intended for evaluation and testing only, not for production use.** It is a pre-production,
> proof-of-concept release: do not deploy it in a production capacity.

The Intel® Media AI Framework connects media pipelines to agentic AI: it turns video and audio processing into
[Model Context Protocol](https://modelcontextprotocol.io/) (MCP) tools that any agent can call, backed by local models
on Intel® Xeon® processors. Your media and your prompts stay on your host.

This pre-release is tagged `v26.12`, on the `maint-26.12` branch. The `main` branch is under active
development and is not production quality: evaluate the tagged release.

### What is in this release

- **Media processing tools** (MCP server `media-processing`): list and probe the media in the workspace, sample frames,
  clip and chunk video, extract and transcribe audio, caption images, detect and track objects, and read text in
  frames. The pipelines run on GStreamer, Intel® DL Streamer and OpenVINO™.
- **Video search** (MCP server `video-curation-search`): index video and audio moments, search them, and resolve each
  result to its source file (by SHA-256) and its exact time in the media.
- **Media curation** (MCP server `media-curation`): one call curates a whole video into the search index, as a
  background job that runs the processing tools and indexes their results.
- **Local models** for reasoning, vision, speech, embedding and reranking, served on the CPU by vLLM behind one LiteLLM
  gateway. For each kind, the installer offers throughput-oriented and quality-oriented models; see the
  [list of models](docs/getting-started.md#25-list-of-models).
- **User interfaces:** the Control Plane (services, model catalog and MCP tools registry), the Demo App UI, the
  Langflow pipeline designer with a ready-made media curation flow, and pgAdmin.
- **One-command installation** of the whole stack on a single host with Docker Compose.

### Requirements

- Ubuntu 24.04 Desktop LTS.
- A 4th Gen Intel® Xeon® Scalable processor or newer, with Intel® AMX and Intel® AVX-512; at least 32 cores per
  socket, 256 GB of memory and 512 GB of storage.

The full requirements are in the
[Getting Started guide](docs/getting-started.md#22-supported-hardware-and-system-requirements).

### Install

Read the [security guide](docs/security.md) first, then:

```bash
git clone https://github.com/OpenVisualCloud/intel-media-ai-framework.git
cd intel-media-ai-framework
git checkout v26.12
./installation.sh
```

The first installation downloads container images and models, which can take an hour or more. The
[installation guide](docs/installation.md) lists the options, and the [Getting Started guide](docs/getting-started.md)
walks through the user interfaces.

### Known limitations

- The MCP servers and the model servers have no login. Run the stack on a dedicated, trusted host. Every published port
  binds to `127.0.0.1`; firewall any port you open beyond it. See
  [Firewall configuration](docs/security.md#firewall-configuration).
- The Control Plane has one shared login, no roles and no rate limit, and its optional edge serves plain HTTP. See
  [Not production-ready yet](ui/control-plane/README.md#not-production-ready-yet).
- The stack runs on a single host.
- The Demo UI supports a single session: one video and one curation job at a time, shared by everyone who uses it.
  Demo videos must be `.mp4`, up to 15 minutes, 1920×1080, 60 fps and 2 GiB.
- The agent can make up results. Check its tool calls in **Langflow Execution** before you rely on an answer. See
  [Demo UI usage boundaries](docs/demo-app-boundaries.md).
- Object detection and tracking need the Ultralytics YOLO models, which are AGPL-3.0 and not installed by default. The
  installer asks whether to install them (`IMF_YOLO=1` answers yes); without them these features are unavailable. See
  [Object Detection Models (AGPL-3.0)](docs/installation.md#object-detection-models-agpl-30).
- Known installation problems and their fixes are in
  [Troubleshooting and Known Limitations](docs/troubleshooting.md).

### Licenses and security

The framework is released under the [Apache License 2.0](LICENSE). The third-party software, models and media it uses,
and their licenses, are listed in [THIRD-PARTY-PROGRAMS](THIRD-PARTY-PROGRAMS). To report a security issue, see
[SECURITY.md](SECURITY.md).
