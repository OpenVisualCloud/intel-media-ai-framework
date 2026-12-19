# Media AI Framework

**Media pipelines meet agentic AI, running on your own Intel® Xeon® servers.**

> [!Caution]
> **This release is meant for evaluation and functional testing only.** It is a pre-production,
> proof-of-concept release. The `main` branch is under active development
> with additional functionality and performance optimizations to be delivered in future releases.
> Releases are tagged on the `maint-YY.MM` branches; see
> [Branching and releases](docs/branching-and-releases.md).

The Media AI Framework, powered by Intel® Agent Toolkit, connects media pipelines to agentic AI. It turns video and
audio processing into [Model Context Protocol](https://modelcontextprotocol.io/) (MCP) tools that any agent can call,
backed by local LLMs and VLMs optimized on Intel® architecture. Developers build media reasoning apps with plain tool
calls and zero-code configuration. All models run locally on CPU, and your media stays on your host.

![Media AI Framework system architecture and component connections](docs/images/architecture_overview.svg)

## Features

- **Media and RAG pipelines as MCP tools:** Media AI Framework provides a set of MCP tools that let an agent: probe,
  sample, clip, chunk, detect objects, caption, transcribe, indexing and search for media. The tools are built on
  GStreamer, Intel® DLStreamer and OpenVINO™ for optimized media processing on Intel CPU.
- **Local models:** Local models handle vision, speech, embedding, reranking and reasoning on your own host. They run
  on CPU behind a single LiteLLM gateway with vLLM backend, so your tokens never leave the machine.
- **Traceable results:** Traceable results let you verify every answer. Each result points back to the exact source
  file by SHA-256 and to the exact nanosecond in the video.
- **Easy deployment:** Easy deployment gets the whole stack running with one command. The installer sets up every
  service on a single host with Docker Compose.

## What is included

The Media AI Framework package includes:

- a control plane for monitoring development tools, models and MCP servers;
- a model catalog of vision, speech, and language models;
- an MCP tools registry for discovering and registering media, ingestion, and database tools;
- a code-free Langflow pipeline designer for composing media pipelines into agentic workflows;
- built-in subgraphs for video curation and semantic search provide ready-to-use starting points that can be customized
  for specific use cases.

## Quick Start

Review the security guide [Choose and Prepare the Host](docs/security.md#1-choose-and-prepare-the-host)
and [Run the Installer Safely](docs/security.md#2-run-the-installer-safely) before proceeding with the installation.

For quick setup, you need **Ubuntu 24.04 LTS Desktop** on a host that meets these requirements.

| Component | Minimum | Recommended |
| :--- | :--- | :--- |
| **System** | Single-socket Intel® Xeon® server | Single/Dual-socket Intel® Xeon® server |
| **Processor** | 4th Gen Intel® Xeon® Scalable (Sapphire Rapids) | 6th Gen Intel® Xeon® Scalable (Granite Rapids) |
| **CPU cores** | 32 per socket | 48 per socket |
| **Processor features** | Intel® AMX, Intel® AVX-512 | Intel® AMX, Intel® AVX-512 |
| **Memory** | 256 GB | 512 GB |
| **Storage** | 512 GB | 1 TB |
| **GPU (optional)** | — | Intel® Arc™ Pro B60 or B70 GPU |
| **Supported List of Models** (see [supported models](docs/getting-started.md#25-list-of-models)) | Throughput-oriented models | Throughput and Quality-oriented models |

Quick start with the following commands:

```bash
# If the system is behind a proxy, export https_proxy first
# Run this if the system does not have git installed:
#   sudo apt update && sudo apt install -y git
git clone https://github.com/OpenVisualCloud/intel-media-ai-framework.git
cd intel-media-ai-framework
git checkout <tag>    # the release to install, from the repository's Releases page
./installation.sh
```

> [!WARNING]
> The MCP servers and model servers have no login. Run the stack on a trusted host, keep the published ports on
> `127.0.0.1` (the default), and read the [security guide](docs/security.md) before you connect an agent.

The first installation downloads container images and models, which can take an hour or more depending on network
connectivity. When it finishes, five services will be available: **Control Plane**, **Demo App UI**, **Langflow**,
**LiteLLM**, and **pgAdmin.**

Please refer to the [Getting Started guide](docs/getting-started.md) for more detailed requirements and setup instructions.

## Accessing the Services

The MCP servers are automatically registered with the Control Plane and ready to use in Langflow. Use the Demo App UI or
Langflow to interact with the media processing and curation tools. For more details on navigating the interfaces and
experimenting with the tools, see [UI User Guides](docs/getting-started.md#32-user-guides).

## Uninstallation

Run the following command to uninstall the Media AI Framework:

```bash
./installation.sh --uninstall
# append --purge to also delete downloaded models and caches (asks whether to delete settings and secrets too)
# append --yes to skip confirmation
```

## Learn more

- [Architecture](docs/architecture.md): components, data flows, storage and deployment options
- [Getting Started](docs/getting-started.md): step-by-step guide for setting up and using the Media AI Framework
- [Video Walkthroughs](docs/video-guide.md): short demo videos of installing, using and uninstalling the framework

### Default MCP servers

- [Media processing tools](mcp-servers/media-processing/README.md): overview of available media processing tools
- [Media curation](mcp-servers/media-curation/README.md): using the media processing tools as a curation MCP tool
- [Video curation search](mcp-servers/video-curation-search/docs/architecture.md): overview of the video search MCP tool

### Tests, Security and Contributing

- [End-to-end tests](tests/README.md): pytest scenarios that check an installed stack the way a user drives it
- [Fuzz tests](mcp-servers/fuzzing/README.md): Atheris harnesses for the MCP servers' trust boundaries
- [Security guide](docs/security.md) and [threat model](docs/threat_model.md): guidance on securing the framework and
  understanding potential threats
- [Test plan](docs/test_plan.md): outlines the testing strategy and coverage for the framework
- [Contributing](docs/contributing.md): guidelines for contributing to the Media AI Framework project
- [Branching and releases](docs/branching-and-releases.md): branches, version tags and how a release is made

## License

[Apache License 2.0](LICENSE). The third-party software, models and media the framework uses, and their licenses, are
listed in [THIRD-PARTY-PROGRAMS](THIRD-PARTY-PROGRAMS). The Ultralytics YOLO26 models for object detection, and the
Ultralytics package that prepares them, are optional, AGPL-3.0, and downloaded from Ultralytics only when you accept
their license terms; see [Object Detection Models (AGPL-3.0)](docs/installation.md#object-detection-models-agpl-30).
To report a security issue, see [SECURITY.md](SECURITY.md).
