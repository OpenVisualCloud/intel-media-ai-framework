# Media AI Framework

**Video understanding for AI agents, running on your own Intel® Xeon® servers.**

The Media AI Framework, powered by Intel® Agentic Toolkit, gives AI agents
[Model Context Protocol](https://modelcontextprotocol.io/) (MCP) tools to process, index and search video. An agent
indexes a video with one call, then asks for moments in plain language. It gets back exact timestamps and the
evidence behind each match. All models run locally on CPU, and your media stays on your host.

![Media AI Framework system architecture and component connections](docs/images/architecture_overview.svg)

## Features

- **Media tools:** probe, sample frames, clip, chunk, extract audio, detect and track objects, OCR, captioning and
  speech transcription, built on GStreamer, Intel® DL Streamer and OpenVINO™.
- **One-call indexing:** a background job does the whole video for the agent, so frames, captions and transcripts
  never fill up the agent's context window.
- **Hybrid search:** vector similarity and keyword search with reranking, plus the evidence behind every match.
- **Local models:** vision, speech, embedding, reranking and reasoning models served on CPU behind a LiteLLM
  gateway.
- **Traceable results:** every answer points back to the exact source file (by SHA-256) and to the nanosecond.
- **Easy to deploy:** a one-command installer for a single host.

## Get started

You need an Intel® Xeon® host with Intel® AMX running Ubuntu, about 250 GB RAM, 150 GB free disk, and Docker
Compose v2.24.4 or newer.

```bash
git clone https://github.com/intel-innersource/applications.media.ai.framework.git
cd applications.media.ai.framework
./installation.sh
```

The first run downloads all models and can take over an hour. When it finishes, open the dashboard at
<http://127.0.0.1:8080> and connect your MCP client to:

- `http://127.0.0.1:8765/mcp`: media-processing
- `http://127.0.0.1:8766/mcp`: media-curation
- `http://127.0.0.1:8000/mcp`: video-curation-search

Full instructions: [installation guide](docs/installation.md).

> [!WARNING]
> The MCP servers and model servers have no login. Run the stack on a trusted host, firewall the model ports, and
> read the [security guide](docs/security.md) before you connect an agent.

## Learn more

- [Architecture](docs/architecture.md): components, data flows, storage and deployment
- [Media processing tools](mcp-servers/media-processing/README.md)
- [Media curation](mcp-servers/media-curation/README.md)
- [Video curation search](mcp-servers/video-curation-search/docs/architecture.md)
- [End-to-end tests](tests/README.md): pytest scenarios that check an installed stack the way a user drives it
- [Fuzz tests](mcp-servers/fuzzing/README.md): Atheris harnesses for the MCP servers' trust boundaries
- [Security guide](docs/security.md) and [threat model](docs/threat_model.md)
- [Test plan](docs/test_plan.md)
- [Contributing](docs/contributing.md)

## License

[Apache License 2.0](LICENSE). To report a security issue, see [SECURITY.md](SECURITY.md).
