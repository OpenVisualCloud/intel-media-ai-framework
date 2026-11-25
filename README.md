# Media AI Framework

The Media AI Framework, powered by Intel(R) Agentic Toolkit, is a software stack that exposes deterministic media
processing, asynchronous video curation, and hybrid semantic search to AI agents as
[Model Context Protocol](https://modelcontextprotocol.io/) (MCP) tools. It ships three decoupled MCP
servers—`media-processing` (built on GStreamer, Intel DL Streamer, and local OpenVINO models), `media-curation`
(background job orchestration), and `video-curation-search` (dense `pgvector` and sparse full-text retrieval with
reranking)—along with generated, sealed JSON Schema contracts for media tool outputs. The stack routes vision,
speech-to-text, embedding, reranking, and reasoning requests through a LiteLLM gateway to locally hosted CPU models
served by vLLM and a lightweight Florence-2 adapter, backed by PostgreSQL with `pgvector`. Source media and derived
artifacts stay in a local workspace referenced by URI and SHA-256 digest while curation runs server-side, keeping
large intermediate payloads out of the calling agent's context window. A single-host Docker Compose installer
(`installation.sh`) deploys the full platform alongside a read-only Control Plane dashboard and optional Langflow
and pgAdmin interfaces, while Helm charts support deploying the media processing and search servers on Kubernetes.

![Media AI Framework system architecture and component connections](docs/images/architecture_overview.svg)

## Links

- To install the whole Media AI Framework software stack on one host, follow
  [`docs/installation.md`](docs/installation.md).
- For an overview of the stack's components, connections and typical data flows, read
  [`docs/architecture.md`](docs/architecture.md).
- To develop software follow [`docs/contribuiting.md`](docs/contributing.md)
