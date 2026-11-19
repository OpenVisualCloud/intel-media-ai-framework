# Media AI Framework

This repository holds MCP tools that take media as input, or that call a model to interpret media.
Today it contains one server and the contracts that server publishes.

| Path | What it is |
|---|---|
| [`mcp-servers/media-processing/`](mcp-servers/media-processing/README.md) | The Media Processing MCP Server. It exposes deterministic media inspection, transformation and model-assisted analysis as typed [Model Context Protocol](https://modelcontextprotocol.io/) tools, built on GStreamer and DL Streamer. |
| [`contracts/media-mcp/`](contracts/media-mcp/README.md) | The JSON Schema documents for the shapes that server returns. The server generates them, and its contract tests fail when a document and its models disagree. |
| [`installation.sh`](installation.sh) | The Media AI Framework software stack installer. It runs the MCP servers on one host with a LiteLLM model gateway, local CPU models, the [`ui/control-plane/`](ui/control-plane/README.md), and optionally [`ui/langflow/`](ui/langflow/compose.yaml) and [`ui/pgadmin/`](ui/pgadmin/compose.yaml). It also uses `plugins/florence2/` and `plugins/enterprise-agentic-toolkit.patch`. Guide: [`docs/installation.md`](docs/installation.md). |

## Where to start

To install the whole Media AI Framework software stack on one host, follow
[`docs/installation.md`](docs/installation.md).

## Contributing

To develop software follow [`docs/contribuiting.md`](docs/contributing.md)
