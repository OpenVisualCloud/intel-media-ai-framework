# Media AI Framework

This repository holds MCP tools that take media as input, or that call a model to interpret media.
Today it contains one server and the contracts that server publishes.

| Path | What it is |
|---|---|
| [`mcp-servers/media-processing/`](mcp-servers/media-processing/README.md) | The Media Processing MCP Server. It exposes deterministic media inspection, transformation and model-assisted analysis as typed [Model Context Protocol](https://modelcontextprotocol.io/) tools, built on GStreamer and DL Streamer. |
| [`contracts/media-mcp/`](contracts/media-mcp/README.md) | The JSON Schema documents for the shapes that server returns. The server generates them, and its contract tests fail when a document and its models disagree. |

## Where to start

Read [`mcp-servers/media-processing/README.md`](mcp-servers/media-processing/README.md) first. It has
the quick start, the `make` targets, and links to the guides in `mcp-servers/media-processing/docs/`.
If you are calling the tools from your own code, start with `docs/using/` in that directory.

Every command in the server's documentation runs from `mcp-servers/media-processing/`, not from the
repository root.

## Contributing

Sign off every commit with `git commit -s`. The sign-off certifies the
[Developer Certificate of Origin](https://developercertificate.org/).

There is no CI: the organization's IP allow list keeps GitHub-hosted runners from reaching this
repository. Before opening a pull request, run the checks yourself from
`mcp-servers/media-processing/`:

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
