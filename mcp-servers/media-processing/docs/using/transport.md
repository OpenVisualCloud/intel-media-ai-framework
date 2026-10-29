---
read this when: you are connecting a client for the first time, or the endpoint answered with an HTTP status instead of a tool result
owns: the transport contract a client meets — the protocol revision served, both transports, every status the HTTP endpoint answers, how cancellation is signalled and what a caller may rely on, and the two constraints a client cannot work around
defers to: docs/using/setup.md for the variables that configure it, docs/using/contract-semantics.md for idempotency and the result envelope, docs/using/error-codes.md for application failure codes, docs/using/tool-api.md for what each tool takes and returns
evidence: tests/protocol/test_http_transport.py drives the HTTP transport over a real socket and tests/protocol/test_stdio_entry_point.py the stdio one over a real subprocess
---
# Transport

The canonical protocol is
[MCP `2026-07-28`](https://modelcontextprotocol.io/specification/2026-07-28), served through the
official `mcp==2.0.0` SDK. `python -m media_mcp` serves either stdio or Streamable HTTP, selected by
configuration; both reach the same tools through the same handlers. The
[Glossary](glossary.md) defines the protocol terms used below.

Two behaviors hold on both transports:

- **Cross-call state is a handle, never a session.** Workspace, artifact, and operation identifiers
  are application values carried in requests and results. No `Mcp-Session-Id` is issued, and an
  inbound one is ignored.
- **A request's progress travels on that request's own response stream**, never on a shared
  subscription.

## Streamable HTTP

`MEDIA_MCP_TRANSPORT=http python -m media_mcp` serves the tool surface at `/mcp`, on the host and port
`MEDIA_MCP_HTTP_HOST` and `MEDIA_MCP_HTTP_PORT` name. The response body is an event stream rather than a
single JSON object, because progress travels on it and closing it is the cancellation signal.

Every status below is pinned by a node in `tests/protocol/test_http_transport.py`, so none of them can
change without a test failing here first:

| Request | Answer |
|---|---|
| `Origin` outside the allowed list | `403`, before dispatch |
| `Host` outside the allowed list | `421` |
| GET or DELETE on `/mcp` | `405` with `Allow: POST` |
| GET on `/health` | `200` with `{"status":"ok"}`, no session and no protocol headers required. **The one route the allowed-host rule does not cover**, because the SDK registers a custom route outside its own transport security: it takes no input, changes nothing, and names no workspace, tool or model, and the loopback bind is what bounds it |
| A routing header disagreeing with the body | `400` with `-32020` `HeaderMismatch` |
| An unsupported requested protocol version | `400` with `-32022`, naming the modern-path version |
| An unknown method | `404` with `-32601` |
| A list result | `resultType`, `ttlMs`, and `cacheScope` |
| An accepted handshake-era notification | `202` with no body |

A conforming client sends `Accept: application/json, text/event-stream`, and each request carries
`io.modelcontextprotocol/protocolVersion` in `_meta` alongside the required `MCP-Protocol-Version`,
`Mcp-Method`, and `Mcp-Name`
[routing headers](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http#request-metadata).
A header that is missing or disagrees with the body is rejected rather than guessed at, including the
case where the modern `_meta` envelope arrives with no `MCP-Protocol-Version` header. Send the header:
without it a request that looks modern is answered on the handshake-era path, with every modern result
field silently absent.

**Streams are not resumable.** A broken stream is retried as a new JSON-RPC request; supply an
application `idempotency_key` on anything expensive so the retry replays instead of re-running.
`Last-Event-ID` is ignored and never echoed.

**The allowed-host list is the trap an integrator meets first.** The `Host` header is matched exactly,
port included, and the default covers `127.0.0.1:<port>` and `localhost:<port>` only. A client that
dials any other name — a container service name, a LAN address — is answered `421` until that name is
added to `MEDIA_MCP_HTTP_ALLOWED_HOSTS`. The server announces its allowed list on stderr at startup for
exactly this reason. `MEDIA_MCP_HTTP_ALLOWED_ORIGINS` is empty by default, which refuses every browser
origin while leaving server-side clients untouched, because they send no `Origin` at all.

**There is no authentication.** The bind address and those two lists are the entire access boundary, so
do not expose this endpoint on a routable address. A deployment that needs to bind anywhere other than
loopback must supply an authentication and policy adapter, and must fail startup when none is
configured.

**One known limitation.** A *notification* carrying the modern `_meta` envelope is answered `400` with
`-32600` rather than `202`; only the handshake-era notification shape is accepted. Nothing a client
needs depends on it — progress travels on the response stream, and cancellation is the stream closing.

## stdio

`MEDIA_MCP_WORKSPACE_ROOT=<dir> python -m media_mcp` validates its configuration, builds the media
collaborators, and serves the same tool surface over stdio. This is the path an interactive client uses;
[Try It Locally](setup.md#connecting-an-interactive-client) carries the client configuration.

**The `initialize` instructions carry no fact a tool cannot answer**, so a client that never surfaces
them to its model loses nothing. `list_workspace_inputs` reports the workspace identifier and every
source digest, and `workspace_id` is an optional argument, which leaves the instructions a convenience
for a human reading a connection panel.

## Cancelling a Call

On HTTP, **closing the response stream is itself the cancellation signal**: there is no
`notifications/cancelled` on this transport. On stdio, the SDK sends that notification by default when a
caller abandons an in-flight request, and interrupting the handler is its default response to one.

A cancellation that arrives is handled: the service records a `cancelled` terminal result and publishes
no partial artifact, and [that result is what an idempotent replay
returns](contract-semantics.md#identifiers-and-idempotency).

**What is unproven is the delivery, on both transports.** No test drives a client-initiated cancellation
of real media work over a real transport, so the two SDK defaults above are read from the dependency
rather than observed. **Treat the per-operation deadline as the only stop you can rely on**, and do not
build a cancel button on this.

## Client Compatibility

**This server is dual-era.** Each connection is routed on the client's first frame: a request carrying
the `2026-07-28` `_meta` envelope opens a modern connection, and anything else — including the
`initialize` handshake — opens a handshake-era one, over the same handlers. `2024-11-05`, `2025-03-26`,
`2025-06-18`, and `2025-11-25` are served on that path. Two consequences are easy to get wrong:
`server/discover` advertising `2026-07-28` alone describes the modern path rather than the whole
surface, and so does the version list a `-32022` refusal names. Discovery itself is optional — a tool
call can be made directly, with no prior discovery and no `initialize`.

The revision a *particular* client negotiates is not a property to assume from that client's
documentation. The only authority is what the two actually negotiate, so measure it and record it. One
measurement exists: the SDK's own client at `mode="legacy"` negotiates a handshake-era revision over HTTP
(`tests/protocol/test_http_transport.py::test_a_handshake_era_client_reaches_the_same_tools`). **No
stdio negotiation is recorded**, so do not read the HTTP result as covering both.

**Every registered tool carries a `readOnlyHint`** — true for the tools that only read, false for the
ones that publish artifacts — so an interactive client need not prompt for confirmation on a read.

## Two Constraints a Client Cannot Work Around

These are contract decisions rather than protocol ones, and they decide what kind of client can drive
this server at all:

- **Every `SourceRef` needs a `workspace://` URI plus the expected SHA-256**, so a human typing a
  filesystem path into a chat window cannot invoke these tools directly. `list_workspace_inputs` is the
  answer: it takes no argument and reports each source's URI and checksum, so a caller obtains both
  without typing a path.
- **Workspaces are provisioned by a trusted runtime, not by a public tool.** There is no workspace
  create, upload, or download tool, and adding one would be an unauthenticated file-path entry point
  rather than a convenience.
