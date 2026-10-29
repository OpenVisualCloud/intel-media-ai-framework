---
read this when: a term in a request, a result, or a sibling document is unfamiliar, or you are unsure whether two similar-sounding terms name the same thing
owns: what a protocol, media, or contract term means to a caller of these tools
defers to: docs/using/error-codes.md for failure codes, docs/using/contract-semantics.md for the rules behind the terms
evidence: not applicable; this document defines words, not behaviour
---
# Glossary

The words a caller of these tools meets: on the wire, in the media, and in what a result carries.
Read this when a term in one of the documents beside it is unfamiliar.

**This document defines words. It does not assign responsibility**, and a term below is a name rather
than a claim about who owns the thing it names.

## MCP Protocol Terms

The canonical protocol is [MCP `2026-07-28`](https://modelcontextprotocol.io/specification/2026-07-28),
the current revision.

| Term | Meaning |
|---|---|
| Modern era | Protocol revisions `2026-07-28` and later. Version, identity, and capabilities travel as per-request metadata; there is no handshake and no session |
| Handshake era | Revisions `2025-11-25` and earlier. Establish a session with an `initialize` handshake. Written `handshake-era` where it qualifies a path, a client, or a notification. The SDK's own client opens one with `mode="legacy"`, which names that connect mode rather than the revisions |
| Dual-era | A server or client that supports both eras |
| `server/discover` | Mandatory RPC returning supported protocol versions, capabilities, extensions, and server identity in one request. Clients may skip it and call a tool directly |
| `_meta` | Per-request metadata carrying `io.modelcontextprotocol/protocolVersion`, client info, and client capabilities |
| Streamable HTTP | The HTTP transport: one POST per JSON-RPC message to a single MCP endpoint; the response is either one JSON object or an SSE stream scoped to that request |
| Routing headers | `MCP-Protocol-Version` (all requests), `Mcp-Method` (all requests), and `Mcp-Name` (`tools/call`, `resources/read`, `prompts/get`). Values must match the request body |
| `HeaderMismatch` | JSON-RPC error `-32020`, returned with HTTP 400 when a required routing header is missing or disagrees with the body |
| `UnsupportedProtocolVersionError` | JSON-RPC error `-32022`, listing the versions the server does support |
| `resultType` | MCP-level completion of the exchange, normally `complete`. A separate vocabulary from the application `status` this repository returns inside a tool result |
| MRTR | Multi Round-Trip Requests ([SEP-2322](https://modelcontextprotocol.io/seps/2322-MRTR)). Instead of the server sending its own request, it returns an `InputRequiredResult`; the client retries the original request with `inputResponses`. This repository's P0 tools never return one |
| Tasks extension | Standard optional extension (`io.modelcontextprotocol/tasks`) for long-running work with durable handles. Not advertised in P0 |
| Subscriptions | `subscriptions/listen` opens the only long-lived stream, carrying list-change and resource-update notifications. Request-scoped progress never travels on it |

Removed in `2026-07-28` and therefore never implemented here: `Mcp-Session-Id`, the GET SSE
stream, `Last-Event-ID` stream resumption, and server-initiated JSON-RPC requests on a
response stream.

## Media Terms

| Term | Meaning |
|---|---|
| PTS | Presentation timestamp. The time a frame or sample is shown or played. Always integer nanoseconds in contracts |
| DTS | Decode timestamp. May differ from PTS when B-frames are present |
| Source time | The timestamp reported on the selected source stream, never overwritten |
| Normalized time | Source time minus the earliest valid selected-stream timeline origin |
| Half-open range | `[start_ns, end_ns)`. The end value is excluded, so adjacent ranges never overlap or duplicate evidence |
| Discontinuity | A break in timeline continuity (seek, edit, reconnect, gap). Increments a sequence number and records a reason |
| VFR | Variable frame rate. Frame times must come from PTS, never from frame index times a nominal rate |
| GOP | Group of pictures. The span between codec access points |
| Technical keyframe | A codec access point, derived from parser/decoder metadata. A timestamp record used for seek and chunk correctness, **not** an image and **not** a quality claim |
| Representative frame | A frame chosen to visually represent a scene. A different concept with a separate contract; a technical keyframe may be a candidate but is not automatically representative |
| Caps | GStreamer capabilities: the negotiated media format between two pipeline elements |
| EOS | End of stream. A finite pipeline must reach EOS, error, or cancellation, then `NULL` |
| `NULL` | The GStreamer state a pipeline must return to on every terminal path so resources are released |
| Bus | The GStreamer message channel carrying `ERROR`, `WARNING`, and `EOS`. Tests wait on bus messages, never on sleeps |
| GStreamer | The media engine that opens video and audio files |
| DL Streamer and OpenVINO | Software used when a tool needs a local AI model to inspect video frames |

## Repository Concepts

| Term | Meaning |
|---|---|
| Tool | One atomic MCP capability with a single authorization, execution, and retry boundary |
| Workspace | An opaque application handle scoping sources, artifacts, and operations. It is not an MCP transport session |
| Artifact | An immutable derived file returned as a reference with a typed manifest, checksum, media type, size, and time range. Media never travels inside a result, and an artifact is output only |
| Evidence | What *supports* an observation: the exact source or artifact target plus a temporal or spatial selector |
| Lineage | How an observation was *produced*: tool contract, pipeline, configuration, model, and prompt-profile versions |
| Idempotency key | A caller-supplied key scoped by principal, tenant, workspace, and tool contract version, used to replay an expensive operation safely |
| Operating envelope | The frozen media limits in [Tool Contract Semantics](contract-semantics.md#media-operating-envelope) |
| Published contract schema | A versioned JSON Schema generated from this repository's own contract models, so a caller can read what a tool returns. Identified as `urn:imf:media-mcp:<family>:<version>` and sealed per version, so a shape cannot change under an unchanged identifier |
| Backend | Which runtime implements a tool: `gstreamer` or `dlstreamer` in the pinned container, or `inference-api` for a hosted model |
| Inference API | The OpenAI-compatible HTTP endpoint another team operates, serving the bigger models this repository calls but does not host |
| Mock-transport evidence | A tool proved against a faked HTTP transport. It shows the client is correct about what it sends and how it reads a reply. **It is never evidence that the real endpoint accepts it** |
| Live-endpoint evidence | A tool proved against the real inference endpoint. Only this can claim the tool works in the integrated system, and it never borrows mock-transport evidence |
| Model identity | The exact model family, revision, weights, and license represented in lineage |
| Model profile | A versioned alias that binds model identity and serving/runtime configuration; production use also requires governance, quality, hardware-policy, and product-admission decisions |
| PoC test profile | A repository-frozen model/runtime configuration used to prove mechanics and deterministic tests; it is not a production model selection or approval |
| Detection profile | What `detect_objects` names by `detection_profile_id` and `detection_profile_version`: one installed object-detection model together with the device, input geometry, label set, and confidence threshold it runs at. You pick a profile and supply none of those. `coco-detection-v1`, version 1, is the one this repository installs by default |
| Analysis profile | What `detect_video_events` names by `analysis_profile_id` and `analysis_profile_version`: a model as above **plus** the reducer, event vocabulary, and analysis frame rate and size that turn observed frames into typed events. Nothing installs one by default, so that tool is absent unless an operator added a profile package — [what you configure decides which tools exist](setup.md#what-you-configure-decides-which-tools-exist), and [Installing an Analysis Profile](analysis-profiles.md) is how one is written |
| ASR | Automatic speech recognition, which turns audio into timestamped text |
| VLM | A vision-language model, which describes visual content such as a sampled frame |
| Embedding | A numerical representation of meaning used to find semantically similar text or visual observations |
| RAG | Retrieval-augmented generation; retrieve authorized evidence first, then generate an answer grounded in that evidence |
| RAG registration | The preparation-time handoff that makes prepared media metadata available for embedding and indexing; it does not answer a query, and no tool here performs it |
| Fixture | A small example file kept for repeatable tests |
| Container | An isolated Linux environment with the required media software already installed. Docker runs it |
