# API reference

[architecture](architecture.md) · [configuration](configuration.md) · [security & limitations](security-and-limitations.md)

The Search MCP Server ([video-curation-search/src/search/search_server.py](../src/search/search_server.py))
exposes **nine MCP tools and one HTTP route**. MCP is the interface: there is no
REST mirror of the tools, and `/health` exists only for the deployment's
readiness probe.

| Transport | Address |
|---|---|
| MCP (Streamable HTTP, stateless), from another container on the Compose network | `http://video-curation-search:8000/mcp` |
| MCP from the host | `http://127.0.0.1:<VIDEO_SEARCH_PORT>/mcp` (published on loopback only, default 8000) |
| Health probe | `GET /health` |

The published port comes from `VIDEO_SEARCH_PORT` in `mcp-servers/.env`, not from
this document; see [configuration.md](configuration.md) for the defaults and how to
change them.

## How to read this reference

Argument and result schemas are declared once in
[video-curation-search/src/search/contracts.py](../src/search/contracts.py) and attached to every tool, so the
`inputSchema` and `outputSchema` a calling model reads already name each field,
its type and its units. **This page is that schema in prose** — every argument
and every result field of every tool, with the constraint the server actually
enforces.

Values inside the JSON blocks are **placeholders, not sample data**:

| Notation | Means |
|---|---|
| `<content_id>`, `<chunk_id>`, `<artifact_id>`, `<uri>`, `<sha256>` | An identifier or locator you copy from a previous result; never one you compose. |
| `<int>`, `<float>`, `<bool>`, `<string>` | A value of that JSON type. |
| `<start_ns>`, `<end_ns>` | Integer nanoseconds on the asset's own timeline. |
| `<EMBEDDING_MODEL>`, `<RERANK_MODEL>` | The tenant's embedding model and the search's reranker: a model from `EMBEDDING_MODELS` or `RERANK_MODELS`, the deployment default when none was chosen ([configuration.md](configuration.md)). |
| `"anything else in quotes"` | A **literal** the server really emits — an enum member, a status string, an error message. Those are contract, not example. |

The authoritative machine-readable schema is the running server's own, so prefer
it over any document when they disagree:

```python
# every tool's name, description, inputSchema and outputSchema, from the live server
from fastmcp import Client

async with Client("http://<host>:<port>/mcp") as client:
    for tool in await client.list_tools():
        print(tool.name, tool.input_schema, tool.output_schema)
```

## The nine tools

| Tool | What it is for | Reads/writes | `readOnly` | `destructive` | `idempotent` | `openWorld` |
|---|---|---|---|---|---|---|
| [`search`](#search) | Find moments by description | reads the index; calls the gateway | ✔ | ✘ | ✔ | ✔ |
| [`retrieve_evidence`](#retrieve_evidence) | Resolve moments to provenance, or list a time window | reads the index only | ✔ | ✘ | ✔ | ✘ |
| [`get_index_state`](#get_index_state) | Ask whether an asset, or a job's work, is searchable | reads the index only | ✔ | ✘ | ✔ | ✘ |
| [`index_chunk`](#index_chunk) | Make derived moments searchable | **writes** the index; calls the gateway | ✘ | ✘ | ✔ | ✔ |
| [`create_text_embedding`](#create_text_embedding) | Embed one text, for diagnosis | writes nothing; calls the gateway | ✔ | ✘ | ✔ | ✔ |
| [`reindex`](#reindex) | Re-embed rows onto the current model | **writes** the index; calls the gateway | ✘ | ✘ | ✔ | ✔ |
| [`delete_content`](#delete_content) | Permanently remove an asset, or one kind of its moments | **deletes** from the index only | ✘ | ✔ | ✔ | ✘ |
| [`select_embedding_model`](#select_embedding_model) | Choose a tenant's embedding model while its index is empty | **writes** one setting row | ✘ | ✘ | ✔ | ✘ |
| [`clear_index`](#clear_index) | Permanently remove everything a tenant's index holds | **deletes** from the index only | ✘ | ✔ | ✔ | ✘ |

`openWorldHint` follows one rule with no exceptions: **true exactly when a tool
calls a model on the shared LiteLLM gateway**. `delete_content` and `clear_index`
change what other callers see but call no model, so they are closed-world, and so is
`select_embedding_model`, which records a choice without calling the model it names. The table is
enforced by
[video-curation-search/tests/contract/test_advertised_surface.py](../tests/contract/test_advertised_surface.py),
not just documented here.

Two capabilities are deliberately **not** tools:

| Folded away | Where it went |
|---|---|
| `rerank_results` | `search` reranks its own candidate pool on every call. |
| `list_chunks_in_time_range` | `retrieve_evidence` takes `from_ns`/`to_ns` instead of a `chunk_id`. |

### Conventions that apply to every tool

- **Time is nanoseconds** on the asset's own timeline: `0` is its first frame,
  one second is `1_000_000_000`. Ranges are half-open `[from_ns, to_ns)` and match
  by **overlap**, not containment.
- **Identifiers are copied, never composed.** `content_id` is the `source.source_id`
  media-processing reports for the source media on every result (`sha256:<hex>`),
  exactly as upstream gave it, so a caller holding media that is not indexed yet takes
  it from `probe_video`. `chunk_id` is an opaque per-moment key only this server's
  results carry. No tool converts a checksum, filename, title, URI or timecode into
  either.
- **Most wrong arguments fail silently.** A mistyped `tenant`, an invented
  `content_id`, a `chunk_id` built from a timestamp, and a window given in
  seconds instead of nanoseconds all return an empty result rather than an
  error. A classification outside `public`, `internal`, `confidential` and
  `restricted` is the exception: it fails schema validation. So do values
  Postgres could not store: a NUL (U+0000) character in any text argument, an
  integer above 9223372036854775807, and a window whose `from_ns` is greater
  than its `to_ns` (an equal pair is an empty window and matches nothing).
  The failure names the argument and the reason and repeats nothing the caller
  sent.
- **Failures nobody foresaw say nothing about the deployment.** A database or
  gateway error reaches the caller as a fixed message (`Error calling tool
  '<name>'`, or for the embedding gateway `the embedding service could not embed
  the text; ...`), and `index_chunk` reports a failed write or embedding with a
  fixed `reason`; the detail is in the server log only. Refusals the server
  chose to make keep their own message.
- **Classification filtering fails closed.** Every asset carries one of those
  four classifications, and every moment a copy of it. `search` and
  `retrieve_evidence` return only the classifications in
  `allowed_classifications`; omitting it applies `DEFAULT_ALLOWED_CLASSIFICATIONS`
  (`public,internal` by default), so `confidential` and `restricted` content is
  returned only when a caller lists it. This is a filter, not authorization.
- **No media bytes, for any classification.** Byte access is deferred for every
  classification, not only restricted ones. This is a property of the server, so
  each tool states it in its own description rather than carrying a constant
  status string on every response or every moment. What you get is text, time
  ranges, URIs and artifact references only.
- **Results are closed allow-lists.** Every result model sets
  `extra="forbid"` and is populated by an explicit projection in `wire.py`, so a
  column added to a table cannot surface in a payload. Anything an operator needs
  for diagnosis goes to `search_trace`, not to the caller.
- **Every read leaves a record, or returns an error.** `search` writes a
  `search_trace` row and `retrieve_evidence`, `get_index_state` and
  `create_text_embedding` a `read_audit` row, each with the caller's `job_id` when
  one is passed. A call whose record
  cannot be written fails instead of returning a result nobody could account for.
- **Every returned moment carries its access policy**: the tenant it was read
  from, its classification, and whether the caller's `allowed_classifications` or
  the deployment default admitted it. It describes the filter this server applied,
  never an authorization of the caller.
- **Anything read once per item drops its null fields; anything read once per call
  keeps them.** A moment, an observation, an artifact reference and a per-bundle
  index outcome all appear once per element of a list you did not bound, so there a
  null is a key repeated at no benefit and it is left out entirely. A per-call
  result keeps its nulls, because the saving is a handful of keys and on the
  diagnostic tools the null is the answer: `reranker_model` null means nothing was
  reranked, and `get_index_state`'s nulls mean nothing is indexed. Exactly two per-item nulls are
  kept for that same reason, and they are the only exceptions: `rerank_score`, whose
  null means the moment was not reranked, and `observations`, whose null means they
  were not looked up. The advertised
  `outputSchema` declares every field in both cases, and no omittable field is ever
  schema-`required`, so a payload is always a valid subset of what was advertised.
- **`tenant` is deployment configuration**, not a search filter. Omitted, it is
  the deployment's `DEFAULT_TENANT`, resolved on every call. Every read and write
  is scoped to it, and another tenant's content answers exactly like content that
  does not exist. `clear_index` is the one exception: it takes no default and needs
  the tenant twice.
- **Each tenant has one embedding model; each search picks its reranker.** Every
  moment a tenant indexes and every query it searches is embedded with the tenant's
  model, the one `select_embedding_model` chose or else `EMBEDDING_MODEL`, because
  vectors from two models are not comparable. It changes only while the tenant's
  index is empty. The reranker is `search`'s `model_id`, from `RERANK_MODELS`. Every
  model argument is named `model_id`, and each description says which model it means;
  `reindex` keeps its older `model` argument.
- **A call holds a database connection only while it is using one**, never across
  a model-gateway call and never two at once. So a `search` takes one connection
  for its retrieval SQL, gives it back, reranks holding nothing, then takes one
  briefly to record its trace. Nothing is held between calls; the MCP session is
  stateless. This is why concurrency scales with the connection pool rather than
  collapsing at half of it - see
  [architecture.md](architecture.md#connection-lifetime-and-request-bounds).
- **Every call is bounded, and the four read tools say which bound they hit.**
  `search`, `retrieve_evidence`, `get_index_state` and `create_text_embedding`
  each fail with an error naming the budget they exceeded, which means
  narrow the request or retry, not that the index is broken. A saturated server
  fails its connection checkout in seconds rather than appearing to hang.
- **The two writers are bounded by their input, not by a clock.** `index_chunk`
  and `reindex` commit incrementally, so neither is cut off part-way: aborting
  would discard the report of what already committed. Instead every argument that
  decides a call's cost (`bundles`, `query`, `text`, `limit`) advertises a ceiling
  in the schema, and a call over one is refused before any work starts.
  `delete_content` is bounded by the one asset it names and runs in a single
  transaction.

---

## `search`

Advertised title: *"Search indexed video and audio moments."*

### What it does

The discovery entry point, and the only tool that takes natural language. Given a
description of a moment, it returns the indexed moments whose text best matches
it, best first, already reranked.

Each call runs this pipeline, all inside the one request:

1. **Embed the query** through the gateway's embedding model. If this fails the
   call fails — it never degrades to keyword-only.
2. **Dense leg** - cosine similarity against each moment's vector (HNSW index),
   restricted to the `tenant`, optionally to one `content_id`, optionally to a
   `from_ns`/`to_ns` window or a `source_type`, always to the allowed
   classifications, and to rows that actually have a vector.
3. **Keyword leg** (`strategy: "hybrid"` only) - Postgres full-text search over
   the moment's generated `tsvector`, ranked by `ts_rank_cd`, under the same
   `tenant`/`content_id`/`from_ns`-`to_ns`/`source_type`/classification filters
   as the dense leg.
4. **Fuse** the two legs by Reciprocal Rank Fusion (`rrf_k = 60`), so a moment
   both legs found outranks one that only one leg found.
5. **Rerank** the fused pool with the cross-encoder model. This is unconditional
   and not separately callable.
6. **Collapse near-duplicates** - candidates of the same `content_id` and
   `source_type` with byte-identical `fused_caption`, in time order each
   touching or overlapping the run so far, or for video frames starting no more
   than 2 s after its latest end (the shape one continuous shot's
   repeatedly-sampled frames take), are merged into one entry: the
   highest-ranked member survives with its `start_ns`/`end_ns` widened to the
   merged span, so a reranked pool is not one scene repeated across the result
   instead of distinct moments. For frames the merged span can include
   stretches no collapsed moment describes, such as a frame the pool did not
   retrieve.
7. **Truncate** to `top_n` and project each row to the wire shape through
   `wire.py` (time range to `start_ns`/`end_ns` plus a formatted `timecode`,
   decimals to floats, the two per-leg scores collapsed into `matched_by`, the
   pool's own order score published as `retrieval_score`, the moment's `modality`
   and its `access_policy`).
8. **Trace** the call into `search_trace`, with the caller's `job_id`: the
   request's parameters; the candidate counts (pool size, rows asked of each leg,
   rows each leg returned, distinct moments after fusion and after collapsing, rows
   returned, effective `hnsw.ef_search`); each returned moment by (`content_id`,
   `chunk_id`) with its retrieval, per-leg and rerank scores, classification and
   `duplicate_count`; the embedding model, revision and `vector_namespace` and the
   reranker model and revision the query was sent to (revisions from configuration,
   null when unpinned); and the access-policy decision the results carry with the
   reranker's outcome. A search narrowed to a `content_id` that returned nothing
   also records whether another tenant holds that content, which the caller never
   sees. This runs *before* the projection, because the per-leg scores it records
   are exactly the fields the projection drops. It fails closed: a trace that
   cannot be written within `SEARCH_TRACE_BUDGET_S` fails the call instead of
   returning results.

The pool sizes are derived from `top_n`, not configurable per call: retrieval is
asked for `min(max(top_n * 3, 30), 100)` candidates. In `hybrid` mode each of the
two legs is then separately asked for `max(pool * 5, 50)` rows before fusion; in
`dense` mode there is no second leg, so the single retrieval call gets the pool
size itself with no `* 5` widening. Reranking and duplicate collapsing always run
over whatever the retrieval step produced, and only `top_n` survive truncation. A
larger `top_n` therefore widens the pool; nothing narrows it.

**What it does not do.** It does not return provenance, artifact references, or
the underlying observations (that is `retrieve_evidence`), does not return media
bytes, does not index or modify anything, does not accept a vector, and has no
identifier-plus-timecode fallback: a `content_id` you do not know can only be
discovered by describing what is in the asset. Its own `from_ns`/`to_ns` narrow
which moments are even candidates for a query - they do not turn `search` into
an unranked time-window browser; use `retrieve_evidence` for that.

**Matching is over indexed text only** - the captions and detected-object labels
`index_chunk` fused into each moment, and, for a `transcript_segment` moment, the
spoken words themselves. Speech is never fused into a frame or event moment, so a
question about what was said has to be searched with
`source_type="transcript_segment"`. Content that is on screen but was never
described is not findable, however good the query.

### Input

| Argument | JSON type | Constraint | Default | Meaning |
|---|---|---|---|---|
| `query` | string | 1 - 2000 chars | *required* | What you are looking for, phrased as a caption would describe the moment. The ceiling is far past any real description; it is there so a runaway prompt cannot be embedded and full-text-parsed as a query. |
| `tenant` | string \| null | non-empty | `null` → `DEFAULT_TENANT` | Index partition to read. Omit it unless you were given one. |
| `top_n` | integer | 1 – 100 | `10` | Maximum moments to return. Also scales the reranked pool. |
| `content_id` | string \| null | — | `null` | Restrict to one asset. Omit to search the whole tenant corpus, which is how a `content_id` is discovered. |
| `strategy` | `"hybrid"` \| `"dense"` | enum | `"hybrid"` | `hybrid` fuses the dense and keyword legs; `dense` runs embedding similarity only. |
| `allowed_classifications` | (`"public"` \| `"internal"` \| `"confidential"` \| `"restricted"`)[] \| null | at least 1 item | `null` → `DEFAULT_ALLOWED_CLASSIFICATIONS` | The classifications to return. Omitting it returns the deployment default (`public,internal` unless configured otherwise); `confidential` and `restricted` are returned only when listed. An empty list or another label is a validation error. |
| `from_ns` | integer \| null | 0 - 9223372036854775807 | `null` | Optional start of a time window narrowing which moments are candidates. Requires `to_ns`; pass both or neither. Does not replace `query`, which is always required. |
| `to_ns` | integer \| null | 0 - 9223372036854775807 | `null` | Optional end of the time window, exclusive. A moment is kept when it overlaps `[from_ns, to_ns)` at all, not only when it fits entirely inside. Requires `from_ns`. |
| `source_type` | `"video_frame"` \| `"video_event"` \| `"transcript_segment"` \| null | enum | `null` | Restrict to one kind of moment. Omit to search every kind. |
| `job_id` | string \| null | 1 - 256 chars | `null` | The caller's opaque job identifier, recorded on this call's trace. Never generated by this server. |
| `model_id` | string \| null | 1 - 256 chars | `null` → `RERANK_MODEL` | The **reranker** that orders the pool, one of `RERANK_MODELS`. Not the embedding model: the query is always embedded with the tenant's. A model not offered is refused with the list that is, before any work. |

### Output — `SearchResult`

```jsonc
{
  "reranker_model": "<RERANK_MODEL>", // null exactly when every chunk's rerank_score is null
  "embedding_model": "<EMBEDDING_MODEL>", // the tenant's, which embedded the query
  "chunks": [
    {
      "content_id": "<content_id>",
      "chunk_id": "<chunk_id>",
      "timecode": "00:00:41.800-00:00:42.200",  // omitted when either bound is unknown
      "start_ns": <start_ns>,
      "end_ns": <end_ns>,
      "fused_caption": "<the indexed text of this moment>",
      "source_type": "video_frame",  // or "video_event" | "transcript_segment"
      "modality": "visual",          // "speech" for a transcript_segment
      "matched_by": "both",          // or "semantic" | "keyword"; always "semantic" in dense mode
      "access_policy": {
        "tenant": "<tenant>",
        "classification": "internal", // or "public" | "confidential" | "restricted"
        "admitted_by": "caller"       // or "default"
      },
      "retrieval_score": <float>,    // the pool's order before reranking
      "rerank_score": <float>,       // null means NOT reranked - see below
      "duplicate_count": <int>       // 1 means no near-duplicates were collapsed into this entry
    }
  ]
}
```

**A chunk carries only the fields it has a value for**, per the null convention
above: a moment with no recorded span has no `timecode` key at all, and
`rerank_score` is the exception whose null stays visible. `reranker_model` sits on the response
rather than on each chunk, so it keeps its null too.

| Field | Type | Meaning |
|---|---|---|
| `reranker_model` | string \| null | Which model produced every chunk's `rerank_score` in this response - one value for the whole call, not per chunk. Null exactly when they are. |
| `embedding_model` | string | The tenant's embedding model, which embedded the query and every moment searched. |
| `chunks[]` | `RankedChunk[]` | Best first. An empty list is a valid answer, not an error. |
| `…content_id` | string | The asset this moment belongs to. Pass it back to narrow later calls. |
| `…chunk_id` | string | This moment's opaque key. The address `retrieve_evidence` and `get_index_state` accept. |
| `…timecode` | string \| null | The moment's span as `HH:MM:SS.mmm-HH:MM:SS.mmm`, pre-formatted from `start_ns`/`end_ns` so it never has to be derived by dividing nanoseconds. Omitted when either bound is unknown, rather than half-formatted. |
| `…start_ns` / `…end_ns` | int \| null | The same span in nanoseconds, half-open. These are what other tools take as arguments; `timecode` is for reading. |
| `…fused_caption` | string | The text this moment was matched on: captions plus a detected-objects sentence for a frame or event moment, the spoken words for a `transcript_segment` moment - never both, because speech is not fused into visual text. What you may paraphrase; quote from `retrieve_evidence` instead. |
| `…source_type` | `"video_frame"` \| `"video_event"` \| `"transcript_segment"` | What kind of moment it is: a sampled frame, a detected event, or an ASR segment. |
| `…modality` | `"visual"` \| `"speech"` | `"speech"` for a transcript segment, whose text is what was said; `"visual"` for a frame or event moment. |
| `…matched_by` | `"semantic"` \| `"keyword"` \| `"both"` | Which retrieval signal found the moment. `"both"` is the strongest evidence it is genuinely on topic. `"keyword"` alone on a conceptual query is the shape a wrong-sense word match takes, so read the caption before relying on it. Always `"semantic"` in `dense` mode, which never runs the keyword leg; it is reported there too because it says which kind of number `retrieval_score` is. |
| `…access_policy` | object | `tenant` (the partition read), `classification` (the asset's label, recorded when it was indexed) and `admitted_by` (`"caller"` when the caller's `allowed_classifications` admitted it, `"default"` when the deployment default did). A statement about the filter applied, not about who is asking. |
| `…retrieval_score` | float | The score retrieval ordered the candidate pool by before reranking: the fused RRF score under `hybrid`, cosine similarity under `dense`. Comparable only within one response. When `rerank_score` is null, the results are in this score's order. |
| `…rerank_score` | float \| null | The cross-encoder score the returned order is sorted by. **Null means these results were NOT reranked** - do not report them as reranked. Not a relevance percentage and not comparable between queries. |
| `…duplicate_count` | int | How many near-duplicate moments were collapsed into this entry. 1 means none were; when greater than 1, `start_ns`/`end_ns` already cover the merged span, not just this one representative's own instant, and for frames may include stretches no collapsed moment describes. |

The result is a **closed allow-list** (`extra="forbid"` on every model in
`contracts.py`, projected through `wire.py`): a field reaches a caller only by
being declared and described there, so a column added to `fusion_chunk` cannot
appear in a payload by being selected. What an operator needs to diagnose a query
goes to `search_trace` instead, which reads the rows before the projection.

**There are no relevance percentages here, and none can be derived.** Two scores
are published: `retrieval_score`, the number retrieval ordered the pool by, and
`rerank_score`, the number the result is sorted by. Neither is calibrated or
comparable between queries or strategies. The two per-leg scores behind a hybrid
`retrieval_score` are recorded in `search_trace` and are not published: they are
not comparable with each other, and `matched_by` is the part of them a caller can
act on. The order is the ranking; do not restate it as a percentage, and do not
re-sort by either score.

**`embed_status` is not reported.** Every leg matches a moment by its stored vector
and `vector_namespace`, not by its status: a result was embedded under the model the
tenant currently queries with. A moment whose vector a superseded model built,
including one `reindex` has marked `stale` but not yet re-embedded, is simply absent.
`get_index_state`'s `searchable`/`stale` counts say how much of an asset that leaves
findable.

### Behaviour and failure modes

| Situation | What happens |
|---|---|
| Reranker unreachable, malformed (not JSON, or not exactly one finite score per candidate), or just too slow | The search still answers, in retrieval's order, with `rerank_score` and `reranker_model` null. A null score is the signal - no score is ever invented. The reranker's own request timeout is what makes this reachable for a slow reranker rather than only an unreachable one. |
| Embedding gateway unreachable or answering with an error | The call **raises** a fixed message (`the embedding service could not embed the text; ...`) that names no URL; the gateway's own error is in the server log. It never returns an empty list to mean "the gateway is down". |
| The whole call outlives its budget | Raises an error naming the budget in seconds. Narrow the request or retry; it does not mean the index is broken. |
| Every connection in the pool is busy | Fails after `PG_POOL_ACQUIRE_TIMEOUT_S` (logged as `PoolTimeout` and masked to `Error calling tool 'search'` for the caller). The server is saturated, not broken; retry. |
| `from_ns` given without `to_ns`, or vice versa | Raises `pass both from_ns and to_ns to narrow by time, or neither`. |
| `from_ns` greater than `to_ns` | Raises `from_ns must not be greater than to_ns: the window is [from_ns, to_ns)` before the query is embedded. |
| `model_id` names a reranker not in `RERANK_MODELS` | Raises, naming the rerankers that are offered. Nothing is embedded or read. |
| The tenant's stored embedding model is no longer in `EMBEDDING_MODELS` | Raises, naming the model. Offer it again, or clear the tenant and select another. |
| `search_trace` write fails or outlives `SEARCH_TRACE_BUDGET_S` | The call **raises** `RecordNotWritten` ("search could not record its trace, so its results are withheld; retry") and returns no results. A search that cannot be accounted for is not returned. |
| Nothing matches | Empty `chunks`, no error. Same answer for a wrong tenant or `content_id`, content of a classification the filter excludes, a moment with no vector, and content that was never described. Use `get_index_state` to tell those apart. |

---

## `retrieve_evidence`

Advertised title: *"Resolve moments to their source and evidence."*

### What it does

The identifier-addressed read path: it answers *"what is at this address in the
index"*, for one asset, in two modes — and exactly one mode per call.

**Single-moment mode (`chunk_id`)** is the citation path. Call it once per moment
you are about to quote, cite or show. It runs four queries:

1. the moment's row joined to its `source_asset`, giving the source URI and the
   artifact references - the provenance `search` deliberately omits;
2. the `text_observation` rows behind it - its captions - each with its own
   modality and confidence;
3. the `detection` rows behind it, confidence-sorted, each with its label, box
   and its own crop reference - every detected box regardless of the confidence
   floor `index_chunk` applies to search's own `Objects:` text;
4. any transcript-segment *moment* overlapping this moment's time span - a
   different `fusion_chunk` row entirely, reported as
   `modality: "transcript_segment"` - so spoken words that were not fused into
   the caption still surface. Each segment is filtered by the same `tenant`
   and `allowed_classifications` as the moment itself, so a visible moment
   never carries speech the caller could not retrieve directly.

**Time-window mode (`from_ns`/`to_ns`)** is the browser: what exists between two
timestamps. It runs **one** query and returns the moments overlapping the
half-open window, ordered by start time, with the observation lookups skipped.
It is **paged**: at most `limit` moments, 50 by default and 200 at the most, from
`offset` onwards. Skipping the observations bounds the payload per moment but not
the number of moments, and a window can be a whole asset - an hour sampled once a
second is thousands of rows - so the page bound is what keeps one call from
returning a timeline dump. A full page does not mean the window ended there.
Ordering carries the chunk key after the start time, because two moments can begin
at the same instant and paging over a partial order lets a row land on two pages or
on none.

Both modes apply `allowed_classifications` (or its default) in SQL, resolve provenance from
`source_asset`, and never expose the internal primary key of a row.

**Every call is audited.** Before anything is returned, the call writes a
`read_audit` row in the same transaction as its read: the tenant, the caller's
`job_id`, the asset, the mode with its chunk key or window and page, the chunk keys
actually returned, and the classification list with who chose it. When nothing was
found, the row also records whether the asset exists under another tenant; the
caller only ever sees the empty list. A call whose audit cannot be written raises
`RecordNotWritten` and returns no evidence.

**What it does not do.** It takes no query and does no ranking or scoring — a
window is time-ordered, not relevance-ordered, so read the returned text and
judge it. It cannot span assets (`content_id` is required), cannot enumerate
assets, and returns no media bytes.

### Input

| Argument | JSON type | Constraint | Default | Meaning |
|---|---|---|---|---|
| `content_id` | string | non-empty | *required* | The asset, as the media-processing `source_id` copied from an earlier result. |
| `chunk_id` | string \| null | — | `null` | **Single-moment mode**: exactly that moment, with its observations resolved. |
| `from_ns` | integer \| null | 0 - 9223372036854775807 | `null` | **Time-window mode**, inclusive start. Requires `to_ns`. |
| `to_ns` | integer \| null | 0 - 9223372036854775807 | `null` | Window end, exclusive. Requires `from_ns`. |
| `limit` | integer \| null | 1 - 200 | `50` | Window mode only: page size. A window is not ranked, so this drops the *later* moments in the window, not the less relevant ones. |
| `offset` | integer \| null | 0 - 9223372036854775807 | `0` | Window mode only: moments to skip from the start of the window. Page two is `offset=limit`. Narrowing `from_ns`/`to_ns` is usually better than paging. |
| `tenant` | string \| null | non-empty | `null` → `DEFAULT_TENANT` | Index partition to read. Omit it unless you were given one. |
| `allowed_classifications` | (`"public"` \| `"internal"` \| `"confidential"` \| `"restricted"`)[] \| null | at least 1 item | `null` → `DEFAULT_ALLOWED_CLASSIFICATIONS` | Same semantics as on `search`; applied in SQL in both modes. A moment it excludes answers as one that does not exist. |
| `job_id` | string \| null | 1 - 256 chars | `null` | The caller's opaque job identifier, recorded on this call's audit row. Never generated by this server. |

`content_id` is the only schema-required argument, because "exactly one of
`chunk_id` or `from_ns`+`to_ns`" cannot be expressed in a JSON schema. The
handler enforces it and **raises before opening a database connection**:

| Given | Error |
|---|---|
| `chunk_id` **and** `from_ns`/`to_ns` | `pass either chunk_id or from_ns/to_ns, not both…` |
| neither | `pass either chunk_id (one moment, with its observations) or from_ns and to_ns…` |
| `from_ns` alone, or `to_ns` alone | `time-window mode needs both from_ns and to_ns` |
| `from_ns` greater than `to_ns` | `from_ns must not be greater than to_ns: the window is [from_ns, to_ns)` |
| `limit` or `offset` beside `chunk_id` | `limit and offset apply to time-window mode only…` - one moment has nothing to page through, and accepting the argument would answer as though it had been applied |

### Output — `Evidence[]`

A list in **both** modes; a single moment comes back as a list of one.

```jsonc
[
  {
    "content_id": "<content_id>",
    "chunk_id": "<chunk_id>",
    "timecode": "00:00:41.800-00:00:42.200",  // omitted when either bound is unknown
    "start_ns": <start_ns>,
    "end_ns": <end_ns>,
    "fused_text": "<the indexed text of this moment>",
    "discontinuity": false,            // true when upstream measured a timeline break inside it
    "source_type": "video_frame",      // or "video_event" | "transcript_segment"
    "modality": "visual",              // "speech" for a transcript_segment
    "access_policy": {"tenant": "<tenant>", "classification": "internal", "admitted_by": "default"},
    "source_uri": "<uri>",             // provenance to cite; a reference, not a download
    "frame_uri": "<uri>",              // the one frame this moment's detections sit in
    "artifacts": [                     // thumbnail/audio only; often empty
      {"kind": "audio", "uri": "<uri>"}
    ],
    "observations": [
      {
        "modality": "vlm_caption",     // free-form; this pipeline writes vlm_caption (whole frame),
                                       // entity_caption (region), scene_caption (event), detection
                                       // (one row per detected box, confidence-sorted, regardless of
                                       // the confidence floor applied to search's Objects: text),
                                       // and transcript_segment (an independently-indexed
                                       // transcript_segment moment whose own time span overlaps
                                       // this moment's)
        "content": "<one caption, detected label, or spoken line, verbatim>",
        "confidence": <float>,         // omitted when the producing tool reported none
        "start_ns": <start_ns>,        // transcript text; omitted for captions and detections
        "end_ns": <end_ns>,
        "box": {"x_min": 0.11, "y_min": 0.42, "x_max": 0.3, "y_max": 0.88}, // detection only, 2 dp
        "crop_uri": "<uri>"            // detection only, when a crop was written
      }
    ]
  }
]
```

Every entry grants references and text only, for every classification - byte access is deferred
pending the upstream artifact-access API. That is a fixed, server-wide fact, stated here and in the
tool's own description rather than repeated as a field on every moment.

**An observation only carries the keys its own kind has.** The six modalities share one model, so a
caption has no `box` and a detection no time span. Absent keys are omitted from the payload rather
than serialized as nulls, which is why the example above shows every possible key but no real
observation carries all of them. The advertised `outputSchema` still declares and describes each one,
so the contract remains complete.

**The same holds for the moment itself.** A field with no value is dropped rather than sent as an
explicit null, so a transcript segment carries no `frame_uri` key. `observations` is the one
exception, for the reason at the end of this section: its
null is load-bearing.

| Field | Type | Meaning |
|---|---|---|
| `content_id` / `chunk_id` | string | Echoed back verbatim, so a result is self-describing. |
| `timecode` | string \| null | The moment's span as `HH:MM:SS.mmm-HH:MM:SS.mmm`. Null when either bound is unknown, rather than half-formatted. |
| `start_ns` / `end_ns` | int \| null | The same span in nanoseconds, half-open. |
| `fused_text` | string | The same value `search` reports as `fused_caption`. |
| `discontinuity` | bool | True when media-processing measured a break in the source timeline (a gap or timestamp jump) inside this moment's span, so its timecode may not map evenly onto the media. Always present, in both modes. |
| `source_type` | `"video_frame"` \| `"video_event"` \| `"transcript_segment"` | What kind of moment it is, the same value `search` reports. Always present, in both modes. |
| `modality` | `"visual"` \| `"speech"` | The moment's own modality, the same value `search` reports: `"speech"` for a transcript segment, otherwise `"visual"`. Always present, in both modes. Not to be confused with `observations[].modality`, which names what produced one observation. |
| `access_policy` | object | The same object `search` reports: `tenant`, the asset's `classification`, and whether the caller's list or the deployment default admitted it. |
| `source_uri` | string \| null | Where the source media lives, from `source_asset`. **This is the provenance to cite.** `content_id` already names this asset's bytes, so no separate digest field is repeated here. |
| `frame_uri` | string \| null | The frame this moment's detections sit in, reported once for the moment because every detection in a chunk shares it. Omitted for a moment with no frame reference, such as a transcript segment. |
| `artifacts[]` | `ArtifactRef[]` | The references with nowhere better to live - thumbnail, audio - trimmed to `kind` and `uri`. **Empty for most frame moments**, whose only artifacts are the frame (already `frame_uri`) and the per-detection crops (already each detection's `crop_uri`, which is what keeps a crop tied to the label it belongs to). Nothing else from the stored reference is published: the artifact's own id addresses nothing any tool here accepts, and its sha256, media type and size are unusable from a server that serves no bytes - while an artifact digest sitting beside `content_id`, also a sha256 of bytes and the one every tool takes, is a silent-failure trap. |
| `observations[]` | `Observation[]` \| null | The individual texts and detections behind the moment: its captions, its detected boxes, then any transcript text tied to it. **`null` means window mode did not look them up; `[]` means they were looked up and nothing was recorded.** |
| `…modality` | string | Which kind of observation this is, and therefore how much to trust it. Free-form, so a row written by another ingest version may carry a value not listed above. |
| `…content` | string | The text itself for a caption or transcript line, or the detected label for a `detection` row - what you may quote. |
| `…confidence` | float | The producing tool's confidence, when it reported one. Omitted otherwise. |
| `…start_ns` / `…end_ns` | int | The observation's own span. Present for transcript text, omitted for captions and detections. |
| `…box` | object | Where a `detection` row's box is in its frame, as normalized `x_min`/`y_min`/`x_max`/`y_max` fractions, **rounded to 2 decimals**. That is 1% of a dimension, finer than a caller can act on given this server serves no pixels, where a raw float spends 17 significant digits saying the same thing. Omitted for every other modality. |
| `…crop_uri` | string | A `detection` row's own crop, when one was written. What differs per detection; the shared frame is on the moment as `frame_uri`. |

**The asymmetry between the modes is deliberate.** A wide window over a long
asset is hundreds of moments, and resolving each one's observations would be
hundreds of queries and a payload far larger than was asked for. So window mode
reports `observations: null`, which is *not looked up* rather than *nothing
exists*: call again with that moment's `chunk_id` to see them. That is also why
this is the one null the response keeps rather than omitting. An absent key would
be indistinguishable from a moment that genuinely has no observations, and a
moment that has none says so with `[]`.

---

## `get_index_state`

Advertised title: *"Check whether an asset or a job's work is indexed and searchable."*

### What it does

Index bookkeeping by asset, by job, or both, always with the tenant's embedding model
and how many moments the whole tenant holds. For each asset, **one summary**: how
many moments exist, how many of those `search` can actually return, how many are
queued or superseded, which vector namespaces and fusion pipeline versions built
them, how many of each kind there are, and what stretch of the timeline they cover.
For a job, its `index_chunk` calls added up from their indexing records. Every
aggregate runs in Postgres; nothing is listed per moment.

It is the tool to call in three situations:

- **Before deriving anything expensive.** Captioning, detection and ASR are the
  costly part of ingestion; this is what tells you whether an asset needs them at
  all, so an already-indexed asset is not re-derived.
- **When a read comes back unexpectedly empty.** It separates "this asset was
  never ingested here" from "it is indexed but its text does not describe what you
  asked for" — two identical-looking empty results with opposite fixes.
- **After an indexing job**, to see how many bundles its calls indexed, skipped
  and failed, by reason code, and which assets it wrote.
- **Before choosing an embedding model.** Called with neither `content_id` nor
  `job_id`, it reports only the tenant: `embedding_model` and `tenant_moment_count`.
  A count of 0 is the only state in which `select_embedding_model` is accepted.

The key distinction it publishes is **present** versus **searchable**: only a
moment whose embedding is built in the current vector namespace can be returned by
either retrieval leg, so `searchable` below `moment_count` means an asset is partly
here and partly invisible.

**Every call is audited** in a `read_audit` row written in the read's own
transaction: the tenant, the `job_id`, the asset asked about, and the assets it
reported moments for. When it found nothing - no moments and no job calls - the row
also records whether the asset or the job exists under another tenant; the caller
only ever sees zeros. A call whose audit cannot be written raises
`RecordNotWritten`.

**What it does not do.** It cannot enumerate a tenant's assets (it reports only on
a `content_id` or `job_id` you already have), does not report coverage gaps
*between* sampled moments (only the outer span they cover), and never starts or
queues any indexing work of its own.

### Input

| Argument | JSON type | Constraint | Default | Meaning |
|---|---|---|---|---|
| `content_id` | string \| null | non-empty | `null` | The asset to report on. Pass this, `job_id`, both, or neither for the tenant alone. |
| `job_id` | string \| null | 1 - 256 chars | `null` | The job to report on, exactly as passed to `index_chunk`. Without a `content_id`, `assets` holds every asset whose moments the job wrote, up to 50. |
| `tenant` | string \| null | non-empty | `null` → `DEFAULT_TENANT` | Index partition to read. Omit it unless you were given one. |
| `chunk_id` | string \| null | - | `null` | Narrow the asset's summary to this one moment. Requires `content_id`. |

The handler raises before opening a connection when `chunk_id` is given without
`content_id`. With neither `content_id` nor `job_id`, `job` is null and `assets` is
empty.

### Output - `IndexState`

```jsonc
{
  "tenant": "<tenant>",
  "current_vector_namespace": "<model>@<revision or unpinned>@<dim>",
  "embedding_model": "<EMBEDDING_MODEL>",
  "tenant_moment_count": <int>,          // every moment the tenant holds, in any state
  "job": {                               // null when no job_id was given
    "job_id": "<job_id>",
    "calls": <int>,                      // 0 means this tenant recorded no call under the job
    "bundles": <int>, "indexed": <int>, "skipped": <int>, "failed": <int>,
    "reason_codes": {"no_text": 1},
    "first_call_at": "<ISO 8601>",       // null when calls is 0
    "last_update_at": "<ISO 8601>"
  },
  "assets": [
    {
      "content_id": "<content_id>",
      "chunk_id": "<chunk_id>",          // echoed back, or null when the whole asset was asked about
      "moment_count": <int>,             // 0 means this tenant holds nothing matching
      "searchable": <int>,               // how many search can return - the number that matters
      "pending": <int>,
      "stale": <int>,
      "vector_namespaces": ["<model>@<revision>@<dim>"], // sorted; anything but the current one needs reindex
      "index_versions": [2],             // sorted fusion pipeline versions
      "coverage": "00:00:00.000-00:02:05.400",  // null when nothing is indexed
      "covered_from_ns": <int>,          // null when nothing is indexed
      "covered_to_ns": <int>,
      "source_type_counts": {"video_frame": 30, "transcript_segment": 12}
    }
  ],
  "assets_truncated": false              // true when the job wrote more than 50 assets
}
```

| Field | Type | Meaning |
|---|---|---|
| `tenant` | string | The partition inspected, after the default applied. |
| `current_vector_namespace` | string | The embedding configuration `search` queries this tenant with, `model@revision@dimension`. |
| `embedding_model` | string | The tenant's embedding model: the one `select_embedding_model` chose, or `EMBEDDING_MODEL`. |
| `tenant_moment_count` | int | Every moment the tenant holds across all assets, in any state. 0 means the index is empty. |
| `job` | `JobSummary` \| null | Null when no `job_id` was given. Otherwise the sum over the tenant's indexing records for that job: `calls`, `bundles`, `indexed`, `skipped`, `failed`, `reason_codes` (skips and failures by code), `first_call_at` and `last_update_at`. **`calls` 0 is the answer for an unknown job or a wrong tenant**, not an error. |
| `assets[]` | `AssetIndexState[]` | With a `content_id`, that one asset (whole, not narrowed by the job). With only a `job_id`, each asset whose moments currently carry that job, ordered by `content_id`. A moment indexed again under a later job counts toward that later job. |
| `…content_id` / `…chunk_id` | string \| null | What the summary describes. `chunk_id` is null unless one was passed. |
| `…moment_count` | int | How many indexed moments match. **0 is the answer for a never-ingested asset, a wrong tenant, and a constructed identifier** - not an error. |
| `…searchable` | int | How many of those `search` can return: embedding built *and* present, in the current vector namespace. Below `moment_count` means part of the asset is unfindable. |
| `…pending` | int | Moments with no vector yet. |
| `…stale` | int | Moments `reindex` has marked for re-embedding and not yet re-embedded. Never counted in `searchable`. `reindex` leaves each one's existing vector and `vector_namespace` in place, and `search` matches on `vector_namespace`, not status: a stale moment whose vector a superseded model built is **not returned by `search`** until re-embedded, while one whose vector is under the current namespace (a model change reverted part-way through a reindex) still is. A moment embedded under a namespace the deployment no longer queries with, which `reindex` has not yet marked, counts in none of `searchable`, `pending`, or `stale`. |
| `…vector_namespaces` | string[] | The namespaces of the asset's stored vectors, sorted. Any entry other than `current_vector_namespace` means part of the asset needs `reindex`. Empty when nothing is embedded. |
| `…index_versions` | int[] | Which fusion pipeline versions built the moments' text, sorted. More than one means the asset was indexed across a pipeline change. |
| `…coverage` | string \| null | `covered_from_ns`-`covered_to_ns` as `HH:MM:SS.mmm`, for reading. Null when nothing is indexed. |
| `…covered_from_ns` / `…covered_to_ns` | int \| null | The earliest start and latest end across the matching moments, in nanoseconds. Compare against the asset's real duration to spot a run that stopped part-way. |
| `…source_type_counts` | object | How many moments of each `source_type`. No `transcript_segment` entry on an asset with speech means ASR was never indexed, which is why a spoken-word query finds nothing. |
| `assets_truncated` | bool | True when a job alone was asked about and it wrote moments of more than 50 assets; ask about the rest by `content_id`. |

`moment_count` above zero does **not** prove the asset was indexed *completely*:
moments commit one at a time, so a run that stopped part-way looks present.
Compare `coverage` against the asset's real duration - that is what the span is
reported for.

---

## `index_chunk`

Advertised title: *"Index video or audio moments so search can find them."*

### What it does

The **only** path that adds content to the index; `delete_content` is the only
one that removes it. You pass media-processing results, each cut to the entries
of its own moment; the server validates, fuses, embeds and persists them. Descriptors never round-trip through
the caller, and no tool anywhere accepts a vector.

For **each bundle in the list**:

1. **Measure and validate** it. A bundle over 128 KiB as compact UTF-8 JSON
   fails alone with `bundle_too_large` (see [Request size](#request-size)).
   Otherwise it is validated against its variant of the advertised bundle schema (below):
   a `source` block, the `execution` block of the result its moment came from,
   and **exactly one** of `frame`, `event`, or `transcript_segment`. An unknown
   field, a value past an upstream bound, a missing required field, or a
   `classification` on the bundle fails that bundle alone with
   `malformed_bundle`. So does a `detect_objects` result whose images do not
   include this moment's own image, a caption result with no observation of it,
   a caption or detection result that still carries another image's entries or
   a crop none of this image's detections names, or a segment whose
   `audio_artifact` is not the artifact its evidence cites.
2. **Check its contracts.** Every media-processing `tool_contract` the bundle
   carries (its own `execution`, and the caption and detection results' when
   present) must be in `ACCEPTED_TOOL_CONTRACTS` and name the tool in whose
   place it appears; otherwise the bundle fails with `unsupported_tool_contract`.
3. **Fuse** it into one descriptor. For a `frame` or `event` bundle: the frame
   or region caption descriptions - and for an `event` bundle, also a
   "Detected event: `<event_type>` (confidence `<float>`)." line built from the
   event itself - go under a `Visible:` label; detected-object labels, counted
   rather than repeated (e.g. "2 person" for two boxes labelled "person") and
   filtered to a confidence floor, go under an `Objects:` label. Together these
   become the moment's searchable text; boxes, confidences, taxonomies and
   artifacts are kept relationally regardless of that floor. For a
   `transcript_segment` bundle, the segment's own text is the moment's
   searchable text. Speech is indexed only this way: a whole `transcript` is not
   accepted on a frame or event bundle. If a caption or detection result the
   bundle carries has no `data` (an upstream `error` or `cancelled` call), or
   its caption entry for this image has status `error`, the bundle fails with
   `upstream_failed`, naming the upstream status, error code and `retryable`:
   that output is unknown, not empty, so the moment is neither skipped nor
   indexed from the rest of the bundle. Any one failed caption observation of
   the image is enough, even beside ones that succeeded, and when failures
   differ a permanent one is reported. A malformed part of the same bundle
   (`malformed_bundle`) or a range past the asset's duration
   (`range_past_duration`) is reported first. Repeat the upstream call only
   when it is `retryable`; otherwise, to index the moment without it, send the
   bundle with only the entries that succeeded, if any remain, or else without
   that result.
4. **Skip** it if that produced no text at all (`no_text`), or if it is a
   segment whose reported language's primary subtag is not in
   `ACCEPTED_LANGUAGES` (`language_not_accepted`, naming the language). A
   segment with no reported language is indexed. Nothing is written for a
   skipped bundle.
5. **Refuse** it with `range_past_duration` if its range ends after the asset's
   duration by more than `DURATION_TOLERANCE_S` (1 s by default), the duration
   coming from the bundle's `source.duration_ns` or one an earlier call
   recorded. The tolerance exists because `probe_video` reports the
   presentation length while upstream timestamps can start after zero.

Once every bundle is fused, the call opens its **indexing record** (tenant,
`job_id`, classification, bundle count, and the outcomes already known). The
record counts outcomes by `reason_code` and lists each bundle's outcome (its
position in the call, `content_id` and `chunk_id` when a key was derived, status
and `reason_code`), so a job's skips and failures are found by `job_id` in the
database. A call
whose record cannot be written fails as a whole and writes nothing. The tenant's
embedding model is read in the same checkout, and a `model_id` naming another one
refuses the call before the record. The fused bundles are then embedded with that
model in as few gateway round trips as possible for the whole list, not one per
bundle, and for each bundle whose embedding succeeded:

6\. **Persist** in one transaction: hold the tenant's embedding model with a shared
   lock and fail the moment as `embedding_model_changed` if it is no longer the one
   that built the vector, upsert `source_asset`, insert the artifact
   rows, upsert the moment on `(tenant, source_id, chunk_key)` with its vector,
   its embedding configuration, its tool contracts, language, discontinuity flag
   and `job_id`, delete the `text_observation`, `detection` and `video_event` rows
   an earlier indexing of the same moment left behind it, insert the new ones,
   and count the moment on the indexing record. Commit.
7\. **Report** one result for this bundle and move to the next. A moment that
   failed here is counted on the record in its own transaction.

Note that step 6 stores the individual `text_observation` captions **without
vectors**: only the fused moment text is embedded, and `search` reads nothing
else.

The list is the unit on purpose: under agent-driven ingestion one asset is
already tens of media-processing calls, so one write call per moment would double
the round trips for what is a loop.

**What it does not do.** It does not call media-processing, sample frames,
caption, detect or transcribe — you do that, then hand the results here. It does
not fetch anything from a URI, and it does not index `chunk_video` or
`clip_video` outputs.

### Input

| Argument | JSON type | Constraint | Default | Meaning |
|---|---|---|---|---|
| `bundles` | object[] | 1 - 30 items, each one of the three bundle variants, each at most 128 KiB | *required* | One entry per moment, carrying the media-processing results it came from cut to its own image's entries. Send an asset's moments in calls of up to 30, with the same `job_id` on each. The ceiling keeps every call under the transport's request body limit (see [Request size](#request-size)), and a batch over it is refused up front rather than accepted and abandoned part-way, having already committed rows. Each bundle is validated by the handler on its own, so an invalid one, an entry that is not an object included, fails alone rather than refusing the call. |
| `classification` | `"public"` \| `"internal"` \| `"confidential"` \| `"restricted"` | enum | *required* | The classification of the asset these moments come from, applied to every moment in the call, and what `search` and `retrieve_evidence` later filter on. It belongs to the asset: indexing never changes a stored classification, so a bundle whose asset is already stored under a different one fails, naming both. |
| `tenant` | string \| null | non-empty | `null` → `DEFAULT_TENANT` | Index partition to write into. The same bytes indexed under two tenants are two independent assets, each with its own classification. |
| `job_id` | string \| null | 1 - 256 chars | `null` | The caller's opaque job identifier, recorded on every moment the call writes and on its indexing record. This server never generates one. |
| `model_id` | string \| null | 1 - 256 chars | `null` | The **embedding model** the caller expects the tenant to use. When given and it differs from the tenant's, the call raises before its indexing record is opened, and nothing is embedded or written. The message begins `embedding_model_mismatch:`, so a caller indexing many calls under one `model_id` can stop at the first. Omit it to embed with the tenant's model, whatever it is. |

#### Bundle shape

`contracts.py` advertises the bundle as three variants built from search's mirror
of the media-processing models it consumes (`search/upstream.py`), each carrying
the upstream types and bounds of the fields search reads; a contract test holds
that mirror to the current upstream models. Fields search does not read are
accepted inside an upstream result and kept as given. Every variant is closed at
its top level: an unknown key, including `transcript`, `chunk`, `clip` or
`classification`, fails the bundle.

```jsonc
{
  // The source block of the result the moment came from, plus probe_video's duration.
  "source": {
    "source_id": "<content_id>",      // copied unchanged; it becomes the content_id
    "uri": "<uri>",
    "sha256": "<sha256>",
    "size_bytes": <int>,
    "duration_ns": <int>              // optional, but see the note below
  },
  "frame": <SampledFrame>,            // one entry of sample_frames' data.frames
  "execution": <ExecutionRef>,        // that sample_frames result's own execution block
  // Optional. Each is the result of a batch call, cut to this frame's own entries (see below);
  // every other field is kept as returned.
  "frame_caption": <CaptionImageResult>,
  "detect_objects": <DetectObjectsResult>
}
```

A `caption_image` or `detect_objects` result covers a batch of images, so a
bundle carries a copy cut to its own image: `frame_caption.data.observations`
holds only the observations whose `frame_artifact` is the frame's artifact,
`detect_objects.data.images` only the entry whose `artifact_uri` is the frame's
URI, and `detect_objects.artifacts` only the crops that entry's detections name
in `crop_artifact_id`. A bundle that still carries another image's entries fails
with `malformed_bundle`, naming them. The same holds for an event's thumbnail.

The `event` variant carries `event` (one `detect_video_events` event), that
call's `execution` and `profile`, and optionally `event_caption` and
`detect_objects` for the event's `thumbnail`: both are matched on the thumbnail
(the caption by its artifact id, the detections by its URI, because upstream
detection images carry no artifact id), so an event that carries either must
carry a thumbnail. The `transcript_segment` variant carries one segment of
`transcribe_audio`'s `data.segments`, that result's `audio_artifact` (the
artifact the segment cites) and its `execution` lineage, which a segment does
not carry itself.

What the server derives from a bundle:

| Derived | From |
|---|---|
| `content_id` | `source.source_id`, exactly as given (for media-processing, `sha256:<hex>`). The source's sha256 is stored separately. |
| `chunk_id` | The upstream identity of what the moment indexes, never its timestamp: `frame:<frame_id>`, `event:<event_id>`, or `segment:<audio artifact_id>:<transcription fingerprint>:<segment_id>`. The fingerprint is the first 16 hex digits of the sha256 of the transcription's `tool_contract`, `model` and `model_revision`, so a second transcription of the same audio is a separate set of moments rather than overwriting the first one's segments by position. A frame and an event on the same instant, or two event profiles reporting the same instant, are distinct moments. Treat the value as opaque. |
| time span | frame: `[pts, pts + source_duration_ns)`; event: its own `source_range`; transcript_segment: its own `evidence.source_range`. |
| tool contracts | One `tool_contract` per media-processing tool behind the moment, keyed by tool name. |
| discontinuity | The `discontinuity` flag of the frame artifact's, event's or segment's source range. |
| language | A segment's reported language, as given; none for a visual moment. |
| searchable text | frame/event: whole-image then region caption descriptions (plus, for an event, a line naming its `event_type` and confidence) under a `Visible:` label, plus detected-object labels - counted, not repeated, and confidence-floored - under an `Objects:` label. transcript_segment: the segment's own text, unlabelled. |
| relational-only | detection boxes and confidences (every detection, regardless of the confidence floor applied to the `Objects:` text), event taxonomy, artifact rows. Kept for `retrieve_evidence`, never embedded. |

#### Request size

The MCP transport refuses a request body over 4 MiB with HTTP 413 before the
tool runs, so a call over it fails as a whole with no per-bundle outcome. Two
bounds keep every valid call under it: at most 30 bundles per call, and at most
128 KiB per bundle as compact UTF-8 JSON, which leaves 256 KiB for the request
envelope and the other arguments. A bundle cut to its own entries is small
(about 6 KiB for a real captioned and detected frame), and one at upstream's own
bounds (a 10,000-character caption, 256 detections and 64 crops) is just under
128 KiB. A bundle over the limit fails alone with `bundle_too_large`. A longer
asset takes more calls, not larger ones.

Passing `source.duration_ns` (available once you have probed the asset) is what
makes partial coverage detectable later and what a moment's range is checked
against; it is `COALESCE`d on conflict, so a later null never clears a known
duration.

### Output — `IndexChunkResult`

```jsonc
{
  "indexed": <int>,                   // how many moments are now searchable
  "skipped": <int>,                   // nothing written, nothing to retry
  "failed":  <int>,                   // errored while the others continued
  "content_ids": ["<content_id>"],    // the asset(s) this call wrote to; one if every bundle came from the same asset
  "results": [                        // one entry per bundle, in the order given,
                                      // each carrying only the keys its outcome has
    {"status": "indexed", "chunk_id": "<chunk_id>"},
    {"status": "skipped", "chunk_id": "<chunk_id>", "reason_code": "no_text", "reason": "<why nothing was written>"},
    {"status": "failed",  "reason_code": "malformed_bundle", "reason": "<what went wrong before a key was derived>"},
    {"status": "failed",  "chunk_id": "<chunk_id>", "reason_code": "write_failed", "reason": "<fixed text: the moment could not be written>"}
  ]
}
```

| Field | Type | Meaning |
|---|---|---|
| `indexed` / `skipped` / `failed` | int | Counts per outcome. They sum to the number of bundles passed. |
| `content_ids` | string[] | The assets this call wrote to, in first-appearance order, reported once for the response rather than on every entry. Empty when nothing was fused. |
| `results[]` | `IndexedChunk[]` | One entry per bundle, **in the order given**, so a result maps back to its input by position. |
| `…status` | `"indexed"` \| `"skipped"` \| `"failed"` | See the table below. |
| `…chunk_id` | string \| null | The moment key the server derived, which is what you would retry or resolve. Present on every outcome decided after the bundle validated, a `malformed_bundle` found in its content included; absent only when it failed before a key could be derived (`bundle_too_large`, or `malformed_bundle` for an entry that is not an object, does not match its variant or has an empty id), which is why such an entry is located by its position rather than by its id. |
| `…reason_code` | string \| null | A stable code to branch on, from the table below. Absent when `status` is `"indexed"`. |
| `…reason` | string \| null | The same reason in words. Absent when `status` is `"indexed"`. |

| Status | `reason_code` | Means |
|---|---|---|
| `indexed` | - | This moment is now searchable. |
| `skipped` | `no_text` | It carried no caption, detected object or transcript text at all. The normal outcome for an uncaptioned frame, **not** a failure to retry. |
| `skipped` | `language_not_accepted` | A segment in a language this deployment does not index; the reason names it. |
| `failed` | `malformed_bundle` | The bundle is not an object, or does not match its variant, or names its own `classification`, or a caption or detection result carries another image's entries. Fix the bundle, not the call. |
| `failed` | `bundle_too_large` | The bundle is over 128 KiB as compact UTF-8 JSON. |
| `failed` | `unsupported_tool_contract` | A media-processing contract version this deployment does not accept. |
| `failed` | `range_past_duration` | The moment ends after the asset's known duration by more than `DURATION_TOLERANCE_S`. |
| `failed` | `classification_mismatch` | The asset is already stored under another classification; both are named and nothing changes. |
| `failed` | `upstream_failed` | A caption or detection this moment needs failed or was cancelled in media-processing; the reason names the upstream status, error code and `retryable`. Repeat that upstream call only when it is retryable, then send the bundle again; otherwise send it with only the entries that succeeded, if any remain, or else without that result. Nothing is written. |
| `failed` | `embedding_failed` / `write_failed` | This server's own failure for that moment; a retry may succeed. The `reason` is a fixed sentence: the database's or gateway's own error is in the server log, not in the reply. |
| `failed` | `embedding_model_changed` | The tenant's embedding model was changed by `select_embedding_model` while this call ran, so the vector built for the moment is no longer comparable. Nothing is written; send the bundle again to embed it with the new model. |

A per-bundle failure is **reported, not raised**: one frame whose caption came
back malformed must not discard the other moments fused in the same call. Each
moment commits on its own, so a run that stops part-way leaves the earlier
moments searchable. Indexing a moment again replaces it: the moment row is
upserted on `(tenant, source_id, chunk_key)` and every caption, detection and
event row beneath it is rewritten in the same transaction, so repeating a call
never duplicates and a corrected derivation leaves only the corrected rows - but
it is never free, because the embedding runs again.

---

## `create_text_embedding`

Advertised title: *"Embed one piece of text."*

### What it does

Exposes the embedding model directly: one text in, one vector out, no index
content stored. It exists for diagnosis - when a search result is surprising and the
question is whether the embedding or the retrieval is at fault — and for callers
that need a vector in the same space as the index for their own comparison.

It is not part of searching or indexing: `search` embeds your query for you and
`index_chunk` embeds each moment it writes. **No tool here accepts a vector as
input**, so a vector from this tool cannot be fed back in.

Text the model cannot take whole is shortened until it fits, and the result says so.

### Input

| Argument | JSON type | Constraint | Default | Meaning |
|---|---|---|---|---|
| `text` | string | 1 - 20000 chars | *required* | The text to embed. A text beyond the embedding model's input limit is shortened to fit. This ceiling exists to bound what one call ships to the gateway. |
| `include_vector` | boolean | — | `false` | Whether to return the floats themselves. Leave it off unless you are going to compute with them. |
| `tenant` | string \| null | non-empty | `null` -> `DEFAULT_TENANT` | The tenant whose embedding model embeds the text, and the one the call is audited under. |
| `job_id` | string \| null | 1 - 256 chars | `null` | The caller's opaque job identifier, recorded on this call's audit row. Never generated by this server. |

### Output — `TextEmbedding`

```jsonc
{
  "model": "<EMBEDDING_MODEL>",
  "dim": <int>,
  "truncated": <bool>,
  "embedding": null   // the floats, only when include_vector was true
}
```

| Field | Type | Meaning |
|---|---|---|
| `model` | string | The model that produced the vector: the tenant's, the same one that embeds its indexed moments and search queries. Vectors from different models are not comparable. |
| `dim` | int | How many dimensions it has. This is what a dimension mismatch against the index is diagnosed from, and it is reported whether or not the floats travel. |
| `truncated` | bool | True means the vector describes only the opening of the text you passed. Nothing in the vector itself reveals that. |
| `embedding` | float[] \| null | The vector, **only when `include_vector` is true**; null otherwise. |

The vector is opt-in because nothing can be read off it: `model`, `dim` and
`truncated` are the whole diagnosis for almost every call, and they are four orders
of magnitude smaller than the floats beside them. Ask for the numbers when you are
going to compute with them - comparing two texts by cosine similarity yourself, or
checking a dimension against the index by hand.

An unreachable gateway **raises** (a fixed message, no URL) rather than returning an empty vector.

**Every answered call is audited** in a `read_audit` row with `tool =
'create_text_embedding'`: the tenant, the `job_id`, and a request holding the
text's sha256 and length, `include_vector`, the model, the dimension and
`truncated`. The text itself is never stored, because `read_audit` is kept
indefinitely. The row is written after the model answers, so a failed model call
leaves none; a call whose audit cannot be written raises `RecordNotWritten` and
returns no embedding.

---

## `reindex`

Advertised title: *"Re-embed indexed moments onto the current model."*

### What it does

Rebuilds vectors for a tenant's moments that are outside the tenant's current
vector namespace (`model@revision@dim`) or were never embedded, so they become
searchable again after the deployment's default model, or the pinned revision of
the tenant's model, changes. It never changes which model a tenant uses: that is
`select_embedding_model`, on an empty index. A
dimension change is not a reindex: `embedding` is a fixed `VECTOR(1024)` column and
`/health` stays unhealthy on a mismatch, so it means recreating the database and
indexing the content again. `search` reads only the current namespace, so selection
follows it: a pinned revision makes every row built before it a candidate even under
the same model name, and a call onto the namespace every row already has selects nothing
and reports `total: 0`.

Work is organised as **runs**, recorded in `reindex_run`. A tenant has at most one
running run (a partial unique index enforces it). The call that opens a run marks
every candidate row `stale` in one pass; every call then continues the run,
claiming one gateway-sized group of stale rows past the run's cursor at a time,
embedding it with no connection held, and writing each row in its own transaction
with the run's count. Concurrent calls for one tenant therefore share the run and
never claim the same row twice. Every call also leaves its own `reindex_call` row,
written in the transaction that opens or resumes the run, with its own `job_id`,
its counts (each counted in the transaction that counts it on the run), and the
run's status when it finished; a call whose row cannot be written claims nothing. It runs
**synchronously inside the call**: there is no background worker, so `limit` is what keeps a call under the request
timeout.

A row is rewritten only while it still holds the text that was embedded. A moment
that `index_chunk` replaced or `delete_content` removed in the meantime is
**skipped**, never overwritten: the replacement already carries a current vector,
and a deleted moment is gone. A row the gateway cannot embed is counted as failed
and stays `stale` behind the cursor, so it cannot stop the run from finishing; the
run then ends `completed_with_errors`, and the next call opens a new run that
retries it. A run opened for a namespace that is no longer current (the
deployment changed while it was open) is closed as `superseded` by the next call.

**What it does not do.** It never calls a captioning, detection or ASR model and
never adds new content: it only re-embeds text already in the index. It is also
not the fix for an empty search: that is almost always content that was never
described, not a stale vector.

### Input

| Argument | JSON type | Constraint | Default | Meaning |
|---|---|---|---|---|
| `model` | string \| null | must equal the tenant's embedding model | `null` -> the tenant's embedding model | A check, not a choice. Any other name is rejected: embedding always calls the tenant's model, so accepting another name would record a model that never produced the vector. A tenant switches models only through `clear_index` and `select_embedding_model`. |
| `tenant` | string \| null | non-empty | `null` -> `DEFAULT_TENANT` | The only tenant whose moments are re-embedded. |
| `job_id` | string \| null | 1 - 256 characters | `null` | The caller's job, recorded on this call's `reindex_call` row and on the run this call opens. A run keeps the job that opened it, which the result names. Never generated by this server. |
| `limit` | integer | 1 - 1000 | `500` | Rows per call. This is the only bound on how long the call runs, since the pass has no wall-clock abort of its own: it commits as it goes, and cutting it off would discard the report of what already landed. |

### Output - `ReindexResult`

```jsonc
{
  "chunks": {
    "run_id": <int>,
    "job_id": "<the opening call's job>" | null,
    "status": "running",             // or "completed", "completed_with_errors", "superseded"
    "total": <int>,                  // rows this call claimed, capped by limit
    "processed": <int>,
    "skipped": <int>,
    "failed": <int>
  }
}
```

| Field | Type | Meaning |
|---|---|---|
| `chunks` | `ReindexScopeReport` | What this call did for the tenant's run. |
| `...run_id` | int \| null | The run this call advanced, shared by every call that continues it. Null (with zero counts) only when the pass returned no report. |
| `...job_id` | string \| null | The job of the call that opened the run. |
| `...status` | string \| null | The run's status after this call. **`"running"`: rows remain, call again.** `"completed"`: every row is on the current namespace. `"completed_with_errors"`: the run finished with rows it could not re-embed; calling again starts a new run that retries them. `"superseded"`: the deployment's namespace changed while this call ran; call again. |
| `...total` | int | Rows this call claimed from the run. |
| `...processed` | int | Re-embedded, and searchable again. |
| `...skipped` | int | Replaced by `index_chunk` or deleted while being re-embedded; left as the newer write made them. |
| `...failed` | int | Errored while the rest continued; those rows keep their old vector and stay invisible to `search` until a later run re-embeds them. |

The run row also keeps the cumulative `total_chunks`, `processed_chunks`,
`skipped_chunks` and `failed_chunks` across every call of the run, and each call's
`reindex_call` row the same counts for that call alone, both for querying in the
database.

---

## `delete_content`

Advertised title: *"Permanently delete an asset from the index."*

### What it does

Hard-deletes, within one tenant, what this server holds for one asset. Without
`source_type`, everything goes: the asset row with its classification, its
artifact references, its moments and the captions, detections and events beneath
them. With `source_type`, only moments of that kind go, with the rows beneath
them and the asset's artifact references that nothing remaining cites; the asset
row, its classification and its other moments stay.

It runs in one transaction. The asset row is locked first, so a deletion waits for
any moment of the same asset that is being written and then removes it too. The
audit record is written in the same transaction, so a deletion that cannot be
recorded does not happen. A moment that an `index_chunk` call commits after the
deletion writes the asset again, as any later indexing would.

**What it does not do.** It never deletes media files, which belong to the
media-processing workspace. It leaves search traces, indexing records and reindex
runs in place as history. It never changes a classification: reclassifying is a
whole-asset deletion followed by `index_chunk` with the new classification. It
takes no classification filter, and like every tenant argument, `tenant` is a
caller-controlled scope, not authorization.

Uses:

- remove content that must leave the index;
- retire a superseded transcription with `source_type="transcript_segment"`
  before indexing its replacement (every segment of the asset goes);
- reclassify an asset (delete, then index again).

### Input

| Argument | JSON type | Constraint | Default | Meaning |
|---|---|---|---|---|
| `content_id` | string | non-empty | required | The asset to delete, copied from an earlier result. |
| `tenant` | string \| null | non-empty | `null` → `DEFAULT_TENANT` | The only tenant anything is deleted from. |
| `source_type` | string \| null | `"video_frame"`, `"video_event"` or `"transcript_segment"` | `null` → the whole asset | Delete only moments of this kind. |
| `job_id` | string \| null | 1 - 256 characters | `null` | The caller's job identifier, recorded on the audit record as given. |

### Output - `DeleteContentResult`

```jsonc
{
  "record_id": "<string>",          // the deletion_record row
  "content_id": "<content_id>",
  "tenant": "<string>",
  "source_type": null,              // or the kind that was deleted
  "job_id": null,
  "deleted": {
    "assets": <int>,                // 1 or 0
    "moments": <int>,
    "artifacts": <int>,
    "observations": <int>,
    "detections": <int>,
    "events": <int>
  }
}
```

| Field | Type | Meaning |
|---|---|---|
| `record_id` | string | The audit record of this call. Every call writes one, including one that found nothing. |
| `content_id`, `tenant` | string | What the deletion applied to, after the tenant default. |
| `source_type` | string \| null | The kind deleted; null means the whole asset. |
| `job_id` | string \| null | As given. |
| `deleted.*` | int ≥ 0 | Rows removed per kind. All zeros means nothing matched in this tenant: already deleted, never indexed here, or a wrong identifier. A repeated deletion returns zeros. |

The audit row (`deletion_record`, `scope = 'asset'`) stores the tenant,
`content_id`, `source_type`, `job_id`, the time and the counts per table. When
nothing matched, it also records whether the same `content_id` exists under another
tenant; the caller only ever sees zero counts.

---

## `select_embedding_model`

Advertised title: *"Choose the embedding model for an empty index."*

### What it does

Makes `model_id` the tenant's **embedding model**: the one every later
`index_chunk` embeds moments with, and every `search`, `create_text_embedding` and
`reindex` call for the tenant uses. It is the embedding model, not the reranker,
which `search` takes per call. A tenant that never selects one uses `EMBEDDING_MODEL`.

A selection is accepted **only while the tenant holds no moments and has no reindex
run open**, because vectors from two models cannot be compared and `search` reads one
model's namespace. It takes a per-tenant lock that every `index_chunk` moment holds
in shared mode for its own transaction, so either the selection sees the moment and
refuses, or the moment sees the new model and fails as `embedding_model_changed`;
never both. To change the model of a populated tenant: stop every job indexing into
it, `clear_index`, `select_embedding_model`, then index the content again.

Only the model name is stored, in `tenant_embedding_profile`. Its revision and
dimension are whatever `EMBEDDING_MODELS` states at the time of each call, so a
revision the operator pins later moves the tenant's vectors out of its namespace
and `reindex` rebuilds them, as for the default model. A model later removed from
`EMBEDDING_MODELS` makes the tenant's embedding calls raise, naming it.

Selecting the model already in effect changes nothing and writes nothing. Every
change writes an `embedding_selection_record` row (tenant, model, previous model,
namespace, `job_id`) in the same transaction.

### Input

| Argument | JSON type | Constraint | Default | Meaning |
|---|---|---|---|---|
| `model_id` | string | 1 - 256 chars, one of `EMBEDDING_MODELS` | *required* | The **embedding model** to use. A model not offered is refused with the list that is. |
| `tenant` | string \| null | non-empty | `null` → `DEFAULT_TENANT` | The tenant whose model changes. |
| `job_id` | string \| null | 1 - 256 chars | `null` | The caller's job identifier, recorded on the selection record. |

### Output - `EmbeddingModelSelection`

```jsonc
{
  "tenant": "<tenant>",
  "model_id": "<EMBEDDING_MODEL>",          // in effect now
  "previous_model_id": "<EMBEDDING_MODEL>", // in effect before; the default when none was selected
  "changed": <bool>,                        // false means model_id was already in effect
  "vector_namespace": "<model>@<revision or unpinned>@<dim>",
  "record_id": "<string>",                  // null when nothing changed
  "job_id": null                            // as given; null when nothing changed
}
```

| Situation | What happens |
|---|---|
| The tenant holds moments | Raises, naming the count and the model they were built with, and pointing at `clear_index`. Nothing changes. |
| A reindex run is open for the tenant | Raises. `clear_index` supersedes the run. |
| `model_id` is not offered | Raises, naming the offered models. |

---

## `clear_index`

Advertised title: *"Permanently delete a tenant's whole index."*

### What it does

Removes **everything the tenant's index holds**: every asset, moment, caption,
detection, event and artifact reference, in one transaction, child tables first, the
same order `delete_content` uses for one asset. It locks every asset row of the
tenant first, so a moment being written waits and is then removed too, and it marks
a running reindex run `superseded` after the moments are gone. A moment committed
after the clear is indexed as usual, so stop every job writing to the tenant first:
for media-curation that means cancelling its jobs.

It keeps the tenant's selected embedding model and the history of what its index
did: search traces, read audits, indexing, reindex and deletion records. Media
files are never touched. The audit row is a `deletion_record` with `scope =
'tenant'` and no `source_id`, written in the same transaction, so a clear that
cannot be recorded does not happen.

`tenant` is **required and has no default**, unlike every other tool, and
`confirm_tenant` must repeat it exactly; a mismatch raises before any connection is
opened. Its main use is the first step of changing a tenant's embedding model.

### Input

| Argument | JSON type | Constraint | Default | Meaning |
|---|---|---|---|---|
| `tenant` | string | non-empty | *required* | The tenant to clear. |
| `confirm_tenant` | string | must equal `tenant` | *required* | The same name again. |
| `job_id` | string \| null | 1 - 256 chars | `null` | The caller's job identifier, recorded on the audit record. |

### Output - `ClearIndexResult`

```jsonc
{
  "record_id": "<string>",          // the deletion_record row
  "tenant": "<tenant>",
  "job_id": null,
  "deleted": {
    "assets": <int>, "moments": <int>, "artifacts": <int>,
    "observations": <int>, "detections": <int>, "events": <int>
  },
  "reindex_superseded": <bool>,     // a running reindex run was ended
  "embedding_model": "<EMBEDDING_MODEL>" // unchanged by the clear
}
```

All zeros means the index was already empty; repeating a clear is safe.

---

## `GET /health`

The only HTTP route besides `/mcp`, and the target of the Compose healthcheck.
A database outage marks the container unhealthy; Compose does not restart it for
that, and the server answers again once the database is back.

```console
$ curl -s http://<host>:<port>/health
{"status":"healthy","service":"Video Curation MCP Server"}
```

Every probe opens its own short-lived database connection, outside the tool
connection pool, and runs `SELECT 1` within 3 seconds. A busy pool therefore
never fails readiness; an unreachable database, refused credentials or a probe
that times out answer `503`, and the next probe that reaches Postgres answers
`200` again:

```console
$ curl -s http://<host>:<port>/health
{"status":"unhealthy","service":"Video Curation MCP Server","reason":"database unreachable"}
```

The reason never names a host or user; the connection error is logged by the
server instead.

The first probe that reaches Postgres also checks that `fusion_chunk`'s declared
vector width matches the configured `EMBEDDING_DIM`, a schema/config drift that
would otherwise surface later as a confusing per-query failure. That check runs
once per process. A mismatch answers `503` with the mismatch as its `reason` and
stays unhealthy for the rest of the process's life: it is fixed by recreating
the database or reconfiguring `EMBEDDING_DIM` and restarting, not by Postgres
recovering.

---

## Typical call sequences

Nothing writes the index unless `index_chunk` is called, and nothing here
orchestrates media-processing for you, so the ordering is the caller's.

### Answering a question about an asset already in the index

```text
search(query=…, tenant=…)                          → ranked moments, text only
retrieve_evidence(content_id=…, chunk_id=…)        → provenance + quotable text, per moment cited
```

### Ingesting an asset the index does not have

```text
get_index_state(content_id=…)                      → assets[0].moment_count 0 ⇒ nothing indexed
<media-processing: sample frames, caption, detect, transcribe>
index_chunk(bundles=[…every moment…], classification="internal", job_id=…)
get_index_state(job_id=…)                          → the job's indexed/skipped/failed, by asset
search(query=…)                                    → now answers
```

### Retiring a transcription, or reclassifying an asset

```text
delete_content(content_id=…, source_type="transcript_segment")   → old segments gone
index_chunk(bundles=[…new segments…], classification=…)          → replacement indexed

delete_content(content_id=…)                                     → whole asset gone
index_chunk(bundles=[…every moment…], classification="confidential")
```

### Choosing the models for a pipeline (one pipeline, one tenant)

```text
get_index_state(tenant=…)                          → tenant_moment_count 0? the model can still change
select_embedding_model(model_id="BAAI/bge-m3", tenant=…)   → changed false when it is already the default
index_chunk(bundles=[…], classification=…, tenant=…, model_id="BAAI/bge-m3")
search(query=…, tenant=…, model_id="BAAI/bge-reranker-v2-m3")   → reranker chosen per call
```

### Changing the embedding model of a populated tenant

```text
<cancel every curation job writing to the tenant>
clear_index(tenant=…, confirm_tenant=…)            → everything gone, the old model kept
select_embedding_model(model_id=…, tenant=…)       → accepted now the index is empty
<index the content again>
```

### Diagnosing an empty search

```text
get_index_state(content_id=…)      → moment_count 0? wrong tenant or never ingested
                                   → searchable < moment_count? embeddings missing ⇒ reindex
                                   → a vector_namespace other than the current one? ⇒ reindex
                                   → stale > 0? a re-embed has not finished ⇒ reindex again
                                   → no transcript_segment in source_type_counts? ASR never indexed
                                   → coverage short of the real duration? a run stopped part-way
retrieve_evidence(content_id=…, from_ns=…, to_ns=…) → what text actually exists in that window
create_text_embedding(text=…)      → is the query embedding's model and dimension what you expect
```

---

## Where these contracts are enforced

| Suite | What it holds |
|---|---|
| [tests/contract/test_advertised_surface.py](../tests/contract/test_advertised_surface.py) | Exactly nine tools, the annotation table above, `delete_content` and `clear_index` as the only destructive tools, `clear_index` as the only tool requiring its tenant, every `model_id` saying which model it means, the folded-away tools staying folded, `search` owning the only `query` argument, `retrieve_evidence` requiring only `content_id`, and `/health` being the only non-`/mcp` route. |
| [tests/contract/test_advertised_descriptions.py](../tests/contract/test_advertised_descriptions.py) | That each tool and argument description actually says what a calling model needs. |
| [tests/contract/test_read_path_surface.py](../tests/contract/test_read_path_surface.py) | The read tools' advertised shapes: both scores, `matched_by`, `modality`, the access-policy object, evidence's `source_type`, `modality` and `discontinuity`, the bounded `job_id`, the `get_index_state` job and per-asset summaries, and that a lost trace or audit is described as an error. |
| [tests/integration/test_read_path.py](../tests/integration/test_read_path.py) | The read path against real PostgreSQL: scores, modality and access policy on search results, the kind, modality and discontinuity flag in evidence, the job and per-asset index state, and the `search_trace` and `read_audit` rows each call writes, including the other-tenant note and a refused record failing the call. |
| [tests/integration/test_search_trace.py](../tests/integration/test_search_trace.py) | What `search_trace` records against real PostgreSQL: each returned moment by its (`content_id`, `chunk_id`) pair with scores and classification, the candidate counts under both strategies, collapsed duplicates, the models and access-policy decision, the other-tenant note, and the row shapes the schema refuses. |
| [tests/contract/test_delete_content_surface.py](../tests/contract/test_delete_content_surface.py) | `delete_content`'s arguments, bounds, result counts and the statements its description makes. |
| [tests/integration/test_delete_content.py](../tests/integration/test_delete_content.py) | What a deletion removes, keeps and records against real PostgreSQL: whole-asset and per-kind deletion, artifact clean-up, tenant scope, the audit record, rollback on failure, waiting for an in-flight write, and reclassification. |
| [tests/integration/test_model_selection.py](../tests/integration/test_model_selection.py) | Model choice against real PostgreSQL: a selected model embedding moments and queries, selection refused on a populated tenant or open reindex run, a moment failing as `embedding_model_changed` when the model changes mid-call, a selection waiting for a moment in flight, the reranker a search names, `reindex` following the tenant's model, and `clear_index` removing one tenant and recording it. |
| [tests/unit/](../tests/unit/) | Per-tool behaviour: wire conversion, the rerank pool arithmetic and degradation contract, both `retrieve_evidence` modes and all five illegal argument combinations, per-bundle outcomes and continuation in `index_chunk`, the `reindex` report, truncation reporting, and the fail-closed trace and audit writes. |

Run them from `video-curation-search/`:

```bash
python -m pytest tests
```

The unit suite replaces Postgres and the gateway with test doubles, so it proves
assembly logic rather than SQL. The SQL is exercised by the integration suite against
a real pgvector container, using synthetic rows inside a rolled-back transaction;
that suite needs a running Docker daemon.
