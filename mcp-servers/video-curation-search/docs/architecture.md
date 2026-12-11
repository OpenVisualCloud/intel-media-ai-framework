# Architecture

[api reference](api-reference.md) · [configuration](configuration.md) · [security & limitations](security-and-limitations.md)

This page is about the **Search MCP Server only**: what it owns, what it
deliberately does not, and how a call flows through it.

The server is **one thin retrieval service that an AI agent orchestrates**. It
owns the index — fusion, embedding, retrieval, reranking and evidence resolution
over Postgres/pgvector — and nothing else. It runs no captioning, no object
detection and no ASR, and it does not drive the server that does.

## Topology

```text
                      ┌───────────────────────────────────┐
                      │           calling AI agent        │
                      │  owns the plan: what to derive,   │
                      │  how finely to sample, when to    │
                      │  index                            │
                      └──────────────┬────────────────────┘
                                     │ MCP (Streamable HTTP, stateless)
                                     ▼
                      ┌───────────────────────────────────┐
                      │   Search MCP Server (this one)    │
                      │   /mcp  +  GET /health            │
                      │                                   │
                      │   search                          │
                      │   retrieve_evidence               │
                      │   get_index_state                 │
                      │   index_chunk                     │
                      │   create_text_embedding           │
                      │   reindex                         │
                      └───────┬───────────────────┬───────┘
                              │ psycopg           │ HTTP
                              ▼                   ▼
                  ┌────────────────────┐  ┌──────────────────────┐
                  │ pgvector           │  │ LiteLLM gateway      │
                  │ Postgres + vector  │  │ /v1/embeddings       │
                  │ extension          │  │ /v1/rerank           │
                  └────────────────────┘  └──────────────────────┘
```

Two dependencies, both external and both configured
([configuration.md](configuration.md)): a Postgres database with the `vector`
extension, and an OpenAI-compatible gateway serving an embedding model and a
reranker model.

**The agent also calls a separate media-analysis MCP server** — for sampling
frames, captioning, detection and transcription — and hands those outputs to this
server's `index_chunk`. That server is out of scope here, and the only fact about
it that shapes this design is the arrow that does **not** exist: **this server
never calls it.** Everything below follows from that.

One pod, one image, one entry point:
`uvicorn search.search_server:app` ([video-curation-search/deploy/Dockerfile](../deploy/Dockerfile)),
serving MCP over Streamable HTTP at `/mcp` in **stateless** mode, plus `/health`.
Each POST is answered with one JSON body (`application/json`), never an event stream. On
SIGTERM, uvicorn stops accepting connections and lets the responses in flight finish before it
stops, but sse-starlette cancels any open event stream at once, and the transport then cancels the
handler behind it. No tool streams progress to its caller, so nothing is lost by answering in JSON.

### Capabilities this server deliberately does not own

| Not part of this server | Why |
|---|---|
| A separate service for embeddings | It would hold no database and wrap the same gateway call this server needs, adding a network hop to every ingested moment and every query. The logic is instead [video-curation-search/src/search/embeddings.py](../src/search/embeddings.py), called in-process. |
| REST routes mirroring the tools | Each capability has **one** entry point, a tool, instead of a tool, a REST handler and a shared wrapper. |
| A server-side ingestion orchestrator | A fixed server-side cadence that calls the media-analysis server itself returns only a count. Leaving derivation to the agent lets it decide what to derive and see every intermediate result. |
| Separate tools for reranking, time-range listing, candidate filtering, context composition, non-text embeddings and reindex status | Folded into the nine tools or left out - see [api-reference.md](api-reference.md#the-nine-tools). |

## The two flows

### Read (the common case)

```text
search(query=…)                  → ranked moments, text only
  └─ retrieve_evidence(chunk_id) → provenance + underlying observations, per moment cited
```

`search` in one call: embed the query → retrieve → fuse the legs → rerank →
truncate → record a trace, or fail.

```text
        query text
            │
            ├─────────────► /v1/embeddings ──► query vector
            │                                      │
            ▼                                      ▼
   websearch_to_tsquery                  embedding <=> query  (HNSW, cosine)
   ts_rank_cd over `fts`  ──┐         ┌── ORDER BY distance LIMIT max(pool*5, 50)
   GIN, LIMIT max(pool*5,50)│         │
                            ▼         ▼
                    Reciprocal Rank Fusion (rrf_k = 60)
                            │
                            ▼
                pool = min(max(top_n*3, 30), 100)
                            │
                            ├─────────► /v1/rerank (cross-encoder)
                            ▼
              collapse same-text runs (frames: gap <= 2 s)
                            ▼
                      [:top_n] → SearchResult
```

Four numbers, each with a reason:

- **`max(pool * 5, 50)` per retrieval leg** — RRF only rewards agreement it can
  see, so each leg has to look past what the other found.
- **`min(max(top_n * 3, 30), 100)` reranked** — a cross-encoder can only improve
  an order over candidates it was *shown*; the ones past `top_n` are exactly the
  ones retrieval may have ranked too low. Floored so a small `top_n` still gets a
  pool worth reranking, capped because each extra candidate is another scored
  pair through the slowest step of the query.
- **`rrf_k = 60`** — the standard constant; it flattens the head of each leg so a
  moment both legs found outranks one either found alone.
- **2 s collapse gap** - one continuous shot's sampled frames can carry
  byte-identical text, and without collapsing they can fill `top_n` with one
  scene. A sampled frame spans one frame duration, so frames of one shot are
  separated by the sampling interval less that duration; 2 s bridges interval
  sampling at 0.5 fps or faster. The sampling interval itself is not known:
  `sample_frames` reports it per call, not per frame, and a bundle carries one
  frame. Not wider, because the same text after a longer gap is more likely the
  shot returning after a cutaway the pool did not retrieve. Only frames are
  bridged; segments and events, which span their own measured ranges, collapse
  only when they touch or overlap, and each kind is grouped on its own so speech
  overlapping a shot does not split it. Collapsing sees only the retrieved pool,
  so a different frame that was not retrieved cannot break a run, and because
  runs chain the merged span can cover several such frames. Collapsing runs
  after reranking, so the cross-encoder still sees the whole pool.

Reranking is **not optional and not a tool**. Shipping that pool out to a
separate tool and back would cost the caller context for candidates it never
keeps. It is affordable as a hard dependency because it degrades: an unreachable
reranker returns the candidates in retrieval's order with **no** `rerank_score`
(never an invented one), so a null score is the caller's signal that the results
were not reranked. A reply that does not score every candidate exactly once with
a finite number, or is not JSON, is treated the same way rather than trusted in
part.

Each result carries the score the pool was ordered by before reranking as
`retrieval_score` (the RRF score under hybrid, cosine similarity under dense), so a
degraded result's order is the order of a number the caller can see. The two
per-leg scores behind a hybrid score stay in the trace; `matched_by` reports which
leg found the moment, under both strategies, because it says which kind of number
`retrieval_score` is.

**Every read leaves a record or fails.** `search` writes its `search_trace` row
after ranking, naming each returned moment by (`content_id`, `chunk_id`) with its
scores and classification, the candidate counts of each phase, the embedding and
reranker models and revisions behind the query, and the access-policy decision
the results carry; `retrieve_evidence` and `get_index_state` write a `read_audit` row in
the same transaction as their read, and `create_text_embedding` one after the model
answers, with a digest of the text rather than the text, committed when the connection is released and
before anything is returned. Each record carries the caller's `job_id`, and a read
audit that found nothing notes whether the content or job exists under another
tenant, which the caller never sees. A record that cannot be written fails the call
with `RecordNotWritten` instead of returning a result nobody could account for.
Every returned moment carries an access-policy object naming its tenant, its
classification and whether the caller's list or the deployment default admitted it:
the filter this server applied, not an authorization.

`retrieve_evidence` is the identifier-addressed read path, in two modes, because
both answer *"what is at this address in the index"* — differing only in whether
the address is a key or a window:

| Mode | Queries | Returns |
|---|---|---|
| `chunk_id` | 4 - the joined row, its `text_observation` captions, its `detection` rows, then transcript-segment moments overlapping its span | one moment, `observations` a list (`[]` when nothing was recorded) |
| `from_ns`/`to_ns` | 1 - the moments overlapping the window, `ORDER BY lower(time_span), chunk_key`, `LIMIT`/`OFFSET` | time-ordered page, `observations: null` |

The asymmetry is the cost of merging the two: a wide window over a long asset is
hundreds of moments, and resolving each one's observations would be hundreds of
queries and a payload far larger than the caller asked for.

Skipping the observations bounds the payload per moment but not the number of
moments, so window mode is paged as well (50 by default, 200 at the most). The
chunk key joins the sort so the order is total: two moments can begin at the same
instant, and `LIMIT`/`OFFSET` over a partial order lets a row land on two pages or
on none.

The difference is carried by `observations` alone, and the null is load-bearing:
window mode leaves the key off its rows entirely, so the model's default supplies
`null` for "not looked up", distinct from the `[]` a resolved moment with nothing
recorded gets. There is no boolean to read first, so a caller cannot forget to.

### Write (only when the read comes back empty)

```text
agent: get_index_state / search              → empty?
agent: <media-analysis server: sample frames, caption, detect, transcribe>
agent: index_chunk(bundles=[…up to 30…])     ──► validate → fuse → record → embed → persist
agent: search                                → now answers
```

`index_chunk` takes a **list** of moments, not one: under agent-driven ingestion
an asset is already tens of media-analysis calls, and making the write one call
per moment would double the round trips for what is a loop. Each moment still
commits on its own, so a run that stops part-way leaves what it wrote in place,
and re-running replaces rather than duplicates: the moment is upserted on
`(tenant, source_id, chunk_key)` and the caption, detection and event rows
beneath it are deleted and rewritten in the same transaction, so a corrected
derivation never leaves its predecessor's rows behind.

A bundle is one of three variants (frame, event, transcript segment), each
carrying the media-processing results its moment was derived from, cut to its
own image's entries, and the `execution` block of the result its moment came
from. A batched caption or detection result attached whole made a bundle's size
grow with the batch, so a batch of real frames could fill the transport's 4 MiB
request body limit, which refuses the call before the handler sees it. A bundle
cut to its own entries is small; each is held to 128 KiB and a call to 30
bundles, so every call within both bounds fits under that limit, and one that
still carries another image's entries fails alone. The variants are built
from `upstream.py`, search's mirror of the upstream models it consumes: the
search image does not install media-processing, so the fields search reads are
restated there with their upstream types and bounds, and a contract test holds
every restated field to the current upstream model. The tool advertises that
typed schema, but its handler receives each bundle as a plain object and
validates it on its own, so one invalid bundle fails alone instead of the call
being refused at the schema. Every upstream `tool_contract` a bundle carries must
be in `ACCEPTED_TOOL_CONTRACTS`; the moment records them per tool.

A per-bundle failure is **reported, not raised** — one frame whose caption came
back malformed must not discard the other twenty-nine moments fused in the same
call. Three outcomes per bundle (`indexed` / `skipped` / `failed`), each skip or
failure with a stable `reason_code`, and one entry per bundle in the order given.
A caption or detection that failed or was cancelled upstream fails its bundle with
`upstream_failed` rather than skipping it or indexing the rest: the missing text is
unknown, not empty, and a skip would tell the caller there is nothing to retry.

Each call writes one `indexing_record`: opened before any moment is written, with
the outcomes fusion already decided, and counted and listed by each moment in
that moment's own transaction, so the record never claims a moment the index does
not hold. Each listed outcome names its bundle position, its key when one was
derived, its status and its `reason_code`. A
call whose record cannot be opened fails and writes nothing. The caller's opaque
`job_id`, when given, is stored on the record and on every moment, which is how a
job's work is found in the database; no tool reads it back yet.

**Nothing writes the index unless the agent calls `index_chunk`.** There is no
background worker and no implicit ingest, so an agent that derives captions to
answer a question and never indexes them has thrown the work away — the next
identical question re-runs the same models. The server's `INSTRUCTIONS` say so
explicitly; that text is the only thing that makes it happen.

### Delete (only when asked)

`delete_content` hard-deletes one asset's index rows within one tenant, or only
its moments of one `source_type`. It is the only path that removes moments, and
it never touches media bytes. One transaction does all of it: lock the asset row
(which a moment write also holds from its asset upsert until it commits), delete
child tables first with one statement each so every count is exact, then write
the `deletion_record` audit row. If any step fails, including the audit write,
nothing is deleted. A per-kind deletion keeps the asset row and its
classification and removes only the artifact references nothing remaining
cites. Reclassifying is a whole-asset deletion followed by indexing again.

`clear_index` removes every asset of one tenant the same way, child tables first
in one transaction, after taking the tenant's reindex lock and every asset row
lock; it marks a running reindex run `superseded` after the moments are gone, the
order a reindex write takes its own locks in, so the two cannot deadlock. Its
`deletion_record` has `scope = 'tenant'` and no `source_id`. It requires the
tenant twice and has no default.

### Model choice

Vectors are comparable only within one `vector_namespace` (`model@revision@dim`),
and every retrieval leg filters on it, so a mismatch returns nothing rather than
failing. The embedding model is therefore a property of a **tenant's index**, not
of a call: `profiles.py` resolves it from `tenant_embedding_profile` (no row means
`EMBEDDING_MODEL`) and every embedding call, from `index_chunk`, `search`,
`create_text_embedding` and `reindex`, is made with that profile, which also
decides the query prefix (`bge-m3` takes none). Only the model name is stored; the
revision and dimension come from `EMBEDDING_MODELS` per call, so pinning a revision
later is a `reindex`, as for the default model.

`select_embedding_model` is accepted only while the tenant holds no moments and has
no open reindex run. Its transaction takes a per-tenant advisory lock exclusively,
then counts the moments; every `index_chunk` moment takes the same lock in shared
mode in its own transaction, then reads the model again (a separate statement, so
it sees a selection that committed while it waited) and fails as
`embedding_model_changed` if the model that built its vector is no longer the
tenant's. So a selection and a moment never both commit. An advisory lock rather
than `FOR SHARE` on the profile row, because a tenant that never selected has no
row to lock.

The reranker is never stored. `search` takes it as `model_id` from `RERANK_MODELS`,
records it in the trace's `models`, and reports the embedding model beside
`reranker_model` in its result.

## Connection lifetime and request bounds

One rule, and every load-related failure this server has had came from breaking
it:

> **No code path holds a pooled connection across a model-gateway call, and no
> code path acquires a second connection while holding one.**

The pool is `PG_POOL_MAX_SIZE` live connections and nothing else. A request that
holds one for its whole duration has taken a connection out of circulation for as
long as it runs, including the time it spends waiting on a model that is not this
server's. Worse, a request that holds one connection while waiting for a second
cannot be waited out: at capacity every waiter is holding exactly what the other
waiters need, so the queue does not drain, it times out. Concurrency collapses to
half the pool and then fails outright rather than degrading.

So `search` runs in four phases, and which of them hold a connection is the whole
point of the ordering:

| Phase | Connection | Why there |
|---|---|---|
| embed the query | none | a gateway round trip; nothing about it needs Postgres |
| retrieve and fuse both legs | one | SQL only, on the one connection the handler checked out |
| rerank and truncate | none | the slowest step of a query, and the one worth holding nothing across |
| write the trace | one, briefly | the rerank scores worth recording only exist after ranking; outside the search budget, with its own short bound, and a failure anywhere in it, checkout included, fails the call rather than return a result with no trace |

The two checkouts are sequential and never overlap, so a query costs one
connection at a time. Running both retrieval legs sequentially on one connection
costs some latency compared with running them concurrently on two, and it halves
each query's connection demand. That is the right trade because a query's two
gateway calls dominate its wall clock anyway.

The re-embedding passes follow the same rule from the other direction. A
migration is a long sequence of gateway calls, so instead of one connection held
across all of them, each pass selects a group of rows, releases the connection,
embeds the group with nothing checked out, then takes a connection to write and
commit. Group size is the embedding batch limit, so one group is one gateway
request.

Every wait is bounded, layered so that the specific bound is the one that
normally fires:

- **Per-dependency timeouts are the real bounds.** A pool checkout waits
  `PG_POOL_ACQUIRE_TIMEOUT_S` rather than the pool library's much longer default,
  so saturation surfaces as a prompt, named error instead of a hang. The same
  wait covers replacing a connection that failed its pre-checkout check, so a
  database still down after a restart fails the call within it. Each gateway
  request has its own timeout, and a single embedding's shrink-and-retry sequence
  has a budget over the whole sequence, since serial retries otherwise multiply
  one request timeout by the retry count.
- **The per-tool budget is a backstop, not the normal bound.** Each read tool
  (`search`, `retrieve_evidence`, `get_index_state`, `create_text_embedding`)
  raises a `TimeoutError` naming the budget it exceeded, so a caller learns to
  narrow the request rather than watching it hang.

That ordering is what preserves the documented degrade path: a slow reranker hits
its own request timeout first and the search returns retrieval order with a null
`rerank_score`, rather than the whole call dying on the outer budget.

**The writers have no wall-clock abort.** `index_chunk` and `reindex` both commit
incrementally, so cutting one off mid-run would discard the report of work already
committed and leave the caller unable to tell what landed - strictly worse than a
slow success. They are bounded by input instead: every argument that decides how
much work a call asks for advertises a ceiling in the schema, so an oversized
request is refused before it occupies the server at all.

## Package layout

| Module | Responsibility |
|---|---|
| [search_server.py](../src/search/search_server.py) | The whole advertised surface: nine `@mcp.tool` handlers, the `/health` route, `INSTRUCTIONS`, the five `ToolAnnotations` risk tiers, and the application lifespan that opens the connection pool before the MCP session manager starts and closes it after it stops. |
| [contracts.py](../src/search/contracts.py) | Every argument description and result model, in one place, so the published schema names its fields and units instead of a bare `object`. Every result model is a closed allow-list (`extra="forbid"`). |
| [wire.py](../src/search/wire.py) | The one storage-to-wire seam: type conversion (int8range → `start_ns`/`end_ns`, `Decimal` → float, datetime → ISO), the per-tool allow-list projections, and the values derived so a caller does not have to (`timecode`, `matched_by`, the artifact-reference trim, the frame hoist, box rounding, `coverage`, `modality`, the access-policy object). Every read tool projects through it, so what reaches a caller is decided in one place rather than field by field across three handlers. |
| [search.py](../src/search/search.py) | The three SQL reads (dense, sparse, index state), RRF fusion, the rerank pool arithmetic, and the strategy dispatch. Split into a retrieval half that is SQL and nothing else, on a connection its caller owns, and a ranking half that calls the reranker and holds no connection. |
| [rerank.py](../src/search/rerank.py) | Cross-encoder call, and its degrade-to-retrieval-order fallback. Not a public entry point. |
| [retrieve.py](../src/search/retrieve.py) | The two evidence modes and their four SQL statements. |
| [embeddings.py](../src/search/embeddings.py) | The single embedding call path (`/v1/embeddings`), plus the word-count fallback used to shorten a text the model rejects as too long. |
| [upstream.py](../src/search/upstream.py) | The media-processing result shapes `index_chunk` consumes, restated with their upstream types and bounds, because the image does not install media-processing. |
| [fuse.py](../src/search/fuse.py) | One validated bundle → one descriptor per moment: the moment key, the tool-contract and language checks, the duration check, and what becomes *searchable text*. |
| [ingest.py](../src/search/ingest.py) | One descriptor → the normalized schema, with its vector and that vector's embedding configuration, in one transaction per moment that also counts the moment on the call's indexing record. |
| [schema_writer.py](../src/search/schema_writer.py) | The upserts/inserts each table needs; the only module that writes DML for the write path. |
| [delete.py](../src/search/delete.py) | `delete_content`'s and `clear_index`'s single-transaction deletions: lock the asset (or every asset of the tenant), delete child-first with exact counts, write the audit record. |
| [profiles.py](../src/search/profiles.py) | Which models build and rank a tenant's vectors: the `EmbeddingProfile` every embedding call takes, its resolution from `tenant_embedding_profile`, the reranker allow-list check, and the locked selection that refuses a populated tenant. |
| [reindex.py](../src/search/reindex.py) | Synchronous, tenant-scoped re-embedding of every `fusion_chunk` row outside the tenant's current vector namespace, tracked as one run per tenant in `reindex_run`, with one `reindex_call` row per call carrying that call's job and counts. The pass owns its connections rather than borrowing one, because it is a sequence of short transactions with a gateway call between them. A row is rewritten only while it still holds the text that was embedded, so a moment replaced or deleted meanwhile is skipped. |
| [trace.py](../src/search/trace.py) | The records read tools and `create_text_embedding` leave: the `search_trace` row and the `read_audit` row, with the other-tenant check for a read that found nothing. Both raise on failure, so the handler withholds the result as `RecordNotWritten`. |
| [config.py](../src/search/config.py) | `config.yaml`-then-env resolution; secrets from env only. See [configuration.md](configuration.md). |
| [db.py](../src/search/db.py) | `SearchConnectionPool`, the one `AsyncConnectionPool` construction, opened and closed by the web application's lifespan (not the MCP server's, which every in-memory client also enters, and a closed pool cannot reopen), `register_vector_async` as its per-connection `configure` callback, and a check before every checkout: a connection a Postgres restart ended is logged and discarded, and its idle neighbours are swept with the pool's own `check()`, so no call is lent one. `acquire()` is the one seam every tool handler checks out a connection through, and the one place the checkout wait is bounded. `probe_connection()` is the readiness probe's own connection outside the pool. |
| [purge_traces.py](../src/search/purge_traces.py) | The operator-run purge of search traces older than `SEARCH_TRACE_RETENTION_DAYS`, in committed batches; refuses when no period is set. |
| [lineage.py](../src/search/lineage.py) | Upstream caption-model lineage, and sha256 normalization. |
| [sql/schema.sql](../sql/schema.sql) | A clean baseline for an empty database, not a migration chain. |
| [sql/apply_schema.sh](../sql/apply_schema.sh) | The one apply path: applies the baseline and records its checksum in one transaction, skips a matching checksum, refuses a differing one. |

Only text reaches the embedding index, so anything that must be findable ends up
in `fused_text`. `fuse.py` sections a frame or event chunk's text by what
produced it, so a caption's prose and a detector's label list stay
distinguishable rather than concatenated into one undifferentiated blob:
caption and region-caption descriptions under a `Visible:` label (an identical
description joined once, though every observation stays in the descriptor), and
**detected object labels** under an `Objects:` label (deduplicated in
first-seen order - a frame with several boxes of the same label is one fact,
and repeating the word would skew both the vector and the full-text rank). A
caption profile writes one or two sentences about what is *salient*, so an
object that is present but not salient would otherwise be stored relationally
and still be unsearchable.

Speech is not fused into a frame or event chunk's text at all, and a frame or
event bundle cannot carry a transcript. Each ASR segment is indexed as its own
`transcript_segment` chunk, time-ranged on the segment's own span independent of
frame sampling cadence, and keyed by its audio artifact, a fingerprint of the
transcription that produced it (its tool contract, model and model revision),
and its segment id, so a second transcription of the same audio adds its own set
of moments. A segment whose reported language is outside `ACCEPTED_LANGUAGES` is
skipped.

## Data placement

```text
source_asset ─┬─ artifact ─── detection (boxes, never embedded)
(tenant,      ├─ fusion_chunk ─┬─ text_observation (one row per caption, never embedded)
 source_id)   │   THE SEARCHABLE│
              │   UNIT          ├─ detection
              │                 └─ video_event (typed events)
              │   fused_text + fts + embedding
              └─ video_event

reindex_run    (re-embedding runs)      search_trace (every query)
reindex_call   (every reindex call, with its own job and counts)
indexing_record (every index_chunk call)   deletion_record (every delete_content and clear_index call)
tenant_embedding_profile (a tenant's selected embedding model)
embedding_selection_record (every change of it)
read_audit     (every retrieve_evidence, get_index_state and create_text_embedding call)
schema_baseline (the checksum of the schema.sql this database was created from)
```

Every data table carries `tenant`, with no default, and every reference is a
`(tenant, ...)` composite foreign key, so the same bytes indexed by two tenants
are independent records at every level and no row can reference another
tenant's asset, artifact, moment or observation.

| Rule | Where |
|---|---|
| One row per upstream source per tenant | `PRIMARY KEY (tenant, source_id)` on `source_asset`; `(tenant, artifact_id)` on `artifact` |
| The searchable unit is one moment: a sampled frame, a detected event, or an ASR segment | `fusion_chunk.source_type` ∈ `video_frame` \| `video_event` \| `transcript_segment` |
| Time is a half-open `INT8RANGE` on the source timeline, matched by GiST overlap | `fusion_chunk.time_span`, `artifact.source_range`, `text_observation.source_range` |
| Dense retrieval is HNSW cosine (`m=16, ef_construction=64`) | `fusion_chunk_embedding_idx` |
| Keyword retrieval is a **generated** `TSVECTOR` + GIN — never computed at query time | `fusion_chunk.fts` |
| Identity of an asset is the upstream `source_id` exactly as given; its sha256 is a separate column | `source_asset.source_id`, `source_asset.sha256` |
| Identity of a moment is its upstream identity, never its timestamp: `frame:<frame_id>`, `event:<event_id>`, `segment:<audio artifact_id>:<transcription fingerprint>:<segment_id>` | `UNIQUE (tenant, source_id, chunk_key)` - the upsert key |
| Each moment records the upstream contract behind each of its parts, findable by contract | `fusion_chunk.tool_contracts` (JSONB keyed by tool), `fusion_chunk_tool_contracts_idx` (GIN) |
| A vector is stored with the configuration that built it; `vector_namespace` is model@revision@dim | `fusion_chunk.embed_*`, `fusion_chunk_vector_has_configuration` |
| At most one event row per event moment, removed with it | `video_event_chunk_uidx`, `ON DELETE CASCADE` on `video_event.chunk_id` |
| Never the bytes, only references | `artifact.uri`; the stored upstream reference keeps everything the producer sent, but a caller is only ever shown `kind` and `uri` |
| Only the fused moment is embedded | `fusion_chunk.embedding`; observations, detections and events are relational |
| A moment counted as embedded carries its vector, and its span is never empty | `fusion_chunk_embedded_has_vector`, `fusion_chunk_nonempty_time_span`, declared inline |

The vector column is declared `VECTOR(1024)` in
[sql/schema.sql](../sql/schema.sql) and is **not** parameterized by config, so
`EMBEDDING_DIM` must match both that width and the model's real output width;
`/health` reports unhealthy when they differ.

## Deliberate absences

| Not here | Instead |
|---|---|
| A client for the media-analysis server | The agent calls that server itself. `config.py` holds no settings for it at all, so choices such as the frame sampling cadence are the agent's, made per asset. |
| A background worker or queue | `reindex` runs synchronously inside the call, bounded by `limit`; the tenant's `reindex_run` row carries the run's cursor and totals between calls and gives it a stable `run_id`. |
| A rerank tool, a filter tool, a context-composition tool | `search` reranks internally; filtering a list you already hold needs no round trip, since every field you would filter on is already in front of you. |
| Byte-level media access | Results carry references a caller can cite or hand to whatever serves that storage, never bytes, and that holds for every classification rather than only restricted ones. Because it is unconditional it is stated once in the tool descriptions and in [security-and-limitations.md](security-and-limitations.md), not as a status field repeated on every response for the caller to re-read. |
| Caller authorization for classifications | Classification filtering fails closed: an omitted `allowed_classifications` applies `DEFAULT_ALLOWED_CLASSIFICATIONS` (`public,internal`), and `confidential` or `restricted` content is returned only when listed. The list is still a caller-supplied argument, not a checked clearance; authentication and authorization belong to the gateway in front of this server. |
| Authentication on the MCP endpoint | The compose file publishes the port on `127.0.0.1` only; anything wider belongs behind an authenticating gateway such as LiteLLM. See [security-and-limitations.md](security-and-limitations.md). |

## Runtime and deployment

| Aspect | Value |
|---|---|
| Image | `python:3.12-slim`, multi-stage, non-root (uid/gid 1000) |
| Entry point | `uvicorn search.search_server:app`, bound to the container port |
| Compose | `mcp-servers/docker-compose.yaml` runs the `video-curation-search` service, brought up by the top-level `installation.sh` |
| Port | published on `127.0.0.1` only (`VIDEO_SEARCH_PORT`, default 8000); reached through an authenticating gateway |
| Probes | readiness `GET /health`, which opens its own database connection and answers 503 while Postgres is unreachable, logging a warning when an outage starts, when its error changes and when the database is back (the repeats, with their traceback, only at debug); the Compose healthcheck calls `/health` |
| Concurrency | Fully async: gateway calls (`httpx.AsyncClient`) and Postgres access (`psycopg` `AsyncConnection`s drawn from a pooled `AsyncConnectionPool`) both yield the event loop, so a slow call never blocks the single uvicorn worker. What bounds real concurrency is not the loop but the pool: `PG_POOL_MAX_SIZE` live connections, and a request that holds one is one another request cannot have. See [Connection lifetime](#connection-lifetime-and-request-bounds) for the rule that keeps that number meaningful. |
| Schema | The `video-curation-search-schema` one-shot container runs [sql/apply_schema.sh](../sql/apply_schema.sh) before the server starts. It applies [sql/schema.sql](../sql/schema.sql) to an empty database, skips one whose recorded checksum matches, and stops with a recreate instruction when it differs. A schema change means recreating the database until versioned migrations are adopted. |

Ports, image tag and every setting are environment variables in `mcp-servers/.env` or the compose file; see
[configuration.md](configuration.md) for the defaults.

## How the design is held in place

Design decisions that a per-file review would not catch are asserted in tests:

| Decision | Test |
|---|---|
| Exactly nine tools, `delete_content` and `clear_index` the only destructive ones; `rerank_results` and `list_chunks_in_time_range` stay folded in | `tests/contract/test_advertised_surface.py` |
| `openWorldHint` true iff the tool calls a model on the gateway (this was violated once, when `search` embedded through the gateway while advertising a closed world) | same |
| MCP is the interface — no `/v1*` route may come back | same |
| Every search reranks a pool wider than `top_n` and returns only `top_n` | `tests/unit/test_ranking.py` |
| A degraded reranker invents no score, and leaves retrieval's rows unmutated | same |
| Exactly one of `chunk_id` / `from_ns`+`to_ns`, rejected before a connection opens | `tests/unit/test_retrieve_evidence_tool.py` |
| Window mode never claims evidence was resolved; the internal `chunk_pk` never leaks | same |
| One bad bundle never discards a call | `tests/unit/test_index_chunk_tool.py` |
| The restated upstream fields match the current media-processing models | `tests/contract/test_upstream_mirror.py` |
| The advertised bundle schema is typed while an invalid bundle still reaches the handler | `tests/contract/test_index_chunk_surface.py` |
| The largest call within the bundle count and size bounds fits under the transport's request body limit | same |
| A deletion is exact, tenant-scoped, recorded in the same transaction, and removes nothing when any step fails | `tests/integration/test_delete_content.py` |
| What each moment and each call records, against the real schema | `tests/integration/test_write_path.py` |
| What a search trace records, against the real schema | `tests/unit/test_search_tool.py`, `tests/integration/test_search_trace.py` |
| A search whose trace, or an evidence or index-state read whose audit, cannot be written returns an error instead of a result | `tests/unit/test_search_tool.py`, `tests/unit/test_retrieve_evidence_tool.py`, `tests/unit/test_get_index_state_tool.py`, `tests/integration/test_read_path.py` |
| Every returned moment carries its access policy, and search results both scores | `tests/contract/test_read_path_surface.py`, `tests/integration/test_read_path.py` |
| Neither gateway call runs with a connection checked out, and a query never nests a checkout | `tests/unit/test_search_tool.py`, `tests/unit/test_ranking.py` |
| As many concurrent queries as the pool is wide all succeed, and more than that queue rather than fail | `tests/integration/test_pool_capacity_and_lifetime.py` |
| The pool opens with the web application and closes after the MCP session manager stops; an in-memory client never touches it | `tests/unit/test_app_lifespan.py`, `tests/integration/test_app_lifespan.py` |
| After a Postgres restart no call is lent a connection the restart ended, and each discarded connection is logged | `tests/integration/test_pool_capacity_and_lifetime.py`, `tests/unit/test_server_plumbing.py` |
| A re-embedding pass holds no connection while it embeds | same, and `tests/unit/test_reindex_tool.py` |
| Readiness follows the database and ignores pool load | `tests/unit/test_server_plumbing.py`, `tests/integration/test_embedding_dimension_check.py` |
| Traces are purged only by the operator, only past a configured period, and never audit history | `tests/integration/test_trace_retention.py`, `tests/unit/test_purge_traces_command.py` |
| Reindex selects by vector namespace, one running run per tenant, and never overwrites a moment replaced or deleted while it was being embedded | `tests/integration/test_reindex_namespace.py`, `tests/integration/test_reindex_races.py`, `tests/integration/test_reindex_batching.py` |
| Every argument that decides a call's cost advertises its ceiling, and an over-ceiling call is refused before any work starts | `tests/contract/test_advertised_surface.py` |
| A read tool that outlives its budget fails naming the bound, and a dependency's own timeout message survives | `tests/unit/test_search_tool.py` |

The suite was validated by mutation: twenty one-line mutations to `search/*.py`
(rerank nothing, collapse the pool to `top_n`, drop the sparse leg, accept both
addressing modes, count `skipped` as `indexed`, re-annotate `search` as
closed-world, …) were applied one at a time — **all twenty were caught, no
survivors.**
