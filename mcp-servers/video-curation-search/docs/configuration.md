# Configuration

[api reference](api-reference.md) · [architecture](architecture.md) · [security & limitations](security-and-limitations.md)

Everything on this page configures the **Search MCP Server** and nothing else.
The server has exactly two external dependencies to point at — a Postgres
database with the `vector` extension, and an OpenAI-compatible LLM gateway
serving an embedding model and a reranker — and both are configured here.

Non-secret settings (hosts, model names) come from
[video-curation-search/config.yaml](../src/search/config.yaml), baked into the image next to
[video-curation-search/config.py](../src/search/config.py). Secrets never appear in that file.

## Resolution order

```text
os.environ[KEY]           ← always wins (in Compose: `.env` and the compose file)
  └─ config.yaml[KEY]     ← the file at /app/src/search/config.yaml in the image
     └─ built-in default
```

`config.py`'s `_get(key, default)` checks `os.environ` first, then the parsed
YAML, then the literal default in `config.py`. **It reads all of this once at
process startup**, so any change requires a restart of the container.

Two consequences worth knowing:

- Secrets (`PGVECTOR_PASSWORD`, `LITELLM_MASTER_KEY`) are read **only** from
  `os.environ`, never from `config.yaml`. They must never be added to
  `config.yaml`.
- Under Compose every setting on this page is an environment variable: the
  `video-curation-search` service reads `mcp-servers/.env` (`env_file: .env`), so
  a key set there beats the value baked into `config.yaml`. Leave a key out
  and the image's `config.yaml` value applies.

## `config.yaml` fields

| Key | Default | Meaning |
|---|---|---|
| `PGHOST` | `localhost` | Postgres host. The compose file sets it to `agentic-postgres`, the toolkit's Postgres. |
| `PGPORT` | `5432` | Postgres port. |
| `PGDATABASE` | `agentdb` | Database name. |
| `PGUSER` | `agentuser` | Database user. |
| `LITELLM_BASE_URL` | `http://localhost:4000` | Gateway base URL, **no trailing `/v1`** — the server appends `/v1/embeddings` and `/v1/rerank` itself. Set it in `.env`. |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | The **default** text-embedding model, as registered on the gateway: the one a tenant uses until `select_embedding_model` chooses another. Used for that tenant's indexed moments, search queries, `create_text_embedding`, and as `reindex`'s only accepted target. Recorded as `fusion_chunk.embed_model` lineage. Always offered, whether or not `EMBEDDING_MODELS` lists it. |
| `EMBEDDING_MODELS` | `BAAI/bge-m3@@1024` | The embedding models a tenant may select, comma-separated as `model@revision@dim`, the revision empty when unpinned. Every dimension must equal `EMBEDDING_DIM`, since the index holds one fixed width; `Qwen/Qwen3-VL-Embedding-2B` (2048) is therefore not offered. An entry for `EMBEDDING_MODEL` may leave its revision empty, deferring to `EMBEDDING_MODEL_REVISION`, but may not pin a different one. A malformed, duplicated or mismatched entry stops the server from starting. **The gateway must serve every model listed.** |
| `EMBEDDING_DIM` | `1024` | **Must match the model's real output width and the fixed `VECTOR(1024)` width in [sql/schema.sql](../sql/schema.sql)**, which is not parameterized by this value. `/health` reports unhealthy when they differ. Also part of each moment's `vector_namespace`. |
| `EMBEDDING_MODEL_REVISION` | empty | The revision of `EMBEDDING_MODEL` the gateway serves, which the gateway does not report itself. Recorded on every embedded moment and part of its `vector_namespace` (`<model>@<revision>@<dim>`, with `unpinned` when empty), so a moment embedded under another revision falls outside the namespace `search` reads. |
| `ACCEPTED_TOOL_CONTRACTS` | `sample_frames@0.1.0,detect_objects@0.1.0,caption_image@0.1.0,detect_video_events@0.1.0,transcribe_audio@0.1.0` | Comma-separated media-processing tool contract versions, as `name@x.y.z`, that `index_chunk` accepts. A bundle built from any other version fails with `unsupported_tool_contract`. Must be non-empty and well-formed, or the server refuses to start. The default is the current upstream versions, which a contract test checks. |
| `DURATION_TOLERANCE_S` | `1` | How far, in seconds, a moment may end past the asset's `duration_ns` and still be indexed; beyond it `index_chunk` fails the moment with `range_past_duration`. `probe_video` reports the presentation length, while upstream timestamps sit on each track's own timeline, which can start after zero (an MP4 edit list), so a source's last moments can end slightly past it. `0` makes the check strict. Must be a non-negative number, or the server refuses to start. |
| `ACCEPTED_LANGUAGES` | `en` | Comma-separated BCP-47 primary subtags whose speech `index_chunk` indexes, compared without case (`en` accepts `en-US`). A transcript segment reported in another language is skipped with `language_not_accepted`; one reported with no language is indexed. Must be non-empty, or the server refuses to start. |
| `RERANK_MODEL` | `BAAI/bge-reranker-base` | The default cross-encoder for the rerank pass every `search` runs, used when a search names no `model_id`. Always offered. |
| `RERANK_MODELS` | `BAAI/bge-reranker-base,BAAI/bge-reranker-v2-m3` | The rerankers a `search` may name as `model_id`, comma-separated as `model` or `model@revision`. An entry for `RERANK_MODEL` without a revision defers to `RERANK_MODEL_REVISION`. **The gateway must serve every model listed.** |
| `RERANK_MODEL_REVISION` | empty | The revision of `RERANK_MODEL` the gateway serves, which the gateway does not report itself. Recorded on every search trace; empty means unpinned and is recorded as null. |
| `DEFAULT_TENANT` | `local` | The tenant a tool call uses when it names none, resolved on every call. A single-tenant deployment sets it once here; an explicit `tenant` argument always wins. |
| `DEFAULT_ALLOWED_CLASSIFICATIONS` | `public,internal` | Comma-separated classifications `search` and `retrieve_evidence` return when a call names none, resolved on every call. Must be a non-empty subset of `public`, `internal`, `confidential`, `restricted`, or the server refuses to start. An explicit `allowed_classifications` argument always replaces it. |
| `PG_POOL_MIN_SIZE` | `4` | Minimum number of connections the async pool keeps open. |
| `PG_POOL_MAX_SIZE` | `10` | Maximum concurrent Postgres connections this process will open - a cap on how many tool calls may touch the database at once, not a hardware limit. |
| `PG_STATEMENT_TIMEOUT_S` | `30` | Longest any one statement may run on a pooled connection before Postgres cancels it. The tool budgets bound how long a caller waits, not how long the database keeps working, so this is what stops a runaway query from holding its connection after the request is gone. The longest legitimate statement is the pass that opens a `reindex` run by marking a tenant's outdated rows stale, which scans all of that tenant's rows; raise this for a corpus where that pass exceeds it. `0` disables it. |
| `PG_LOCK_TIMEOUT_S` | `5` | Longest a statement waits for a lock another session holds before failing. Bounds a write stuck behind another transaction's row lock; a lock wait that ends here fails that write rather than holding the connection. `0` disables it. |
| `PG_POOL_ACQUIRE_TIMEOUT_S` | `5` | How long a request waits for a free connection before failing with `PoolTimeout`. Overrides the pool library's own 30-second default, which is long enough that a saturated server looks like a hung one. Raise it only if a legitimately slow query is holding connections; the better fix is usually to find what is holding one longer than its own database work. |

**Pool capacity.** This project never overrides `max_waiting` (default `0`, which sets no limit on
the pool's waiting queue; see `psycopg_pool.AsyncConnectionPool`). A caller beyond
`PG_POOL_MAX_SIZE` therefore queues rather than being rejected outright, and within the acquire
window one replica can serve about

```text
PG_POOL_MAX_SIZE * (PG_POOL_ACQUIRE_TIMEOUT_S / average_connection_hold_seconds)
```

concurrent requests. A request beyond that fails with a catchable `PoolTimeout`; nothing is
corrupted and nothing hangs. With the defaults (`min_size=4`, `max_size=10`, a 5-second window), a
request that holds a connection for 2 seconds gives 25, and one that holds it for 100 milliseconds
gives 500.

The short window is a deliberate trade: a saturated deployment reports itself in 5 seconds rather
than after a long hang. It is affordable because a request holds a connection only for its own SQL,
never across the two model calls that dominate a query (see
[architecture.md](architecture.md#connection-lifetime-and-request-bounds)). Capacity is the ratio of
the two numbers, so a shorter hold buys back more than a shorter window costs. Recompute the formula
when `PG_POOL_MAX_SIZE`, `PG_POOL_ACQUIRE_TIMEOUT_S`, `replicaCount` or the real concurrency changes.

### Request bounds

Layered deliberately: the per-dependency timeouts are the real bounds, and the per-tool budget is a
backstop that should not normally be what fires. That ordering is what keeps the reranker's degrade
path reachable - a slow reranker hits its own request timeout and `search` returns retrieval order
with a null `rerank_score`, instead of the whole call dying on the outer budget.

| Key | Default | Meaning |
|---|---|---|
| `EMBEDDING_HTTP_TIMEOUT_S` | `10` | Per-request timeout for embedding one text. |
| `EMBEDDING_BATCH_HTTP_TIMEOUT_S` | `60` | Per-request timeout for embedding a batch. Separate from the single-text bound because a batch of up to 64 texts is legitimately slower, and one number covering both would either cut batches short or leave a single embedding waiting far too long. |
| `EMBEDDING_BUDGET_S` | `20` | Bound on embedding one text as an *operation*, not one request. A text the gateway rejects as too long is retried shortened, serially, so without this the cost of one embedding is the request timeout multiplied by the retry count. A text that spends this budget is reported as that text's own failure, leaving the rest of its batch unaffected. |
| `RERANK_HTTP_TIMEOUT_S` | `10` | Per-request timeout for the cross-encoder call. This is the number that makes the degrade path reachable rather than theoretical. |
| `SEARCH_BUDGET_S` | `45` | Backstop for one `search` call, up to the finished result. The trace write that follows is outside it. |
| `SEARCH_TRACE_RETENTION_DAYS` | empty | Days a search trace is kept before `python -m search.purge_traces` may delete it, across tenants. Empty means no period is decided: the purge refuses and nothing is deleted. A value other than a whole number of days, at least 1, stops the server from starting. Read audits, indexing records and deletion records are not purged. |
| `SEARCH_TRACE_BUDGET_S` | `2` | Bound on writing one search's trace, the pool checkout included. The trace fails closed: reaching this bound, or any failure while writing, fails the search with `RecordNotWritten` instead of returning its result. |
| `RETRIEVE_EVIDENCE_BUDGET_S` | `20` | Backstop for one `retrieve_evidence` call. |
| `INDEX_STATE_BUDGET_S` | `10` | Backstop for one `get_index_state` call. |
| `CREATE_TEXT_EMBEDDING_BUDGET_S` | `30` | Backstop for one `create_text_embedding` call. Wider than the embedding budget it contains, so the inner bound is the one that reports. |

There is no budget for `index_chunk` or `reindex`, on purpose. Both commit incrementally, so a
wall-clock abort would discard the report of work already committed and leave the caller unable to
tell what landed. They are bounded by input instead: `bundles`, `query`, `text` and `limit` each
advertise a ceiling in the tool schema, so an oversized call is refused before it occupies the
server. A `reindex` that has more to do returns `status: "running"`, which is the caller's signal
to call again.

There are no settings for the media-analysis MCP server, because this server
never calls it (see [architecture.md](architecture.md#topology)). Choices such
as the frame sampling cadence are the calling agent's, made per asset.

## Secrets

| Env var | Fallback | Source |
|---|---|---|
| `PGVECTOR_PASSWORD` | `PGPASSWORD` | The compose file sets it from `POSTGRES_PASSWORD` in `.env`. |
| `LITELLM_MASTER_KEY` | `LITELLM_API_KEY` | Set `LITELLM_API_KEY` in `.env` to your gateway's key. |

Keep `.env` out of version control and out of images.

## LLM gateway

Set `LITELLM_BASE_URL` (no trailing `/v1`) and `LITELLM_API_KEY` in `mcp-servers/.env`
to point the server at your gateway. The key is an environment variable only, never
committed. `.env.example` ships a placeholder host that resolves only on a network
that defines it, so replace it. Verify what the container actually resolved:

```bash
docker compose exec video-curation-search \
  python3 -c "from search import config; print(config.LITELLM_BASE_URL, config.EMBEDDING_MODEL)"
```

**Corporate proxy note.** `http_proxy`/`https_proxy`/`no_proxy` (and the upper-case
spellings) from `.env` are forwarded as-is into the containers. If the gateway host
is reachable *only through* the proxy, make sure `no_proxy` does **not** match it: a
broad corporate suffix entry usually does, which causes a bypass that fails for
hosts that require the proxy.

## Schema

The one-shot `video-curation-search-schema` container runs
[sql/apply_schema.sh](../sql/apply_schema.sh) before the server starts. The script
applies [sql/schema.sql](../sql/schema.sql) to an empty database and records its
checksum, does nothing when the recorded checksum matches, and fails when it
differs, so the server does not start: the schema is a baseline, not a migration,
so a changed schema means recreating the database.

## Reconfiguring a running deployment (no code change)

Change the value in `mcp-servers/.env`, then recreate the container, since
`config.py` only reads at startup:

```bash
cd mcp-servers
docker compose up -d video-curation-search
```

Secrets change the same way: edit `.env`, then recreate the container.

### Choosing a tenant's embedding model

A tenant's embedding model is chosen with the `select_embedding_model` tool, from
`EMBEDDING_MODELS`, and only while its index is empty: a Langflow pipeline (one
pipeline, one tenant) selects it once before ingestion starts. To change it on a
populated tenant, cancel every curation job writing to it, call `clear_index`,
select the new model, and index the content again. `reindex` does not change models.
See [api-reference.md](api-reference.md#select_embedding_model).

### Changing `EMBEDDING_MODEL` is a two-step operation

Vectors are comparable only within one vector namespace (model, revision and
dimension), so pointing the deployment at a new default model, or pinning a new
revision of a model in use, leaves every existing moment built under the old one
invisible to `search` until it is re-embedded. This applies to every tenant that
has not selected a model of its own, and to tenants whose selected model's revision
changed. After the restart, call the `reindex` tool for each such tenant until its
`status` is no longer `"running"`:

```jsonc
{"limit": 500}
```

Each call advances the tenant's one re-embedding run by up to `limit` rows
synchronously and reports `total`/`processed`/`skipped`/`failed`. A run that ends
`"completed_with_errors"` left rows it could not re-embed; calling again starts a
new run that retries them. If the new model's dimension differs from the current
one, the fixed-width vector column in [sql/schema.sql](../sql/schema.sql) must
change first, which means recreating the database: `EMBEDDING_DIM` alone does not
resize it.

## Purging search traces

Search traces are purged only by an operator, once `SEARCH_TRACE_RETENTION_DAYS`
is set, from inside the running server, where the configuration and credentials
already are:

```bash
docker compose exec video-curation-search python -m search.purge_traces --dry-run
docker compose exec video-curation-search python -m search.purge_traces
```

`--dry-run` reports how many traces are past the period and deletes none. The
purge deletes oldest first in committed batches, so an interrupted run keeps what
it deleted and can simply be rerun.

## Running with Docker Compose

`mcp-servers/docker-compose.yaml` runs this server, media-processing and media-curation
against the Enterprise Agent Toolkit that the top-level `installation.sh` deploys: the
index lives in the toolkit's Postgres (`agentic-postgres`, database `agentdb`), and the
servers join the toolkit's `docker_db-net` and `docker_agentic-net` networks, so the
toolkit has to be running first. `installation.sh` starts the servers through
`mcp-servers/up.sh`:

```bash
cd mcp-servers
POSTGRES_PASSWORD=… ./up.sh   # agentuser's password (pgvector_password in the toolkit's vault.yml)
```

`up.sh` prepares media-processing's wheelhouse once, writes a `.env` from
`.env.example` (the `POSTGRES_PASSWORD` it is given, free host ports, and the
container uid:gid), and runs `docker compose up -d --wait`. The server then answers at
`http://localhost:8000/mcp` (change the port with `VIDEO_SEARCH_PORT`). The gateway
settings are not generated: set `LITELLM_BASE_URL` and `LITELLM_API_KEY` in `.env` to
your own gateway before the first search or index call.

To run only this server, with the toolkit running and `POSTGRES_PASSWORD`,
`LITELLM_BASE_URL` and `LITELLM_API_KEY` set in `.env`, start it alone:

```bash
docker compose up -d --wait video-curation-search
```

A one-shot `video-curation-search-schema` container runs first. It applies
`sql/schema.sql` to an empty database, or confirms the recorded checksum, and the
server starts only after it succeeds. Settings come from `.env` through the
same environment variables as everywhere else on this page; `PGHOST`, `PGPORT`,
`PGDATABASE`, `PGUSER` and `PGVECTOR_PASSWORD` are set by the compose file itself.

## Local development

`config.yaml`'s defaults target a local Postgres and gateway. Supply the secrets
as env vars, and run with `src/` on the Python path (the same way `deploy/Dockerfile`
does it for the image):

```bash
export PGVECTOR_PASSWORD=…
export LITELLM_MASTER_KEY=…
PYTHONPATH=src uvicorn search.search_server:app --host 127.0.0.1 --port 8000
```

The unit and contract tests need neither Postgres nor the gateway: both are replaced with test
doubles. The integration tests need a running Docker daemon, because each session starts an
ephemeral pgvector container. The tests also read the sibling `../media-processing/src`, so
run them from `video-curation-search/` inside a checkout that includes it:

```bash
uv sync --locked --group fuzz               # fuzz: Atheris, for tests/fuzz
python -m pytest tests                      # everything
python -m pytest tests/unit tests/contract  # no Docker needed
python -m pytest tests/fuzz --fuzz-seconds 60  # fuzz each harness (../../fuzzing/README.md)
```

### Dependencies

`pyproject.toml` declares the dependency ranges and is the only file edited by
hand. `uv.lock` resolves them, indirect dependencies included, and the two
requirements files are hashed exports of that lock: `requirements.txt` is what
`deploy/Dockerfile` installs (with `--require-hashes --no-deps`), and
`requirements-dev.txt` adds the test dependencies. After changing a range, or to
take newer releases within the ranges, regenerate all three with the uv version
pinned in `../media-processing/.github/bootstrap/requirements-uv.txt`, the repository's
one uv pin (`pyproject.toml` only sets a minimum), from `video-curation-search/`:

```bash
uv lock                      # add --upgrade-package <name> to move one package
uv export --locked --no-dev --no-emit-project --format requirements.txt --output-file requirements.txt
uv export --locked --no-emit-project --format requirements.txt --output-file requirements-dev.txt
```

`tests/unit/test_dependency_lock.py` checks that every line is an exact, hashed
pin of the locked version; with that uv on `PATH` it also checks that the lock
is current and that the exports are what uv would write. Recreate the virtual
environment from `requirements-dev.txt` after a change rather than upgrading it
in place.
