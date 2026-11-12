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
os.environ[KEY]           ← always wins
  └─ config.yaml[KEY]     ← the file at /app/src/search/config.yaml in the image,
     └─ built-in default     which a ConfigMap volume-mounts OVER in Kubernetes
```

`config.py`'s `_get(key, default)` checks `os.environ` first, then the parsed
YAML, then the literal default in `config.py`. **It reads all of this once at
process startup**, so any change requires a pod restart.

Three consequences worth knowing:

- **In Kubernetes the ConfigMap *replaces* the file, it does not merge with it.**
  `templates/configmap.yaml` renders `config.yaml` as exactly the Helm
  `config:` block, and the volume mount uses `subPath: config.yaml` over the same
  path. A key present in the image's `config.yaml` but absent from `values.yaml`'s
  `config:` therefore falls back to `config.py`'s built-in default in-cluster —
  not to the baked-in file's value. `DEFAULT_TENANT` is the one key in that
  position; both values are `default`, so nothing differs in practice.
- Secrets (`PGVECTOR_PASSWORD`, `LITELLM_MASTER_KEY`) are read **only** from
  `os.environ`, never from `config.yaml`. They must never be added to
  `config.yaml` or to a Helm `values.yaml`.
- An env var set on the pod beats the ConfigMap, so `values.yaml`'s `env:` list is
  the escape hatch for a one-off override without touching the ConfigMap.

## `config.yaml` fields

| Key | Default | Meaning |
|---|---|---|
| `PGHOST` | `localhost` | Postgres host. `deploy.sh` sets the in-cluster pgvector Service in `PGVECTOR_NAMESPACE`. |
| `PGPORT` | `5432` | Postgres port. |
| `PGDATABASE` | `agentdb` | Database name. |
| `PGUSER` | `agentuser` | Database user. |
| `LITELLM_BASE_URL` | `http://localhost:4000` | Gateway base URL, **no trailing `/v1`** — the server appends `/v1/embeddings` and `/v1/rerank` itself. `deploy.sh` sets the in-cluster gateway Service by default. |
| `EMBEDDING_MODEL` | `BAAI/bge-large-en-v1.5` | Text-embedding model as registered on the gateway. Used for indexed moments, search queries, `create_text_embedding`, and as `reindex`'s only accepted target. Also recorded as `fusion_chunk.embed_model` lineage. |
| `EMBEDDING_DIM` | `1024` | **Must match the model's real output width and the fixed `VECTOR(1024)` width in [sql/schema.sql](../sql/schema.sql)**, which is not parameterized by this value. `/health` reports unhealthy when they differ. Also part of each moment's `vector_namespace`. |
| `EMBEDDING_MODEL_REVISION` | empty | The revision of `EMBEDDING_MODEL` the gateway serves, which the gateway does not report itself. Recorded on every embedded moment and part of its `vector_namespace` (`<model>@<revision>@<dim>`, with `unpinned` when empty), so a moment embedded under another revision falls outside the namespace `search` reads. |
| `ACCEPTED_TOOL_CONTRACTS` | `sample_frames@0.1.0,detect_objects@0.1.0,caption_image@0.1.0,detect_video_events@0.1.0,transcribe_audio@0.1.0` | Comma-separated media-processing tool contract versions, as `name@x.y.z`, that `index_chunk` accepts. A bundle built from any other version fails with `unsupported_tool_contract`. Must be non-empty and well-formed, or the server refuses to start. The default is the current upstream versions, which a contract test checks. |
| `DURATION_TOLERANCE_S` | `1` | How far, in seconds, a moment may end past the asset's `duration_ns` and still be indexed; beyond it `index_chunk` fails the moment with `range_past_duration`. `probe_video` reports the presentation length, while upstream timestamps sit on each track's own timeline, which can start after zero (an MP4 edit list), so a source's last moments can end slightly past it. `0` makes the check strict. Must be a non-negative number, or the server refuses to start. |
| `ACCEPTED_LANGUAGES` | `en` | Comma-separated BCP-47 primary subtags whose speech `index_chunk` indexes, compared without case (`en` accepts `en-US`). A transcript segment reported in another language is skipped with `language_not_accepted`; one reported with no language is indexed. Must be non-empty, or the server refuses to start. |
| `RERANK_MODEL` | `BAAI/bge-reranker-base` | Cross-encoder model for the rerank pass every `search` runs. |
| `RERANK_MODEL_REVISION` | empty | The revision of `RERANK_MODEL` the gateway serves, which the gateway does not report itself. Recorded on every search trace; empty means unpinned and is recorded as null. |
| `DEFAULT_TENANT` | `default` | The tenant a tool call uses when it names none, resolved on every call. A single-tenant deployment sets it once here; an explicit `tenant` argument always wins. |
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
| `PGVECTOR_PASSWORD` | `PGPASSWORD` | `deploy.sh` reads it from the existing pgvector credentials Secret in `PGVECTOR_NAMESPACE`. |
| `LITELLM_MASTER_KEY` | `LITELLM_API_KEY` | `deploy.sh` reads it from the gateway Deployment's own env in `GATEWAY_NAMESPACE`, unless you export `LITELLM_API_KEY` yourself. |

Both are delivered to the pod through `envFrom` on a single Secret:

```yaml
envFrom:
  - secretRef:
      name: video-curation-secrets
```

> **That Secret can be shared with anything else deployed in the same namespace.**
> **Patch it; never re-`apply` it wholesale**, or one service's deploy deletes
> another service's key. `deploy.sh` creates it with
> `kubectl create secret … --dry-run=client -o yaml | kubectl apply -f -`, which
> replaces the whole `data` map — fine while this server owns both keys, but
> check before adding a second writer to the same Secret.

## Chart values

[video-curation-search/helm-chart/values.yaml](../helm-chart/values.yaml) holds
everything about how the pod runs, as opposed to what the process reads. The ones
worth knowing:

| Value | Default | Notes |
|---|---|---|
| `nameOverride` / `fullnameOverride` | `video-curation-search-mcp` | Fixes the release's resource names; the ConfigMap and Service names derive from it. |
| `image.repository` / `image.tag` | `localhost/video-curation-search-mcp` / `1.0.0` | `deploy.sh` sets both from `IMAGE`. `pullPolicy` is `IfNotPresent`, which is why a rollout needs the annotation below. |
| `service.type` / `port` / `nodePort` | `ClusterIP` / `8000` / `30820` | ClusterIP: reached only through an authenticating gateway, with no ingress. `nodePort` is rendered only when `service.type` is `NodePort`, which is for local testing; `deploy.sh` sets both with `SERVICE_TYPE=NodePort`. |
| `livenessProbe` / `readinessProbe` | TCP on `http` / `GET /health` | Readiness answers 503 while Postgres is unreachable, so the pod leaves its Service; liveness is TCP, so it is not restarted for it. Each is rendered from its values as written, so any probe handler works. |
| `resources` | requests 250m / 256Mi, limits 1 CPU / 1Gi | One replica by default (`replicaCount: 1`). |
| `podSecurityContext` / `securityContext` | non-root uid/gid 1000, no privilege escalation, all capabilities dropped | Matches the image, which also runs as 1000. |
| `config:` | the table above | Rendered into the ConfigMap and mounted over the image's `config.yaml`. **Never put a secret here.** |
| `env:` | empty proxy vars, `no_proxy` for cluster-local names | Wins over the ConfigMap; `deploy.sh` forwards the deploying shell's proxy settings into it. |
| `envFrom:` | `secretRef: video-curation-secrets` | How the two secrets reach the process. |
| `volumeMounts:` | `/app/src/search/config.yaml`, `subPath: config.yaml` | The `subPath` is why the ConfigMap replaces the file rather than the directory. |

`deploy.sh` additionally sets `--set-string podAnnotations.deployedAt=<timestamp>`
on every `helm upgrade`, which is what forces a new pod when the image tag has not
changed.

## LLM gateway

By default `deploy.sh` points `LITELLM_BASE_URL` at the in-cluster gateway
Service and auto-fetches that deployment's own master key. To use an
external/staging gateway instead, export both before running it:

```bash
export LITELLM_BASE_URL=https://<your-gateway-host>   # no trailing /v1
export LITELLM_API_KEY=<key>                          # env var only, never committed
./video-curation-search/deploy.sh
```

If `LITELLM_BASE_URL` is overridden without `LITELLM_API_KEY`, `deploy.sh` warns
and falls back to the in-cluster key, which will not authenticate against an
external gateway.

**An override does not persist into later runs.** `deploy.sh` always writes both
`config.PGHOST` and `config.LITELLM_BASE_URL` explicitly into a temporary values
file (falling back to the in-cluster default when the env var is unset) and passes
both `values.yaml` and that file to `helm upgrade`. So running `./video-curation-search/deploy.sh`
from a clean shell restores the in-cluster gateway and re-reads the in-cluster
key. Verify what a pod actually resolved:

```bash
kubectl exec deploy/<release-name> -n <namespace> -- \
  python3 -c "from search import config; print(config.LITELLM_BASE_URL, config.EMBEDDING_MODEL)"
```

**Gotcha — verify gateway keys against the live pod, not the Deployment spec.**
`deploy.sh` fetches the master key with `kubectl get deploy … -o jsonpath=…`,
which reads the *declared* spec. If that Deployment was edited (e.g. the key
rotated) without the pod restarting, the spec and the running gateway can silently
disagree, and `deploy.sh` bakes in a key the gateway rejects (`401
token_not_found_in_db`). When debugging gateway auth, check the real pod:

```bash
kubectl exec <gateway-pod> -n <gateway-namespace> -- env | grep LITELLM_MASTER_KEY
```

**Corporate proxy note.** `http_proxy`/`https_proxy`/`no_proxy` are forwarded from
the shell running `deploy.sh` into the pod's `env:` as-is. If the gateway host is
reachable *only through* the proxy, make sure `no_proxy` does **not** match it — a
broad corporate suffix entry usually does, which causes a bypass that fails for
hosts that require the proxy. `deploy.sh` warns when it detects this. Fix it in
the shell you deploy from:

```bash
env LITELLM_BASE_URL=https://<your-gateway-host> \
    LITELLM_API_KEY=<key> \
    no_proxy="localhost,127.0.0.1,<node-ip>" \
    NO_PROXY="localhost,127.0.0.1,<node-ip>" \
    ./video-curation-search/deploy.sh
```

## `deploy.sh` environment variables

Deployment-time only — these are not read by the server.

| Variable | Default | Effect |
|---|---|---|
| `NAMESPACE` | `video-curation` | Namespace for the release, Secret and ConfigMap. |
| `PGVECTOR_NAMESPACE` | `pgvector` | Where the existing pgvector pod and its credentials Secret live; also becomes `PGHOST`. |
| `GATEWAY_NAMESPACE` | `genai-gateway` | Where the gateway Deployment lives; also becomes the default `LITELLM_BASE_URL`. |
| `IMAGE` | `video-curation-search-mcp:1.0.0` | Image ref to build/import and deploy. |
| `SKIP_BUILD` | `false` | `true` reuses an already-built image. |
| `CONTAINER_TOOL` | auto | `podman` (preferred — it is the branch wired to import into containerd's `k8s.io` namespace), else `nerdctl`/`docker`. |
| `SERVICE_TYPE` | `ClusterIP` | `ClusterIP`, or `NodePort` for local testing only. Any other value stops the deploy. |
| `NODE_PORT` | `30820` | NodePort for the Service; used only with `SERVICE_TYPE=NodePort`. |
| `LITELLM_BASE_URL` / `LITELLM_API_KEY` | in-cluster | See above. |

`deploy.sh` deploys only this server: it builds the image, imports it into
containerd, runs [sql/apply_schema.sh](../sql/apply_schema.sh) in the Postgres
pod, writes the Secret, and installs its own Helm release. The apply script
applies [sql/schema.sql](../sql/schema.sql) to an empty database and records its
checksum, does nothing when the recorded checksum matches, and stops the deploy
before the release when it differs: the schema is a baseline, not a migration,
so a changed schema means recreating the database.

## Reconfiguring a running deployment (no code change)

**Preferred** — re-run `deploy.sh` with the override exported. This updates the
ConfigMap *and* forces a restart in one step:

```bash
export EMBEDDING_MODEL=<other-model>
./video-curation-search/deploy.sh
```

**Manually**, without a redeploy — edit the ConfigMap (or
`helm upgrade --set config.KEY=value`), then restart, since `config.py` only reads
at startup:

```bash
kubectl edit configmap <release-name>-config -n <namespace>
kubectl rollout restart deployment/<release-name> -n <namespace>
```

Secrets are never in the ConfigMap — update the Secret the same way (patch, then
`kubectl rollout restart`), or export the variable and re-run `deploy.sh`.

### Changing `EMBEDDING_MODEL` is a two-step operation

Vectors are comparable only within one vector namespace (model, revision and
dimension), so pointing the deployment at a new model, or pinning a new
`EMBEDDING_MODEL_REVISION`, leaves every existing moment invisible to `search`
until it is re-embedded. After the restart, call the `reindex` tool for each
tenant until its `status` is no longer `"running"`:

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
kubectl exec -n video-curation deploy/video-curation-search-mcp -- python -m search.purge_traces --dry-run
kubectl exec -n video-curation deploy/video-curation-search-mcp -- python -m search.purge_traces
docker compose exec video-curation-search python -m search.purge_traces   # Compose
```

`--dry-run` reports how many traces are past the period and deletes none. The
purge deletes oldest first in committed batches, so an interrupted run keeps what
it deleted and can simply be rerun.

## Running with Docker Compose

`mcp-servers/docker-compose.yaml` runs PostgreSQL with pgvector, this server and
media-processing together, for local use. `mcp-servers/up.sh` wraps it:

```bash
cd mcp-servers
./up.sh
```

`up.sh` prepares media-processing's wheelhouse once, writes a `.env` from
`.env.example` (a random `POSTGRES_PASSWORD`, free host ports, and the container
uid:gid), and runs `docker compose up -d --wait`. The server then answers at
`http://localhost:8000/mcp` (change the port with `VIDEO_SEARCH_PORT`). The gateway
settings are not generated: set `LITELLM_BASE_URL` and `LITELLM_API_KEY` in `.env` to
your own gateway before the first search or index call.

To run only this server, copy `.env.example` to `.env`, set `POSTGRES_PASSWORD`,
`LITELLM_BASE_URL` and `LITELLM_API_KEY`, and start the two services it needs:

```bash
docker compose up -d --wait pgvector-db video-curation-search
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
python -m pytest tests                      # everything
python -m pytest tests/unit tests/contract  # no Docker needed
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
