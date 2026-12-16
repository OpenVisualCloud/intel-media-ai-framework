# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Non-secret settings load from config.yaml (baked into the image next to this file; a deployment
can mount its own config.yaml over the SAME path to override it without a rebuild).
An environment variable of the same name always wins over config.yaml, for local overrides.
Secrets (passwords, API keys) are NEVER read from config.yaml - only from environment
variables.
"""

import math
import os
import re
from collections.abc import Callable
from pathlib import Path

import yaml
from psycopg.conninfo import make_conninfo

from .contracts import CLASSIFICATIONS

_CONFIG_PATH = Path(__file__).parent / "config.yaml"
_yaml_config: dict = {}
if _CONFIG_PATH.exists():
    _loaded = yaml.safe_load(_CONFIG_PATH.read_text()) or {}
    if not isinstance(_loaded, dict):
        raise ValueError(f"{_CONFIG_PATH} must be a mapping of setting names to values")
    _yaml_config = _loaded


def _get(key: str, default: str = "") -> str:
    if key in os.environ:
        return os.environ[key]
    value = _yaml_config.get(key, default)
    return "" if value is None else str(value)


PG_HOST = _get("PGHOST", "localhost")
PG_PORT = int(_get("PGPORT", "5432"))
PG_DATABASE = _get("PGDATABASE", "agentdb")
PG_USER = _get("PGUSER", "agentuser")
# Secret - env var only, never in config.yaml.
PG_PASSWORD = os.environ.get("PGVECTOR_PASSWORD", os.environ.get("PGPASSWORD", ""))

# Bounds on the async connection pool. min_size mirrors psycopg_pool's own library default; max_size
# is deliberately modest - this server runs one uvicorn worker on one event loop, so it caps how many
# tool calls may touch Postgres concurrently, not a hardware limit.
PG_POOL_MIN_SIZE = int(_get("PG_POOL_MIN_SIZE", "4"))
PG_POOL_MAX_SIZE = int(_get("PG_POOL_MAX_SIZE", "10"))

# How long a handler waits for a free connection before failing. Deliberately short: no code path
# holds a connection across a network call to the model gateway, so every checkout is bounded by a
# query rather than by a request, and a wait longer than a few seconds means the pool is genuinely
# saturated. Failing fast then is more useful than a request that hangs long enough for the caller
# to have given up on it.
PG_POOL_ACQUIRE_TIMEOUT_S = float(_get("PG_POOL_ACQUIRE_TIMEOUT_S", "5"))

# Server-side bounds on every pooled connection's work. The tool budgets bound the caller's wait but
# cannot stop a statement Postgres is still running, so without these a runaway query or a write
# blocked on a row lock keeps its connection, and any locks it holds, after the request is gone.
# The longest legitimate statement is the pass that opens a reindex run by marking a tenant's
# outdated rows stale, which scans all of that tenant's rows; raise the statement bound for a corpus
# where that exceeds it.
# Zero disables either bound, as it does in Postgres itself.
PG_STATEMENT_TIMEOUT_S = float(_get("PG_STATEMENT_TIMEOUT_S", "30"))
PG_LOCK_TIMEOUT_S = float(_get("PG_LOCK_TIMEOUT_S", "5"))

LITELLM_BASE_URL = _get("LITELLM_BASE_URL", "http://localhost:4000")
# Secret - env var only, never in config.yaml.
LITELLM_API_KEY = os.environ.get("LITELLM_MASTER_KEY", os.environ.get("LITELLM_API_KEY", ""))

# Per-request bounds on the gateway calls. EMBEDDING_BUDGET_S bounds a single embedding *operation*,
# not one HTTP request: an over-long text is retried against progressively shorter inputs, so without
# an operation-level budget the worst case is the HTTP timeout multiplied by the retry count.
# The batch path gets its own, longer HTTP timeout because one request there carries up to a few
# dozen texts.
EMBEDDING_HTTP_TIMEOUT_S = float(_get("EMBEDDING_HTTP_TIMEOUT_S", "10"))
EMBEDDING_BUDGET_S = float(_get("EMBEDDING_BUDGET_S", "20"))
EMBEDDING_BATCH_HTTP_TIMEOUT_S = float(_get("EMBEDDING_BATCH_HTTP_TIMEOUT_S", "60"))

# A slow reranker degrades a query to retrieval order rather than failing it, so this bound trades
# ranking quality for latency and can be tighter than the embedding bound, which has no fallback.
RERANK_HTTP_TIMEOUT_S = float(_get("RERANK_HTTP_TIMEOUT_S", "10"))

# Whole-tool budgets, a backstop behind the per-dependency timeouts above rather than the normal
# bound on a request: reaching one means something escaped its own timeout. Read tools only. The two
# writers commit incrementally and report per-item outcomes, so aborting one part-way would discard
# the report of work already committed instead of saving the caller anything; they are bounded by
# how much work a single call may accept (see contracts.py) rather than by wall clock.
SEARCH_BUDGET_S = float(_get("SEARCH_BUDGET_S", "45"))
RETRIEVE_EVIDENCE_BUDGET_S = float(_get("RETRIEVE_EVIDENCE_BUDGET_S", "20"))
INDEX_STATE_BUDGET_S = float(_get("INDEX_STATE_BUDGET_S", "10"))
CREATE_TEXT_EMBEDDING_BUDGET_S = float(_get("CREATE_TEXT_EMBEDDING_BUDGET_S", "30"))

# The search trace is written after the result is complete and fails the search when it cannot be,
# so its bound, the pool checkout included, is how long a finished search may wait to be recorded.
SEARCH_TRACE_BUDGET_S = float(_get("SEARCH_TRACE_BUDGET_S", "2"))


def _parse_retention_days(raw: str, setting: str) -> int | None:
    if not raw.strip():
        return None
    try:
        days = int(raw)
    except ValueError:
        days = 0
    if days < 1:
        raise ValueError(f"{setting} must be a whole number of days, at least 1, or empty; got {raw!r}")
    return days


# How long a search trace is kept before the operator-run purge (python -m search.purge_traces) may
# delete it. Empty by default, which means traces are kept and the purge deletes nothing.
SEARCH_TRACE_RETENTION_DAYS = _parse_retention_days(
    _get("SEARCH_TRACE_RETENTION_DAYS", ""),
    "SEARCH_TRACE_RETENTION_DAYS",
)

EMBEDDING_MODEL = _get("EMBEDDING_MODEL", "BAAI/bge-m3")
# The gateway reports no model revision, so the deployment states the one it serves. Empty means
# unpinned: rows record no revision, and pinning one later puts them outside the current namespace.
EMBEDDING_MODEL_REVISION = _get("EMBEDDING_MODEL_REVISION", "")
EMBEDDING_DIM = int(_get("EMBEDDING_DIM", "1024"))
RERANK_MODEL = _get("RERANK_MODEL", "BAAI/bge-reranker-base")
# Like EMBEDDING_MODEL_REVISION, stated by the deployment because the gateway reports none. Recorded
# on every search trace; empty means unpinned and is recorded as null.
RERANK_MODEL_REVISION = _get("RERANK_MODEL_REVISION", "")

# Known embedding-model families that require a query-side instruction prefix for asymmetric
# retrieval (a short query embedded differently from a long passage), keyed by the model name's own
# prefix, taken from each family's published usage recipe. Extend this table when a new family that
# needs one is offered - nothing else has to change. An unrecognized model gets no prefix, not a
# corrupted one.
EMBEDDING_QUERY_PREFIXES: dict[str, str] = {
    # bge-m3 takes queries as written, with no instruction. Listed first because the first match wins.
    "BAAI/bge-m3": "",
    "BAAI/bge-": "Represent this sentence for searching relevant passages: ",
}


def embedding_query_prefix(model: str | None = None) -> str:
    name = EMBEDDING_MODEL if model is None else model
    for name_prefix, instruction in EMBEDDING_QUERY_PREFIXES.items():
        if name.startswith(name_prefix):
            return instruction
    return ""


# Indexed text is embedded as written; no supported family needs a passage-side instruction.
EMBEDDING_DOCUMENT_PREFIX = ""


def vector_namespace(
    model: str | None = None,
    dim: int | None = None,
    revision: str | None = None,
) -> str:
    """The space a stored vector lives in. Vectors are comparable only within one namespace, so a row
    outside the current one needs reindexing. Without arguments, the deployment default's."""
    if model is None:
        revision = EMBEDDING_MODEL_REVISION
    return f"{model or EMBEDDING_MODEL}@{revision or 'unpinned'}@{dim or EMBEDDING_DIM}"


_MODEL_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:-]*$")
_REVISION_PATTERN = re.compile(r"^[A-Za-z0-9._-]*$")


def _parse_model_entries(raw: str, setting: str, parts: int) -> list[list[str]]:
    entries = [entry.strip() for entry in raw.split(",") if entry.strip()]
    if not entries:
        raise ValueError(f"{setting} must name at least one model; got {raw!r}")
    parsed = []
    for entry in entries:
        fields = entry.split("@")
        if (
            len(fields) > parts
            or not _MODEL_NAME_PATTERN.match(fields[0])
            or not all(_REVISION_PATTERN.match(field) for field in fields[1:])
        ):
            raise ValueError(f"{setting} has a malformed entry {entry!r}")
        parsed.append(fields)
    names = [fields[0] for fields in parsed]
    if len(set(names)) != len(names):
        raise ValueError(f"{setting} names a model more than once; got {raw!r}")
    return parsed


def parse_embedding_models(raw: str, setting: str = "EMBEDDING_MODELS") -> dict[str, tuple[str, int]]:
    """model@revision@dim entries, comma-separated, revision empty when unpinned. Every entry must
    have the deployment's EMBEDDING_DIM: the index holds one fixed vector width."""
    models: dict[str, tuple[str, int]] = {}
    for fields in _parse_model_entries(raw, setting, 3):
        if len(fields) != 3 or not fields[2].isdigit():
            raise ValueError(
                f"{setting} entry {'@'.join(fields)!r} must be model@revision@dim, revision empty when unpinned"
            )
        dim = int(fields[2])
        if dim != EMBEDDING_DIM:
            raise ValueError(
                f"{setting} entry {fields[0]!r} has dimension {dim}, but the index holds "
                f"{EMBEDDING_DIM}-dimension vectors (EMBEDDING_DIM); a model of another width cannot "
                f"be offered"
            )
        models[fields[0]] = (fields[1], dim)
    return models


def parse_rerank_models(raw: str, setting: str = "RERANK_MODELS") -> dict[str, str]:
    """model or model@revision entries, comma-separated."""
    return {fields[0]: fields[1] if len(fields) == 2 else "" for fields in _parse_model_entries(raw, setting, 2)}


def _revision_of(entry) -> str:
    return entry[0] if isinstance(entry, tuple) else entry


def _require_default_listed(models: dict, default: str, stated, setting: str, default_setting: str):
    """The deployment default is always selectable, under its own settings. A list entry naming it
    may leave the revision empty, deferring to those settings, but may not pin another revision or
    state another dimension, or the two would describe different vectors under one name."""
    listed = models.get(default)
    if listed is not None:
        mismatch = _revision_of(listed) not in ("", _revision_of(stated)) or (
            isinstance(listed, tuple) and listed[1] != stated[1]
        )
        if mismatch:
            raise ValueError(
                f"{setting} lists {default!r} as {listed!r}, but {default_setting} and its "
                f"revision settings state {stated!r}; make them agree"
            )
    return {**models, default: stated}


# The embedding models a tenant may select, with the revision and dimension the gateway serves each
# at. The deployment default (EMBEDDING_MODEL) is always included.
EMBEDDING_MODELS = _require_default_listed(
    parse_embedding_models(_get("EMBEDDING_MODELS", "BAAI/bge-m3@@1024")),
    EMBEDDING_MODEL,
    (EMBEDDING_MODEL_REVISION, EMBEDDING_DIM),
    "EMBEDDING_MODELS",
    "EMBEDDING_MODEL",
)

# The rerankers a search may name, with the revision the gateway serves each at. The deployment
# default (RERANK_MODEL) is always included.
RERANK_MODELS = _require_default_listed(
    parse_rerank_models(_get("RERANK_MODELS", "BAAI/bge-reranker-base,BAAI/bge-reranker-v2-m3")),
    RERANK_MODEL,
    RERANK_MODEL_REVISION,
    "RERANK_MODELS",
    "RERANK_MODEL",
)


# The tenant a tool call uses when it names none: a single-tenant deployment sets it once here.
DEFAULT_TENANT = _get("DEFAULT_TENANT", "local")


def parse_classifications(raw: str, setting: str) -> tuple[str, ...]:
    labels = tuple(dict.fromkeys(label.strip() for label in raw.split(",") if label.strip()))
    unknown = [label for label in labels if label not in CLASSIFICATIONS]
    if not labels or unknown:
        raise ValueError(
            f"{setting} must be a comma-separated, non-empty subset of {', '.join(CLASSIFICATIONS)}; got {raw!r}"
        )
    return labels


def parse_http_names(raw: str, setting: str) -> tuple[str, ...]:
    """A comma-separated list of Host names or browser origins; empty is none. An empty entry or a bare
    `*` is refused: either is a typo or a wish to switch the check off, and neither should do so silently."""
    if not raw.strip():
        return ()
    entries = tuple(entry.strip() for entry in raw.split(","))
    if not all(entries) or "*" in entries:
        raise ValueError(f"{setting} must be a comma-separated list with no empty or `*` entry; got {raw!r}")
    return tuple(dict.fromkeys(entries))


# The DNS-rebinding defense: FastMCP's Host/Origin guard, in strict mode on every route. A request is
# answered only when its Host names a loopback address, this machine's own hostname (the Compose service
# name another container dials), the address the connection arrived on, or an entry here. Entries match
# by name, whatever the port, so a remapped host port needs no entry; `name:port` is accepted and the
# port ignored.
HTTP_ALLOWED_HOSTS = parse_http_names(_get("SEARCH_MCP_HTTP_ALLOWED_HOSTS"), "SEARCH_MCP_HTTP_ALLOWED_HOSTS")
# Browser origins, exact (`http://host:port`). Empty, the default, answers only a request with no Origin
# (every server-side client), one from the same origin, or a loopback page calling a loopback name.
HTTP_ALLOWED_ORIGINS = parse_http_names(_get("SEARCH_MCP_HTTP_ALLOWED_ORIGINS"), "SEARCH_MCP_HTTP_ALLOWED_ORIGINS")


# The classifications search and retrieve_evidence return when a caller names none. Fail-closed:
# confidential and restricted content is returned only to a caller that lists it explicitly.
DEFAULT_ALLOWED_CLASSIFICATIONS = parse_classifications(
    _get("DEFAULT_ALLOWED_CLASSIFICATIONS", "public,internal"),
    "DEFAULT_ALLOWED_CLASSIFICATIONS",
)

_TOOL_CONTRACT_PATTERN = re.compile(r"^[a-z][a-z0-9_]*@[0-9]+\.[0-9]+\.[0-9]+$")
_LANGUAGE_SUBTAG_PATTERN = re.compile(r"^[a-z]{2,8}$")


def _parse_list(raw: str, setting: str, pattern: re.Pattern, normalize: Callable[[str], str] = str) -> frozenset[str]:
    values = frozenset(normalize(value.strip()) for value in raw.split(",") if value.strip())
    invalid = sorted(value for value in values if not pattern.match(value))
    if not values or invalid:
        raise ValueError(f"{setting} must be a non-empty comma-separated list; got {raw!r}")
    return values


# The media-processing tool contract versions index_chunk accepts, as name@x.y.z. A bundle built from
# any other version fails rather than being indexed under a shape this server was not checked against.
ACCEPTED_TOOL_CONTRACTS = _parse_list(
    _get(
        "ACCEPTED_TOOL_CONTRACTS",
        "sample_frames@0.1.0,detect_objects@0.1.0,caption_image@0.1.0,detect_video_events@0.1.0,transcribe_audio@0.1.0",
    ),
    "ACCEPTED_TOOL_CONTRACTS",
    _TOOL_CONTRACT_PATTERN,
)

# The languages whose speech is indexed, as BCP-47 primary subtags. A segment reported in another
# language is skipped; one reported with no language is indexed.
ACCEPTED_LANGUAGES = _parse_list(
    _get("ACCEPTED_LANGUAGES", "en"),
    "ACCEPTED_LANGUAGES",
    _LANGUAGE_SUBTAG_PATTERN,
    str.lower,
)

# Detections below this confidence never reach the fused text. This is a floor on the *rendered*
# label list only - descriptor["detections"] (and the detection table, for retrieve_evidence) still
# keeps every box regardless. The default, 0.0, filters nothing.
DETECTION_CONFIDENCE_FLOOR = float(_get("DETECTION_CONFIDENCE_FLOOR", "0.0"))


def _parse_tolerance_ns(raw: str, setting: str) -> int:
    try:
        seconds = float(raw)
    except ValueError:
        seconds = math.nan
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"{setting} must be a non-negative number of seconds; got {raw!r}")
    return round(seconds * 1_000_000_000)


# How far past probe_video's duration a moment may end and still be indexed. That duration is the
# source's presentation length, while upstream timestamps sit on each track's own timeline, which can
# start after zero (an MP4 edit list), so a moment at the very end can end past it. Upstream publishes
# no start offset to correct for. 0 makes the check strict.
DURATION_TOLERANCE_NS = _parse_tolerance_ns(
    _get("DURATION_TOLERANCE_S", "1"),
    "DURATION_TOLERANCE_S",
)

# The fusion pipeline's own revision - bump this by hand when fuse.py/ingest.py change what a
# fusion_chunk row's fused_text/descriptor contains, so a re-ingested row's index_version reflects
# which pipeline logic actually produced it. Implementation knowledge about this code, not an
# operator-configurable value, so no env/yaml resolution.
PIPELINE_VERSION = 2

# No media-processing settings here. This server neither calls that server nor knows it exists:
# sampling, captioning, detection and transcription are the calling agent's own tool calls against it,
# and index_chunk takes the results (see search_server.py's module docstring). Choices such as the
# frame sampling cadence are therefore the agent's, made per asset.


def pg_dsn() -> str:
    """A libpq connection string; make_conninfo quotes each value, so none can inject parameters."""
    return make_conninfo(
        host=PG_HOST,
        port=PG_PORT,
        dbname=PG_DATABASE,
        user=PG_USER,
        password=PG_PASSWORD,
        application_name="video-curation-search",
    )
