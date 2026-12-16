# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Targets 4 and 5: the arguments of the seven MCP tools, and the size limits on them (threat model AV15).

Input: byte 0 selects the tool (modulo 7), byte 1 holds fault-injection flags (embedding gateway
fails / answers garbage, reranker fails / answers garbage, and a database error on the Nth statement),
the rest is the tool's JSON arguments. The call goes through an in-process MCP client, so the SDK's
argument validation runs; the database is a spy that records every statement and its parameters and
emulates the few server-side refusals the real one would raise (NUL in text, integers outside int64,
an inverted int8range, a lone surrogate); both gateway calls (embeddings, rerank) run the real httpx
request building against a mock transport.

Allowed: nothing escapes a call. Findings (violation keys):
- `reply-shape`: a success that does not match the tool's advertised output schema, or no reply at all;
- `leak:<kind>`: a reply (error text or a returned string) that carries a traceback, an exception class
  name, SQL text, the database DSN, a gateway URL or key, or a raw database/gateway message;
- `rejected-reached-db`: arguments the server refused (SDK validation, or its own up-front check) still
  opened a connection or ran a statement;
- `dynamic-sql`: a statement that is not one of the service's static SQL templates (caller data in text);
- `filter-missing`: a retrieval or evidence statement run without the tenant or classification filter, or
  with a tenant / classification list other than the caller's (or the deployment default);
- `oversize-bundle`: an index_chunk bundle over MAX_BUNDLE_BYTES that was not reported as too large,
  or whose data reached a statement; a call over MAX_BUNDLES_PER_CALL that was not refused;
- `slow-call`: one call over 2 s on stubs (the fake gateway answers at once);
- any exception the call raises that is not a tool error.
"""

import asyncio
import json
import logging
import re
import time
import types
from contextlib import AsyncExitStack, asynccontextmanager

from psycopg.types.range import Range

# media_payloads and vectors come from mcp-servers/video-curation-search/tests/, which the runner puts on the path.
import fuzzlib

with fuzzlib.instrument_imports():
    import httpx
    import jsonschema
    import psycopg
    from fastmcp import Client

    from search import (
        config,
        contracts,
        delete,
        embeddings,
        ingest,
        profiles,
        reindex,
        rerank,
        retrieve,
        schema_writer,
        search_server,
        trace,
    )
    from search import search as search_mod

import vectors

fuzzlib.instrument_all()
logging.disable(logging.CRITICAL)  # FastMCP prints a traceback per tool error

TOOLS = [
    "search",
    "retrieve_evidence",
    "get_index_state",
    "index_chunk",
    "delete_content",
    "create_text_embedding",
    "reindex",
    "select_embedding_model",
    "clear_index",
]
SLOW_S = 2.0
FAKE_DB_TOKEN = "PGSRVMSG"
FAKE_GW_TOKEN = "GWSRVMSG"

# --------------------------------------------------------------------------- static SQL templates


def _collect_templates() -> set[str]:
    found: set[str] = set()

    def walk(value) -> None:
        if (
            isinstance(value, str)
            and "%(" in value
            or isinstance(value, str)
            and value.lstrip().upper()[:6] in ("SELECT", "INSERT", "UPDATE", "DELETE", "WITH  ", "WITH\n")
        ):
            found.add(" ".join(value.split()))
        elif isinstance(value, (tuple, list)):
            for item in value:
                walk(item)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)

    for module in (delete, ingest, profiles, reindex, retrieve, schema_writer, search_mod, trace):
        for name, value in vars(module).items():
            if name.isupper() or name.startswith("_"):
                walk(value)
    return found


TEMPLATES = _collect_templates()
_SET_LOCAL = re.compile(r"^SET LOCAL hnsw\.(ef_search = \d+|iterative_scan = 'relaxed_order');$")

# Statements that read the corpus for a caller, and the filter text each must carry.
_FILTERED = {
    " ".join(sql.split()): kind
    for sql, kind in (
        (search_mod._VECTOR_SQL, "search"),
        (search_mod._VECTOR_SQL_EXACT, "search"),
        (search_mod._SPARSE_SQL, "search"),
        (retrieve._RESOLVE_MOMENT_SQL, "evidence"),
        (retrieve._RESOLVE_RANGE_SQL, "evidence"),
        (retrieve._OVERLAPPING_TRANSCRIPT_SQL, "evidence"),
    )
}

# Statements answered with the same rows whatever their parameters: columns, then rows.
_FIXED_ANSWERS = {
    " ".join(search_mod._JOB_SUMMARY_SQL.split()): (
        ("calls", "bundles", "indexed", "skipped", "failed", "reason_codes", "first_call_at", "last_update_at"),
        [(1, 2, 2, 0, 0, {}, None, None)],
    ),
    " ".join(search_mod._JOB_ASSETS_SQL.split()): (("source_id",), [("c" * 64,)]),
    " ".join(search_mod._TENANT_MOMENTS_SQL.split()): (("moments",), [(0,)]),
    " ".join(profiles._HAS_MOMENTS_SQL.split()): (("count",), [(0,)]),
}

# --------------------------------------------------------------------------- the database spy


class State:
    def __init__(self) -> None:
        self.reset(0)

    def reset(self, flags: int) -> None:
        self.statements: list[tuple[str, object]] = []
        self.pg_rejections: list[str] = []
        self.acquired = 0
        self.flags = flags
        self.fail_at = (flags >> 4) & 0xF  # 0: never, n: the n-th statement


S = State()
_FIELD_INT64 = (-(2**63), 2**63 - 1)
_FIELD_INT32 = (-(2**31), 2**31 - 1)


def _walk_values(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _walk_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk_values(item)
    else:
        yield value


def _walk_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str):
                yield key
            yield from _walk_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk_strings(item)


def _json_contains_nul(raw: str) -> bool:
    if "\\u0000" not in raw and "\\u0000" not in raw.lower():
        return False
    try:
        decoded = json.loads(raw)
    except ValueError:
        return False
    return any("\x00" in text for text in _walk_strings(decoded))


def _emulate_postgres(sql: str, params) -> None:
    """What the driver or the server would refuse, for the parameters this statement carries."""
    if not isinstance(params, dict):
        return
    for value in _walk_values(params):
        if isinstance(value, str):
            try:
                value.encode("utf-8")  # a lone surrogate: UnicodeEncodeError, as psycopg's text dumper
            except UnicodeEncodeError:
                S.pg_rejections.append("surrogate")
                raise
            if "\x00" in value:
                S.pg_rejections.append("nul")
                raise psycopg.DataError(f"{FAKE_DB_TOKEN}[nul]: PostgreSQL text fields cannot contain NUL (0x00) bytes")
            if _json_contains_nul(value):
                S.pg_rejections.append("json-nul")
                raise psycopg.errors.UntranslatableCharacter(
                    f"{FAKE_DB_TOKEN}[json-nul]: unsupported Unicode escape sequence"
                )
        elif isinstance(value, int) and not isinstance(value, bool):
            if not _FIELD_INT64[0] <= value <= _FIELD_INT64[1]:
                S.pg_rejections.append("int64")
                raise psycopg.errors.NumericValueOutOfRange(f"{FAKE_DB_TOKEN}[int64]: bigint out of range")
    profile_version = params.get("detection_profile_version")
    if (
        isinstance(profile_version, int)
        and not isinstance(profile_version, bool)
        and not _FIELD_INT32[0] <= profile_version <= _FIELD_INT32[1]
    ):
        S.pg_rejections.append("int32")
        raise psycopg.errors.NumericValueOutOfRange(f"{FAKE_DB_TOKEN}[int32]: integer out of range")
    for low, high in (("from_ns", "to_ns"), ("start_ns", "end_ns")):
        if "int8range" in sql and params.get(low) is not None and params.get(high) is not None:
            if params[low] > params[high]:
                S.pg_rejections.append("range")
                raise psycopg.errors.DataException(
                    f"{FAKE_DB_TOKEN}[range]: range lower bound must be less than or equal to range upper bound"
                )


class _Column:
    def __init__(self, name: str) -> None:
        self.name = name


class FakeCursor:
    def __init__(self) -> None:
        self.description = None
        self._rows: list[tuple] = []
        self._one: tuple | None = None
        self.rowcount = 1

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def execute(self, sql, params=None):
        S.statements.append((sql, params))
        if S.fail_at and len(S.statements) == S.fail_at:
            raise psycopg.errors.SerializationFailure(f"{FAKE_DB_TOKEN}[injected]: could not serialize access")
        _emulate_postgres(sql, params)
        self._answer(" ".join(sql.split()), params if isinstance(params, dict) else {})

    def _answer(self, sql: str, params: dict) -> None:
        self.description, self._rows, self._one = None, [], None
        if sql.startswith("SET "):
            return
        expected = {
            search_mod._VECTOR_SQL: "search",
            search_mod._VECTOR_SQL_EXACT: "search",
            search_mod._SPARSE_SQL: "search",
        }
        allowed = params.get("allowed_classifications") or ["public"]
        if any(sql == " ".join(k.split()) for k in expected):
            self._set(
                (
                    "content_id",
                    "chunk_id",
                    "source_range",
                    "fused_caption",
                    "source_type",
                    "classification",
                    "embed_status",
                    "score",
                ),
                [
                    (
                        "c" * 64,
                        f"frame:f{i}",
                        _range(i * 10**9, (i + 1) * 10**9),
                        f"a dog {i}",
                        "video_frame",
                        allowed[0],
                        "embedded",
                        0.5 - i / 100,
                    )
                    for i in range(4)
                ],
            )
        elif sql == " ".join(retrieve._RESOLVE_MOMENT_SQL.split()):
            self._set(
                (
                    "chunk_pk",
                    "content_id",
                    "source_uri",
                    "chunk_id",
                    "source_range",
                    "fused_text",
                    "artifact_refs",
                    "classification",
                    "discontinuity",
                    "source_type",
                ),
                [
                    (
                        7,
                        params["content_id"],
                        "workspace://x/a.mp4",
                        params["chunk_id"],
                        _range(0, 10**9),
                        "a dog",
                        [],
                        allowed[0],
                        False,
                        "video_frame",
                    )
                ],
            )
        elif sql == " ".join(retrieve._RESOLVE_RANGE_SQL.split()):
            self._set(
                (
                    "content_id",
                    "source_uri",
                    "chunk_id",
                    "source_range",
                    "fused_text",
                    "artifact_refs",
                    "classification",
                    "discontinuity",
                    "source_type",
                ),
                [
                    (
                        params["content_id"],
                        "workspace://x/a.mp4",
                        "frame:f1",
                        _range(0, 10**9),
                        "a dog",
                        [],
                        allowed[0],
                        False,
                        "video_frame",
                    )
                ],
            )
        elif sql == " ".join(retrieve._CAPTIONS_SQL.split()):
            self._rows = [("vlm_caption", "a dog", 0.9, _range(0, 10**9))]
        elif sql == " ".join(search_mod._INDEX_STATE_SQL.split()):
            self._set(
                (
                    "content_id",
                    "moment_count",
                    "searchable",
                    "pending",
                    "stale",
                    "vector_namespaces",
                    "index_versions",
                    "covered_from_ns",
                    "covered_to_ns",
                    "source_type_counts",
                ),
                [(c, 2, 2, 0, 0, ["ns"], [1], 0, 10**9, {"video_frame": 2}) for c in params["content_ids"]],
            )
        elif sql in _FIXED_ANSWERS:
            self._set(*_FIXED_ANSWERS[sql])
        elif sql == " ".join(reindex._GET_RUN_SQL.split()):
            self._set(("run_id", "job_id", "status"), [(1, "j", "completed")])
            self._one = self._rows[0]
        elif "EXISTS" in sql:
            self._one = (False,)
        elif "RETURNING" in sql:
            self._one = (params.get("duration_ns") if "source_asset" in sql else 1,)
        elif "FOR UPDATE" in sql and "source_asset" in sql:
            self._one = (1,)

    def _set(self, columns, rows) -> None:
        self.description = [_Column(c) for c in columns]
        self._rows = rows
        self._one = rows[0] if rows else None

    async def fetchall(self):
        return list(self._rows)

    async def fetchone(self):
        return self._one


def _range(low: int, high: int):
    return Range(low, high, "[)")


class FakeConnection:
    def cursor(self):
        return FakeCursor()

    async def execute(self, sql, params=None):
        cur = FakeCursor()
        await cur.execute(sql, params)
        return cur

    async def commit(self):
        return None

    async def rollback(self):
        return None


@asynccontextmanager
async def _acquire(timeout=None):
    S.acquired += 1
    yield FakeConnection()


# --------------------------------------------------------------------------- the gateway (real httpx)


def _gateway(request: httpx.Request) -> httpx.Response:
    flags = S.flags
    body = json.loads(request.content)
    if request.url.path.endswith("/v1/embeddings"):
        if flags & 1:
            return httpx.Response(500, text=f"{FAKE_GW_TOKEN} upstream exploded")
        inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
        if flags & 2:
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}] * len(inputs)})
        return httpx.Response(
            200, json={"data": [{"index": i, "embedding": vectors.constant()} for i in range(len(inputs))]}
        )
    if flags & 4:
        return httpx.Response(503, text=f"{FAKE_GW_TOKEN} rerank down")
    docs = body["documents"]
    if flags & 8:
        return httpx.Response(200, json={"results": [{"index": 0}]})
    return httpx.Response(
        200, json={"results": [{"index": i, "relevance_score": 1.0 - i / 1000} for i in range(len(docs))]}
    )


def _shim():
    shim = types.SimpleNamespace(**vars(httpx))
    shim.AsyncClient = lambda *a, **k: httpx.AsyncClient(transport=httpx.MockTransport(_gateway))
    return shim


embeddings.httpx = _shim()
rerank.httpx = _shim()
search_server.db.acquire = _acquire

# --------------------------------------------------------------------------- the client

LOOP = asyncio.new_event_loop()
CLIENT = Client(search_server.mcp)
_SESSION = AsyncExitStack()
LOOP.run_until_complete(_SESSION.enter_async_context(CLIENT))
OUTPUT_SCHEMAS = {t.name: t.output_schema for t in LOOP.run_until_complete(CLIENT.list_tools())}

_LEAKS = [
    ("traceback", re.compile(r"Traceback \(most recent|File \"[^\"]+\.py\"")),
    (
        "sql",
        re.compile(
            r"\b(SELECT|INSERT INTO|UPDATE|DELETE FROM)\b[^.]{0,60}\b(FROM|SET|VALUES|WHERE)\b|"
            r"fusion_chunk|source_asset|indexing_record|%\(\w+\)s"
        ),
    ),
    (
        "class-name",
        re.compile(
            r"\b(psycopg\w*|httpx\w*|pydantic\w*|(?!StructuredError\b)(?:[A-Z][a-z]+){1,4}(?:Error|Exception))\b"
        ),
    ),
    ("gateway-url", re.compile(r"https?://|/v1/(embeddings|rerank)|Bearer ")),
    ("backend-message", re.compile(f"{FAKE_DB_TOKEN}|{FAKE_GW_TOKEN}")),
    (
        "internal-error",
        re.compile(
            r"codec can't|has no attribute|index out of range|NoneType|not subscriptable|"
            r"unhashable|object is not|unexpected keyword|positional argument|KeyError"
        ),
    ),
    ("dsn", re.compile(r"host=\S+ port=|password=")),
]


def _strings(value):
    yield from _walk_strings(value)


def _leaks_in(text: str, arguments) -> list[str]:
    # What the caller typed is theirs to see again: blank it out before looking for what is not.
    for caller in sorted(set(_strings(arguments)), key=len, reverse=True):
        if len(caller) >= 3:
            text = text.replace(caller, "")
    sdk_refusal = bool(_ARG_VALIDATION.search(text))  # the SDK's standard argument report, judged apart
    text = _PYDANTIC_STANDARD.sub("", text)
    secrets = [config.pg_dsn(), config.PG_HOST, config.LITELLM_BASE_URL]
    found = [kind for kind, rx in _LEAKS if rx.search(text)]
    found += [f"pg-{cause}" for cause in re.findall(rf"{FAKE_DB_TOKEN}\[([\w-]+)\]", text)]
    found = [k for k in found if k != "backend-message" or FAKE_GW_TOKEN in text]
    found += ["dsn" for s in secrets if s and s in text]
    if sdk_refusal:  # pydantic's wording ("Unexpected keyword argument") is not a server internal
        found = [k for k in found if k not in ("class-name", "internal-error")]
    return sorted(set(found))


# The server's argument-validation refusal (`_argument_failure`) and the SDK's legacy wording.
_ARG_VALIDATION = re.compile(r"^\d+ argument validation errors?:|validation errors? for call\[\w+\]")
_PYDANTIC_STANDARD = re.compile(
    r"For further information visit https://errors\.pydantic\.dev/\S+|"
    r"validation errors? for call\[\w+\]"
)


def _is_validation_rejection(text: str) -> bool:
    return bool(_ARG_VALIDATION.search(text))


def _expected_filter(arguments: dict) -> tuple[str, list[str]]:
    tenant = arguments.get("tenant")
    allowed = arguments.get("allowed_classifications")
    return (
        config.DEFAULT_TENANT if tenant is None else tenant,
        list(config.DEFAULT_ALLOWED_CLASSIFICATIONS) if allowed is None else list(dict.fromkeys(allowed)),
    )


def _check_sql(tool: str, arguments: dict) -> None:
    if S.pg_rejections:
        raise fuzzlib.violation(f"pg-rejected:{S.pg_rejections[0]}:{tool}", repr(arguments)[:300])
    if not S.statements:
        return
    tenant, allowed = _expected_filter(arguments)
    for sql, params in S.statements:
        flat = " ".join(sql.split())
        if flat not in TEMPLATES and not _SET_LOCAL.match(flat):
            raise fuzzlib.violation("dynamic-sql", flat[:200])
        kind = _FILTERED.get(flat)
        if kind is None:
            continue
        ok = (
            isinstance(params, dict)
            and "tenant = %(tenant)s" in flat
            and "classification = ANY(%(allowed_classifications)s::text[])" in flat
            and params.get("tenant") == tenant
            and list(params.get("allowed_classifications") or []) == allowed
            and allowed
        )
        if not ok:
            raise fuzzlib.violation("filter-missing", f"{tool}: {flat[:80]} {params!r:.200}")


def _check_bundles(arguments: dict, result) -> None:
    bundles = arguments.get("bundles")
    if not isinstance(bundles, list):
        return
    over_count = len(bundles) > contracts.MAX_BUNDLES_PER_CALL
    if over_count and (S.acquired or S.statements or not result.is_error):
        raise fuzzlib.violation("oversize-bundle", f"{len(bundles)} bundles accepted or reached the db")
    if over_count or result.is_error or not isinstance(result.structured_content, dict):
        return
    entries = result.structured_content.get("results", [])
    for i, bundle in enumerate(bundles):
        try:
            size = len(json.dumps(bundle, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        except (UnicodeEncodeError, ValueError):
            continue
        if size > contracts.MAX_BUNDLE_BYTES and i < len(entries):
            entry = entries[i]
            if entry.get("reason_code") != "bundle_too_large":
                raise fuzzlib.violation("oversize-bundle", f"bundle {i} is {size} bytes: {entry}")


async def _call(tool: str, arguments: dict):
    return await asyncio.wait_for(CLIENT.call_tool(tool, arguments, raise_on_error=False), 30)


def test_one_input(data: bytes) -> None:
    if len(data) < 3:
        return
    tool = TOOLS[data[0] % len(TOOLS)]
    try:
        arguments = json.loads(data[2:].decode("utf-8", "replace"))
    except ValueError:
        return
    if not isinstance(arguments, dict):
        return
    S.reset(data[1])
    started = time.monotonic()
    result = LOOP.run_until_complete(_call(tool, arguments))
    elapsed = time.monotonic() - started
    if elapsed > SLOW_S:
        raise fuzzlib.violation("slow-call", f"{tool} took {elapsed:.1f}s")

    text = " ".join(getattr(block, "text", "") or "" for block in result.content or [])
    if result.is_error:
        if _is_validation_rejection(text) and (S.acquired or S.statements):
            raise fuzzlib.violation("rejected-reached-db", f"{tool}: {text[:160]}")
        if not text:
            raise fuzzlib.violation("reply-shape", f"{tool}: error without text")
        replied = text
    else:
        content = result.structured_content
        schema = OUTPUT_SCHEMAS.get(tool)
        if schema is not None:
            try:
                jsonschema.validate(content, schema)
            except jsonschema.ValidationError as exc:
                raise fuzzlib.violation("reply-shape", f"{tool}: {exc.message[:160]}") from None
        replied = json.dumps(content, ensure_ascii=False, default=str)
    kinds = _leaks_in(replied, arguments)
    if kinds:
        where = "error" if result.is_error else "result"
        raise fuzzlib.violation(f"leak:{'+'.join(kinds)}:{tool}:{where}", replied[:300])
    _check_sql(tool, arguments)
    if tool == "index_chunk":
        _check_bundles(arguments, result)


if __name__ == "__main__":
    fuzzlib.main(test_one_input)
