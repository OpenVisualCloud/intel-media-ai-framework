# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What a caller reads when a call fails, and what is refused before any work starts.

Two promises, both seen over the protocol as an agent sees them. A failure the server did not
foresee (a database error, a gateway answering 500) reaches the caller as a fixed message, with its
detail in the server log only: driver text names hosts, roles and constraints, and a gateway error
names the deployment's internal URL. A refusal the server did decide on keeps its own words, since
that is the message the caller is meant to act on.

The second promise is that a value Postgres is known to refuse, such as NUL in text, an integer
beyond 64 bits or a reversed window, is refused by the argument contract itself, before an embedding
call is paid for or a connection is checked out.
"""

import asyncio
import logging
from contextlib import asynccontextmanager

import httpx
import psycopg
import pytest
import vectors
from fastmcp import Client
from fastmcp.exceptions import ToolError
from media_payloads import caption_of, detect_objects_of, frame, frame_bundle

from search import embeddings, profiles, search_server
from search.contracts import EMBEDDING_MODEL_MISMATCH

pytestmark = pytest.mark.security

GATEWAY_URL = "http://gateway.internal:4000/v1/embeddings"
DRIVER_TEXT = "FATAL: password authentication failed for user svc_curation at db.internal:5432"
INT64_MAX = 2**63 - 1


class _Connection:
    async def commit(self):
        return None

    async def rollback(self):
        return None


@pytest.fixture
def touched(monkeypatch):
    """Everything that costs something: connections checked out and embedding requests made."""
    calls: list[str] = []

    @asynccontextmanager
    async def acquire(timeout=None):
        calls.append("db")
        raise psycopg_error()
        yield  # pragma: no cover

    async def post(input_value, timeout, model):
        calls.append("embedding")
        return httpx.Response(500, request=httpx.Request("POST", GATEWAY_URL))

    async def tenant_profile(tenant):
        return profiles.default_embedding_profile()

    monkeypatch.setattr(search_server.db, "acquire", acquire)
    monkeypatch.setattr(search_server, "_tenant_profile", tenant_profile)
    monkeypatch.setattr(embeddings, "_post_embeddings", post)
    return calls


def psycopg_error() -> Exception:
    return psycopg.OperationalError(DRIVER_TEXT)


def _call(tool: str, arguments: dict):
    async def call():
        async with Client(search_server.mcp) as client:
            return await client.call_tool(tool, arguments)

    return asyncio.run(call())


def _refusal(tool: str, arguments: dict) -> str:
    with pytest.raises(ToolError) as raised:
        _call(tool, arguments)
    return str(raised.value)


# ---------------------------------------------------------------------------
# Unforeseen failures are masked; the detail goes to the log.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("retrieve_evidence", {"content_id": "a" * 64, "chunk_id": "frame:f"}),
        ("get_index_state", {"content_id": "a" * 64}),
        ("delete_content", {"content_id": "a" * 64}),
        ("reindex", {}),
    ],
)
def test_a_database_failure_reaches_the_caller_without_the_driver_text(touched, caplog, tool, arguments):
    with caplog.at_level(logging.ERROR, logger=search_server.logger.name):
        message = _refusal(tool, arguments)

    assert "svc_curation" not in message and "db.internal" not in message
    server_records = [r for r in caplog.records if r.name == search_server.logger.name]
    assert any("svc_curation" in (r.exc_text or "") for r in server_records)


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [("search", {"query": "a dog"}), ("create_text_embedding", {"text": "a dog"})],
)
def test_a_gateway_failure_reaches_the_caller_without_the_gateway_url(touched, caplog, tool, arguments):
    with caplog.at_level(logging.ERROR, logger=search_server.logger.name):
        message = _refusal(tool, arguments)

    assert "gateway.internal" not in message and "500" not in message
    assert "embedding" in message
    assert "gateway.internal" in caplog.text


def _frame_bundle():
    sampled = frame("frm_1s", 1_000_000_000)
    return frame_bundle(
        sampled,
        caption_of(sampled["artifact"], "A dog."),
        detect_objects_of(sampled["artifact"], "dog"),
    )


@pytest.fixture
def index_chunk_stubs(monkeypatch):
    @asynccontextmanager
    async def acquire(timeout=None):
        yield _Connection()

    async def create(conn, **kwargs):
        return "record-1"

    async def record_outcome(conn, record_id, outcome):
        return None

    monkeypatch.setattr(search_server.db, "acquire", acquire)
    monkeypatch.setattr(search_server.sw, "create_indexing_record", create)
    monkeypatch.setattr(search_server.sw, "record_outcome", record_outcome)


def _index(bundles):
    result = _call("index_chunk", {"bundles": bundles, "classification": "public"}).structured_content
    assert result is not None
    return result


def test_a_failed_write_is_reported_with_a_fixed_reason(index_chunk_stubs, monkeypatch, caplog):
    async def embed(texts, profile):
        return [vectors.constant() for _ in texts]

    async def ingest(*args, **kwargs):
        raise psycopg_error()

    monkeypatch.setattr(search_server, "generate_embeddings_batched", embed)
    monkeypatch.setattr(search_server, "ingest_chunk", ingest)

    # A failed write is one moment's outcome, reported in the result, so it is logged as a warning.
    with caplog.at_level(logging.WARNING, logger=search_server.logger.name):
        (entry,) = _index([_frame_bundle()])["results"]

    assert (entry["status"], entry["reason_code"]) == ("failed", "write_failed")
    assert "svc_curation" not in entry["reason"]
    assert "svc_curation" in caplog.text


def test_a_failed_embedding_is_reported_with_a_fixed_reason(index_chunk_stubs, monkeypatch, caplog):
    async def post(input_value, timeout, model):
        return httpx.Response(500, request=httpx.Request("POST", GATEWAY_URL))

    monkeypatch.setattr(embeddings, "_post_embeddings", post)

    with caplog.at_level(logging.WARNING, logger=search_server.logger.name):
        (entry,) = _index([_frame_bundle()])["results"]

    assert (entry["status"], entry["reason_code"]) == ("failed", "embedding_failed")
    assert "gateway.internal" not in entry["reason"]
    assert "gateway.internal" in caplog.text


def test_an_index_call_for_another_embedding_model_is_refused_with_a_recognisable_message(index_chunk_stubs):
    """media-curation stops a job at the first such refusal, recognising it by its first word, so the
    text a client receives must begin with it."""
    message = _refusal("index_chunk", {"bundles": [_frame_bundle()], "classification": "public", "model_id": "other"})

    assert message.startswith(f"{EMBEDDING_MODEL_MISMATCH}: ")
    assert "'other'" in message


def test_a_lone_surrogate_in_a_bundle_is_refused_without_codec_text(index_chunk_stubs):
    bundle = _frame_bundle()
    bundle["source"]["uri"] += "\ud800"

    (entry,) = _index([bundle])["results"]

    assert (entry["status"], entry["reason_code"]) == ("failed", "malformed_bundle")
    assert "codec" not in entry["reason"]


def test_a_deliberate_refusal_keeps_its_own_message(touched):
    assert "pass both from_ns and to_ns" in _refusal("search", {"query": "a dog", "from_ns": 1})
    assert "needs a content_id" in _refusal("get_index_state", {"chunk_id": "c"})
    assert "is not tenant" in _refusal("reindex", {"model": "not-the-model"})
    assert touched == []


# ---------------------------------------------------------------------------
# Values Postgres refuses are refused up front.
# ---------------------------------------------------------------------------

WINDOW = {"content_id": "a" * 64}


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("search", {"query": "dog", "from_ns": 5, "to_ns": 3}),
        ("retrieve_evidence", {**WINDOW, "from_ns": 5, "to_ns": 3}),
    ],
)
def test_a_reversed_window_is_refused_before_any_work(touched, tool, arguments):
    assert "from_ns must not be greater than to_ns" in _refusal(tool, arguments)
    assert touched == []


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("search", {"query": "dog", "from_ns": 0, "to_ns": INT64_MAX + 1}),
        ("search", {"query": "dog", "from_ns": INT64_MAX + 1, "to_ns": INT64_MAX + 2}),
        ("retrieve_evidence", {**WINDOW, "from_ns": 0, "to_ns": INT64_MAX + 1}),
        ("retrieve_evidence", {**WINDOW, "from_ns": INT64_MAX + 1, "to_ns": INT64_MAX + 2}),
        ("retrieve_evidence", {**WINDOW, "from_ns": 0, "to_ns": 1, "offset": INT64_MAX + 1}),
    ],
)
def test_an_integer_beyond_64_bits_is_refused_before_any_work(touched, tool, arguments):
    assert "9223372036854775807" in _refusal(tool, arguments)
    assert touched == []


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("search", {"query": "a\x00b"}),
        ("search", {"query": "dog", "tenant": "a\x00b"}),
        ("search", {"query": "dog", "content_id": "a\x00b"}),
        ("search", {"query": "dog", "job_id": "a\x00b"}),
        ("retrieve_evidence", {"content_id": "a\x00b", "chunk_id": "c"}),
        ("retrieve_evidence", {"content_id": "a", "chunk_id": "c\x00"}),
        ("retrieve_evidence", {"content_id": "a", "chunk_id": "c", "tenant": "\x00"}),
        ("retrieve_evidence", {"content_id": "a", "chunk_id": "c", "job_id": "\x00"}),
        ("get_index_state", {"content_id": "a\x00b"}),
        ("get_index_state", {"job_id": "a\x00b"}),
        ("get_index_state", {"content_id": "a", "chunk_id": "c\x00"}),
        ("delete_content", {"content_id": "a\x00b"}),
        ("delete_content", {"content_id": "a", "job_id": "a\x00b"}),
        ("create_text_embedding", {"text": "a", "job_id": "a\x00b"}),
        ("create_text_embedding", {"text": "a\x00b"}),
        ("reindex", {"job_id": "a\x00b"}),
        ("reindex", {"model": "a\x00b"}),
        ("search", {"query": "dog", "model_id": "a\x00b"}),
        ("index_chunk", {"bundles": [{}], "classification": "public", "model_id": "a\x00b"}),
        ("select_embedding_model", {"model_id": "a\x00b"}),
        ("select_embedding_model", {"model_id": "BAAI/bge-m3", "job_id": "a\x00b"}),
        ("clear_index", {"tenant": "a\x00b", "confirm_tenant": "a\x00b"}),
        ("clear_index", {"tenant": "t", "confirm_tenant": "t", "job_id": "a\x00b"}),
        ("index_chunk", {"bundles": [{}], "classification": "public", "tenant": "a\x00b"}),
        ("index_chunk", {"bundles": [{}], "classification": "public", "job_id": "a\x00b"}),
    ],
)
def test_a_nul_in_a_text_argument_is_refused_before_any_work(touched, tool, arguments):
    assert "NUL" in _refusal(tool, arguments)
    assert touched == []


@pytest.mark.parametrize(
    ("mutate", "expected_reason"),
    [
        (lambda b: b["source"].__setitem__("size_bytes", INT64_MAX + 1), "9223372036854775807"),
        (lambda b: b["source"].__setitem__("size_bytes", -1), "greater than or equal to 0"),
        (lambda b: b["source"].__setitem__("duration_ns", INT64_MAX + 1), "9223372036854775807"),
        (lambda b: b["frame"]["artifact"]["source_range"].__setitem__("end_ns", INT64_MAX + 1), "64-bit"),
        (lambda b: b["detect_objects"]["data"].__setitem__("detection_profile_version", 2**31), "32-bit"),
    ],
)
def test_out_of_range_bundle_integers_fail_before_embedding(index_chunk_stubs, monkeypatch, mutate, expected_reason):
    embedded: list[str] = []

    async def embed(texts, is_query=False):
        embedded.extend(texts)
        return [vectors.constant() for _ in texts]

    monkeypatch.setattr(search_server, "generate_embeddings_batched", embed)
    bundle = _frame_bundle()
    mutate(bundle)

    (entry,) = _index([bundle])["results"]

    assert (entry["status"], entry["reason_code"]) == ("failed", "malformed_bundle")
    assert expected_reason in entry["reason"]
    assert not embedded


def test_equal_window_bounds_and_int64_max_are_accepted_by_schema(monkeypatch):
    @asynccontextmanager
    async def acquire(timeout=None):
        yield _Connection()

    async def run_search(*_args, **_kwargs):
        return []

    async def record_trace(**_kwargs):
        return None

    async def embed(_text, _profile, is_query=False):
        return vectors.constant()

    monkeypatch.setattr(search_server.db, "acquire", acquire)
    monkeypatch.setattr(search_server, "generate_embedding", embed)
    monkeypatch.setattr(search_server, "_record_trace", record_trace)
    monkeypatch.setattr(search_server, "retrieve_candidates", run_search)

    result = _call("search", {"query": "dog", "from_ns": INT64_MAX, "to_ns": INT64_MAX})
    assert not result.is_error


def test_a_nul_inside_a_bundle_fails_that_bundle_alone(index_chunk_stubs, monkeypatch):
    async def embed(texts, profile):
        return [vectors.constant() for _ in texts]

    async def ingest(*args, **kwargs):
        return 1

    monkeypatch.setattr(search_server, "generate_embeddings_batched", embed)
    monkeypatch.setattr(search_server, "ingest_chunk", ingest)
    bundle = _frame_bundle()
    bundle["source"]["uri"] += "\x00"

    refused, indexed = _index([bundle, _frame_bundle()])["results"]

    assert (refused["status"], refused["reason_code"]) == ("failed", "malformed_bundle")
    assert "NUL" in refused["reason"]
    assert indexed["status"] == "indexed"


# ---------------------------------------------------------------------------
# Argument-validation failures are short and echo nothing.
# ---------------------------------------------------------------------------


def test_an_argument_validation_failure_names_the_field_and_not_the_value(touched):
    message = _refusal("search", {"query": "dog", "top_n": 5000, "strategy": "SECRET-VALUE"})

    assert "top_n" in message and "strategy" in message
    assert "5000" not in message and "SECRET-VALUE" not in message
    assert "errors.pydantic.dev" not in message and "input_value" not in message
    assert "validation error" in message
    assert touched == []
