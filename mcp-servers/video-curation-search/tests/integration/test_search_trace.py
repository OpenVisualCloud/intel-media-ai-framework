# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What search records in search_trace, against the real schema: each returned moment by its
(content_id, chunk_id) pair with its scores and classification, how many candidates each phase
produced, the models behind the query, the access-policy decision, and whether an asset search that
found nothing named content another tenant holds.

Moments are written through index_chunk from payloads built on the upstream models. Every moment and
the query embed to the same vector, so the semantic leg returns every moment of the tenant and the
keyword leg is what tells them apart. The reranker passes its pool through unscored. index_chunk and
the trace commit on the test's connection, so every test picks its own tenant.
"""

import hashlib
from contextlib import asynccontextmanager

import psycopg
import pytest
import vectors
from media_payloads import caption_of, frame, frame_bundle, source

from search import config, search_server
from search import search as search_module

pytestmark = pytest.mark.security


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


@pytest.fixture
def handlers(conn, monkeypatch):
    @asynccontextmanager
    async def on_test_connection(timeout=None):
        yield conn

    async def fake_embed(text, profile, is_query=False):
        return vectors.constant()

    async def fake_embed_batch(texts, profile, is_query=False):
        return [vectors.constant() for _ in texts]

    async def passthrough(query_text, candidates, trace=None, model=None):
        return candidates

    monkeypatch.setattr(search_server.db, "acquire", on_test_connection)
    monkeypatch.setattr(search_server, "generate_embedding", fake_embed)
    monkeypatch.setattr(search_server, "generate_embeddings_batched", fake_embed_batch)
    monkeypatch.setattr(search_module, "rerank", passthrough)
    return search_server


_FRAME_NS = 33_366_667


def _frame(source_id: str, frame_id: str, seconds: int, caption: str):
    sampled = frame(frame_id, seconds * 1_000_000_000, duration_ns=_FRAME_NS)
    return frame_bundle(
        sampled,
        caption_of(sampled["artifact"], caption),
        source_block=source(source_id),
    )


async def _index(handlers, tenant, *bundles, classification="public"):
    await handlers.index_chunk(bundles=list(bundles), classification=classification, tenant=tenant)


async def _traces(conn, tenant, job_id=None) -> list[dict]:
    cursor = await conn.execute(
        "SELECT job_id, query_text, normalized_spec, candidate_counts, results, models, "
        "policy_decisions, exists_in_other_tenant FROM search_trace "
        "WHERE tenant = %s AND (%s::text IS NULL OR job_id = %s) ORDER BY created_at, trace_id",
        (tenant, job_id, job_id),
    )
    columns = [c.name for c in cursor.description]
    return [dict(zip(columns, row)) for row in await cursor.fetchall()]


async def test_the_trace_names_each_returned_moment_as_search_returned_it(conn, handlers):
    tenant = "trace-pairs"
    public_id, internal_id = _digest("trace pairs public"), _digest("trace pairs internal")
    await _index(handlers, tenant, _frame(public_id, "frm_tp_car", 0, "A red car"))
    await _index(
        handlers,
        tenant,
        _frame(internal_id, "frm_tp_bus", 0, "A red bus"),
        classification="internal",
    )

    result = await handlers.search(
        query="red car",
        tenant=tenant,
        allowed_classifications=["public", "internal"],
    )

    (trace,) = await _traces(conn, tenant)
    assert [(e["content_id"], e["chunk_id"]) for e in trace["results"]] == [
        (chunk.content_id, chunk.chunk_id) for chunk in result.chunks
    ]
    assert {e["content_id"] for e in trace["results"]} == {public_id, internal_id}
    for entry, chunk in zip(trace["results"], result.chunks):
        assert entry["classification"] == chunk.access_policy.classification
        assert entry["retrieval_score"] == pytest.approx(chunk.retrieval_score)
        assert entry["dense_score"] == pytest.approx(1.0)
        assert entry["rerank_score"] is None
        assert entry["duplicate_count"] == 1
    assert trace["policy_decisions"] == {
        "tenant": tenant,
        "allowed_classifications": ["public", "internal"],
        "admitted_by": "caller",
        "reranker_outcome": None,
    }
    assert trace["models"]["embedding"]["vector_namespace"] == config.vector_namespace()
    assert trace["models"]["reranker"]["model"] == config.RERANK_MODEL


async def test_the_trace_counts_what_each_leg_and_phase_produced(conn, handlers):
    tenant, source_id = "trace-counts", _digest("trace counts")
    await _index(
        handlers,
        tenant,
        _frame(source_id, "frm_tc_car", 0, "A red car"),
        _frame(source_id, "frm_tc_bike", 1, "A blue bicycle"),
        _frame(source_id, "frm_tc_bus", 2, "A red bus"),
    )

    await handlers.search(query="red", tenant=tenant, top_n=2)
    await handlers.search(query="red", tenant=tenant, top_n=2, strategy="dense")

    hybrid, dense = (trace["candidate_counts"] for trace in await _traces(conn, tenant))
    assert hybrid == {
        "pool_size": 30,
        "per_leg_requested": 150,
        "dense": 3,
        "sparse": 2,
        "fused": 3,
        "after_collapse": 3,
        "returned": 2,
        "effective_ef_search": 150,
    }
    assert dense == {
        "pool_size": 30,
        "per_leg_requested": 30,
        "dense": 3,
        "sparse": None,
        "fused": None,
        "after_collapse": 3,
        "returned": 2,
        "effective_ef_search": 40,
    }


async def test_collapsed_frames_are_counted_on_their_representative(conn, handlers):
    tenant, source_id = "trace-collapse", _digest("trace collapse")
    await _index(
        handlers,
        tenant,
        _frame(source_id, "frm_tl_0", 0, "A red car parked"),
        _frame(source_id, "frm_tl_1", 1, "A red car parked"),
        _frame(source_id, "frm_tl_5", 5, "A blue bicycle"),
    )

    result = await handlers.search(query="red car", tenant=tenant)

    (trace,) = await _traces(conn, tenant)
    assert [chunk.duplicate_count for chunk in result.chunks] == [2, 1]
    assert [entry["duplicate_count"] for entry in trace["results"]] == [2, 1]
    assert (trace["candidate_counts"]["fused"], trace["candidate_counts"]["after_collapse"]) == (3, 2)


async def test_an_asset_search_that_found_nothing_records_whether_another_tenant_holds_it(
    conn,
    handlers,
):
    """The caller only ever sees an empty list; the note stays in the trace."""
    owner, other = "trace-owner", "trace-other"
    held, unknown = _digest("trace held elsewhere"), _digest("trace held nowhere")
    await _index(handlers, owner, _frame(held, "frm_th_car", 0, "A red car"))

    elsewhere = await handlers.search(query="red car", tenant=other, content_id=held)
    nowhere = await handlers.search(query="red car", tenant=other, content_id=unknown)
    unnarrowed = await handlers.search(query="red car", tenant=other)
    found = await handlers.search(query="red car", tenant=owner, content_id=held)

    assert (elsewhere.chunks, nowhere.chunks, unnarrowed.chunks) == ([], [], [])
    assert len(found.chunks) == 1
    assert [trace["exists_in_other_tenant"] for trace in await _traces(conn, other)] == [
        True,
        False,
        None,
    ]
    assert [trace["exists_in_other_tenant"] for trace in await _traces(conn, owner)] == [None]


async def test_a_jobs_traces_are_found_within_its_tenant_only(conn, handlers):
    for tenant in ("trace-job-a", "trace-job-b"):
        await handlers.search(query="red car", tenant=tenant, job_id="job-shared")
    await handlers.search(query="blue bus", tenant="trace-job-a", job_id="job-other")

    traces = await _traces(conn, "trace-job-a", job_id="job-shared")

    assert [(t["job_id"], t["query_text"]) for t in traces] == [("job-shared", "red car")]


_VALID_TRACE = {
    "normalized_spec": "{}",
    "candidate_counts": "{}",
    "results": "[]",
    "models": "{}",
    "policy_decisions": "{}",
}


async def _insert_trace(conn, **overrides):
    values = {**_VALID_TRACE, **overrides}
    columns = ", ".join(values)
    placeholders = ", ".join(["%s"] * len(values))
    await conn.execute(
        f"INSERT INTO search_trace (tenant, query_text, {columns}) VALUES ('t', 'q', {placeholders})",
        tuple(values.values()),
    )


async def test_a_well_formed_trace_row_is_accepted(conn):
    await _insert_trace(conn)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("normalized_spec", "[]"),
        ("candidate_counts", "[]"),
        ("results", "{}"),
        ("models", "[]"),
        ("policy_decisions", "[]"),
    ],
)
async def test_a_trace_column_outside_its_shape_is_refused(conn, column, value):
    with pytest.raises(psycopg.errors.CheckViolation):
        await _insert_trace(conn, **{column: value})


@pytest.mark.parametrize("column", sorted(_VALID_TRACE))
async def test_a_trace_without_a_recorded_part_is_refused(conn, column):
    with pytest.raises(psycopg.errors.NotNullViolation, match=column):
        await _insert_trace(conn, **{column: None})
