# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The read path against a real database: what search and retrieve_evidence report about each moment,
what get_index_state reports by asset and by job, and the records every read leaves behind.

Moments are written through index_chunk from payloads built on the upstream models, so the fields read
back here are the ones the write path actually stored. index_chunk commits each moment on the test's
connection, so every test picks its own tenant.
"""

import hashlib
from contextlib import asynccontextmanager

import psycopg
import pytest
import vectors
from media_payloads import (
    audio_artifact,
    caption_of,
    frame,
    frame_bundle,
    segment_bundle,
    source,
    transcript_segment,
)

from search import config, search_server
from search import search as search_module
from search.trace import RecordNotWritten


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


@pytest.fixture
def handlers(conn, monkeypatch):
    """The real handlers on the test's own connection, with canned model calls. The reranker passes
    its pool through unscored, the degraded path, so the retrieval order is what comes back."""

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


def _frame(source_id: str, frame_id: str, pts_ns: int, caption: str, discontinuity: bool = False):
    sampled = frame(frame_id, pts_ns, discontinuity=discontinuity)
    return frame_bundle(
        sampled,
        caption_of(sampled["artifact"], caption),
        source_block=source(source_id),
    )


def _uncaptioned_frame(source_id: str, frame_id: str, pts_ns: int):
    return frame_bundle(frame(frame_id, pts_ns), source_block=source(source_id))


def _segment(source_id: str, segment_id: str, text: str, start_ns: int):
    audio_id = f"aud_{source_id[:8]}"
    return segment_bundle(
        transcript_segment(segment_id, text, audio_id, start_ns, start_ns + 2_000_000_000),
        audio=audio_artifact(audio_id),
        source_block=source(source_id),
    )


async def _index(handlers, tenant, *bundles, job_id=None, classification="public"):
    result = await handlers.index_chunk(
        bundles=list(bundles),
        classification=classification,
        tenant=tenant,
        job_id=job_id,
    )
    return [entry.chunk_id for entry in result.results]


async def _audits(conn, tenant) -> list[dict]:
    """The tenant's audit rows. Rows written in one transaction share created_at, so a test that
    makes several calls tells them apart by what each was asked for rather than by order."""
    cursor = await conn.execute(
        "SELECT tool, job_id, source_id, request, exposed, allowed_classifications, "
        "classification_filter_source, exists_in_other_tenant FROM read_audit WHERE tenant = %s",
        (tenant,),
    )
    columns = [c.name for c in cursor.description]
    return [dict(zip(columns, row)) for row in await cursor.fetchall()]


def _audit_for(audits: list[dict], **asked) -> dict:
    (audit,) = [
        audit
        for audit in audits
        if all(audit.get(key, audit["request"].get(key)) == value for key, value in asked.items())
    ]
    return audit


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["dense", "hybrid"])
async def test_search_reports_scores_modality_and_access_policy(conn, handlers, strategy):
    tenant, source_id = f"rp-search-{strategy}", _digest(f"read path search {strategy}")
    await _index(
        handlers,
        tenant,
        _frame(source_id, f"frm_rp_{strategy}", 1_000_000_000, "A red car parks by the door"),
        _segment(source_id, "seg_0", "that red car is mine", 4_000_000_000),
    )

    by_caller = await handlers.search(
        query="red car",
        tenant=tenant,
        strategy=strategy,
        allowed_classifications=["public"],
    )
    by_default = await handlers.search(query="red car", tenant=tenant, strategy=strategy)

    assert {chunk.modality: chunk.source_type for chunk in by_caller.chunks} == {
        "visual": "video_frame",
        "speech": "transcript_segment",
    }
    for chunk in by_caller.chunks:
        assert chunk.rerank_score is None
        assert isinstance(chunk.retrieval_score, float) and chunk.retrieval_score > 0
        assert chunk.access_policy.model_dump() == {
            "tenant": tenant,
            "classification": "public",
            "admitted_by": "caller",
        }
    if strategy == "dense":
        assert {chunk.matched_by for chunk in by_caller.chunks} == {"semantic"}
        assert all(chunk.retrieval_score == pytest.approx(1.0) for chunk in by_caller.chunks)
    scores = [chunk.retrieval_score for chunk in by_caller.chunks]
    assert scores == sorted(scores, reverse=True), "an unreranked result is in retrieval order"
    assert {chunk.access_policy.admitted_by for chunk in by_default.chunks} == {"default"}


async def test_search_records_the_callers_job_on_its_trace(conn, handlers):
    tenant, source_id = "rp-trace-job", _digest("read path trace job")
    await _index(handlers, tenant, _frame(source_id, "frm_rp_trace", 0, "A red car"))

    await handlers.search(query="red car", tenant=tenant, job_id="job-search-1")
    await handlers.search(query="red car", tenant=tenant)

    cursor = await conn.execute(
        "SELECT job_id FROM search_trace WHERE tenant = %s ORDER BY created_at",
        (tenant,),
    )
    assert [row[0] for row in await cursor.fetchall()] == ["job-search-1", None]


@pytest.mark.security
async def test_a_search_whose_trace_the_database_refuses_returns_an_error(conn, handlers):
    """The schema bounds job_id, and calling the handler directly skips the advertised bound, so the
    trace insert itself is what refuses here."""
    tenant, source_id = "rp-trace-refused", _digest("read path trace refused")
    await _index(handlers, tenant, _frame(source_id, "frm_rp_refused", 0, "A red car"))

    with pytest.raises(RecordNotWritten) as raised:
        await handlers.search(query="red car", tenant=tenant, job_id="j" * 257)

    assert isinstance(raised.value.__cause__, psycopg.errors.CheckViolation)


# ---------------------------------------------------------------------------
# retrieve_evidence
# ---------------------------------------------------------------------------


async def test_a_measured_discontinuity_reaches_evidence_in_both_modes(conn, handlers):
    tenant, source_id = "rp-discontinuity", _digest("read path discontinuity")
    broken, smooth = await _index(
        handlers,
        tenant,
        _frame(source_id, "frm_rp_broken", 1_000_000_000, "A red car", discontinuity=True),
        _frame(source_id, "frm_rp_smooth", 5_000_000_000, "A blue car"),
    )

    (by_key,) = await handlers.retrieve_evidence(content_id=source_id, chunk_id=broken, tenant=tenant)
    by_window = await handlers.retrieve_evidence(
        content_id=source_id,
        from_ns=0,
        to_ns=10_000_000_000,
        tenant=tenant,
    )

    assert by_key.discontinuity is True
    assert [(entry.chunk_id, entry.discontinuity) for entry in by_window] == [
        (broken, True),
        (smooth, False),
    ]
    assert by_key.access_policy.model_dump() == {
        "tenant": tenant,
        "classification": "public",
        "admitted_by": "default",
    }


async def test_evidence_reports_each_moments_kind_and_modality_as_search_does(conn, handlers):
    tenant, source_id = "rp-evidence-kind", _digest("read path evidence kind")
    frame_key, segment_key = await _index(
        handlers,
        tenant,
        _frame(source_id, "frm_rp_kind", 1_000_000_000, "A red car parks by the door"),
        _segment(source_id, "seg_kind", "that red car is mine", 4_000_000_000),
    )

    searched = await handlers.search(query="red car", tenant=tenant, content_id=source_id)
    by_key = {
        key: (await handlers.retrieve_evidence(content_id=source_id, chunk_id=key, tenant=tenant))[0]
        for key in (frame_key, segment_key)
    }
    by_window = await handlers.retrieve_evidence(
        content_id=source_id,
        from_ns=0,
        to_ns=10_000_000_000,
        tenant=tenant,
    )

    expected = {frame_key: ("video_frame", "visual"), segment_key: ("transcript_segment", "speech")}
    assert {key: (e.source_type, e.modality) for key, e in by_key.items()} == expected
    assert {e.chunk_id: (e.source_type, e.modality) for e in by_window} == expected
    assert {c.chunk_id: (c.source_type, c.modality) for c in searched.chunks} == expected


@pytest.mark.security
async def test_every_evidence_call_is_audited_with_exactly_what_it_exposed(conn, handlers):
    tenant, source_id = "rp-evidence-audit", _digest("read path evidence audit")
    first, second, third = await _index(
        handlers,
        tenant,
        *(_frame(source_id, f"frm_rp_audit_{i}", i * 1_000_000_000, f"A car {i}") for i in range(3)),
    )

    await handlers.retrieve_evidence(
        content_id=source_id,
        chunk_id=first,
        tenant=tenant,
        job_id="job-ev",
        allowed_classifications=["public"],
    )
    await handlers.retrieve_evidence(
        content_id=source_id,
        from_ns=0,
        to_ns=10_000_000_000,
        limit=2,
        offset=1,
        tenant=tenant,
    )
    await handlers.retrieve_evidence(content_id=source_id, chunk_id="frame:nope", tenant=tenant)

    audits = await _audits(conn, tenant)
    by_key = _audit_for(audits, chunk_id=first)
    by_window = _audit_for(audits, mode="window")
    missing = _audit_for(audits, chunk_id="frame:nope")
    assert by_key == {
        "tool": "retrieve_evidence",
        "job_id": "job-ev",
        "source_id": source_id,
        "request": {"mode": "moment", "chunk_id": first},
        "exposed": [first],
        "allowed_classifications": ["public"],
        "classification_filter_source": "caller",
        "exists_in_other_tenant": None,
    }
    assert by_window["request"] == {
        "mode": "window",
        "from_ns": 0,
        "to_ns": 10_000_000_000,
        "limit": 2,
        "offset": 1,
    }
    assert by_window["exposed"] == [second, third]
    assert by_window["classification_filter_source"] == "default"
    assert (missing["exposed"], missing["exists_in_other_tenant"]) == ([], False)


@pytest.mark.security
async def test_evidence_held_by_another_tenant_is_not_found_and_the_audit_says_where(conn, handlers):
    source_id = _digest("read path evidence elsewhere")
    (chunk_id,) = await _index(
        handlers,
        "rp-owner",
        _frame(source_id, "frm_rp_elsewhere", 0, "A red car"),
    )

    shown = await handlers.retrieve_evidence(content_id=source_id, chunk_id=chunk_id, tenant="rp-owner")
    elsewhere = await handlers.retrieve_evidence(
        content_id=source_id,
        chunk_id=chunk_id,
        tenant="rp-reader",
    )
    nowhere = await handlers.retrieve_evidence(
        content_id=_digest("never indexed anywhere"),
        from_ns=0,
        to_ns=1,
        tenant="rp-reader",
    )

    assert len(shown) == 1
    assert elsewhere == [] and nowhere == []
    reader_audits = await _audits(conn, "rp-reader")
    assert _audit_for(reader_audits, source_id=source_id)["exists_in_other_tenant"] is True
    assert _audit_for(reader_audits, mode="window")["exists_in_other_tenant"] is False
    assert [audit["exists_in_other_tenant"] for audit in await _audits(conn, "rp-owner")] == [None]


@pytest.mark.security
async def test_evidence_whose_audit_the_database_refuses_is_withheld(conn, handlers):
    tenant, source_id = "rp-audit-refused", _digest("read path audit refused")
    (chunk_id,) = await _index(handlers, tenant, _frame(source_id, "frm_rp_audit_refused", 0, "A car"))

    with pytest.raises(RecordNotWritten, match="retrieve_evidence") as raised:
        await handlers.retrieve_evidence(
            content_id=source_id,
            chunk_id=chunk_id,
            tenant=tenant,
            job_id="j" * 257,
        )

    assert isinstance(raised.value.__cause__, psycopg.errors.CheckViolation)


# ---------------------------------------------------------------------------
# get_index_state
# ---------------------------------------------------------------------------


@pytest.mark.security
async def test_a_jobs_calls_are_added_up_within_the_tenant_only(conn, handlers):
    tenant, source_id = "rp-job-summary", _digest("read path job summary")
    await _index(
        handlers,
        tenant,
        _frame(source_id, "frm_rp_job_0", 0, "A red car"),
        _uncaptioned_frame(source_id, "frm_rp_job_1", 1_000_000_000),
        job_id="job-sum",
    )
    await _index(handlers, tenant, _frame(source_id, "frm_rp_job_2", 2_000_000_000, "A van"), job_id="job-sum")
    await _index(
        handlers,
        "rp-job-other",
        _frame(_digest("other tenant job"), "frm_rp_job_x", 0, "A bus"),
        job_id="job-sum",
    )

    state = await handlers.get_index_state(job_id="job-sum", tenant=tenant)

    job = state.job.model_dump()
    assert {key: job[key] for key in ("calls", "bundles", "indexed", "skipped", "failed")} == {
        "calls": 2,
        "bundles": 3,
        "indexed": 2,
        "skipped": 1,
        "failed": 0,
    }
    assert job["reason_codes"] == {"no_text": 1}
    assert job["first_call_at"] is not None and job["last_update_at"] >= job["first_call_at"]
    assert [(asset.content_id, asset.moment_count) for asset in state.assets] == [(source_id, 2)]


async def test_a_jobs_assets_are_ordered_bounded_and_follow_a_later_job(conn, handlers, monkeypatch):
    tenant = "rp-job-assets"
    first, second = sorted([_digest("job assets one"), _digest("job assets two")])
    await _index(handlers, tenant, _frame(second, "frm_rp_ja_2", 0, "A van"), job_id="job-a")
    await _index(handlers, tenant, _frame(first, "frm_rp_ja_1", 0, "A car"), job_id="job-a")

    both = await handlers.get_index_state(job_id="job-a", tenant=tenant)
    monkeypatch.setattr(search_server, "MAX_INDEX_STATE_ASSETS", 1)
    bounded = await handlers.get_index_state(job_id="job-a", tenant=tenant)
    await _index(handlers, tenant, _frame(first, "frm_rp_ja_1", 0, "A car"), job_id="job-b")
    after_reindexing = await handlers.get_index_state(job_id="job-a", tenant=tenant)

    assert [asset.content_id for asset in both.assets] == [first, second]
    assert both.assets_truncated is False
    assert ([asset.content_id for asset in bounded.assets], bounded.assets_truncated) == ([first], True)
    assert [asset.content_id for asset in after_reindexing.assets] == [second]


async def test_an_asset_reports_the_namespace_its_vectors_were_built_in(conn, handlers, monkeypatch):
    tenant, source_id = "rp-namespace", _digest("read path namespace")
    await _index(handlers, tenant, _frame(source_id, "frm_rp_ns", 0, "A red car"))
    built_in = config.vector_namespace()

    monkeypatch.setattr(config, "EMBEDDING_MODEL_REVISION", "revision-after-the-index")
    state = await handlers.get_index_state(content_id=source_id, tenant=tenant)

    (asset,) = state.assets
    assert state.current_vector_namespace == config.vector_namespace() != built_in
    assert asset.vector_namespaces == [built_in]
    assert asset.index_versions == [config.PIPELINE_VERSION]
    assert (asset.moment_count, asset.searchable) == (1, 0)


@pytest.mark.security
async def test_index_state_found_elsewhere_is_reported_as_nothing_and_audited_as_elsewhere(
    conn,
    handlers,
):
    source_id = _digest("read path state elsewhere")
    await _index(
        handlers,
        "rp-state-owner",
        _frame(source_id, "frm_rp_state", 0, "A red car"),
        job_id="job-own",
    )

    await handlers.get_index_state(content_id=source_id, tenant="rp-state-owner")
    by_asset = await handlers.get_index_state(content_id=source_id, tenant="rp-state-reader")
    by_job = await handlers.get_index_state(job_id="job-own", tenant="rp-state-reader")
    nothing = await handlers.get_index_state(
        content_id=_digest("state never indexed"),
        job_id="job-never",
        tenant="rp-state-reader",
    )

    assert [asset.moment_count for asset in by_asset.assets] == [0]
    assert (by_job.job.calls, by_job.assets) == (0, [])
    assert nothing.job.calls == 0
    owner_audits = await _audits(conn, "rp-state-owner")
    assert [(a["exposed"], a["exists_in_other_tenant"]) for a in owner_audits] == [([source_id], None)]
    reader_audits = await _audits(conn, "rp-state-reader")
    assert _audit_for(reader_audits, source_id=source_id)["exists_in_other_tenant"] is True
    assert _audit_for(reader_audits, job_id="job-own")["exists_in_other_tenant"] is True
    assert _audit_for(reader_audits, job_id="job-never")["exists_in_other_tenant"] is False
    assert _audit_for(reader_audits, job_id="job-own")["source_id"] is None
    assert {a["tool"] for a in reader_audits} == {"get_index_state"}
    assert all(a["allowed_classifications"] is None for a in reader_audits)


# ---------------------------------------------------------------------------
# create_text_embedding
# ---------------------------------------------------------------------------


@pytest.mark.security
async def test_an_embedding_call_is_audited_as_a_model_call_without_its_text(
    conn,
    handlers,
    monkeypatch,
):
    async def fake_embed_reporting(text, profile):
        return vectors.constant(), False

    monkeypatch.setattr(search_server, "generate_embedding_reporting_truncation", fake_embed_reporting)
    text = "the quarterly figures nobody may see"

    await handlers.create_text_embedding(text=text, tenant="rp-embed", job_id="job-embed")

    (audit,) = await _audits(conn, "rp-embed")
    assert audit == {
        "tool": "create_text_embedding",
        "job_id": "job-embed",
        "source_id": None,
        "request": {
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "text_length": len(text),
            "include_vector": False,
            "model": config.EMBEDDING_MODEL,
            "dim": config.EMBEDDING_DIM,
            "truncated": False,
        },
        "exposed": [],
        "allowed_classifications": None,
        "classification_filter_source": None,
        "exists_in_other_tenant": None,
    }


# ---------------------------------------------------------------------------
# The read_audit table
# ---------------------------------------------------------------------------


@pytest.mark.security
@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("tool", "search"),
        ("request", "[]"),
        ("exposed", "{}"),
        ("job_id", ""),
        ("classification_filter_source", "server"),
    ],
)
async def test_a_read_audit_row_outside_its_shape_is_refused(conn, column, value):
    row = {
        "tool": "retrieve_evidence",
        "tenant": "rp-shape",
        "request": "{}",
        "exposed": "[]",
        "job_id": None,
        "classification_filter_source": None,
    } | {column: value}

    with pytest.raises(psycopg.errors.CheckViolation):
        await conn.execute(
            "INSERT INTO read_audit (tool, tenant, request, exposed, job_id, classification_filter_source) "
            "VALUES (%(tool)s, %(tenant)s, %(request)s, %(exposed)s, %(job_id)s, "
            "%(classification_filter_source)s)",
            row,
        )
