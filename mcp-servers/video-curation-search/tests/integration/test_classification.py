# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Classification against the real schema and the real handlers.

Every asset carries exactly one of the four upstream labels, and each of its moments carries a copy the
database keeps equal to it. Indexing never changes a stored label: a bundle that disagrees with it
fails alone. Reads fail closed: a caller that names no classifications sees only what
DEFAULT_ALLOWED_CLASSIFICATIONS admits, and `confidential` or `restricted` content only when it lists
that label itself.
"""

import asyncio
import hashlib
import random
from contextlib import asynccontextmanager

import psycopg
import pytest
import vectors
from media_payloads import caption_of, frame, frame_bundle, source

from search import config, schema_writer, search_server
from search import search as search_module

pytestmark = pytest.mark.security

_INSERT_SOURCE_SQL = "INSERT INTO source_asset (tenant, source_id, uri, classification) VALUES (%s, %s, %s, %s)"
_INSERT_CHUNK_SQL = f"""
INSERT INTO fusion_chunk (tenant, source_id, chunk_key, classification, source_type, time_span,
                          fused_text, embedding, vector_namespace, embed_model, embed_status,
                          {vectors.CONFIGURATION_COLUMNS})
VALUES (%(tenant)s, %(source_id)s, %(chunk_key)s, %(classification)s, %(source_type)s,
        int8range(%(start_ns)s::bigint, %(start_ns)s::bigint + 500000000), %(fused_text)s, %(embedding)s,
        %(vector_namespace)s, %(embed_model)s, 'embedded', {vectors.CONFIGURATION_VALUES})
"""


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


# Wider than search's collapse gap, so moments of one asset sharing a text stay separate results
# rather than collapsing as one shot's frames.
_MOMENT_SPACING_NS = 5_000_000_000


async def _seed_asset(
    conn, tenant, source_id, classification, count, embedding_for, fused_text, source_type="video_frame"
):
    await conn.execute(_INSERT_SOURCE_SQL, (tenant, source_id, "workspace://c.mp4", classification))
    for i in range(count):
        await conn.execute(
            _INSERT_CHUNK_SQL,
            {
                "tenant": tenant,
                "source_id": source_id,
                "chunk_key": f"frame:{i}",
                "classification": classification,
                "source_type": source_type,
                "start_ns": i * _MOMENT_SPACING_NS,
                "fused_text": fused_text,
                "embedding": embedding_for(i),
                "vector_namespace": vectors.namespace(),
                "embed_model": config.EMBEDDING_MODEL,
            },
        )


@pytest.fixture
def traces() -> list[dict]:
    return []


@pytest.fixture
def handlers(conn, monkeypatch, traces):
    """The real handlers on the test's own connection, with canned model calls. The trace is captured
    rather than written, because writing it commits the test's connection."""

    @asynccontextmanager
    async def on_test_connection(timeout=None):
        yield conn

    async def fake_embed_batch(texts, profile, is_query=False):
        return [vectors.constant() for _ in texts]

    async def fake_rerank(query_text, candidates, trace=None, model=None):
        return candidates

    async def capture_trace(**fields):
        traces.append(fields)

    monkeypatch.setattr(search_server.db, "acquire", on_test_connection)
    monkeypatch.setattr(search_server, "generate_embeddings_batched", fake_embed_batch)
    monkeypatch.setattr(search_module, "rerank", fake_rerank)
    monkeypatch.setattr(search_server, "_record_trace", capture_trace)
    return search_server


def _frame_bundle(source_id: str, frame_id: str, caption: str = "A red car"):
    sampled = frame(frame_id, 10_000_000_000)
    return frame_bundle(sampled, caption_of(sampled["artifact"], caption), source_block=source(source_id))


async def _stored(conn, tenant, source_id):
    asset = await conn.execute(
        "SELECT classification FROM source_asset WHERE tenant = %s AND source_id = %s",
        (tenant, source_id),
    )
    moments = await conn.execute(
        "SELECT chunk_key, classification, fused_text FROM fusion_chunk "
        "WHERE tenant = %s AND source_id = %s ORDER BY chunk_key",
        (tenant, source_id),
    )
    row = await asset.fetchone()
    return (row[0] if row else None), await moments.fetchall()


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
_UNCLASSIFIED_INSERTS = {
    "source_asset": (
        "INSERT INTO source_asset (tenant, source_id) VALUES ('t', %s)",
        (_digest("null asset"),),
    ),
    "fusion_chunk": (
        "INSERT INTO fusion_chunk (tenant, source_id, chunk_key, source_type, time_span, fused_text) "
        "VALUES ('t', %s, 'k', 'video_frame', int8range(0, 1), 'x')",
        (_digest("null moment"),),
    ),
}


@pytest.mark.parametrize("table", sorted(_UNCLASSIFIED_INSERTS))
async def test_a_row_without_a_classification_is_refused(conn, table):
    sql, params = _UNCLASSIFIED_INSERTS[table]

    with pytest.raises(psycopg.errors.NotNullViolation, match='"classification"'):
        await conn.execute(sql, params)


@pytest.mark.parametrize("table", ["source_asset", "fusion_chunk"])
async def test_a_label_outside_the_upstream_vocabulary_is_refused(conn, table):
    source_id = _digest(f"vocabulary {table}")
    if table == "fusion_chunk":
        await conn.execute(_INSERT_SOURCE_SQL, ("t", source_id, None, "public"))

    with pytest.raises(psycopg.errors.CheckViolation):
        if table == "source_asset":
            await conn.execute(_INSERT_SOURCE_SQL, ("t", source_id, None, "secret"))
        else:
            await conn.execute(
                _INSERT_CHUNK_SQL,
                {
                    "tenant": "t",
                    "source_id": source_id,
                    "chunk_key": "k",
                    "classification": "secret",
                    "source_type": "video_frame",
                    "start_ns": 0,
                    "fused_text": "x",
                    "embedding": vectors.constant(),
                    "vector_namespace": vectors.namespace(),
                    "embed_model": config.EMBEDDING_MODEL,
                },
            )


async def test_the_schema_allows_exactly_the_upstream_vocabulary(conn):
    source_id = _digest("every label")
    for i, label in enumerate(("public", "internal", "confidential", "restricted")):
        await _seed_asset(conn, "t", f"{source_id}-{i}", label, 1, lambda _: vectors.constant(), "x")


async def test_a_moment_classified_differently_from_its_asset_is_refused(conn):
    source_id = _digest("moment differs from asset")
    await conn.execute(_INSERT_SOURCE_SQL, ("t", source_id, None, "internal"))

    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        await conn.execute(
            _INSERT_CHUNK_SQL,
            {
                "tenant": "t",
                "source_id": source_id,
                "chunk_key": "k",
                "classification": "public",
                "source_type": "video_frame",
                "start_ns": 0,
                "fused_text": "x",
                "embedding": vectors.constant(),
                "vector_namespace": vectors.namespace(),
                "embed_model": config.EMBEDDING_MODEL,
            },
        )


async def test_an_asset_label_cannot_be_changed_beneath_its_moments(conn):
    source_id = _digest("relabel beneath moments")
    await _seed_asset(conn, "t", source_id, "internal", 1, lambda _: vectors.constant(), "x")

    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        await conn.execute(
            "UPDATE source_asset SET classification = 'public' WHERE tenant = 't' AND source_id = %s",
            (source_id,),
        )


# ---------------------------------------------------------------------------
# Write path
# ---------------------------------------------------------------------------
async def test_a_bundle_disagreeing_with_the_stored_label_fails_and_changes_nothing(conn, handlers):
    source_id = _digest("stored label wins")
    first = await handlers.index_chunk(
        bundles=[_frame_bundle(source_id, "frm_label_a", "A red car")],
        classification="internal",
        tenant="label-t",
    )
    assert first.indexed == 1, first.results

    result = await handlers.index_chunk(
        bundles=[
            _frame_bundle(source_id, "frm_label_a", "A blue van"),
            _frame_bundle(source_id, "frm_label_b", "A green bus"),
        ],
        classification="public",
        tenant="label-t",
    )

    assert (result.indexed, result.failed) == (0, 2)
    for entry in result.results:
        assert entry.status == "failed"
        assert "'internal'" in entry.reason and "'public'" in entry.reason
    asset_label, moments = await _stored(conn, "label-t", source_id)
    assert asset_label == "internal"
    assert [(key, label) for key, label, _ in moments] == [("frame:frm_label_a", "internal")]
    assert "A red car" in moments[0][2]


async def test_reindexing_with_the_same_label_replaces_the_moment(conn, handlers):
    source_id = _digest("same label replay")
    for caption in ("A red car", "A blue van"):
        result = await handlers.index_chunk(
            bundles=[_frame_bundle(source_id, "frm_replay", caption)],
            classification="confidential",
            tenant="label-t",
        )
        assert result.indexed == 1, result.results

    asset_label, moments = await _stored(conn, "label-t", source_id)
    assert asset_label == "confidential"
    assert [(key, label) for key, label, _ in moments] == [("frame:frm_replay", "confidential")]
    assert "A blue van" in moments[0][2]


async def test_the_first_index_of_an_asset_records_the_call_label_on_asset_and_moments(conn, handlers):
    source_id = _digest("first index label")
    result = await handlers.index_chunk(
        bundles=[_frame_bundle(source_id, "frm_first_a"), _frame_bundle(source_id, "frm_first_b")],
        classification="restricted",
        tenant="label-t",
    )

    assert result.indexed == 2, result.results
    asset_label, moments = await _stored(conn, "label-t", source_id)
    assert asset_label == "restricted"
    assert {label for _, label, _ in moments} == {"restricted"}


async def test_a_mismatch_on_one_asset_does_not_fail_another_asset_in_the_same_call(conn, handlers):
    stored, fresh = _digest("mixed call stored"), _digest("mixed call fresh")
    await handlers.index_chunk(
        bundles=[_frame_bundle(stored, "frm_mixed_stored")],
        classification="restricted",
        tenant="label-t",
    )

    result = await handlers.index_chunk(
        bundles=[_frame_bundle(stored, "frm_mixed_stored"), _frame_bundle(fresh, "frm_mixed_fresh")],
        classification="public",
        tenant="label-t",
    )

    assert [entry.status for entry in result.results] == ["failed", "indexed"]
    assert (await _stored(conn, "label-t", stored))[0] == "restricted"
    assert (await _stored(conn, "label-t", fresh))[0] == "public"


async def test_two_tenants_label_the_same_bytes_independently(conn, handlers):
    source_id = _digest("same bytes two labels")
    for tenant, label in (("label-a", "restricted"), ("label-b", "public")):
        result = await handlers.index_chunk(
            bundles=[_frame_bundle(source_id, "frm_two_labels")],
            classification=label,
            tenant=tenant,
        )
        assert result.indexed == 1, result.results

    replay = await handlers.index_chunk(
        bundles=[_frame_bundle(source_id, "frm_two_labels", "A blue van")],
        classification="public",
        tenant="label-b",
    )

    assert replay.indexed == 1, replay.results
    assert (await _stored(conn, "label-a", source_id))[0] == "restricted"
    assert (await _stored(conn, "label-b", source_id))[0] == "public"


async def test_a_bundle_carrying_its_own_classification_fails_alone(conn, handlers):
    source_id = _digest("per bundle label")
    overriding = {**_frame_bundle(source_id, "frm_override_a"), "classification": "public"}

    result = await handlers.index_chunk(
        bundles=[overriding, _frame_bundle(source_id, "frm_override_b")],
        classification="internal",
        tenant="label-t",
    )

    assert [entry.status for entry in result.results] == ["failed", "indexed"]
    assert "classification" in result.results[0].reason
    _, moments = await _stored(conn, "label-t", source_id)
    assert [(key, label) for key, label, _ in moments] == [("frame:frm_override_b", "internal")]


# ---------------------------------------------------------------------------
# Read path
# ---------------------------------------------------------------------------
_LABELS = ("public", "internal", "confidential", "restricted")


@pytest.fixture
async def labelled_corpus(conn):
    """One asset per label under one tenant. The confidential and restricted assets are the closer
    matches on both legs and outnumber top_n, so a leg that filtered after its scan would return them
    or come back short."""
    rng = random.Random(11)
    query = vectors.unit(rng)
    tenant = "read-t"
    sizes = {"public": 6, "internal": 6, "confidential": 40, "restricted": 40}
    texts = {
        "public": "a crowd in the stands",
        "internal": "a crowd near the bench",
        "confidential": "a referee blows the whistle",
        "restricted": "a referee blows the whistle loudly",
    }
    noise = {"public": 0.4, "internal": 0.4, "confidential": 0.01, "restricted": 0.01}
    sources = {}
    for label in _LABELS:
        sources[label] = _digest(f"read corpus {label}")
        await _seed_asset(
            conn,
            tenant,
            sources[label],
            label,
            sizes[label],
            lambda _, label=label: vectors.near(query, rng, noise[label]),
            texts[label],
        )
    return {"tenant": tenant, "query": query, "sources": sources}


def _labels(rows) -> set[str]:
    return {row["classification"] for row in rows}


@pytest.mark.parametrize("strategy", ["dense", "hybrid"])
async def test_search_without_a_filter_returns_only_the_default_labels(
    handlers,
    labelled_corpus,
    monkeypatch,
    strategy,
):
    async def embed_query(text, profile, is_query=False):
        return labelled_corpus["query"]

    monkeypatch.setattr(search_server, "generate_embedding", embed_query)

    result = await handlers.search(
        query="referee whistle crowd",
        tenant=labelled_corpus["tenant"],
        top_n=10,
        strategy=strategy,
    )

    assert len(result.chunks) == 10
    assert {chunk.access_policy.classification for chunk in result.chunks} <= {"public", "internal"}


@pytest.mark.parametrize("strategy", ["dense", "hybrid"])
async def test_search_returns_confidential_and_restricted_only_when_listed(
    handlers,
    labelled_corpus,
    monkeypatch,
    strategy,
):
    async def embed_query(text, profile, is_query=False):
        return labelled_corpus["query"]

    monkeypatch.setattr(search_server, "generate_embedding", embed_query)

    only_restricted = await handlers.search(
        query="referee whistle",
        tenant=labelled_corpus["tenant"],
        top_n=10,
        strategy=strategy,
        allowed_classifications=["restricted"],
    )
    both = await handlers.search(
        query="referee whistle",
        tenant=labelled_corpus["tenant"],
        top_n=50,
        strategy=strategy,
        allowed_classifications=["confidential", "restricted"],
    )

    assert len(only_restricted.chunks) == 10
    assert {chunk.access_policy.classification for chunk in only_restricted.chunks} == {"restricted"}
    assert {chunk.access_policy.classification for chunk in both.chunks} == {"confidential", "restricted"}


@pytest.mark.parametrize("leg", ["dense", "sparse", "hybrid"])
async def test_every_retrieval_leg_filters_before_it_fills_the_pool(conn, labelled_corpus, leg):
    tenant, query = labelled_corpus["tenant"], labelled_corpus["query"]
    allowed = ["public", "internal"]
    if leg == "dense":
        rows = await search_module.vector_search(
            conn,
            query,
            tenant,
            top_n=10,
            allowed_classifications=allowed,
            vector_namespace=config.vector_namespace(),
        )
    elif leg == "sparse":
        rows = await search_module.sparse_search(
            conn,
            "referee whistle crowd",
            tenant,
            top_n=10,
            allowed_classifications=allowed,
            vector_namespace=config.vector_namespace(),
        )
    else:
        rows = await search_module.hybrid_search(
            conn,
            "referee whistle crowd",
            query,
            tenant,
            top_n=10,
            allowed_classifications=allowed,
            vector_namespace=config.vector_namespace(),
        )

    assert len(rows) == 10
    assert _labels(rows) == {"public", "internal"}


async def test_the_trace_records_the_filter_applied_and_who_chose_it(
    handlers,
    traces,
    labelled_corpus,
    monkeypatch,
):
    async def embed_query(text, profile, is_query=False):
        return labelled_corpus["query"]

    monkeypatch.setattr(search_server, "generate_embedding", embed_query)

    await handlers.search(query="crowd", tenant=labelled_corpus["tenant"])
    await handlers.search(
        query="crowd",
        tenant=labelled_corpus["tenant"],
        allowed_classifications=["restricted"],
    )

    default, explicit = (trace["policy_decisions"] for trace in traces)
    assert default["allowed_classifications"] == ["public", "internal"]
    assert default["admitted_by"] == "default"
    assert explicit["allowed_classifications"] == ["restricted"]
    assert explicit["admitted_by"] == "caller"


async def test_evidence_without_a_filter_hides_confidential_and_restricted_moments(
    handlers,
    labelled_corpus,
):
    tenant, sources = labelled_corpus["tenant"], labelled_corpus["sources"]

    for label in _LABELS:
        by_key = await handlers.retrieve_evidence(
            content_id=sources[label],
            chunk_id="frame:0",
            tenant=tenant,
        )
        by_window = await handlers.retrieve_evidence(
            content_id=sources[label],
            from_ns=0,
            to_ns=60_000_000_000,
            tenant=tenant,
        )
        visible = label in ("public", "internal")
        assert bool(by_key) is visible, label
        assert bool(by_window) is visible, label


async def test_evidence_returns_a_listed_label_and_nothing_else(handlers, labelled_corpus):
    tenant, sources = labelled_corpus["tenant"], labelled_corpus["sources"]

    restricted = await handlers.retrieve_evidence(
        content_id=sources["restricted"],
        chunk_id="frame:0",
        tenant=tenant,
        allowed_classifications=["restricted"],
    )
    public_under_restricted = await handlers.retrieve_evidence(
        content_id=sources["public"],
        from_ns=0,
        to_ns=60_000_000_000,
        tenant=tenant,
        allowed_classifications=["restricted"],
    )

    assert [entry.access_policy.classification for entry in restricted] == ["restricted"]
    assert public_under_restricted == []


async def test_a_changed_server_default_applies_on_the_next_call(
    handlers,
    labelled_corpus,
    monkeypatch,
):
    tenant, sources = labelled_corpus["tenant"], labelled_corpus["sources"]

    monkeypatch.setattr(config, "DEFAULT_ALLOWED_CLASSIFICATIONS", ("public",))
    internal_hidden = await handlers.retrieve_evidence(
        content_id=sources["internal"],
        chunk_id="frame:0",
        tenant=tenant,
    )
    monkeypatch.setattr(config, "DEFAULT_ALLOWED_CLASSIFICATIONS", ("public", "confidential"))
    confidential_shown = await handlers.retrieve_evidence(
        content_id=sources["confidential"],
        chunk_id="frame:0",
        tenant=tenant,
    )

    assert internal_hidden == []
    assert [entry.access_policy.classification for entry in confidential_shown] == ["confidential"]


async def test_two_concurrent_first_writes_with_different_labels_cannot_both_succeed(pg_container):
    """The second writer waits on the first's uncommitted row, then sees it and refuses, rather than
    either overwriting it or failing with a raw constraint error."""
    source_id = _digest("concurrent first writes")
    dsn = pg_container.get_connection_url(driver=None)
    first = await psycopg.AsyncConnection.connect(dsn)
    second = await psycopg.AsyncConnection.connect(dsn)
    try:
        await schema_writer.upsert_source_asset(
            first,
            source_id=source_id,
            tenant="race-t",
            uri=None,
            sha256=None,
            size_bytes=None,
            classification="public",
        )
        waiting = asyncio.create_task(
            schema_writer.upsert_source_asset(
                second,
                source_id=source_id,
                tenant="race-t",
                uri=None,
                sha256=None,
                size_bytes=None,
                classification="restricted",
            )
        )
        await asyncio.sleep(0.2)
        assert not waiting.done()
        await first.commit()

        with pytest.raises(schema_writer.ClassificationMismatch, match="'public'.*'restricted'"):
            await waiting
        await second.rollback()

        cursor = await second.execute(
            "SELECT classification FROM source_asset WHERE tenant = 'race-t' AND source_id = %s",
            (source_id,),
        )
        assert await cursor.fetchall() == [("public",)]
    finally:
        await first.execute(
            "DELETE FROM source_asset WHERE tenant = 'race-t' AND source_id = %s",
            (source_id,),
        )
        await first.commit()
        await first.close()
        await second.close()
