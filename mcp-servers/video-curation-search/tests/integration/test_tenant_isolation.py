# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tenant is part of every key, against the real schema.

The same bytes indexed by two tenants are independent records at every level: asset, artifact,
moment and the rows derived beneath it. The database refuses a row of one tenant that references
another tenant's asset, artifact, moment or observation, and refuses any row written without a tenant.
Every read and write path is scoped to the caller's tenant, so another tenant's content answers as
content that does not exist.

Tests that go through the handlers commit, and pg_container is shared by the whole session, so each
of those indexes under tenants and identifiers of its own.
"""

import hashlib
import random
from contextlib import asynccontextmanager

import psycopg
import pytest
import vectors
from media_payloads import (
    caption_of,
    detect_objects_of,
    event_bundle,
    frame,
    frame_bundle,
    source,
    video_event,
)

from search import config, reindex, search_server
from search import search as search_module
from search.profiles import default_embedding_profile

pytestmark = pytest.mark.security

_INSERT_SOURCE_SQL = "INSERT INTO source_asset (tenant, source_id, uri, classification) VALUES (%s, %s, %s, 'public')"
_INSERT_ARTIFACT_SQL = "INSERT INTO artifact (tenant, artifact_id, source_id, kind, uri) VALUES (%s, %s, %s, %s, %s)"
_INSERT_CHUNK_SQL = f"""
INSERT INTO fusion_chunk (tenant, source_id, chunk_key, classification, source_type, time_span,
                          fused_text, embedding, vector_namespace, embed_model, embed_status,
                          {vectors.CONFIGURATION_COLUMNS})
VALUES (%(tenant)s, %(source_id)s, %(chunk_key)s, 'public', %(source_type)s,
        int8range(%(start_ns)s, %(end_ns)s), %(fused_text)s, %(embedding)s, %(vector_namespace)s,
        %(embed_model)s, 'embedded', {vectors.CONFIGURATION_VALUES})
RETURNING chunk_id
"""

_CHILD_TABLES = ("artifact", "fusion_chunk", "text_observation", "detection", "video_event")


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


async def _insert_chunk(
    conn,
    tenant,
    source_id,
    chunk_key,
    embedding,
    fused_text="a moment",
    start_ns=0,
    source_type="video_frame",
    embed_model=None,
    vector_namespace=None,
) -> int:
    cursor = await conn.execute(
        _INSERT_CHUNK_SQL,
        {
            "tenant": tenant,
            "source_id": source_id,
            "chunk_key": chunk_key,
            "source_type": source_type,
            "start_ns": start_ns,
            "end_ns": start_ns + 500_000_000,
            "fused_text": fused_text,
            "embedding": embedding,
            "vector_namespace": vector_namespace or vectors.namespace(),
            "embed_model": embed_model or config.EMBEDDING_MODEL,
        },
    )
    return (await cursor.fetchone())[0]


async def _count(conn, table: str, tenant: str, source_id: str | None = None) -> int:
    if table == "detection":
        sql = (
            "SELECT count(*) FROM detection d JOIN fusion_chunk fc USING (tenant, chunk_id) "
            "WHERE d.tenant = %s AND (%s::text IS NULL OR fc.source_id = %s)"
        )
    else:
        sql = f"SELECT count(*) FROM {table} WHERE tenant = %s AND (%s::text IS NULL OR source_id = %s)"
    cursor = await conn.execute(sql, (tenant, source_id, source_id))
    return (await cursor.fetchone())[0]


@pytest.fixture
def handlers(conn, monkeypatch):
    """The real handlers on the test's own connection, with a canned embedding per text."""

    @asynccontextmanager
    async def on_test_connection(timeout=None):
        yield conn

    async def fake_embed_batch(texts, profile, is_query=False):
        return [vectors.constant() for _ in texts]

    monkeypatch.setattr(search_server.db, "acquire", on_test_connection)
    monkeypatch.setattr(search_server, "generate_embeddings_batched", fake_embed_batch)
    return search_server


def _frame_bundle(source_id: str, sampled: dict, captions=(), labels=(), uri="workspace://inputs/same.mp4"):
    return frame_bundle(
        sampled,
        caption_of(sampled["artifact"], *captions) if captions else None,
        detect_objects_of(sampled["artifact"], *labels) if labels else None,
        source_block=source(source_id, uri=uri),
    )


def _event_bundle(source_id: str, event: dict, caption: str):
    return event_bundle(
        event,
        caption_of(event["thumbnail"], caption),
        source_block=source(source_id, uri="workspace://inputs/same.mp4"),
    )


async def _index(handlers, tenant: str, *bundles):
    return await handlers.index_chunk(bundles=list(bundles), classification="public", tenant=tenant)


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------
async def test_the_same_bytes_under_two_tenants_are_independent_records(conn, handlers):
    source_id = _digest("same bytes")
    sampled = frame("frm_same_bytes", 10_000_000_000)

    for tenant in ("tenant-a", "tenant-b"):
        result = await _index(handlers, tenant, _frame_bundle(source_id, sampled, ("A red car",)))
        assert (result.indexed, result.failed) == (1, 0), result.results

    for table in ("source_asset", "artifact", "fusion_chunk", "text_observation"):
        cursor = await conn.execute(
            f"SELECT tenant FROM {table} WHERE source_id = %s ORDER BY tenant",
            (source_id,),
        )
        assert [row[0] for row in await cursor.fetchall()] == ["tenant-a", "tenant-b"], table


async def test_an_upsert_for_one_tenant_leaves_the_other_untouched(conn, handlers):
    source_id = _digest("upsert isolation")
    sampled = frame("frm_upsert_isolation", 10_000_000_000)
    await _index(handlers, "tenant-a", _frame_bundle(source_id, sampled, ("A red car",)))
    await _index(handlers, "tenant-b", _frame_bundle(source_id, sampled, ("A red car",)))

    corrected = _frame_bundle(source_id, sampled, ("A blue van",), uri="workspace://inputs/moved.mp4")
    await _index(handlers, "tenant-a", corrected)

    cursor = await conn.execute(
        "SELECT sa.tenant, sa.uri, fc.fused_text FROM source_asset sa "
        "JOIN fusion_chunk fc USING (tenant, source_id) WHERE sa.source_id = %s ORDER BY sa.tenant",
        (source_id,),
    )
    (a_tenant, a_uri, a_text), (b_tenant, b_uri, b_text) = await cursor.fetchall()
    assert (a_tenant, a_uri) == ("tenant-a", "workspace://inputs/moved.mp4")
    assert "blue van" in a_text
    assert (b_tenant, b_uri) == ("tenant-b", "workspace://inputs/same.mp4")
    assert "red car" in b_text and "blue van" not in b_text


async def test_replaying_for_one_tenant_replaces_only_that_tenants_child_rows(conn, handlers):
    source_id = _digest("replay isolation")
    sampled = frame("frm_replay_isolation", 10_000_000_000)
    original = _frame_bundle(source_id, sampled, ("A red car",), ("car", "person"))
    await _index(handlers, "tenant-a", original)
    await _index(handlers, "tenant-b", original)

    await _index(handlers, "tenant-a", _frame_bundle(source_id, sampled, ("A blue van",), ("van",)))

    async def derived(tenant):
        captions = await conn.execute(
            "SELECT content FROM text_observation WHERE tenant = %s AND source_id = %s",
            (tenant, source_id),
        )
        labels = await conn.execute(
            "SELECT d.label FROM detection d JOIN fusion_chunk fc USING (tenant, chunk_id) "
            "WHERE d.tenant = %s AND fc.source_id = %s ORDER BY d.label",
            (tenant, source_id),
        )
        return [r[0] for r in await captions.fetchall()], [r[0] for r in await labels.fetchall()]

    assert await derived("tenant-a") == (["A blue van"], ["van"])
    assert await derived("tenant-b") == (["A red car"], ["car", "person"])


async def test_deleting_one_tenants_asset_cascades_only_that_tenants_rows(conn, handlers):
    source_id = _digest("cascade isolation")
    sampled = frame("frm_cascade_isolation", 10_000_000_000)
    event = video_event("evt_cascade_isolation", 20_000_000_000, 22_000_000_000)
    bundles = (
        _frame_bundle(source_id, sampled, ("A red car",), ("car",)),
        _event_bundle(source_id, event, "A door opens"),
    )
    await _index(handlers, "tenant-a", *bundles)
    await _index(handlers, "tenant-b", *bundles)
    before = {table: await _count(conn, table, "tenant-b", source_id) for table in _CHILD_TABLES}
    assert all(before.values()), before

    await conn.execute(
        "DELETE FROM source_asset WHERE tenant = 'tenant-a' AND source_id = %s",
        (source_id,),
    )

    for table in _CHILD_TABLES:
        assert await _count(conn, table, "tenant-a", source_id) == 0, table
        assert await _count(conn, table, "tenant-b", source_id) == before[table], table


# ---------------------------------------------------------------------------
# Cross-tenant references
# ---------------------------------------------------------------------------
_A, _B = "fk-tenant-a", "fk-tenant-b"
_A_SOURCE, _B_SOURCE = _digest("fk source a"), _digest("fk source b")
_A_ART, _B_ART = "art_fk_a", "art_fk_b"


@pytest.fixture
async def two_tenants(conn):
    """Each tenant holds its own asset, artifact, moment and observation, and only its own."""
    ids = {}
    for tenant, source_id, artifact_id in ((_A, _A_SOURCE, _A_ART), (_B, _B_SOURCE, _B_ART)):
        await conn.execute(_INSERT_SOURCE_SQL, (tenant, source_id, "workspace://fk.mp4"))
        await conn.execute(
            _INSERT_ARTIFACT_SQL,
            (tenant, artifact_id, source_id, "frame", "workspace://f.jpg"),
        )
        chunk_pk = await _insert_chunk(conn, tenant, source_id, "frame:fk", vectors.constant())
        cursor = await conn.execute(
            "INSERT INTO text_observation (tenant, source_id, chunk_id, modality, content, local_id) "
            "VALUES (%s, %s, %s, 'vlm_caption', 'a caption', 'obs_fk') RETURNING observation_pk",
            (tenant, source_id, chunk_pk),
        )
        ids[tenant] = {"chunk": chunk_pk, "observation": (await cursor.fetchone())[0]}
    return ids


def _cross_tenant_rows(ids):
    """Rows of tenant A, each referencing exactly one thing that exists only under tenant B."""
    a_chunk, b_chunk = ids[_A]["chunk"], ids[_B]["chunk"]
    b_observation = ids[_B]["observation"]
    return {
        "artifact -> B source": (
            _INSERT_ARTIFACT_SQL,
            (_A, "art_fk_x", _B_SOURCE, "frame", "workspace://x.jpg"),
        ),
        "fusion_chunk -> B source": (
            "INSERT INTO fusion_chunk (tenant, source_id, chunk_key, classification, source_type, "
            "time_span, fused_text) "
            "VALUES (%s, %s, 'frame:x', 'public', 'video_frame', int8range(0, 1), 'x')",
            (_A, _B_SOURCE),
        ),
        "text_observation -> B source": (
            "INSERT INTO text_observation (tenant, source_id, modality, content, local_id) "
            "VALUES (%s, %s, 'vlm_caption', 'x', 'obs_x')",
            (_A, _B_SOURCE),
        ),
        "text_observation -> B moment": (
            "INSERT INTO text_observation (tenant, source_id, chunk_id, modality, content, local_id) "
            "VALUES (%s, %s, %s, 'vlm_caption', 'x', 'obs_x')",
            (_A, _A_SOURCE, b_chunk),
        ),
        "text_observation -> B artifact": (
            "INSERT INTO text_observation (tenant, source_id, chunk_id, artifact_id, modality, "
            "content, local_id) VALUES (%s, %s, %s, %s, 'vlm_caption', 'x', 'obs_x')",
            (_A, _A_SOURCE, a_chunk, _B_ART),
        ),
        "detection -> B moment": (
            "INSERT INTO detection (tenant, chunk_id, label) VALUES (%s, %s, 'car')",
            (_A, b_chunk),
        ),
        "detection -> B frame artifact": (
            "INSERT INTO detection (tenant, chunk_id, frame_artifact_id, label) VALUES (%s, %s, %s, 'car')",
            (_A, a_chunk, _B_ART),
        ),
        "detection -> B crop artifact": (
            "INSERT INTO detection (tenant, chunk_id, crop_artifact_id, label) VALUES (%s, %s, %s, 'car')",
            (_A, a_chunk, _B_ART),
        ),
        "detection -> B observation": (
            "INSERT INTO detection (tenant, chunk_id, entity_caption_pk, label) VALUES (%s, %s, %s, 'car')",
            (_A, a_chunk, b_observation),
        ),
        "video_event -> B source": (
            "INSERT INTO video_event (tenant, source_id) VALUES (%s, %s)",
            (_A, _B_SOURCE),
        ),
        "video_event -> B moment": (
            "INSERT INTO video_event (tenant, source_id, chunk_id) VALUES (%s, %s, %s)",
            (_A, _A_SOURCE, b_chunk),
        ),
        "video_event -> B thumbnail": (
            "INSERT INTO video_event (tenant, source_id, thumbnail_artifact_id) VALUES (%s, %s, %s)",
            (_A, _A_SOURCE, _B_ART),
        ),
    }


_PLACEHOLDER_IDS = {tenant: {"chunk": 0, "observation": 0} for tenant in (_A, _B)}
_CROSS_TENANT_CASES = sorted(_cross_tenant_rows(_PLACEHOLDER_IDS))


@pytest.mark.parametrize("case", _CROSS_TENANT_CASES)
async def test_a_row_referencing_another_tenants_record_is_refused(conn, two_tenants, case):
    sql, params = _cross_tenant_rows(two_tenants)[case]

    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        await conn.execute(sql, params)


async def test_the_same_references_within_one_tenant_are_accepted(conn, two_tenants):
    a_chunk, a_observation = two_tenants[_A]["chunk"], two_tenants[_A]["observation"]
    await conn.execute(_INSERT_ARTIFACT_SQL, (_A, "art_fk_crop", _A_SOURCE, "crop", "workspace://c.jpg"))
    await conn.execute(
        "INSERT INTO detection (tenant, chunk_id, frame_artifact_id, crop_artifact_id, "
        "entity_caption_pk, label) VALUES (%s, %s, %s, 'art_fk_crop', %s, 'car')",
        (_A, a_chunk, _A_ART, a_observation),
    )
    await conn.execute(
        "INSERT INTO video_event (tenant, source_id, chunk_id, thumbnail_artifact_id) VALUES (%s, %s, %s, %s)",
        (_A, _A_SOURCE, a_chunk, _A_ART),
    )


# ---------------------------------------------------------------------------
# No row without a tenant
# ---------------------------------------------------------------------------
_TENANTLESS_INSERTS = {
    "reindex_run": "INSERT INTO reindex_run (target_namespace) VALUES ('ns')",
    "reindex_call": "INSERT INTO reindex_call (run_id) VALUES (1)",
    "source_asset": "INSERT INTO source_asset (source_id) VALUES ('s')",
    "artifact": "INSERT INTO artifact (artifact_id, source_id, kind, uri) VALUES ('a', 's', 'frame', 'u')",
    "fusion_chunk": (
        "INSERT INTO fusion_chunk (source_id, chunk_key, source_type, time_span, fused_text) "
        "VALUES ('s', 'k', 'video_frame', int8range(0, 1), 't')"
    ),
    "text_observation": (
        "INSERT INTO text_observation (source_id, modality, content, local_id) VALUES ('s', 'vlm_caption', 'c', 'l')"
    ),
    "detection": "INSERT INTO detection (label) VALUES ('car')",
    "video_event": "INSERT INTO video_event (source_id) VALUES ('s')",
    "search_trace": "INSERT INTO search_trace (query_text) VALUES ('q')",
    "indexing_record": ("INSERT INTO indexing_record (classification, bundle_count) VALUES ('public', 1)"),
    "deletion_record": ("INSERT INTO deletion_record (scope, source_id, deleted) VALUES ('asset', 's', '{}')"),
    "tenant_embedding_profile": ("INSERT INTO tenant_embedding_profile (model, vector_namespace) VALUES ('m', 'ns')"),
    "embedding_selection_record": (
        "INSERT INTO embedding_selection_record (model, previous_model, vector_namespace) VALUES ('m', 'p', 'ns')"
    ),
    "read_audit": ("INSERT INTO read_audit (tool, request, exposed) VALUES ('get_index_state', '{}', '[]')"),
}


@pytest.mark.parametrize("table", sorted(_TENANTLESS_INSERTS))
async def test_a_row_without_a_tenant_is_refused(conn, table):
    with pytest.raises(psycopg.errors.NotNullViolation, match='"tenant"'):
        await conn.execute(_TENANTLESS_INSERTS[table])


async def test_every_tenant_column_is_required_and_has_no_default(conn):
    cursor = await conn.execute(
        "SELECT table_name, is_nullable, column_default FROM information_schema.columns "
        "WHERE table_schema = 'public' AND column_name = 'tenant' ORDER BY table_name"
    )
    rows = await cursor.fetchall()

    assert {table for table, _, _ in rows} == set(_TENANTLESS_INSERTS)
    assert all(nullable == "NO" and default is None for _, nullable, default in rows), rows


# ---------------------------------------------------------------------------
# Retrieval legs
# ---------------------------------------------------------------------------
async def _seed_corpus(conn, tenant, source_id, count, embedding_for, fused_text):
    await conn.execute(_INSERT_SOURCE_SQL, (tenant, source_id, "workspace://corpus.mp4"))
    for i in range(count):
        await _insert_chunk(
            conn,
            tenant,
            source_id,
            f"frame:{i}",
            embedding_for(i),
            fused_text=fused_text,
            start_ns=i * 1_000_000_000,
        )


async def test_the_sparse_leg_returns_only_the_callers_tenant(conn):
    source_id = _digest("sparse isolation")
    await _seed_corpus(
        conn, "sparse-b", source_id, 50, lambda i: vectors.constant(), "a referee blows the whistle at the referee"
    )
    await _seed_corpus(conn, "sparse-a", source_id, 15, lambda i: vectors.constant(), "a crowd near the referee")

    rows = await search_module.sparse_search(
        conn,
        "referee whistle",
        "sparse-a",
        top_n=10,
        allowed_classifications=["public"],
        vector_namespace=config.vector_namespace(),
    )

    assert len(rows) == 10
    assert all(row["fused_caption"] == "a crowd near the referee" for row in rows)


async def test_the_hybrid_search_returns_only_the_callers_tenant(conn):
    rng = random.Random(3)
    query = vectors.unit(rng)
    source_id = _digest("hybrid isolation")
    await _seed_corpus(
        conn, "hybrid-b", source_id, 60, lambda i: vectors.near(query, rng, 0.01), "a referee blows the whistle"
    )
    await _seed_corpus(
        conn, "hybrid-a", source_id, 12, lambda i: vectors.near(query, rng, 0.3), "a crowd in the stands"
    )

    rows = await search_module.hybrid_search(
        conn,
        "referee whistle",
        query,
        "hybrid-a",
        top_n=10,
        allowed_classifications=["public"],
        vector_namespace=config.vector_namespace(),
    )

    assert len(rows) == 10
    assert all(row["fused_caption"] == "a crowd in the stands" for row in rows)


# ---------------------------------------------------------------------------
# Read tools answer another tenant's content as absent
# ---------------------------------------------------------------------------
async def test_evidence_for_another_tenants_moment_is_not_found(conn, handlers):
    source_id = _digest("evidence isolation")
    sampled = frame("frm_evidence_isolation", 10_000_000_000)
    await _index(handlers, "owner", _frame_bundle(source_id, sampled, ("A red car",), ("car",)))

    by_key = await handlers.retrieve_evidence(
        content_id=source_id,
        chunk_id="frame:frm_evidence_isolation",
        tenant="other",
    )
    by_window = await handlers.retrieve_evidence(
        content_id=source_id,
        from_ns=0,
        to_ns=60_000_000_000,
        tenant="other",
    )
    owner = await handlers.retrieve_evidence(
        content_id=source_id,
        chunk_id="frame:frm_evidence_isolation",
        tenant="owner",
    )

    assert by_key == [] and by_window == []
    assert len(owner) == 1


async def test_index_state_for_another_tenants_asset_matches_an_asset_never_indexed(conn, handlers):
    source_id = _digest("index state isolation")
    sampled = frame("frm_index_state_isolation", 10_000_000_000)
    await _index(handlers, "owner", _frame_bundle(source_id, sampled, ("A red car",)))

    other = await handlers.get_index_state(content_id=source_id, tenant="other")
    absent = await handlers.get_index_state(content_id=_digest("never indexed"), tenant="other")

    (other_asset,) = other.model_dump()["assets"]
    (absent_asset,) = absent.model_dump()["assets"]
    assert other_asset["moment_count"] == 0
    assert {**other_asset, "content_id": None} == {**absent_asset, "content_id": None}
    assert other.model_dump(exclude={"assets"}) == absent.model_dump(exclude={"assets"})


# ---------------------------------------------------------------------------
# Reindex
# ---------------------------------------------------------------------------
async def test_reindexing_one_tenant_never_touches_another(conn, pooled_db, monkeypatch):
    async def fake_batched(texts, profile):
        return [vectors.constant(0.3) for _ in texts]

    monkeypatch.setattr(reindex, "generate_embeddings_batched", fake_batched)
    source_id = _digest("reindex isolation")
    for tenant in ("reindex-a", "reindex-b"):
        await conn.execute(_INSERT_SOURCE_SQL, (tenant, source_id, "workspace://r.mp4"))
        for i in range(3):
            await _insert_chunk(
                conn,
                tenant,
                source_id,
                f"frame:{i}",
                vectors.constant(0.2),
                start_ns=i * 1_000_000_000,
                embed_model="old-model",
                vector_namespace=f"old-model@unpinned@{config.EMBEDDING_DIM}",
            )
    await conn.commit()
    await pooled_db()

    report = await reindex.queue_reindex(profile=default_embedding_profile(), tenant="reindex-a")

    assert (report["processed"], report["failed"]) == (3, 0)
    cursor = await conn.execute(
        "SELECT tenant, embed_model, embed_status, embedding FROM fusion_chunk "
        "WHERE source_id = %s ORDER BY tenant, chunk_key",
        (source_id,),
    )
    rows = await cursor.fetchall()
    assert [(t, m, s) for t, m, s, _ in rows] == (
        [("reindex-a", config.EMBEDDING_MODEL, "embedded")] * 3 + [("reindex-b", "old-model", "embedded")] * 3
    )
    for tenant, _, _, vector in rows:
        if tenant == "reindex-b":
            assert vector.to_list() == pytest.approx(vectors.constant(0.2))
