# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Which models a tenant's index is built and ranked with, against the real schema.

Assets are built from the upstream media-processing models and indexed through the real index_chunk
handler. The gateway is replaced by fakes that record which model each call named, so these cases
show which model a tool asked for and what the database holds afterwards. Handlers commit and the
database is shared by the session, so each test uses tenants and identifiers of its own.
"""

import asyncio
import hashlib
from contextlib import asynccontextmanager

import psycopg
import pytest
import vectors
from media_payloads import caption_of, frame, frame_bundle, source

from search import config, profiles, search_server
from search import search as search_module
from search.contracts import EMBEDDING_MODEL_MISMATCH

_DEFAULT = "BAAI/bge-m3"
_OTHER = "BAAI/bge-large-en-v1.5"


@pytest.fixture(autouse=True)
def second_embedding_model(monkeypatch):
    """A model beside the default, as an operator offers one through EMBEDDING_MODELS."""
    assert config.EMBEDDING_MODEL == _DEFAULT
    monkeypatch.setitem(config.EMBEDDING_MODELS, _OTHER, ("", config.EMBEDDING_DIM))


def _source_id(label: str) -> str:
    return "sha256:" + hashlib.sha256(label.encode()).hexdigest()


def _bundle(source_id: str, frame_id: str, pts_ns: int, caption: str) -> dict:
    sampled = frame(frame_id, pts_ns)
    return frame_bundle(
        sampled,
        source_block=source(source_id),
        caption=caption_of(sampled["artifact"], caption),
    )


@pytest.fixture
def gateway(conn, monkeypatch):
    """Every handler on the test's connection, and a record of the model each gateway call named."""
    calls: list[tuple[str, str]] = []

    @asynccontextmanager
    async def on_test_connection(timeout=None):
        yield conn

    async def embed_batch(texts, profile, is_query=False):
        calls.append(("embed", profile.model))
        return [vectors.constant() for _ in texts]

    async def embed(text, profile, is_query=False):
        calls.append(("query", profile.model))
        return vectors.constant()

    async def rerank(query_text, candidates, trace=None, model=None):
        name = profiles.rerank_model(None).model if model is None else model.model
        calls.append(("rerank", name))
        if trace is not None:
            trace["reranker_outcome"] = "answered"
            trace["reranker_model"] = name
        return [{**candidate, "rerank_score": 1.0} for candidate in candidates]

    monkeypatch.setattr(search_server.db, "acquire", on_test_connection)
    monkeypatch.setattr(search_server, "generate_embeddings_batched", embed_batch)
    monkeypatch.setattr(search_server, "generate_embedding", embed)
    monkeypatch.setattr(search_module, "rerank", rerank)
    return calls


async def _rows(conn, sql, params=()):
    cursor = await conn.execute(sql, params)
    return await cursor.fetchall()


async def _index(tenant, source_id, *frames, model_id=None):
    return await search_server.index_chunk(
        bundles=[_bundle(source_id, f"frm_{i}", i * 1_000_000_000, text) for i, text in enumerate(frames)],
        classification="public",
        tenant=tenant,
        model_id=model_id,
    )


async def test_an_empty_tenant_selects_a_model_and_indexes_and_searches_with_it(conn, gateway):
    tenant, source_id = "sel-other", _source_id("selected other")

    selection = await search_server.select_embedding_model(model_id=_OTHER, tenant=tenant, job_id="job-s")
    result = await _index(tenant, source_id, "A red car parked by the harbour.", model_id=_OTHER)
    found = await search_server.search(query="a red car", tenant=tenant, top_n=5)

    selected_namespace = profiles.embedding_profile(_OTHER).namespace
    assert (selection.changed, selection.previous_model_id, selection.model_id) == (True, _DEFAULT, _OTHER)
    assert selection.vector_namespace == selected_namespace
    assert result.indexed == 1
    assert await _rows(
        conn,
        "SELECT vector_namespace, embed_model, embed_query_prefix FROM fusion_chunk WHERE tenant = %s",
        (tenant,),
    ) == [(selected_namespace, _OTHER, profiles.embedding_profile(_OTHER).query_prefix)]
    assert [chunk.content_id for chunk in found.chunks] == [source_id]
    assert found.embedding_model == _OTHER
    assert gateway == [("embed", _OTHER), ("query", _OTHER), ("rerank", config.RERANK_MODEL)]
    assert await _rows(
        conn,
        "SELECT model, previous_model, vector_namespace, job_id FROM embedding_selection_record WHERE tenant = %s",
        (tenant,),
    ) == [(_OTHER, _DEFAULT, selected_namespace, "job-s")]


async def test_another_tenant_keeps_the_deployment_default(conn, gateway):
    await search_server.select_embedding_model(model_id=_OTHER, tenant="sel-isolated-a")

    state = await search_server.get_index_state(tenant="sel-isolated-b")

    assert state.embedding_model == _DEFAULT
    assert state.current_vector_namespace == config.vector_namespace()


async def test_selecting_the_model_in_effect_writes_nothing(conn, gateway):
    tenant = "sel-noop"

    selection = await search_server.select_embedding_model(model_id=_DEFAULT, tenant=tenant)

    assert (selection.changed, selection.record_id) == (False, None)
    assert await _rows(conn, "SELECT 1 FROM tenant_embedding_profile WHERE tenant = %s", (tenant,)) == []
    assert await _rows(conn, "SELECT 1 FROM embedding_selection_record WHERE tenant = %s", (tenant,)) == []


async def test_a_populated_tenant_refuses_a_new_model_and_keeps_its_own(conn, gateway):
    tenant, source_id = "sel-populated", _source_id("populated")
    await _index(tenant, source_id, "A dog runs on the beach.")

    with pytest.raises(profiles.SelectionRefused, match="clear_index"):
        await search_server.select_embedding_model(model_id=_OTHER, tenant=tenant)

    state = await search_server.get_index_state(tenant=tenant)
    assert (state.embedding_model, state.tenant_moment_count) == (_DEFAULT, 1)
    assert await _rows(conn, "SELECT 1 FROM embedding_selection_record WHERE tenant = %s", (tenant,)) == []


async def test_a_running_reindex_run_refuses_a_new_model(conn, gateway):
    tenant = "sel-reindexing"
    await conn.execute(
        "INSERT INTO reindex_run (tenant, target_namespace) VALUES (%s, %s)",
        (tenant, config.vector_namespace()),
    )
    await conn.commit()

    with pytest.raises(profiles.SelectionRefused, match="reindex run"):
        await search_server.select_embedding_model(model_id=_OTHER, tenant=tenant)


@pytest.mark.security
async def test_a_model_the_deployment_does_not_offer_is_refused(conn, gateway):
    with pytest.raises(profiles.ModelNotOffered, match="BAAI/bge-m3"):
        await search_server.select_embedding_model(model_id="Qwen/Qwen3-VL-Embedding-2B", tenant="sel-unknown")


async def test_index_chunk_naming_another_model_writes_nothing(conn, gateway):
    tenant, source_id = "sel-guard", _source_id("guarded")

    with pytest.raises(ValueError, match=f"^{EMBEDDING_MODEL_MISMATCH}: .*nothing was indexed"):
        await _index(tenant, source_id, "A boat on a lake.", model_id=_OTHER)

    assert gateway == []
    assert await _rows(conn, "SELECT 1 FROM indexing_record WHERE tenant = %s", (tenant,)) == []
    assert await _rows(conn, "SELECT 1 FROM fusion_chunk WHERE tenant = %s", (tenant,)) == []


async def test_a_model_selected_while_moments_were_being_embedded_fails_them(conn, gateway, monkeypatch):
    """The call resolved the default model, and the tenant switched before any moment was written: each
    moment sees the new model inside its own transaction and fails rather than landing in a namespace
    the tenant no longer searches."""
    tenant, source_id = "sel-race", _source_id("race")

    async def embed_while_the_model_changes(texts, profile, is_query=False):
        await search_server.select_embedding_model(model_id=_OTHER, tenant=tenant)
        return [vectors.constant() for _ in texts]

    monkeypatch.setattr(search_server, "generate_embeddings_batched", embed_while_the_model_changes)

    result = await _index(tenant, source_id, "A kite above a field.", "A child holds the string.")

    assert [(r.status, r.reason_code) for r in result.results] == [
        ("failed", "embedding_model_changed"),
        ("failed", "embedding_model_changed"),
    ]
    assert await _rows(conn, "SELECT 1 FROM fusion_chunk WHERE tenant = %s", (tenant,)) == []
    assert await _rows(
        conn,
        "SELECT failed, reason_codes FROM indexing_record WHERE tenant = %s",
        (tenant,),
    ) == [(2, {"embedding_model_changed": 2})]


async def test_a_selection_waits_for_a_moment_in_flight(conn, pg_container):
    """A moment's transaction holds the tenant's model: a selection cannot commit between that
    moment's check and its write."""
    tenant = "sel-lock"
    holder = await psycopg.AsyncConnection.connect(pg_container.get_connection_url(driver=None))
    try:
        await profiles.hold_embedding_profile(holder, tenant)
        await conn.execute("SET lock_timeout = '200ms'")
        with pytest.raises(psycopg.errors.LockNotAvailable):
            await profiles.select_embedding_model(conn, tenant, _OTHER, None)
        await holder.rollback()
        await conn.execute("SET lock_timeout = 0")
        outcome = await profiles.select_embedding_model(conn, tenant, _OTHER, None)
    finally:
        await holder.close()

    assert outcome["changed"] is True


async def test_search_reranks_with_the_model_it_names_and_records_it(conn, gateway):
    tenant, source_id = "sel-rerank", _source_id("rerank")
    await _index(tenant, source_id, "A cyclist crosses a bridge.")

    found = await search_server.search(
        query="a cyclist",
        tenant=tenant,
        model_id="BAAI/bge-reranker-v2-m3",
    )

    assert found.reranker_model == "BAAI/bge-reranker-v2-m3"
    assert ("rerank", "BAAI/bge-reranker-v2-m3") in gateway
    (models,) = (await _rows(conn, "SELECT models FROM search_trace WHERE tenant = %s", (tenant,)))[0]
    assert models["reranker"] == {"model": "BAAI/bge-reranker-v2-m3", "revision": None}
    assert models["embedding"]["model"] == _DEFAULT


@pytest.mark.security
async def test_clear_index_empties_the_tenant_and_lets_the_model_change(conn, gateway):
    tenant, source_id = "clear-switch", _source_id("clear and switch")
    other, other_source = "clear-bystander", _source_id("bystander")
    await _index(tenant, source_id, "A train enters a station.", "A crowd waits on the platform.")
    await _index(other, other_source, "A bird on a wire.")
    await conn.execute(
        "INSERT INTO reindex_run (tenant, target_namespace) VALUES (%s, %s)",
        (tenant, config.vector_namespace()),
    )
    await conn.commit()

    cleared = await search_server.clear_index(tenant=tenant, confirm_tenant=tenant, job_id="job-c")
    selection = await search_server.select_embedding_model(model_id=_OTHER, tenant=tenant)
    again = await search_server.clear_index(tenant=tenant, confirm_tenant=tenant)

    assert cleared.deleted.model_dump() == {
        "assets": 1,
        "moments": 2,
        "artifacts": 2,
        "observations": 2,
        "detections": 0,
        "events": 0,
    }
    assert (cleared.reindex_superseded, cleared.embedding_model, cleared.job_id) == (True, _DEFAULT, "job-c")
    assert selection.changed is True
    assert again.deleted.model_dump() == dict.fromkeys(again.deleted.model_dump(), 0)
    assert again.embedding_model == _OTHER
    for table in ("source_asset", "artifact", "fusion_chunk", "text_observation"):
        assert await _rows(conn, f"SELECT 1 FROM {table} WHERE tenant = %s", (tenant,)) == []
    assert (await search_server.get_index_state(tenant=other)).tenant_moment_count == 1
    assert await _rows(
        conn,
        "SELECT status FROM reindex_run WHERE tenant = %s",
        (tenant,),
    ) == [("superseded",)]
    assert await _rows(
        conn,
        "SELECT scope, source_id, job_id, deleted->>'fusion_chunk' FROM deletion_record "
        "WHERE tenant = %s ORDER BY created_at",
        (tenant,),
    ) == [("tenant", None, "job-c", "2"), ("tenant", None, None, "0")]
    assert await _rows(conn, "SELECT count(*) FROM indexing_record WHERE tenant = %s", (tenant,)) == [(1,)]


@pytest.mark.security
async def test_clear_index_refuses_a_confirmation_that_differs(conn, gateway):
    tenant, source_id = "clear-mismatch", _source_id("mismatch")
    await _index(tenant, source_id, "A lamp on a desk.")

    with pytest.raises(ValueError, match="nothing was deleted"):
        await search_server.clear_index(tenant=tenant, confirm_tenant=tenant.upper())

    assert (await search_server.get_index_state(tenant=tenant)).tenant_moment_count == 1


@pytest.mark.security
async def test_a_tenant_scoped_deletion_record_names_no_asset(conn):
    with pytest.raises(psycopg.errors.CheckViolation):
        await conn.execute(
            "INSERT INTO deletion_record (tenant, scope, source_id, deleted) VALUES ('t', 'tenant', 's', '{}')"
        )
    await conn.rollback()
    with pytest.raises(psycopg.errors.CheckViolation):
        await conn.execute("INSERT INTO deletion_record (tenant, scope, deleted) VALUES ('t', 'asset', '{}')")


async def test_reindex_follows_the_tenants_selected_model(conn, gateway, monkeypatch):
    """A pinned revision changes the tenant's namespace; reindex re-embeds with the tenant's model,
    not the deployment default."""
    tenant, source_id = "sel-reindex", _source_id("reindex other")
    await search_server.select_embedding_model(model_id=_OTHER, tenant=tenant)
    await _index(tenant, source_id, "A fountain in a square.")
    monkeypatch.setitem(config.EMBEDDING_MODELS, _OTHER, ("rev-2", config.EMBEDDING_DIM))

    async def batched(texts, profile, is_query=False):
        gateway.append(("reembed", profile.model))
        return [vectors.constant() for _ in texts]

    monkeypatch.setattr("search.reindex.generate_embeddings_batched", batched)
    with pytest.raises(ValueError, match="select_embedding_model"):
        await search_server.reindex(model=_DEFAULT, tenant=tenant)
    report = await search_server.reindex(tenant=tenant)

    assert (report.chunks.status, report.chunks.processed) == ("completed", 1)
    assert ("reembed", _OTHER) in gateway
    assert await _rows(conn, "SELECT vector_namespace FROM fusion_chunk WHERE tenant = %s", (tenant,)) == [
        (f"{_OTHER}@rev-2@{config.EMBEDDING_DIM}",)
    ]


async def test_a_stored_model_no_longer_offered_fails_loudly(conn, gateway, monkeypatch):
    tenant = "sel-withdrawn"
    await search_server.select_embedding_model(model_id=_OTHER, tenant=tenant)
    monkeypatch.delitem(config.EMBEDDING_MODELS, _OTHER)

    with pytest.raises(profiles.ModelNotOffered, match=_OTHER):
        await search_server.search(query="anything", tenant=tenant)


async def test_concurrent_selections_of_one_tenant_record_one_change(pg_container, pooled_db):
    """Two first selections race on a tenant with no profile row: the lock serializes them, so one
    changes the model and the other finds it already in effect."""
    await pooled_db(max_size=4)
    tenant = "sel-concurrent"

    async def select():
        async with search_server.db.acquire() as connection:
            return await profiles.select_embedding_model(connection, tenant, _OTHER, None)

    outcomes = await asyncio.gather(select(), select())

    assert sorted(outcome["changed"] for outcome in outcomes) == [False, True]
