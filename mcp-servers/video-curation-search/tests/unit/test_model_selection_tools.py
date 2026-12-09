# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The arguments that choose models, and the two tools that change a tenant's index as a whole.

Each handler is driven with its storage and gateway steps replaced, so what is under test is what it
refuses before doing any work, which model it hands each step, and what it reports.
"""

from contextlib import asynccontextmanager

import pytest
import vectors
from fakes import FakeConnection, fake_acquire, handler
from media_payloads import captioned_frame_bundle

from search import config, delete, ingest, profiles, search_server
from search.contracts import EMBEDDING_MODEL_MISMATCH

search_tool = handler(search_server.search)
index_chunk_tool = handler(search_server.index_chunk)
select_tool = handler(search_server.select_embedding_model)
clear_tool = handler(search_server.clear_index)


@asynccontextmanager
async def _must_not_connect(timeout=None):
    raise AssertionError("a refused call opened a connection")
    yield  # pragma: no cover - required so this is a generator function


@pytest.mark.security
async def test_a_reranker_the_deployment_does_not_offer_is_refused_before_any_work(monkeypatch):
    monkeypatch.setattr(search_server.db, "acquire", _must_not_connect)

    with pytest.raises(profiles.ModelNotOffered, match="BAAI/bge-reranker-v2-m3"):
        await search_tool(query="a painting", model_id="BAAI/bge-reranker-large")


async def test_search_hands_the_named_reranker_to_ranking_and_reports_the_embedding_model(monkeypatch):
    seen: dict = {}

    async def embed(text, profile, is_query=False):
        seen["embedding"] = profile.model
        return vectors.constant()

    async def retrieve(conn, trace, **kwargs):
        seen["namespace"] = kwargs["vector_namespace"]
        return []

    async def rank(query_text, candidates, top_n, trace, reranker=None):
        seen["reranker"] = reranker
        return []

    async def log_search(conn, **fields):
        seen["models"] = fields["models"]

    monkeypatch.setattr(search_server.db, "acquire", fake_acquire(FakeConnection))
    monkeypatch.setattr(search_server, "generate_embedding", embed)
    monkeypatch.setattr(search_server, "retrieve_candidates", retrieve)
    monkeypatch.setattr(search_server, "rank_candidates", rank)
    monkeypatch.setattr(search_server, "log_search", log_search)

    result = await search_tool(query="a painting", model_id="BAAI/bge-reranker-v2-m3")

    assert seen["reranker"] == profiles.RerankModel("BAAI/bge-reranker-v2-m3", "")
    assert seen["embedding"] == config.EMBEDDING_MODEL
    assert seen["namespace"] == config.vector_namespace()
    assert seen["models"]["reranker"] == {"model": "BAAI/bge-reranker-v2-m3", "revision": None}
    assert result.embedding_model == config.EMBEDDING_MODEL


async def test_index_chunk_naming_another_embedding_model_opens_no_record(monkeypatch):
    created: list = []

    async def create_record(conn, **kwargs):
        created.append(kwargs)
        return "record-1"

    monkeypatch.setattr(search_server.db, "acquire", fake_acquire(FakeConnection))
    monkeypatch.setattr(search_server.sw, "create_indexing_record", create_record)

    with pytest.raises(ValueError, match=f"^{EMBEDDING_MODEL_MISMATCH}: .*BAAI/bge-large-en-v1.5"):
        await index_chunk_tool(
            bundles=[captioned_frame_bundle("frm_0", 0, "A red car")],
            classification="public",
            model_id="BAAI/bge-large-en-v1.5",
        )

    assert not created


async def test_index_chunk_naming_the_tenants_model_indexes_with_it(monkeypatch):
    embedded_with: list = []

    async def embed_batch(texts, profile, is_query=False):
        embedded_with.append(profile)
        return [vectors.constant() for _ in texts]

    async def write(conn, descriptor, tenant, embedding, classification, profile=None, **kwargs):
        embedded_with.append(profile)

    async def create_record(conn, **kwargs):
        return "record-1"

    monkeypatch.setattr(search_server.db, "acquire", fake_acquire(FakeConnection))
    monkeypatch.setattr(search_server.sw, "create_indexing_record", create_record)
    monkeypatch.setattr(search_server, "generate_embeddings_batched", embed_batch)
    monkeypatch.setattr(search_server, "ingest_chunk", write)

    result = await index_chunk_tool(
        bundles=[captioned_frame_bundle("frm_0", 0, "A red car")],
        classification="public",
        model_id=config.EMBEDDING_MODEL,
    )

    assert result.indexed == 1
    assert embedded_with == [profiles.default_embedding_profile()] * 2


async def test_a_moment_the_model_changed_under_is_reported_with_its_own_code(monkeypatch):
    async def embed_batch(texts, profile, is_query=False):
        return [vectors.constant() for _ in texts]

    async def write(conn, descriptor, tenant, embedding, classification, profile, **kwargs):
        raise ingest.EmbeddingModelChanged(profile.namespace, "BAAI/bge-large-en-v1.5@unpinned@1024")

    async def create_record(conn, **kwargs):
        return "record-1"

    recorded: list = []

    async def record_outcome(conn, record_id, outcome):
        recorded.append(outcome)

    monkeypatch.setattr(search_server.db, "acquire", fake_acquire(FakeConnection))
    monkeypatch.setattr(search_server.sw, "create_indexing_record", create_record)
    monkeypatch.setattr(search_server.sw, "record_outcome", record_outcome)
    monkeypatch.setattr(search_server, "generate_embeddings_batched", embed_batch)
    monkeypatch.setattr(search_server, "ingest_chunk", write)

    result = await index_chunk_tool(
        bundles=[captioned_frame_bundle("frm_0", 0, "A red car")],
        classification="public",
    )

    (entry,) = result.results
    assert (entry.status, entry.reason_code) == ("failed", "embedding_model_changed")
    assert entry.reason is not None and "send it again" in entry.reason
    assert recorded[0]["reason_code"] == "embedding_model_changed"


async def test_a_selection_applies_to_the_default_tenant_and_reports_the_change(monkeypatch):
    monkeypatch.setattr(config, "DEFAULT_TENANT", "single")
    calls: list = []

    async def select(conn, tenant, model, job_id):
        calls.append((tenant, model, job_id))
        return {
            "model": model,
            "previous_model": config.EMBEDDING_MODEL,
            "changed": True,
            "vector_namespace": "BAAI/bge-large-en-v1.5@unpinned@1024",
            "record_id": "rec-1",
        }

    monkeypatch.setattr(search_server.db, "acquire", fake_acquire(FakeConnection))
    monkeypatch.setattr(profiles, "select_embedding_model", select)

    result = await select_tool(model_id="BAAI/bge-large-en-v1.5", job_id="job-1")

    assert calls == [("single", "BAAI/bge-large-en-v1.5", "job-1")]
    assert result.model_dump() == {
        "tenant": "single",
        "model_id": "BAAI/bge-large-en-v1.5",
        "previous_model_id": config.EMBEDDING_MODEL,
        "changed": True,
        "vector_namespace": "BAAI/bge-large-en-v1.5@unpinned@1024",
        "record_id": "rec-1",
        "job_id": "job-1",
    }


async def test_a_selection_that_changed_nothing_records_no_job(monkeypatch):
    async def select(conn, tenant, model, job_id):
        return {"model": model, "previous_model": model, "changed": False, "vector_namespace": "ns", "record_id": None}

    monkeypatch.setattr(search_server.db, "acquire", fake_acquire(FakeConnection))
    monkeypatch.setattr(profiles, "select_embedding_model", select)

    result = await select_tool(model_id=config.EMBEDDING_MODEL, job_id="job-1")

    assert (result.changed, result.record_id, result.job_id) == (False, None, None)


@pytest.mark.security
@pytest.mark.parametrize("confirm", ["acme ", "ACME", "other"])
async def test_a_clear_whose_confirmation_differs_opens_no_connection(monkeypatch, confirm):
    monkeypatch.setattr(search_server.db, "acquire", _must_not_connect)

    with pytest.raises(ValueError, match="nothing was deleted"):
        await clear_tool(tenant="acme", confirm_tenant=confirm)


async def test_a_clear_reports_what_it_removed_by_kind(monkeypatch):
    calls: list = []

    async def clear(conn, tenant, job_id):
        calls.append((tenant, job_id))
        deleted = dict.fromkeys(delete.DELETED_TABLES, 0) | {"source_asset": 2, "fusion_chunk": 9}
        return {"record_id": "rec-1", "deleted": deleted, "reindex_superseded": True}

    monkeypatch.setattr(search_server.db, "acquire", fake_acquire(FakeConnection))
    monkeypatch.setattr(search_server, "clear_tenant", clear)

    result = await clear_tool(tenant="acme", confirm_tenant="acme", job_id="job-1")

    assert calls == [("acme", "job-1")]
    assert result.model_dump() == {
        "record_id": "rec-1",
        "tenant": "acme",
        "job_id": "job-1",
        "deleted": {"assets": 2, "moments": 9, "artifacts": 0, "observations": 0, "detections": 0, "events": 0},
        "reindex_superseded": True,
        "embedding_model": config.EMBEDDING_MODEL,
    }


@pytest.mark.security
async def test_the_tenant_clear_deletes_child_tables_first_then_supersedes_the_run():
    connection = FakeConnection(
        ((), [()]),
        ((), []),
        *[((), []) for _ in delete.DELETED_TABLES],
        ((), [()]),
        (("record_id",), [("rec-1",)]),
    )

    outcome = await delete.clear_tenant(connection, "acme", "job-1")

    statements = [sql.strip() for sql, _ in connection.executed]
    assert "pg_advisory_xact_lock(hashtext('reindex_run')" in statements[0]
    assert statements[1].startswith("SELECT 1 FROM source_asset") and "FOR UPDATE" in statements[1]
    assert [s.split()[2] for s in statements[2:8]] == list(delete.DELETED_TABLES)
    assert statements[8].startswith("UPDATE reindex_run")
    assert "INSERT INTO deletion_record" in statements[9]
    assert connection.params_of(9)["scope"] == "tenant" and connection.params_of(9)["source_id"] is None
    assert (outcome["record_id"], outcome["reindex_superseded"]) == ("rec-1", True)
    assert connection.commits == 1
