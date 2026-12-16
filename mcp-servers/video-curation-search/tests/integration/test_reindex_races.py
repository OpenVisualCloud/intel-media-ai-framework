# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What reindex does when other writers act on its rows while it is embedding them.

The pass embeds with no connection checked out, so between claiming a row and writing its new vector,
index_chunk may replace the moment and delete_content may remove it. Either one leaves the stored row
newer than the text reindex embedded, and writing over it would put a vector built from superseded
text beside the replacement's text, or count a moment that no longer exists. Such a row is skipped.
Concurrent reindex calls for one tenant share its run and never claim the same row twice.

Moments are indexed through the real index_chunk handler from the upstream media-processing models,
and then moved out of the current vector namespace by pinning a new model revision, which is what a
real revision change does to them.
"""

import asyncio
import hashlib

import pytest
import vectors
from media_payloads import captioned_frame_bundle, source

from search import config, reindex, search_server
from search.profiles import default_embedding_profile


def _reindex(**kwargs):
    """A re-embedding pass onto the deployment default's profile, as configured when it is called."""
    return reindex.queue_reindex(profile=default_embedding_profile(), **kwargs)


def _source_id(label: str) -> str:
    return "sha256:" + hashlib.sha256(label.encode()).hexdigest()


@pytest.fixture
async def indexed(conn, pooled_db, monkeypatch):
    """Index frames under the unpinned revision, then pin a new one so every frame needs reindexing."""
    await pooled_db(max_size=6)

    async def index_chunk_embedder(texts, profile, is_query=False):
        return [vectors.constant(0.7) for _ in texts]

    monkeypatch.setattr(search_server, "generate_embeddings_batched", index_chunk_embedder)

    async def index(tenant: str, source_id: str, count: int, caption: str = "A red car") -> None:
        bundles = [
            captioned_frame_bundle(
                f"frm_{i}",
                i * 1_000_000_000,
                f"{caption} {i}.",
                source_block=source(source_id),
            )
            for i in range(count)
        ]
        result = await search_server.index_chunk(
            bundles=bundles,
            classification="public",
            tenant=tenant,
        )
        assert result.indexed == count

    async def outdate() -> None:
        monkeypatch.setattr(config, "EMBEDDING_MODEL_REVISION", "rev-race")

    return index, outdate


def _reindex_embedder(monkeypatch, during=None):
    async def embed(texts, profile):
        if during is not None:
            await during()
        return [vectors.constant(0.3) for _ in texts]

    monkeypatch.setattr(reindex, "generate_embeddings_batched", embed)


async def test_a_moment_replaced_while_it_is_being_re_embedded_keeps_the_newer_write(
    conn,
    indexed,
    monkeypatch,
):
    index, outdate = indexed
    tenant, source_id = "race-replay", _source_id("race replay")
    await index(tenant, source_id, 1)
    await outdate()
    _reindex_embedder(monkeypatch, during=lambda: index(tenant, source_id, 1, caption="A blue bus"))

    report = await _reindex(tenant=tenant)

    assert (report["total"], report["processed"], report["skipped"], report["failed"]) == (1, 0, 1, 0)
    cursor = await conn.execute(
        "SELECT fused_text, embed_status, vector_namespace, embedding FROM fusion_chunk "
        "WHERE tenant = %s AND source_id = %s",
        (tenant, source_id),
    )
    fused_text, status, namespace, embedding = await cursor.fetchone()
    assert "blue bus" in fused_text
    assert (status, namespace) == ("embedded", config.vector_namespace())
    assert embedding.to_list() == pytest.approx(vectors.constant(0.7))


@pytest.mark.parametrize("source_type", [None, "video_frame"])
async def test_a_moment_deleted_while_it_is_being_re_embedded_is_skipped(
    conn,
    indexed,
    monkeypatch,
    source_type,
):
    index, outdate = indexed
    tenant = f"race-delete-{source_type or 'asset'}"
    source_id = _source_id(tenant)
    await index(tenant, source_id, 3)
    await outdate()
    deleted = {}

    async def delete():
        result = await search_server.delete_content(
            content_id=source_id,
            tenant=tenant,
            source_type=source_type,
        )
        deleted["moments"] = result.deleted.moments

    _reindex_embedder(monkeypatch, during=delete)

    report = await _reindex(tenant=tenant)

    assert (report["total"], report["processed"], report["skipped"], report["failed"]) == (3, 0, 3, 0)
    assert report["status"] == "completed"
    assert deleted == {"moments": 3}
    cursor = await conn.execute("SELECT count(*) FROM fusion_chunk WHERE tenant = %s", (tenant,))
    assert (await cursor.fetchone())[0] == 0


async def test_concurrent_calls_share_one_run_and_never_claim_a_row_twice(
    conn,
    indexed,
    monkeypatch,
):
    index, outdate = indexed
    tenant, source_id = "race-concurrent", _source_id("race concurrent")
    count = 2 * reindex.MAX_BATCH_SIZE + 3
    await index(tenant, source_id, count)
    await outdate()
    _reindex_embedder(monkeypatch, during=lambda: asyncio.sleep(0.01))

    reports = await asyncio.gather(
        _reindex(tenant=tenant),
        _reindex(tenant=tenant),
    )

    assert len({report["run_id"] for report in reports}) == 1
    assert sum(report["total"] for report in reports) == count
    assert sum(report["processed"] for report in reports) == count
    assert all(report["skipped"] == report["failed"] == 0 for report in reports)
    cursor = await conn.execute(
        "SELECT status, total_chunks, processed_chunks FROM reindex_run WHERE run_id = %s",
        (reports[0]["run_id"],),
    )
    assert await cursor.fetchone() == ("completed", count, count)
    cursor = await conn.execute(
        "SELECT count(*) FROM fusion_chunk WHERE tenant = %s AND embed_status = 'embedded' AND vector_namespace = %s",
        (tenant, config.vector_namespace()),
    )
    assert (await cursor.fetchone())[0] == count
