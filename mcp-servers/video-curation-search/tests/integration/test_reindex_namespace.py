# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Which rows reindex selects, and how runs are scoped.

A vector is comparable only with others in its vector namespace (model@revision@dim), and search
reads only the deployment's current one, so a row outside it is invisible to search whatever its
model name. Selection therefore follows the namespace: a pinned revision or a changed dimension
makes every row built before it a candidate, even under the same model. A tenant has at most one
running run, and a run belongs to one target namespace and one tenant.
"""

import psycopg
import pytest
import vectors

from search import config, reindex
from search.profiles import default_embedding_profile


@pytest.fixture
def gateway(monkeypatch):
    async def fake_batched(texts, profile):
        return [vectors.constant(0.4) for _ in texts]

    monkeypatch.setattr(reindex, "generate_embeddings_batched", fake_batched)


async def _seed(
    conn,
    tenant: str,
    source_id: str,
    namespace: str | None,
    count: int = 1,
    status: str = "embedded",
    model: str | None = None,
) -> None:
    await conn.execute(
        "INSERT INTO source_asset (source_id, tenant, classification) VALUES (%s, %s, 'public') ON CONFLICT DO NOTHING",
        (source_id, tenant),
    )
    embedded = namespace is not None
    for i in range(count):
        await conn.execute(
            f"""
            INSERT INTO fusion_chunk
                (source_id, chunk_key, tenant, time_span, fused_text, source_type, embedding,
                 embed_model, vector_namespace, embed_status, classification,
                 {vectors.CONFIGURATION_COLUMNS})
            VALUES (%s, %s, %s, int8range(%s, %s), %s, 'video_frame', %s::vector, %s, %s, %s,
                    'public', {vectors.CONFIGURATION_VALUES})
            """,
            (
                source_id,
                f"{namespace}:{i}",
                tenant,
                i * 1000,
                i * 1000 + 100,
                f"moment {i}",
                vectors.literal(0.2) if embedded else None,
                (model or config.EMBEDDING_MODEL) if embedded else None,
                namespace,
                status,
            ),
        )
    await conn.commit()


async def _rows(conn, tenant: str) -> list[tuple]:
    cursor = await conn.execute(
        "SELECT vector_namespace, embed_model_revision, embed_status FROM fusion_chunk "
        "WHERE tenant = %s ORDER BY chunk_id",
        (tenant,),
    )
    return await cursor.fetchall()


async def test_pinning_a_revision_re_embeds_rows_built_under_the_same_model(
    conn,
    pooled_db,
    gateway,
    monkeypatch,
):
    source_id = "1" * 64
    await _seed(conn, "pinned-revision", source_id, config.vector_namespace(), count=2)
    await pooled_db()
    monkeypatch.setattr(config, "EMBEDDING_MODEL_REVISION", "rev-2")

    report = await reindex.queue_reindex(profile=default_embedding_profile(), tenant="pinned-revision")

    assert (report["status"], report["processed"]) == ("completed", 2)
    assert await _rows(conn, "pinned-revision") == [(config.vector_namespace(), "rev-2", "embedded")] * 2


async def test_a_row_labelled_with_another_dimension_is_re_embedded(conn, pooled_db, gateway):
    source_id = "2" * 64
    other_dimension = f"{config.EMBEDDING_MODEL}@unpinned@{config.EMBEDDING_DIM // 2}"
    await _seed(conn, "other-dimension", source_id, other_dimension)
    await pooled_db()

    report = await reindex.queue_reindex(profile=default_embedding_profile(), tenant="other-dimension")

    assert report["processed"] == 1
    assert (await _rows(conn, "other-dimension"))[0][0] == config.vector_namespace()


async def test_a_row_already_in_the_current_namespace_is_left_alone(conn, pooled_db, gateway):
    source_id = "3" * 64
    await _seed(conn, "already-current", source_id, config.vector_namespace())
    await pooled_db()

    report = await reindex.queue_reindex(profile=default_embedding_profile(), tenant="already-current")

    assert (report["status"], report["total"]) == ("completed", 0)
    cursor = await conn.execute("SELECT embedding FROM fusion_chunk WHERE tenant = 'already-current'")
    assert (await cursor.fetchone())[0].to_list() == pytest.approx(vectors.constant(0.2))


async def test_a_row_that_was_never_embedded_is_selected(conn, pooled_db, gateway):
    source_id = "4" * 64
    await _seed(conn, "never-embedded", source_id, None, status="pending")
    await pooled_db()

    report = await reindex.queue_reindex(profile=default_embedding_profile(), tenant="never-embedded")

    assert report["processed"] == 1
    assert (await _rows(conn, "never-embedded"))[0][::2] == (config.vector_namespace(), "embedded")


async def test_a_run_for_a_namespace_no_longer_current_is_superseded(
    conn,
    pooled_db,
    gateway,
    monkeypatch,
):
    source_id = "5" * 64
    await _seed(conn, "superseded", source_id, "old-model@unpinned@1", count=3, model="old-model")
    await pooled_db()

    first = await reindex.queue_reindex(profile=default_embedding_profile(), tenant="superseded", limit=1)
    monkeypatch.setattr(config, "EMBEDDING_MODEL_REVISION", "rev-3")
    second = await reindex.queue_reindex(profile=default_embedding_profile(), tenant="superseded")

    assert first["status"] == "running"
    assert second["run_id"] != first["run_id"]
    assert (second["status"], second["processed"]) == ("completed", 3)
    cursor = await conn.execute(
        "SELECT run_id, status, target_namespace FROM reindex_run WHERE tenant = 'superseded' ORDER BY run_id"
    )
    assert await cursor.fetchall() == [
        (first["run_id"], "superseded", f"{config.EMBEDDING_MODEL}@unpinned@{config.EMBEDDING_DIM}"),
        (second["run_id"], "completed", config.vector_namespace()),
    ]
    assert await _rows(conn, "superseded") == [(config.vector_namespace(), "rev-3", "embedded")] * 3


@pytest.mark.security
async def test_the_database_refuses_a_second_running_run_for_one_tenant(conn):
    insert = "INSERT INTO reindex_run (tenant, target_namespace, status) VALUES (%s, 'ns', 'running')"
    await conn.execute(insert, ("one-running-a",))
    await conn.execute(insert, ("one-running-b",))

    with pytest.raises(psycopg.errors.UniqueViolation):
        await conn.execute(insert, ("one-running-a",))


@pytest.mark.security
async def test_a_tenant_never_resumes_another_tenants_run(conn, pooled_db, gateway):
    source_id = "6" * 64
    for tenant in ("resume-a", "resume-b"):
        await _seed(conn, tenant, source_id, "old-model@unpinned@1", count=2, model="old-model")
    await pooled_db()

    a_first = await reindex.queue_reindex(profile=default_embedding_profile(), tenant="resume-a", limit=1)
    b_report = await reindex.queue_reindex(profile=default_embedding_profile(), tenant="resume-b")

    assert b_report["run_id"] != a_first["run_id"]
    assert (b_report["status"], b_report["processed"]) == ("completed", 2)
    cursor = await conn.execute(
        "SELECT status, processed_chunks FROM reindex_run WHERE run_id = %s", (a_first["run_id"],)
    )
    assert await cursor.fetchone() == ("running", 1)
