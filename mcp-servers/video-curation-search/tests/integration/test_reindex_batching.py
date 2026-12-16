# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""How one reindex run carries a tenant's re-embedding across as many calls as it takes.

The run row holds the cursor and the running totals between calls, so a continuation reuses it and
never repeats the whole-table pass that marked its rows stale. A row that cannot be embedded is left
stale behind the cursor rather than claimed again by every later call of the same run, so it can
never stop a run from finishing; a later run retries it.

The pass owns its own connections rather than borrowing one, because it is a sequence of short
transactions with gateway calls between them, so these tests run it against a real pool and read the
results back on a separate connection, which is also the only way to see that what it claims to have
written is committed. Each test seeds a tenant of its own, since the pass is scoped by tenant.
"""

import psycopg
import pytest
import vectors

from search import config, reindex, search_server
from search.profiles import default_embedding_profile

_OLD_NAMESPACE = f"old-model@unpinned@{config.EMBEDDING_DIM}"


def _reindex(**kwargs):
    """A re-embedding pass onto the deployment default's profile, as configured when it is called."""
    return reindex.queue_reindex(profile=default_embedding_profile(), **kwargs)


@pytest.fixture
def gateway(monkeypatch):
    """Answer every batch with one canned vector per text, and count the round trips."""
    batches: list[list[str]] = []

    async def fake_batched(texts, profile):
        batches.append(list(texts))
        return [vectors.constant() for _ in texts]

    monkeypatch.setattr(reindex, "generate_embeddings_batched", fake_batched)
    return batches


async def _seed_chunks(
    conn,
    source_id: str,
    count: int,
    tenant: str,
    index_version: int = 1,
) -> None:
    await conn.execute(
        "INSERT INTO source_asset (source_id, tenant, classification) VALUES (%s, %s, 'public')",
        (source_id, tenant),
    )
    for i in range(count):
        await conn.execute(
            f"""
            INSERT INTO fusion_chunk
                (source_id, chunk_key, tenant, time_span, fused_text, source_type,
                 embedding, embed_model, vector_namespace, embed_status, index_version,
                 classification, {vectors.CONFIGURATION_COLUMNS})
            VALUES (%s, %s, %s, int8range(%s, %s), %s, 'video_frame', %s::vector, 'old-model',
                    %s, 'embedded', %s, 'public', {vectors.CONFIGURATION_VALUES})
            """,
            (
                source_id,
                f"pts_{i}",
                tenant,
                i * 1000,
                i * 1000 + 100,
                f"chunk {i}",
                vectors.literal(0.2),
                _OLD_NAMESPACE,
                index_version,
            ),
        )
    await conn.commit()


async def _run(conn, run_id: int) -> dict:
    cursor = await conn.execute("SELECT * FROM reindex_run WHERE run_id = %s", (run_id,))
    columns = [c.name for c in cursor.description]
    return dict(zip(columns, await cursor.fetchone()))


async def _calls(conn, tenant: str) -> list[tuple]:
    cursor = await conn.execute(
        "SELECT run_id, job_id, total_chunks, processed_chunks, skipped_chunks, failed_chunks, "
        "status, finished_at IS NOT NULL FROM reindex_call WHERE tenant = %s ORDER BY call_id",
        (tenant,),
    )
    return await cursor.fetchall()


async def _statuses(conn, tenant: str) -> dict[str, tuple[str, str]]:
    cursor = await conn.execute(
        "SELECT chunk_key, vector_namespace, embed_status FROM fusion_chunk WHERE tenant = %s",
        (tenant,),
    )
    return {key: (namespace, status) for key, namespace, status in await cursor.fetchall()}


def _counts(report: dict) -> tuple[int, int, int, int]:
    return report["total"], report["processed"], report["skipped"], report["failed"]


async def test_a_run_continues_across_calls_and_its_totals_add_up(conn, pooled_db, gateway):
    source_id = "b" * 64
    await _seed_chunks(conn, source_id, 5, tenant="reuse-one-run")
    await pooled_db()

    reports = [await _reindex(tenant="reuse-one-run", limit=2) for _ in range(3)]

    assert len({report["run_id"] for report in reports}) == 1
    assert [report["status"] for report in reports] == ["running", "running", "completed"]
    assert [_counts(report) for report in reports] == [(2, 2, 0, 0), (2, 2, 0, 0), (1, 1, 0, 0)]

    run = await _run(conn, reports[0]["run_id"])
    assert (
        run["total_chunks"],
        run["processed_chunks"],
        run["skipped_chunks"],
        run["failed_chunks"],
    ) == (5, 5, 0, 0)
    assert (run["status"], run["target_namespace"]) == ("completed", config.vector_namespace())
    cursor = await conn.execute("SELECT count(*) FROM reindex_run WHERE tenant = 'reuse-one-run'")
    assert (await cursor.fetchone())[0] == 1


async def test_re_embedded_rows_carry_the_current_configuration_and_are_searchable(
    conn,
    pooled_db,
    gateway,
):
    source_id = "a" * 64
    await _seed_chunks(conn, source_id, 3, tenant="current-configuration")
    await pooled_db()

    await _reindex(tenant="current-configuration")

    cursor = await conn.execute(
        """
        SELECT embed_model, embed_model_revision, embed_status, vector_namespace, embed_dim,
               embed_query_prefix, embed_document_prefix, embed_max_input_words
        FROM fusion_chunk WHERE tenant = 'current-configuration'
        """
    )
    rows = await cursor.fetchall()
    assert len(rows) == 3
    for row in rows:
        assert row == (
            config.EMBEDDING_MODEL,
            config.EMBEDDING_MODEL_REVISION or None,
            "embedded",
            config.vector_namespace(),
            config.EMBEDDING_DIM,
            config.embedding_query_prefix(),
            config.EMBEDDING_DOCUMENT_PREFIX,
            350,
        )
    state = await search_server.get_index_state(content_id=source_id, tenant="current-configuration")
    (asset,) = state.assets
    assert (asset.moment_count, asset.searchable, asset.stale) == (3, 3, 0)
    assert asset.vector_namespaces == [config.vector_namespace()]


async def test_a_batch_short_of_the_limit_finishes_the_run(conn, pooled_db, gateway):
    source_id = "c" * 64
    await _seed_chunks(conn, source_id, 3, tenant="short-batch")
    await pooled_db()

    report = await _reindex(tenant="short-batch", limit=500)

    assert report["status"] == "completed"
    assert _counts(report) == (3, 3, 0, 0)


async def test_a_batch_larger_than_one_gateway_request_is_split_and_committed_group_by_group(
    conn,
    pooled_db,
    gateway,
):
    source_id = "f" * 64
    await _seed_chunks(conn, source_id, reindex.MAX_BATCH_SIZE + 5, tenant="grouped")
    await pooled_db()

    report = await _reindex(tenant="grouped", limit=500)

    assert [len(batch) for batch in gateway] == [reindex.MAX_BATCH_SIZE, 5]
    assert report["processed"] == reindex.MAX_BATCH_SIZE + 5
    statuses = await _statuses(conn, "grouped")
    assert set(statuses.values()) == {(config.vector_namespace(), "embedded")}


async def test_a_row_the_gateway_cannot_embed_costs_only_itself(conn, pooled_db, monkeypatch):
    source_id = "g" * 64
    await _seed_chunks(conn, source_id, 3, tenant="partial-failure")
    await pooled_db()

    async def one_text_fails(texts, profile):
        return [
            RuntimeError("this text could not be embedded") if text.endswith("1") else vectors.constant()
            for text in texts
        ]

    monkeypatch.setattr(reindex, "generate_embeddings_batched", one_text_fails)

    report = await _reindex(tenant="partial-failure", limit=500)

    assert _counts(report) == (3, 2, 0, 1)
    assert report["status"] == "completed_with_errors"
    statuses = await _statuses(conn, "partial-failure")
    assert statuses["pts_0"] == statuses["pts_2"] == (config.vector_namespace(), "embedded")
    assert statuses["pts_1"] == (_OLD_NAMESPACE, "stale")


async def test_a_row_that_keeps_failing_never_stops_its_run_from_finishing(
    conn,
    pooled_db,
    monkeypatch,
):
    """With limit=1 the failing row is the whole of the first call, so a run that claimed it again on
    every call would never get past it."""
    source_id = "h" * 64
    await _seed_chunks(conn, source_id, 4, tenant="poison-row")
    await pooled_db()

    async def first_row_fails(texts, profile):
        return [RuntimeError("unembeddable") if text == "chunk 0" else vectors.constant() for text in texts]

    monkeypatch.setattr(reindex, "generate_embeddings_batched", first_row_fails)

    reports = [await _reindex(tenant="poison-row", limit=1) for _ in range(4)]

    assert len({report["run_id"] for report in reports}) == 1
    assert [report["status"] for report in reports] == [
        "running",
        "running",
        "running",
        "completed_with_errors",
    ]
    run = await _run(conn, reports[0]["run_id"])
    assert (run["processed_chunks"], run["failed_chunks"]) == (3, 1)
    assert (await _statuses(conn, "poison-row"))["pts_0"] == (_OLD_NAMESPACE, "stale")


async def test_a_later_run_retries_the_rows_an_earlier_run_could_not_embed(
    conn,
    pooled_db,
    monkeypatch,
):
    source_id = "i" * 64
    await _seed_chunks(conn, source_id, 3, tenant="retry-failures")
    await pooled_db()
    gateway_up = False

    async def fails_until_recovered(texts, profile):
        return [
            vectors.constant() if gateway_up or text != "chunk 1" else RuntimeError("unembeddable") for text in texts
        ]

    monkeypatch.setattr(reindex, "generate_embeddings_batched", fails_until_recovered)
    first = await _reindex(tenant="retry-failures")
    gateway_up = True
    second = await _reindex(tenant="retry-failures")

    assert first["status"] == "completed_with_errors"
    assert second["run_id"] != first["run_id"]
    assert (second["status"], _counts(second)) == ("completed", (1, 1, 0, 0))
    assert set((await _statuses(conn, "retry-failures")).values()) == {(config.vector_namespace(), "embedded")}


async def test_an_unexpected_error_keeps_the_committed_groups_and_a_later_run_retries_the_rest(
    conn,
    pooled_db,
    monkeypatch,
):
    """Gateway errors come back per text and are counted as failed; anything else ends the call. The
    groups committed before it are already counted on the run row, the group in flight is left stale
    behind the cursor, and the run then finishes with errors so that a new run picks those rows up."""
    source_id = "j" * 64
    await _seed_chunks(conn, source_id, reindex.MAX_BATCH_SIZE + 3, tenant="interrupted")
    await pooled_db()
    calls = 0

    async def second_group_breaks(texts, profile):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("connection lost")
        return [vectors.constant() for _ in texts]

    monkeypatch.setattr(reindex, "generate_embeddings_batched", second_group_breaks)

    with pytest.raises(RuntimeError, match="connection lost"):
        await _reindex(tenant="interrupted")

    cursor = await conn.execute("SELECT run_id FROM reindex_run WHERE tenant = 'interrupted'")
    (run_id,) = await cursor.fetchone()
    run = await _run(conn, run_id)
    assert (run["status"], run["processed_chunks"]) == ("running", reindex.MAX_BATCH_SIZE)

    resumed = await _reindex(tenant="interrupted")
    assert (resumed["run_id"], resumed["status"]) == (run_id, "completed_with_errors")
    assert _counts(resumed) == (0, 0, 0, 0)

    retried = await _reindex(tenant="interrupted")
    assert retried["run_id"] != run_id
    assert (retried["status"], _counts(retried)) == ("completed", (3, 3, 0, 0))


async def test_the_run_keeps_the_job_of_the_call_that_opened_it(conn, pooled_db, gateway):
    source_id = "k" * 64
    await _seed_chunks(conn, source_id, 3, tenant="run-job")
    await pooled_db()

    opened = await _reindex(tenant="run-job", job_id="job-opener", limit=1)
    continued = await _reindex(tenant="run-job", job_id="job-other", limit=1)
    anonymous = await _reindex(tenant="run-job", limit=1)

    assert {opened["run_id"], continued["run_id"], anonymous["run_id"]} == {opened["run_id"]}
    assert [r["job_id"] for r in (opened, continued, anonymous)] == ["job-opener"] * 3
    run = await _run(conn, opened["run_id"])
    assert (run["job_id"], run["run_id"]) == ("job-opener", opened["run_id"])


async def test_every_call_records_its_own_job_and_counts_on_the_run_it_shared(
    conn,
    pooled_db,
    gateway,
):
    source_id = "m" * 64
    await _seed_chunks(conn, source_id, 3, tenant="call-jobs")
    await pooled_db()

    opened = await _reindex(tenant="call-jobs", job_id="job-opener", limit=2)
    continued = await _reindex(tenant="call-jobs", job_id="job-other", limit=2)
    anonymous = await _reindex(tenant="call-jobs", limit=2)

    run_id = opened["run_id"]
    assert (continued["run_id"], continued["job_id"]) == (run_id, "job-opener")
    assert anonymous["run_id"] != run_id
    assert await _calls(conn, "call-jobs") == [
        (run_id, "job-opener", 2, 2, 0, 0, "running", True),
        (run_id, "job-other", 1, 1, 0, 0, "completed", True),
        (anonymous["run_id"], None, 0, 0, 0, 0, "completed", True),
    ]


async def test_a_call_counts_the_rows_it_could_not_embed(conn, pooled_db, monkeypatch):
    source_id = "n" * 64
    await _seed_chunks(conn, source_id, 3, tenant="call-failures")
    await pooled_db()

    async def one_text_fails(texts, profile):
        return [RuntimeError("unembeddable") if text == "chunk 1" else vectors.constant() for text in texts]

    monkeypatch.setattr(reindex, "generate_embeddings_batched", one_text_fails)

    report = await _reindex(tenant="call-failures", job_id="job-failures")

    assert await _calls(conn, "call-failures") == [
        (report["run_id"], "job-failures", 3, 2, 0, 1, "completed_with_errors", True),
    ]


async def test_a_call_that_ends_early_keeps_the_counts_it_committed(conn, pooled_db, monkeypatch):
    source_id = "o" * 64
    await _seed_chunks(conn, source_id, reindex.MAX_BATCH_SIZE + 3, tenant="call-interrupted")
    await pooled_db()
    calls = 0

    async def second_group_breaks(texts, profile):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("connection lost")
        return [vectors.constant() for _ in texts]

    monkeypatch.setattr(reindex, "generate_embeddings_batched", second_group_breaks)

    with pytest.raises(RuntimeError, match="connection lost"):
        await _reindex(tenant="call-interrupted", job_id="job-interrupted")

    ((_, job_id, total, processed, skipped, failed, status, finished),) = await _calls(
        conn,
        "call-interrupted",
    )
    assert (job_id, total, processed, skipped, failed) == (
        "job-interrupted",
        reindex.MAX_BATCH_SIZE + 3,
        reindex.MAX_BATCH_SIZE,
        0,
        0,
    )
    assert (status, finished) == (None, False)


async def test_a_call_whose_record_cannot_be_written_claims_nothing(conn, pooled_db, gateway):
    source_id = "p" * 64
    await _seed_chunks(conn, source_id, 3, tenant="call-unrecorded")
    await pooled_db()
    opened = await _reindex(tenant="call-unrecorded", job_id="job-opener", limit=1)

    with pytest.raises(psycopg.errors.CheckViolation):
        await _reindex(tenant="call-unrecorded", job_id="j" * 257, limit=1)

    run = await _run(conn, opened["run_id"])
    assert (run["status"], run["total_chunks"], run["processed_chunks"]) == ("running", 1, 1)
    assert sorted(status for _, status in (await _statuses(conn, "call-unrecorded")).values()) == [
        "embedded",
        "stale",
        "stale",
    ]
    assert [call[1] for call in await _calls(conn, "call-unrecorded")] == ["job-opener"]


async def test_a_run_opened_without_a_job_records_none(conn, pooled_db, gateway):
    source_id = "l" * 64
    await _seed_chunks(conn, source_id, 1, tenant="run-no-job")
    await pooled_db()

    report = await _reindex(tenant="run-no-job")

    assert report["job_id"] is None
    assert (await _run(conn, report["run_id"]))["job_id"] is None


async def test_reembedding_leaves_the_pipeline_version_untouched(conn, pooled_db, gateway):
    """index_version records which revision of the fusion pipeline produced a row's fused_text;
    re-embedding does not rerun fusion, so it must not change."""
    source_id = "e" * 64
    await _seed_chunks(conn, source_id, 2, tenant="pipeline-version", index_version=3)
    await pooled_db()

    await _reindex(tenant="pipeline-version")

    cursor = await conn.execute("SELECT index_version FROM fusion_chunk WHERE tenant = 'pipeline-version'")
    assert [row[0] for row in await cursor.fetchall()] == [3, 3]
