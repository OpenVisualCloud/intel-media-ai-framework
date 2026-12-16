# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Re-embedding of a tenant's moments onto its current vector namespace, tracked in
reindex_run.

A vector is comparable only with others in its namespace (model@revision@dim), and search reads only
the tenant's current one, so every row outside it, or never embedded, is a candidate. Reads and writes
fusion_chunk, the table index_chunk owns, and embeds through .embeddings, the same in-process call
path index_chunk and search use. Every statement is scoped to one tenant.

Runs synchronously (no background worker or queue in this stack). A tenant has at most one running
run. The call that opens it marks every candidate row stale in one pass; every call then advances
the run's cursor, claiming one gateway-sized group of stale rows past it at a time, so concurrent
calls share the run without claiming a row twice, and a row that cannot be embedded stays stale
behind the cursor instead of being claimed again by each later call. The run finishes once nothing
stale remains past its cursor; a later call opens a new run, which retries what is still stale.

Each group is embedded with no connection checked out. This is the longest-running operation in the
server, and holding a connection across its gateway calls would occupy one concurrent searches need.
A row is rewritten only while it still holds the text that was embedded: index_chunk may replace the
moment and delete_content may remove it in the meantime, and either leaves it skipped.

Every call also leaves its own reindex_call row with the caller's job and the call's own counts,
since a run keeps only the job of the call that opened it.
"""

from . import db
from .embeddings import MAX_BATCH_SIZE, generate_embeddings_batched
from .profiles import EmbeddingProfile

# Serialises opening a run per tenant: without it, two first calls would both find no running run.
_LOCK_TENANT_SQL = "SELECT pg_advisory_xact_lock(hashtext('reindex_run'), hashtext(%(tenant)s));"

_RUNNING_RUN_SQL = """
SELECT run_id, target_namespace FROM reindex_run
WHERE tenant = %(tenant)s AND status = 'running';
"""

# Runs once per run, not once per call: the predicate cannot use a partial index and scans the
# tenant's rows. Touching updated_at on rows already stale also invalidates any write a superseded
# run still has in flight for them.
_MARK_STALE_SQL = """
UPDATE fusion_chunk
SET embed_status = 'stale', updated_at = NOW()
WHERE tenant = %(tenant)s
  AND (vector_namespace IS DISTINCT FROM %(namespace)s OR embed_status <> 'embedded');
"""

_SUPERSEDE_RUN_SQL = """
UPDATE reindex_run SET status = 'superseded', updated_at = NOW() WHERE run_id = %(run_id)s;
"""

_CREATE_RUN_SQL = """
INSERT INTO reindex_run (tenant, job_id, target_namespace)
VALUES (%(tenant)s, %(job_id)s, %(namespace)s)
RETURNING run_id;
"""

_OPEN_CALL_SQL = """
INSERT INTO reindex_call (tenant, run_id, job_id)
VALUES (%(tenant)s, %(run_id)s, %(job_id)s)
RETURNING call_id;
"""

_LOCK_RUN_SQL = """
SELECT cursor_chunk_id FROM reindex_run
WHERE run_id = %(run_id)s AND status = 'running'
FOR UPDATE;
"""

_SELECT_CLAIM_SQL = """
SELECT chunk_id, fused_text, updated_at
FROM fusion_chunk
WHERE tenant = %(tenant)s AND embed_status = 'stale' AND chunk_id > %(cursor)s
ORDER BY chunk_id
LIMIT %(limit)s;
"""

_ADVANCE_CURSOR_SQL = """
UPDATE reindex_run
SET cursor_chunk_id = %(cursor)s, total_chunks = total_chunks + %(claimed)s, updated_at = NOW()
WHERE run_id = %(run_id)s;
"""

_COUNT_CLAIMED_SQL = """
UPDATE reindex_call SET total_chunks = total_chunks + %(claimed)s WHERE call_id = %(call_id)s;
"""

# index_version is left untouched: it records which revision of the fusion pipeline produced the
# row's fused_text, and re-embedding does not rerun that pipeline.
_UPDATE_CHUNK_SQL = """
UPDATE fusion_chunk
SET embedding = %(embedding)s, vector_namespace = %(vector_namespace)s,
    embed_model = %(embed_model)s, embed_model_revision = %(embed_model_revision)s,
    embed_dim = %(embed_dim)s, embed_query_prefix = %(embed_query_prefix)s,
    embed_document_prefix = %(embed_document_prefix)s,
    embed_max_input_words = %(embed_max_input_words)s, embed_status = 'embedded', updated_at = NOW()
WHERE tenant = %(tenant)s AND chunk_id = %(chunk_id)s
  AND embed_status = 'stale' AND updated_at = %(claimed_at)s;
"""

_COUNT_SQL = {
    outcome: f"""
UPDATE reindex_run SET {outcome}_chunks = {outcome}_chunks + 1, updated_at = NOW()
WHERE run_id = %(run_id)s;
"""
    for outcome in ("processed", "skipped", "failed")
}

_COUNT_CALL_SQL = {
    outcome: f"""
UPDATE reindex_call SET {outcome}_chunks = {outcome}_chunks + 1 WHERE call_id = %(call_id)s;
"""
    for outcome in ("processed", "skipped", "failed")
}

# A run stays running while stale rows remain past its cursor. Once it has finished, the last of its
# concurrent calls to end settles which way: rows another call still had in flight are stale when the
# first one ends, so an earlier verdict of errors is revisited. A superseded run stays superseded.
_FINISH_SQL = """
UPDATE reindex_run r
SET status = CASE
        WHEN r.status = 'running' AND EXISTS (
            SELECT 1 FROM fusion_chunk c
            WHERE c.tenant = r.tenant AND c.embed_status = 'stale' AND c.chunk_id > r.cursor_chunk_id
        ) THEN 'running'
        WHEN r.failed_chunks > 0 OR EXISTS (
            SELECT 1 FROM fusion_chunk c WHERE c.tenant = r.tenant AND c.embed_status = 'stale'
        ) THEN 'completed_with_errors'
        ELSE 'completed'
    END,
    updated_at = NOW()
WHERE r.run_id = %(run_id)s AND r.status <> 'superseded'
RETURNING status;
"""

_GET_RUN_SQL = "SELECT run_id, job_id, status FROM reindex_run WHERE run_id = %(run_id)s;"

_FINISH_CALL_SQL = """
UPDATE reindex_call SET status = %(status)s, finished_at = NOW() WHERE call_id = %(call_id)s;
"""


async def _open_or_resume_run(
    conn,
    tenant: str,
    namespace: str,
    job_id: str | None,
) -> tuple[int, int]:
    """The run this call advances and the call's own record, committed together, so a call whose
    record cannot be written neither opens a run nor claims anything. Marking runs before the
    superseded run is touched, so this transaction never holds a run row while waiting on a moment
    that a call of that run has locked and is about to count on it."""
    async with conn.cursor() as cur:
        await cur.execute(_LOCK_TENANT_SQL, {"tenant": tenant})
        await cur.execute(_RUNNING_RUN_SQL, {"tenant": tenant})
        running = await cur.fetchone()
        if running is not None and running[1] == namespace:
            run_id = running[0]
        else:
            await cur.execute(_MARK_STALE_SQL, {"tenant": tenant, "namespace": namespace})
            if running is not None:
                await cur.execute(_SUPERSEDE_RUN_SQL, {"run_id": running[0]})
            await cur.execute(
                _CREATE_RUN_SQL,
                {"tenant": tenant, "job_id": job_id, "namespace": namespace},
            )
            run_id = (await cur.fetchone())[0]
        await cur.execute(_OPEN_CALL_SQL, {"tenant": tenant, "run_id": run_id, "job_id": job_id})
        call_id = (await cur.fetchone())[0]
    await conn.commit()
    return run_id, call_id


async def _claim(conn, run_id: int, call_id: int, tenant: str, limit: int) -> list[dict]:
    """The next stale rows past the run's cursor, with the cursor moved past them in the same
    transaction. Empty once the run has finished or been superseded."""
    async with conn.cursor() as cur:
        await cur.execute(_LOCK_RUN_SQL, {"run_id": run_id})
        locked = await cur.fetchone()
        if locked is None:
            await conn.commit()
            return []
        await cur.execute(_SELECT_CLAIM_SQL, {"tenant": tenant, "cursor": locked[0], "limit": limit})
        columns = [c.name for c in cur.description]
        rows = [dict(zip(columns, row)) for row in await cur.fetchall()]
        if rows:
            await cur.execute(
                _ADVANCE_CURSOR_SQL,
                {
                    "run_id": run_id,
                    "cursor": rows[-1]["chunk_id"],
                    "claimed": len(rows),
                },
            )
            await cur.execute(_COUNT_CLAIMED_SQL, {"call_id": call_id, "claimed": len(rows)})
    await conn.commit()
    return rows


async def _count(conn, run_id: int, call_id: int, outcome: str) -> None:
    async with conn.cursor() as cur:
        await cur.execute(_COUNT_SQL[outcome], {"run_id": run_id})
        await cur.execute(_COUNT_CALL_SQL[outcome], {"call_id": call_id})
    await conn.commit()


async def _write(conn, run_id: int, call_id: int, params: dict) -> str:
    """One moment per transaction, counted on the run and the call in the same transaction, so a
    write that fails discards neither the rows already written beside it nor the counts of them."""
    try:
        async with conn.cursor() as cur:
            await cur.execute(_UPDATE_CHUNK_SQL, params)
            outcome = "processed" if cur.rowcount == 1 else "skipped"
            await cur.execute(_COUNT_SQL[outcome], {"run_id": run_id})
            await cur.execute(_COUNT_CALL_SQL[outcome], {"call_id": call_id})
        await conn.commit()
        return outcome
    except Exception:  # pylint: disable=broad-exception-caught  # one row's failure is counted, not raised
        await conn.rollback()
        await _count(conn, run_id, call_id, "failed")
        return "failed"


async def queue_reindex(
    tenant: str,
    profile: EmbeddingProfile,
    job_id: str | None = None,
    limit: int = 500,
) -> dict:
    """Advance the tenant's re-embedding run by up to limit rows, opening one if none is running for
    the namespace of profile, the tenant's embedding profile. Returns the run's id, the job that
    opened it and its status after this call, with this call's own counts; "running" means stale
    rows remain and another call continues.
    """
    namespace = profile.namespace
    configuration = profile.configuration()
    async with db.acquire() as conn:
        run_id, call_id = await _open_or_resume_run(conn, tenant, namespace, job_id)

    counts = {"total": 0, "processed": 0, "skipped": 0, "failed": 0}
    while counts["total"] < limit:
        async with db.acquire() as conn:
            group = await _claim(
                conn,
                run_id,
                call_id,
                tenant,
                min(MAX_BATCH_SIZE, limit - counts["total"]),
            )
        if not group:
            break
        counts["total"] += len(group)

        embeddings = await generate_embeddings_batched([row["fused_text"] for row in group], profile)
        async with db.acquire() as conn:
            for row, embedding in zip(group, embeddings):
                # generate_embeddings_batched reports a text it could not embed as that text's own
                # exception rather than raising, so one unembeddable row costs only itself.
                if isinstance(embedding, Exception):
                    await _count(conn, run_id, call_id, "failed")
                    outcome = "failed"
                else:
                    outcome = await _write(
                        conn,
                        run_id,
                        call_id,
                        {
                            **configuration,
                            "tenant": tenant,
                            "chunk_id": row["chunk_id"],
                            "claimed_at": row["updated_at"],
                            "embedding": embedding,
                        },
                    )
                counts[outcome] += 1

    async with db.acquire() as conn:
        async with conn.cursor() as cur:
            await cur.execute(_FINISH_SQL, {"run_id": run_id})
            await cur.execute(_GET_RUN_SQL, {"run_id": run_id})
            row = await cur.fetchone()
            if row is None or cur.description is None:
                raise RuntimeError(f"reindex run {run_id} is missing after it was finished")
            run = dict(zip([c.name for c in cur.description], row))
            await cur.execute(_FINISH_CALL_SQL, {"call_id": call_id, "status": run["status"]})
        await conn.commit()
    return {**run, **counts}
