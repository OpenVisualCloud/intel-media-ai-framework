# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Hard deletion of one asset's index rows within one tenant, or of every row a tenant's index holds,
recorded in deletion_record.

Everything runs in one transaction on the caller's connection, the audit row included, so a deletion
either happens completely and is recorded, or does not happen. The asset row is locked first: a moment
being written for the same asset holds that lock through its own transaction (ingest_chunk upserts the
asset before anything else), so the two never interleave. A moment committed after the deletion
writes the asset again, as any later index_chunk call would.

Tables are cleared child first, one statement each, because a cascade does not report what it removed
and the record has to. With a source_type, only that kind of moment goes, with the rows beneath it and
the asset's artifacts nothing left references; the asset row stays, and so does its classification.
Media bytes are never touched: they belong to the media-processing workspace.

Clearing a tenant removes the same tables in the same order for every asset at once. It takes the
tenant's reindex lock first, so a run cannot open half-way through, locks every asset row, and marks
a running reindex run superseded after the moments are gone, the order a reindex write takes its
own locks in. The records of what the tenant's index did (indexing, reindex, deletion, search and
read records) and its selected embedding model are kept.
"""

import json

_LOCK_ASSET_SQL = """
SELECT 1 FROM source_asset WHERE tenant = %(tenant)s AND source_id = %(source_id)s FOR UPDATE;
"""

_EXISTS_IN_OTHER_TENANT_SQL = """
SELECT EXISTS (SELECT 1 FROM source_asset WHERE source_id = %(source_id)s AND tenant <> %(tenant)s);
"""

_TARGET_MOMENTS = """
SELECT chunk_id FROM fusion_chunk
WHERE tenant = %(tenant)s AND source_id = %(source_id)s
  AND (%(source_type)s::text IS NULL OR source_type = %(source_type)s)
"""

# A whole-asset deletion also takes any detection found on one of the asset's images, which the
# artifact cascade would otherwise remove uncounted.
_DELETE_DETECTIONS_SQL = f"""
DELETE FROM detection d
WHERE d.tenant = %(tenant)s
  AND (d.chunk_id IN ({_TARGET_MOMENTS})
       OR (%(source_type)s::text IS NULL AND d.frame_artifact_id IN (
           SELECT artifact_id FROM artifact WHERE tenant = %(tenant)s AND source_id = %(source_id)s)));
"""

_DELETE_OBSERVATIONS_SQL = f"""
DELETE FROM text_observation
WHERE tenant = %(tenant)s AND source_id = %(source_id)s
  AND (%(source_type)s::text IS NULL OR chunk_id IN ({_TARGET_MOMENTS}));
"""

_DELETE_EVENTS_SQL = f"""
DELETE FROM video_event
WHERE tenant = %(tenant)s AND source_id = %(source_id)s
  AND (%(source_type)s::text IS NULL OR chunk_id IN ({_TARGET_MOMENTS}));
"""

_DELETE_MOMENTS_SQL = """
DELETE FROM fusion_chunk
WHERE tenant = %(tenant)s AND source_id = %(source_id)s
  AND (%(source_type)s::text IS NULL OR source_type = %(source_type)s);
"""

# Run after the moments and the rows beneath them are gone, so "referenced" means referenced by
# something that remains.
_DELETE_ARTIFACTS_SQL = """
DELETE FROM artifact a
WHERE a.tenant = %(tenant)s AND a.source_id = %(source_id)s
  AND (%(source_type)s::text IS NULL OR (
      NOT EXISTS (
          SELECT 1 FROM fusion_chunk fc
          WHERE fc.tenant = a.tenant AND fc.source_id = a.source_id
            AND fc.artifact_refs @> jsonb_build_array(jsonb_build_object('artifact_id', a.artifact_id)))
      AND NOT EXISTS (
          SELECT 1 FROM text_observation o WHERE o.tenant = a.tenant AND o.artifact_id = a.artifact_id)
      AND NOT EXISTS (
          SELECT 1 FROM detection d WHERE d.tenant = a.tenant AND d.frame_artifact_id = a.artifact_id)
      AND NOT EXISTS (
          SELECT 1 FROM detection d WHERE d.tenant = a.tenant AND d.crop_artifact_id = a.artifact_id)
      AND NOT EXISTS (
          SELECT 1 FROM video_event e
          WHERE e.tenant = a.tenant AND e.thumbnail_artifact_id = a.artifact_id)));
"""

_DELETE_ASSET_SQL = """
DELETE FROM source_asset
WHERE tenant = %(tenant)s AND source_id = %(source_id)s AND %(source_type)s::text IS NULL;
"""

_INSERT_RECORD_SQL = """
INSERT INTO deletion_record
    (tenant, scope, source_id, source_type, job_id, deleted, exists_in_other_tenant)
VALUES (%(tenant)s, %(scope)s, %(source_id)s, %(source_type)s, %(job_id)s, %(deleted)s,
        %(exists_in_other_tenant)s)
RETURNING record_id;
"""

# Child first: each table is cleared before anything it references.
_DELETIONS = (
    ("detection", _DELETE_DETECTIONS_SQL),
    ("text_observation", _DELETE_OBSERVATIONS_SQL),
    ("video_event", _DELETE_EVENTS_SQL),
    ("fusion_chunk", _DELETE_MOMENTS_SQL),
    ("artifact", _DELETE_ARTIFACTS_SQL),
    ("source_asset", _DELETE_ASSET_SQL),
)

DELETED_TABLES: tuple[str, ...] = tuple(table for table, _ in _DELETIONS)


async def delete_content(
    conn,
    tenant: str,
    source_id: str,
    source_type: str | None = None,
    job_id: str | None = None,
) -> dict:
    """Delete one asset's index rows, or only its moments of one source_type, and record the
    deletion. Returns the record's id and the rows removed per table; an asset with nothing left to
    remove returns zeros and is recorded all the same."""
    params = {"tenant": tenant, "source_id": source_id, "source_type": source_type}
    deleted = dict.fromkeys(DELETED_TABLES, 0)
    exists_in_other_tenant = None
    try:
        async with conn.cursor() as cur:
            await cur.execute(_LOCK_ASSET_SQL, params)
            if await cur.fetchone() is None:
                await cur.execute(_EXISTS_IN_OTHER_TENANT_SQL, params)
                (exists_in_other_tenant,) = await cur.fetchone()
            else:
                for table, sql in _DELETIONS:
                    await cur.execute(sql, params)
                    deleted[table] = cur.rowcount
            await cur.execute(
                _INSERT_RECORD_SQL,
                {
                    **params,
                    "scope": "asset",
                    "job_id": job_id,
                    "deleted": json.dumps(deleted),
                    "exists_in_other_tenant": exists_in_other_tenant,
                },
            )
            (record_id,) = await cur.fetchone()
        await conn.commit()
    except BaseException:
        await conn.rollback()
        raise
    return {"record_id": str(record_id), "deleted": deleted}


_LOCK_REINDEX_SQL = "SELECT pg_advisory_xact_lock(hashtext('reindex_run'), hashtext(%(tenant)s));"

_LOCK_TENANT_ASSETS_SQL = "SELECT 1 FROM source_asset WHERE tenant = %(tenant)s FOR UPDATE;"

# Child first, as for one asset. The asset rows go last, so nothing is left referencing them.
_TENANT_DELETIONS = tuple((table, f"DELETE FROM {table} WHERE tenant = %(tenant)s;") for table in DELETED_TABLES)

_SUPERSEDE_RUNNING_REINDEX_SQL = """
UPDATE reindex_run SET status = 'superseded', updated_at = NOW()
WHERE tenant = %(tenant)s AND status = 'running';
"""


async def clear_tenant(conn, tenant: str, job_id: str | None = None) -> dict:
    """Delete every index row the tenant holds and record the deletion. Returns the record's id, the
    rows removed per table and whether a running reindex run was superseded; an empty tenant returns
    zeros and is recorded all the same."""
    params = {"tenant": tenant}
    deleted = dict.fromkeys(DELETED_TABLES, 0)
    try:
        async with conn.cursor() as cur:
            await cur.execute(_LOCK_REINDEX_SQL, params)
            await cur.execute(_LOCK_TENANT_ASSETS_SQL, params)
            for table, sql in _TENANT_DELETIONS:
                await cur.execute(sql, params)
                deleted[table] = cur.rowcount
            await cur.execute(_SUPERSEDE_RUNNING_REINDEX_SQL, params)
            reindex_superseded = cur.rowcount > 0
            await cur.execute(
                _INSERT_RECORD_SQL,
                {
                    **params,
                    "scope": "tenant",
                    "source_id": None,
                    "source_type": None,
                    "job_id": job_id,
                    "deleted": json.dumps(deleted),
                    "exists_in_other_tenant": None,
                },
            )
            (record_id,) = await cur.fetchone()
        await conn.commit()
    except BaseException:
        await conn.rollback()
        raise
    return {
        "record_id": str(record_id),
        "deleted": deleted,
        "reindex_superseded": reindex_superseded,
    }
