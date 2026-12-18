# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The job table: creating, claiming, progressing and finishing curation jobs.

Every write a worker makes is conditioned on it still holding the job's lease, so a worker that
stalled past its lease and was replaced cannot overwrite the progress of the one that took over.
"""

import hashlib
import logging
import uuid
from pathlib import Path
from typing import Any, LiteralString, cast

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from .pipeline import UnitReport

logger = logging.getLogger(__name__)

JobRow = dict[str, Any]

ACTIVE = ("queued", "running")
TERMINAL = ("succeeded", "partial", "failed", "cancelled")
SCHEMA_PATH = Path(__file__).resolve().parents[2] / "sql" / "schema.sql"
_SCHEMA_LOCK_ID = 0x6375726174696F6E  # "curation"


class SchemaMismatch(Exception):
    pass


class LeaseLost(Exception):
    """Another worker took this job over; this one must stop working on it."""


def new_job_id() -> str:
    return f"cur_{uuid.uuid4().hex}"


async def apply_schema(conn: psycopg.AsyncConnection, path: Path = SCHEMA_PATH) -> str:
    """Apply the baseline to a database without it, or confirm the recorded one. Returns what
    happened: "applied" or "unchanged"."""
    text = path.read_text(encoding="utf-8")
    checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()
    async with conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock(%s)", (_SCHEMA_LOCK_ID,))
        cursor = await conn.execute("SELECT to_regclass('curation.schema_baseline') IS NOT NULL")
        flag = await cursor.fetchone()
        if flag and flag[0]:
            cursor = await conn.execute("SELECT checksum FROM curation.schema_baseline")
            recorded = [row[0] for row in await cursor.fetchall()]
            if recorded == [checksum]:
                return "unchanged"
            raise SchemaMismatch(
                f"the curation schema was created from {recorded or 'an unrecorded baseline'}, not "
                f"{checksum}; drop the curation schema so it is recreated"
            )
        # schema.sql ships with the package and is never built from input.
        await conn.execute(cast(LiteralString, text))
        await conn.execute("INSERT INTO curation.schema_baseline (checksum) VALUES (%s)", (checksum,))
    return "applied"


class JobStore:
    def __init__(self, pool: AsyncConnectionPool[Any], max_recorded_errors: int):
        self._pool = pool
        self._max_errors = max_recorded_errors

    # One argument per column of the request.
    async def create(  # pylint: disable=too-many-arguments
        self, *, tenant: str, classification: str, source_uri: str, source_sha256: str, plan: dict, plan_hash: str
    ) -> tuple[JobRow, bool]:
        """Queue a job, or return the active job already doing the same work. The second value is
        True when an existing job was returned."""
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            for _ in range(3):
                await cursor.execute(
                    """
                    INSERT INTO curation.job (job_id, tenant, classification, source_uri,
                                              source_sha256, plan, plan_hash, status)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, 'queued')
                    ON CONFLICT (tenant, source_sha256, plan_hash, classification)
                        WHERE status IN ('queued', 'running')
                    DO NOTHING
                    RETURNING *
                    """,
                    (new_job_id(), tenant, classification, source_uri, source_sha256, Jsonb(plan), plan_hash),
                )
                created = await cursor.fetchone()
                if created is not None:
                    return created, False
                await cursor.execute(
                    """
                    SELECT * FROM curation.job
                    WHERE tenant = %s AND source_sha256 = %s AND plan_hash = %s
                      AND classification = %s AND status IN ('queued', 'running')
                    """,
                    (tenant, source_sha256, plan_hash, classification),
                )
                existing = await cursor.fetchone()
                if existing is not None:
                    return existing, True
            raise RuntimeError("could not create the job or find the active one it conflicted with")

    async def get(self, job_id: str) -> JobRow | None:
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            await cursor.execute("SELECT * FROM curation.job WHERE job_id = %s", (job_id,))
            return await cursor.fetchone()

    async def cancel(self, job_id: str) -> JobRow | None:
        """Cancel a queued job at once; ask a running one to stop at its next unit."""
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            await cursor.execute(
                """
                UPDATE curation.job SET
                    status = CASE WHEN status = 'queued' THEN 'cancelled' ELSE status END,
                    finished_at = CASE WHEN status = 'queued' THEN NOW() ELSE finished_at END,
                    cancel_requested = CASE WHEN status = 'running' THEN TRUE
                                            ELSE cancel_requested END,
                    updated_at = NOW()
                WHERE job_id = %s
                RETURNING *
                """,
                (job_id,),
            )
            return await cursor.fetchone()

    async def claim(self, owner: str, lease_s: float) -> JobRow | None:
        """Take the oldest queued job, or a running one whose lease lapsed."""
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            await cursor.execute(
                """
                UPDATE curation.job SET
                    status = 'running', lease_owner = %s,
                    lease_until = NOW() + make_interval(secs => %s),
                    started_at = COALESCE(started_at, NOW()), updated_at = NOW()
                WHERE job_id = (
                    SELECT job_id FROM curation.job
                    WHERE status = 'queued' OR (status = 'running' AND lease_until < NOW())
                    ORDER BY created_at
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1
                )
                RETURNING *
                """,
                (owner, lease_s),
            )
            return await cursor.fetchone()

    async def _update(self, job_id: str, owner: str, assignments: LiteralString, params: tuple) -> JobRow:
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            await cursor.execute(
                f"UPDATE curation.job SET {assignments}, updated_at = NOW() "
                "WHERE job_id = %s AND lease_owner = %s AND status = 'running' RETURNING *",
                (*params, job_id, owner),
            )
            row = await cursor.fetchone()
        if row is None:
            raise LeaseLost(job_id)
        return row

    async def renew(self, job_id: str, owner: str, lease_s: float) -> JobRow:
        return await self._update(job_id, owner, "lease_until = NOW() + make_interval(secs => %s)", (lease_s,))

    async def describe_source(self, job_id: str, owner: str, content_id: str, duration_ns: int | None) -> None:
        await self._update(job_id, owner, "content_id = %s, duration_ns = %s", (content_id, duration_ns))

    async def set_total(self, job_id: str, owner: str, stage: str, total: int) -> None:
        await self._update(
            job_id,
            owner,
            "totals = totals || jsonb_build_object(%s::text, %s::int)",
            (stage, total),
        )

    def _report_assignments(self) -> LiteralString:
        return (
            "indexed = indexed + %s, skipped = skipped + %s, failed = failed + %s, "
            "errors = errors || " + _capped("errors") + ", "
            "error_count = error_count + %s, "
            "error_kinds = " + _MERGED_KINDS + ", "
            "warnings = warnings || " + _capped("warnings", new_only=True)
        )

    def _report_params(self, report: UnitReport) -> tuple:
        return (
            report.indexed,
            report.skipped,
            report.failed,
            Jsonb(report.errors),
            self._max_errors,
            len(report.errors),
            Jsonb(report.kinds()),
            Jsonb(report.warnings),
            self._max_errors,
        )

    async def finish_unit(self, job_id: str, owner: str, unit: str, report: UnitReport) -> None:
        await self._update(
            job_id,
            owner,
            "completed_units = array_append(completed_units, %s), " + self._report_assignments(),
            (unit, *self._report_params(report)),
        )

    async def note(self, job_id: str, owner: str, report: UnitReport) -> None:
        await self._update(job_id, owner, self._report_assignments(), self._report_params(report))

    async def finish(self, job_id: str, owner: str, status: str, fatal_error: dict | None = None) -> JobRow:
        if status not in TERMINAL:
            raise ValueError(f"{status!r} is not a terminal status")
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            await cursor.execute(
                """
                UPDATE curation.job SET status = %s, fatal_error = %s, finished_at = NOW(),
                    lease_owner = NULL, lease_until = NULL, updated_at = NOW()
                WHERE job_id = %s AND lease_owner = %s AND status = 'running'
                RETURNING *
                """,
                (status, Jsonb(fatal_error) if fatal_error else None, job_id, owner),
            )
            row = await cursor.fetchone()
        if row is None:
            raise LeaseLost(job_id)
        return row


_MERGED_KINDS: LiteralString = (
    "(SELECT COALESCE(jsonb_object_agg(kind, total), '{}'::jsonb) FROM ("
    "SELECT kind, SUM(count)::int AS total FROM ("
    "SELECT key AS kind, value::int AS count FROM jsonb_each_text(error_kinds) "
    "UNION ALL SELECT key, value::int FROM jsonb_each_text(%s::jsonb)"
    ") AS parts GROUP BY kind) AS merged)"
)


def _capped(column: LiteralString, *, new_only: bool = False) -> LiteralString:
    """Append the elements of a JSON array parameter while the column holds fewer than the cap; with new_only,
    only those it does not hold yet (a job resumed after a restart reports its job-level warnings again)."""
    unheld: LiteralString = f" AND NOT {column} @> jsonb_build_array(item)" if new_only else ""
    return (
        "(SELECT COALESCE(jsonb_agg(item ORDER BY position), '[]'::jsonb) "
        "FROM jsonb_array_elements(%s::jsonb) WITH ORDINALITY AS added(item, position) "
        f"WHERE position <= %s - jsonb_array_length({column}){unheld})"
    )


def final_status(row: JobRow, *, fatal: bool, cancelled: bool) -> str:
    if cancelled:
        return "cancelled"
    troubled = row["failed"] > 0 or row["error_count"] > 0
    if fatal or row["indexed"] == 0:
        return "failed"
    return "partial" if troubled else "succeeded"


class StoredJob:
    """A claimed job as the pipeline sees it."""

    def __init__(self, store: JobStore, row: JobRow, owner: str):
        self._store = store
        self._owner = owner
        self.job_id: str = row["job_id"]
        self.tenant: str = row["tenant"]
        self.classification: str = row["classification"]
        self._done = set(row["completed_units"])
        self._cancel = bool(row["cancel_requested"])

    def is_done(self, unit: str) -> bool:
        return unit in self._done

    def observe(self, row: JobRow) -> None:
        self._cancel = self._cancel or bool(row["cancel_requested"])

    async def cancelled(self) -> bool:
        if not self._cancel:
            row = await self._store.get(self.job_id)
            self._cancel = bool(row and row["cancel_requested"])
        return self._cancel

    async def describe_source(self, content_id: str, duration_ns: int | None) -> None:
        await self._store.describe_source(self.job_id, self._owner, content_id, duration_ns)

    async def set_total(self, stage: str, total: int) -> None:
        await self._store.set_total(self.job_id, self._owner, stage, total)

    async def finish_unit(self, unit: str, report: UnitReport) -> None:
        await self._store.finish_unit(self.job_id, self._owner, unit, report)
        self._done.add(unit)

    async def note(self, report: UnitReport) -> None:
        await self._store.note(self.job_id, self._owner, report)


def public_view(row: JobRow) -> dict[str, Any]:
    """A job as the get_curation_job tool reports it."""
    completed = row["completed_units"]
    progress = {
        stage: {"done": sum(1 for unit in completed if unit.startswith(f"{stage}:")), "total": total}
        for stage, total in (row["totals"] or {}).items()
    }
    return {
        "job_id": row["job_id"],
        "status": row["status"],
        "cancel_requested": row["cancel_requested"],
        "tenant": row["tenant"],
        "classification": row["classification"],
        "source_uri": row["source_uri"],
        "content_id": row["content_id"],
        "duration_ns": row["duration_ns"],
        "plan": row["plan"],
        "progress": progress,
        "counts": {"indexed": row["indexed"], "skipped": row["skipped"], "failed": row["failed"]},
        "error_count": row["error_count"],
        "error_kinds": row["error_kinds"],
        "errors": row["errors"],
        "warnings": row["warnings"],
        "fatal_error": row["fatal_error"],
        "created_at": _iso(row["created_at"]),
        "started_at": _iso(row["started_at"]),
        "finished_at": _iso(row["finished_at"]),
    }


def _iso(value) -> str | None:
    return value.isoformat() if value is not None else None
