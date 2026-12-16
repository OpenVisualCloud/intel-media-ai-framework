# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Operator-run purge of search traces older than SEARCH_TRACE_RETENTION_DAYS, across every tenant.

    python -m search.purge_traces [--dry-run]

Nothing schedules it, and with no retention period configured it refuses and deletes nothing. Rows
are deleted oldest first in committed batches, so no single statement holds locks for long or runs
into the statement timeout, and an interrupted purge keeps what it already deleted and can be rerun.
Only search_trace is purged: read audits, indexing records and deletion records are kept as history.
"""

import argparse
import asyncio
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import cast

import psycopg

from . import config, db

BATCH_SIZE = 5000
_NOT_CONFIGURED = "SEARCH_TRACE_RETENTION_DAYS is not set, so no retention period is decided; nothing was purged"


class RetentionNotConfigured(Exception):
    pass


@dataclass(frozen=True)
class PurgeReport:
    cutoff: datetime
    retention_days: int
    traces: int
    dry_run: bool


async def purge(
    conn: psycopg.AsyncConnection,
    *,
    retention_days: int | None,
    dry_run: bool = False,
    batch_size: int = BATCH_SIZE,
) -> PurgeReport:
    if retention_days is None:
        raise RetentionNotConfigured(_NOT_CONFIGURED)
    async with conn.cursor() as cur:
        await cur.execute("SELECT now() - make_interval(days => %s)", (retention_days,))
        (cutoff,) = cast(tuple[datetime], await cur.fetchone())
        await conn.commit()

        if dry_run:
            await cur.execute("SELECT count(*) FROM search_trace WHERE created_at < %s", (cutoff,))
            (traces,) = cast(tuple[int], await cur.fetchone())
            await conn.commit()
            return PurgeReport(cutoff, retention_days, traces, dry_run=True)

        traces = 0
        while True:
            await cur.execute(
                "DELETE FROM search_trace WHERE trace_id IN ("
                " SELECT trace_id FROM search_trace WHERE created_at < %s"
                " ORDER BY created_at LIMIT %s)",
                (cutoff, batch_size),
            )
            deleted = cur.rowcount
            await conn.commit()
            traces += deleted
            if deleted < batch_size:
                return PurgeReport(cutoff, retention_days, traces, dry_run=False)


async def _run(dry_run: bool) -> PurgeReport:
    async with await psycopg.AsyncConnection.connect(config.pg_dsn()) as conn:
        await db.configure_connection(conn)
        return await purge(conn, retention_days=config.SEARCH_TRACE_RETENTION_DAYS, dry_run=dry_run)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m search.purge_traces",
        description="Delete search traces older than SEARCH_TRACE_RETENTION_DAYS, across tenants.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="report how many traces would be deleted, delete none",
    )
    args = parser.parse_args(argv)
    if config.SEARCH_TRACE_RETENTION_DAYS is None:
        print(_NOT_CONFIGURED, file=sys.stderr)
        return 2
    report = asyncio.run(_run(args.dry_run))
    verb = "would delete" if report.dry_run else "deleted"
    print(
        f"search traces older than {report.cutoff.isoformat()} ({report.retention_days} days): {verb} {report.traces}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
