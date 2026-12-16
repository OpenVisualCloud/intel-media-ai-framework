# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import logging
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import psycopg
from pgvector.psycopg import register_vector_async
from psycopg_pool import AsyncConnectionPool

from . import config

logger = logging.getLogger(__name__)

_VECTOR_COLUMN_TYPE_RE = re.compile(r"vector\((\d+)\)")

_DIMENSIONED_COLUMNS = (("fusion_chunk", "embedding"),)


class EmbeddingDimensionMismatch(Exception):
    """sql/schema.sql's VECTOR(N) is a literal, not derived from config.EMBEDDING_DIM - the two can
    drift apart. verify_embedding_dimension is the runtime check that catches it."""


async def configure_connection(conn: psycopg.AsyncConnection) -> None:
    """Prepare one new physical connection: register the vector type and set the session's statement
    and lock timeouts. SET takes no bind parameters, so the values go through set_config, and the
    transaction that opens is committed so the connection enters the pool idle."""
    await register_vector_async(conn)
    await conn.execute(
        "SELECT set_config('statement_timeout', %s, false), set_config('lock_timeout', %s, false)",
        (_milliseconds(config.PG_STATEMENT_TIMEOUT_S), _milliseconds(config.PG_LOCK_TIMEOUT_S)),
    )
    await conn.commit()


def _milliseconds(seconds: float) -> str:
    return str(round(seconds * 1000))


class SearchConnectionPool(AsyncConnectionPool):
    """This server's connection pool, the one construction both the server and its tests use.

    open=False: no connection opens at construction (module import happens before uvicorn's event
    loop exists); the ASGI application's lifespan (search_server) awaits pool.open()/pool.close().
    configure runs once per new physical connection, check_before_lending once per checkout.
    """

    def __init__(self, conninfo: str, min_size: int, max_size: int):
        super().__init__(
            conninfo=conninfo,
            min_size=min_size,
            max_size=max_size,
            configure=configure_connection,
            check=self.check_before_lending,
            open=False,
        )

    async def check_before_lending(self, conn: psycopg.AsyncConnection) -> None:
        """A Postgres restart ends every idle pooled connection without the pool knowing, so an
        unchecked pool would lend each one to a call that then fails.

        One failed check means the others idle beside it are likely dead too, and the pool backs off
        between consecutive failed checks of one checkout, so working through them one at a time
        outlasts the acquire timeout. A failure therefore sweeps the idle connections first, with the
        pool's own check(), and the caller's retry gets a new one. The pool reports a failed checkout
        check only at INFO, so it is logged here, where a restart becomes visible."""
        try:
            await self.check_connection(conn)
        except Exception as exc:
            logger.warning("discarding a pooled connection that failed its check: %s", exc)
            await self.check()
            raise


pool = SearchConnectionPool(config.pg_dsn(), config.PG_POOL_MIN_SIZE, config.PG_POOL_MAX_SIZE)


@asynccontextmanager
async def acquire(timeout: float | None = None) -> AsyncIterator[psycopg.AsyncConnection]:
    """The one seam every tool handler uses to reach Postgres. Delegates to
    AsyncConnectionPool.connection(), whose own `async with conn:` wrapping commits on clean exit and
    rolls back on an exception before the connection returns to the pool - so a handler body placed
    entirely inside one `async with db.acquire() as conn:` block never needs its own manual commit for
    a read-only path, and never leaves a connection idle-in-transaction in the pool.

    A checkout must cover database work and nothing else: never a call to the model gateway, and
    never a nested checkout, since a pool where every held connection is waiting for a second one
    cannot make progress. That is what makes the default wait below short enough to be a useful
    saturation signal rather than an arbitrary cutoff mid-request.

    timeout defaults to config.PG_POOL_ACQUIRE_TIMEOUT_S rather than to None, which the pool would
    otherwise read as its own much longer library default.
    """
    if timeout is None:
        timeout = config.PG_POOL_ACQUIRE_TIMEOUT_S
    async with pool.connection(timeout=timeout) as conn:
        yield conn


@asynccontextmanager
async def probe_connection() -> AsyncIterator[psycopg.AsyncConnection]:
    """A connection opened outside the pool for the readiness probe, so readiness reports whether
    Postgres is reachable rather than whether the pool has a free connection: a busy pool is not a
    reason to take the pod out of its Service. The caller bounds the whole probe."""
    conn = await psycopg.AsyncConnection.connect(config.pg_dsn(), autocommit=True)
    try:
        yield conn
    finally:
        await conn.close()


async def verify_embedding_dimension(conn: psycopg.AsyncConnection) -> None:
    """Raise EmbeddingDimensionMismatch if any vector column's declared width disagrees with
    config.EMBEDDING_DIM. One cheap catalog lookup per column, no table scan."""
    for table, column in _DIMENSIONED_COLUMNS:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = %s::regclass AND attname = %s",
                (table, column),
            )
            row = await cur.fetchone()
        if row is None:
            continue
        match = _VECTOR_COLUMN_TYPE_RE.fullmatch(row[0])
        if match is None:
            continue
        declared_dim = int(match.group(1))
        if declared_dim != config.EMBEDDING_DIM:
            raise EmbeddingDimensionMismatch(
                f"{table}.{column} is declared vector({declared_dim}) but config.EMBEDDING_DIM is "
                f"{config.EMBEDDING_DIM} (EMBEDDING_MODEL={config.EMBEDDING_MODEL!r}); the schema was "
                f"created for a different model; recreate the database for this one."
            )
