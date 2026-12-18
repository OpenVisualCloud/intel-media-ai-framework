# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import psycopg
import pytest
import schema_apply
from pgvector.psycopg import register_vector_async
from psycopg_pool import AsyncConnectionPool
from testcontainers.community.postgres import PostgresContainer

from search import db


@pytest.fixture(scope="session")
def pg_container():
    """One disposable database for the session, with the schema applied once through the same apply
    script every deployment runs. Committed, so connections from a pool see it too."""
    with PostgresContainer("pgvector/pgvector:1.0.0-pg16") as container:
        schema_apply.install(container)
        exit_code, output = schema_apply.apply(container, container.dbname)
        assert exit_code == 0, output
        yield container


@pytest.fixture
async def conn(pg_container):
    """One connection whose transaction is rolled back at teardown, for tests that write their own rows.

    Isolation here covers only what this connection itself leaves uncommitted. A test that commits, or
    that exercises code owning its own connections, shares state with the rest of the session and has
    to pick identifiers that do not collide.
    """
    connection = await psycopg.AsyncConnection.connect(pg_container.get_connection_url(driver=None))
    try:
        await register_vector_async(connection)
        yield connection
        await connection.rollback()
    finally:
        await connection.close()


@pytest.fixture
async def pooled_db(pg_container, monkeypatch):
    """Point search.db.pool at the container, and hand back a factory that opens it at a chosen size.
    The pool is a db.SearchConnectionPool, so it carries every setting the server's own pool does.

    Anything that acquires its own connection - the two re-embedding passes, and every handler now
    that a query's phases each take a connection only for as long as they need one - runs against
    this rather than against a connection a test passed in. max_size is a parameter because pool
    capacity is itself the thing under test: how a query behaves at capacity is only observable with a
    pool small enough to reach it.
    """
    dsn = pg_container.get_connection_url(driver=None)
    opened: list[AsyncConnectionPool] = []

    async def open_pool(max_size: int = 4, min_size: int = 1) -> AsyncConnectionPool:
        pool = db.SearchConnectionPool(dsn, min_size=min_size, max_size=max_size)
        await pool.open()
        opened.append(pool)
        monkeypatch.setattr(db, "pool", pool)
        return pool

    yield open_pool

    for pool in opened:
        await pool.close()
