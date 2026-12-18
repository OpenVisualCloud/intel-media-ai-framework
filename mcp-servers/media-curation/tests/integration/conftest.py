# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import psycopg
import pytest
from psycopg_pool import AsyncConnectionPool
from testcontainers.community.postgres import PostgresContainer

from curation.jobs import JobStore, apply_schema


@pytest.fixture(scope="session")
def pg_dsn():
    """One disposable PostgreSQL for the session, the image the stack deploys."""
    with PostgresContainer("pgvector/pgvector:1.0.0-pg16") as container:
        yield container.get_connection_url(driver=None)


@pytest.fixture
async def fresh_schema(pg_dsn):
    """Drop the curation schema so each test starts from what a new deployment sees."""
    async with await psycopg.AsyncConnection.connect(pg_dsn, autocommit=True) as conn:
        await conn.execute("DROP SCHEMA IF EXISTS curation CASCADE")
    yield pg_dsn


@pytest.fixture
async def pool(fresh_schema):
    pool = AsyncConnectionPool(fresh_schema, min_size=1, max_size=4, open=False, kwargs={"autocommit": True})
    await pool.open(wait=True)
    async with pool.connection() as conn:
        await apply_schema(conn)
    yield pool
    await pool.close()


@pytest.fixture
def store(pool):
    return JobStore(pool, max_recorded_errors=3)
