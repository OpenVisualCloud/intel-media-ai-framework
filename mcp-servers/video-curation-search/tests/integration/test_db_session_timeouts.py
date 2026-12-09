# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Every pooled connection carries a statement and a lock timeout set by Postgres itself. A tool
budget ends the caller's wait but not the server's work, so a query that runs away or a write stuck
behind another transaction's row lock would otherwise keep its connection after the request is gone.
"""

import psycopg
import pytest

from search import config, db

pytestmark = pytest.mark.security

_SOURCE_ID = "t" * 64


async def _setting(conn, name: str) -> str:
    cur = await conn.execute("SELECT current_setting(%s)", (name,))
    return (await cur.fetchone())[0]


def test_the_servers_pool_prepares_connections_with_the_timeouts():
    assert db.pool._configure is db.configure_connection


@pytest.mark.parametrize(
    ("statement_s", "lock_s", "expected"),
    [
        (30, 5, ("30s", "5s")),
        (0.25, 0.1, ("250ms", "100ms")),
        (0, 0, ("0", "0")),
    ],
)
async def test_a_pooled_connection_carries_the_configured_timeouts(
    pooled_db,
    monkeypatch,
    statement_s,
    lock_s,
    expected,
):
    monkeypatch.setattr(config, "PG_STATEMENT_TIMEOUT_S", statement_s)
    monkeypatch.setattr(config, "PG_LOCK_TIMEOUT_S", lock_s)
    await pooled_db()

    async with db.acquire() as conn:
        assert (await _setting(conn, "statement_timeout"), await _setting(conn, "lock_timeout")) == expected


async def test_a_statement_past_the_bound_is_cancelled_and_the_connection_stays_usable(
    pooled_db,
    monkeypatch,
):
    monkeypatch.setattr(config, "PG_STATEMENT_TIMEOUT_S", 0.2)
    await pooled_db(max_size=1)

    with pytest.raises(psycopg.errors.QueryCanceled):
        async with db.acquire() as conn:
            await conn.execute("SELECT pg_sleep(5)")

    async with db.acquire() as conn:
        cur = await conn.execute("SELECT 1")
        assert await cur.fetchone() == (1,)


async def test_a_write_blocked_on_a_row_lock_fails_at_the_lock_bound(pg_container, pooled_db, monkeypatch):
    monkeypatch.setattr(config, "PG_LOCK_TIMEOUT_S", 0.2)
    await pooled_db()
    holder = await psycopg.AsyncConnection.connect(pg_container.get_connection_url(driver=None))
    try:
        await holder.execute(
            "INSERT INTO source_asset (source_id, tenant, classification) VALUES (%s, 'lock-timeout', 'public')",
            (_SOURCE_ID,),
        )
        await holder.commit()
        await holder.execute("SELECT 1 FROM source_asset WHERE source_id = %s FOR UPDATE", (_SOURCE_ID,))

        with pytest.raises(psycopg.errors.LockNotAvailable):
            async with db.acquire() as conn:
                await conn.execute("UPDATE source_asset SET uri = 'blocked' WHERE source_id = %s", (_SOURCE_ID,))
    finally:
        await holder.rollback()
        await holder.execute("DELETE FROM source_asset WHERE source_id = %s", (_SOURCE_ID,))
        await holder.commit()
        await holder.close()
