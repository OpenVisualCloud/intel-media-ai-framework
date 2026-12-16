# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The web application's lifespan against a real pool and a real Postgres: connections are
available to a handler while the application is up, and gone once it has stopped."""

import pytest
from psycopg_pool import PoolClosed

from search import db, search_server


async def test_connections_are_available_while_the_application_is_up_and_not_after(
    pg_container,
    monkeypatch,
):
    pool = db.SearchConnectionPool(pg_container.get_connection_url(driver=None), min_size=1, max_size=2)
    monkeypatch.setattr(db, "pool", pool)

    async with search_server.app.router.lifespan_context(search_server.app):
        async with db.acquire() as connection:
            cursor = await connection.execute("SELECT 1")
            assert await cursor.fetchone() == (1,)

    assert pool.closed
    with pytest.raises(PoolClosed):
        async with db.acquire():
            pass
