# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The invariant that makes this server survive load: no code path holds a pooled connection across a
model-gateway call, and no code path takes a second connection while holding one.

Both halves matter. A query that held a connection for the whole handler and then took a second one
inside retrieval would halve the pool's real concurrency, and every request past that point would wait
on a connection that could not arrive until a request already holding one finished - at capacity,
every concurrent query would fail rather than queue. A re-embedding pass that held one connection
across an entire migration's worth of gateway calls would starve searches the same way.

The pool also has to outlive the database's own restarts. A restart ends every idle connection the
pool holds, and a pool that lends those out unchecked fails as many calls as it had connections
before it notices.

Needs a real Postgres and a real pool: the failure is exhaustion of a fixed number of live
connections, and a fake acquire that hands out an object per call has no capacity to exhaust. The
pools here are deliberately tiny - capacity is the thing under test, so the test has to be able to
reach it.
"""

import logging

import anyio
import pytest
import vectors
from psycopg_pool import PoolTimeout

from search import config, db, reindex, search_server
from search import search as search_module
from search.profiles import default_embedding_profile

_TENANT = "pool-capacity"
_SOURCE_ID = "7" * 64
_VECTOR = vectors.constant()
# Retrieval only considers rows embedded by the model it is querying with, so a seeded row has to
# carry this deployment's own namespace to be findable at all.
_VECTOR_NAMESPACE = config.vector_namespace()

_SEED_SQL = """
INSERT INTO source_asset (source_id, tenant, classification) VALUES (%(source_id)s, %(tenant)s, 'public')
ON CONFLICT (tenant, source_id) DO NOTHING;
"""

_SEED_CHUNK_SQL = f"""
INSERT INTO fusion_chunk
    (source_id, chunk_key, tenant, source_type, time_span, fused_text, embedding, vector_namespace,
     embed_status, embed_model, classification, {vectors.CONFIGURATION_COLUMNS})
VALUES
    (%(source_id)s, %(chunk_key)s, %(tenant)s, 'video_frame', int8range(0, 1000000000),
     %(fused_text)s, %(embedding)s, %(namespace)s, 'embedded', %(model)s, 'public',
     {vectors.CONFIGURATION_VALUES})
ON CONFLICT DO NOTHING;
"""


@pytest.fixture
def gateway(monkeypatch):
    """Stand in for both model calls, so what a query waits on here is only the pool.

    The embedding and the reranker call are the model calls a query makes, and the reranker is the
    slowest step, so both are the points where a held connection would do the most damage. Neither
    is faked away as instantaneous: each yields to the event loop, which is what
    lets a concurrent query interleave and reach capacity.
    """

    async def fake_embedding(text, profile, is_query=False):
        await anyio.sleep(0.05)
        return _VECTOR

    async def fake_rerank(query_text, candidates, trace=None, model=None):
        await anyio.sleep(0.05)
        return candidates

    monkeypatch.setattr(search_server, "generate_embedding", fake_embedding)
    monkeypatch.setattr(search_module, "rerank", fake_rerank)


async def _seed(conn) -> None:
    await conn.execute(_SEED_SQL, {"source_id": _SOURCE_ID, "tenant": _TENANT})
    await conn.execute(
        _SEED_CHUNK_SQL,
        {
            "source_id": _SOURCE_ID,
            "chunk_key": "pts_0",
            "tenant": _TENANT,
            "fused_text": "a player in a white jersey takes a jump shot",
            "embedding": _VECTOR,
            "namespace": _VECTOR_NAMESPACE,
            "model": config.EMBEDDING_MODEL,
        },
    )
    await conn.commit()


async def test_as_many_concurrent_queries_as_the_pool_is_wide_all_succeed(conn, pooled_db, gateway):
    """At max_size=N, N concurrent queries must all return: a query
    needing two connections at once would cap real concurrency at N/2 and turns the rest into errors,
    because each waiter already holds one of the connections the others are waiting for.
    """
    await _seed(conn)
    pool_size = 2
    await pooled_db(min_size=pool_size, max_size=pool_size)

    results = {}

    async def query(index: int) -> None:
        results[index] = await search_server.search(
            query="a jump shot from the corner",
            tenant=_TENANT,
            top_n=5,
        )

    async with anyio.create_task_group() as tg:
        for index in range(pool_size):
            tg.start_soon(query, index)

    assert len(results) == pool_size
    for result in results.values():
        assert [chunk.chunk_id for chunk in result.chunks] == ["pts_0"]


async def test_more_concurrent_queries_than_connections_queue_instead_of_failing(
    conn,
    pooled_db,
    gateway,
):
    """Past capacity the extra queries have to wait and then run, not fail. That only holds while a
    query releases each connection before it needs the next one - a query holding one while waiting
    for another cannot be waited out, since no amount of waiting frees what the waiters hold.
    """
    await _seed(conn)
    await pooled_db(min_size=1, max_size=2)

    results = []

    async def query() -> None:
        result = await search_server.search(
            query="a jump shot from the corner",
            tenant=_TENANT,
            top_n=5,
        )
        results.append(result)

    async with anyio.create_task_group() as tg:
        for _ in range(6):
            tg.start_soon(query)

    assert len(results) == 6


async def test_a_query_cancelled_mid_flight_leaves_the_pool_usable(conn, pooled_db, gateway):
    """A cancelled query must return its connection in a reusable state. The pool discards a
    connection handed back mid-operation rather than lending it out with an open transaction on it,
    and a single-connection pool is what proves the discard-and-replace actually happens: if the
    cancelled query's connection were leaked instead, there would be nothing left to serve the query
    after it.
    """
    await _seed(conn)
    await pooled_db(min_size=1, max_size=1)

    with anyio.move_on_after(0.01) as scope:
        async with db.acquire() as held:
            await held.execute("SELECT pg_sleep(5)")
    assert scope.cancelled_caught

    result = await search_server.search(
        query="a jump shot from the corner",
        tenant=_TENANT,
        top_n=5,
    )
    assert [chunk.chunk_id for chunk in result.chunks] == ["pts_0"]


async def test_a_re_embedding_pass_holds_no_connection_while_it_embeds(conn, pooled_db, monkeypatch):
    """Asserted by making the embedding call itself need the pool's only connection.

    A migration is many gateway calls, and the pass must not hold a connection across any of them.
    Against a one-connection pool that is directly observable: the stand-in embedding call below
    takes a connection of its own, which can only succeed if the pass is not holding one at that
    moment. The real gateway call needs no connection, so this stands in for "the pass is not holding
    one here" rather than for anything the gateway does.
    """
    tenant = "reindex-lifetime"
    source_id = "8" * 64
    await conn.execute(_SEED_SQL, {"source_id": source_id, "tenant": tenant})
    for i in range(3):
        await conn.execute(
            _SEED_CHUNK_SQL,
            {
                "source_id": source_id,
                "chunk_key": f"pts_{i}",
                "tenant": tenant,
                "fused_text": f"a moment {i}",
                "embedding": _VECTOR,
                "namespace": "old@768",
                "model": "old-model",
            },
        )
    await conn.commit()
    await pooled_db(min_size=1, max_size=1)

    async def embed_needing_a_connection(texts, profile):
        async with db.acquire() as own:
            await own.execute("SELECT 1")
        return [_VECTOR for _ in texts]

    monkeypatch.setattr(reindex, "generate_embeddings_batched", embed_needing_a_connection)

    report = await reindex.queue_reindex(profile=default_embedding_profile(), tenant=tenant, limit=500)

    assert (report["status"], report["processed"]) == ("completed", 3)


@pytest.mark.security
async def test_a_query_that_cannot_get_a_connection_says_so_within_the_acquire_timeout(
    conn,
    pooled_db,
    gateway,
    monkeypatch,
):
    """Saturation has to surface as a prompt, named failure. The pool's own default wait is 30s, long
    enough that a caller sees a hang rather than an overloaded server, so every checkout inherits a
    configured bound instead.
    """
    await _seed(conn)
    await pooled_db(min_size=1, max_size=1)
    monkeypatch.setattr(db.config, "PG_POOL_ACQUIRE_TIMEOUT_S", 0.2)

    async with db.acquire() as held:
        await held.execute("SELECT 1")
        with pytest.raises(PoolTimeout):
            await search_server.search(
                query="a jump shot from the corner",
                tenant=_TENANT,
                top_n=5,
            )


async def test_one_query_completes_against_a_single_connection_pool(conn, pooled_db, gateway):
    """The narrowest statement of the nesting half: one connection is enough for one query. A query
    that takes a second connection while holding the first cannot complete here at all, however long
    it waits, because the connection it waits for is the one it is holding.
    """
    await _seed(conn)
    await pooled_db(min_size=1, max_size=1)

    result = await search_server.search(
        query="a jump shot from the corner",
        tenant=_TENANT,
        top_n=5,
    )

    assert [chunk.chunk_id for chunk in result.chunks] == ["pts_0"]


async def _terminate_other_backends(conn) -> None:
    """End every other client session on the database, as a Postgres restart does, and wait until
    they are gone: pg_terminate_backend only signals, and a backend still exiting has not yet closed
    its socket."""
    await conn.execute(
        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
        "WHERE datname = current_database() AND pid <> pg_backend_pid() "
        "AND backend_type = 'client backend'"
    )
    await conn.commit()
    with anyio.fail_after(10):
        while True:
            cur = await conn.execute(
                "SELECT count(*) FROM pg_stat_activity "
                "WHERE datname = current_database() AND pid <> pg_backend_pid() "
                "AND backend_type = 'client backend'"
            )
            (remaining,) = await cur.fetchone()
            await conn.commit()
            if remaining == 0:
                return
            await anyio.sleep(0.05)


async def _backend_pid() -> int:
    async with db.acquire() as pooled:
        cur = await pooled.execute("SELECT pg_backend_pid()")
        row = await cur.fetchone()
        assert row is not None
        (pid,) = row
    return pid


async def _open_production_sized_pool(pooled_db):
    """A restart costs the pool every connection it holds, so recovery is only proven at the size
    production runs: a pool small enough to be swept one connection at a time within the acquire
    timeout hides a pool that cannot be."""
    pool = await pooled_db(min_size=config.PG_POOL_MIN_SIZE, max_size=config.PG_POOL_MAX_SIZE)
    await pool.wait()
    return pool


def _discards(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == "search.db"]


async def test_every_call_after_a_database_restart_gets_a_working_connection(
    conn,
    pooled_db,
    caplog,
):
    """The failure seen against a restarted Postgres: each idle connection the restart ended was lent
    to the next call, which failed with `terminating connection due to administrator command`, once
    per connection the pool held. Every call after the restart has to get a working connection
    within the configured acquire timeout, and the first dead connection found has to clear the rest:
    stepping through them one checkout at a time, with the pool's backoff between attempts, outlasts
    that timeout."""
    await _open_production_sized_pool(pooled_db)
    before = await _backend_pid()

    await _terminate_other_backends(conn)

    with caplog.at_level(logging.WARNING, logger="search.db"):
        after = {await _backend_pid() for _ in range(config.PG_POOL_MIN_SIZE + 1)}

    assert before not in after
    assert len(_discards(caplog)) == 1


async def test_concurrent_calls_after_a_database_restart_all_succeed(conn, pooled_db, gateway):
    """Calls arriving together each take a different dead connection; none of them may fail."""
    await _seed(conn)
    await _open_production_sized_pool(pooled_db)

    await _terminate_other_backends(conn)

    results = []

    async def query() -> None:
        results.append(
            await search_server.search(
                query="a jump shot from the corner",
                tenant=_TENANT,
                top_n=5,
            )
        )

    async with anyio.create_task_group() as tg:
        for _ in range(config.PG_POOL_MIN_SIZE):
            tg.start_soon(query)

    assert [[chunk.chunk_id for chunk in r.chunks] for r in results] == [["pts_0"]] * len(results)
    assert len(results) == config.PG_POOL_MIN_SIZE


async def test_the_first_search_after_a_database_restart_succeeds(conn, pooled_db, gateway):
    await _seed(conn)
    await _open_production_sized_pool(pooled_db)

    await _terminate_other_backends(conn)

    result = await search_server.search(
        query="a jump shot from the corner",
        tenant=_TENANT,
        top_n=5,
    )
    assert [chunk.chunk_id for chunk in result.chunks] == ["pts_0"]


async def test_a_connection_discarded_after_a_database_restart_is_logged(conn, pooled_db, caplog):
    """Without this a restart is invisible in the server's logs: the pool reports a connection that
    failed its checkout check only at INFO, below the level the server logs at."""
    pool = await pooled_db(min_size=1, max_size=1)
    await pool.wait()
    await _terminate_other_backends(conn)

    with caplog.at_level(logging.WARNING, logger="search.db"):
        await _backend_pid()

    discarded = _discards(caplog)
    assert len(discarded) == 1
    assert discarded[0].levelno == logging.WARNING
    assert discarded[0].exc_info is None
    assert "terminating connection due to administrator command" in discarded[0].getMessage()


async def test_a_working_connection_passes_its_check_and_is_reused(pooled_db, caplog):
    """The check must only replace connections that no longer work: a healthy one is lent again,
    the same backend, with nothing logged."""
    await pooled_db(min_size=1, max_size=1)

    with caplog.at_level(logging.WARNING, logger="search.db"):
        first = await _backend_pid()
        second = await _backend_pid()

    assert first == second
    assert _discards(caplog) == []
