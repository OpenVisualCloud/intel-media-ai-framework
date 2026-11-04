"""A slow database call must not stall an unrelated, concurrent tool call on this single-worker
event loop. Before the async connection pool, every SQL call was synchronous psycopg run directly
inside an `async def` tool handler with no `await` point of its own - so a coroutine doing a slow
query held the event loop for its whole duration, and nothing else queued on that loop could even
start running until it finished. Needs a real Postgres: the failure mode is about the event loop
actually yielding control, which a fake connection has no way to exhibit either way.
"""

import time

import anyio

from search import db, search_server

_CONTENT_ID = "9" * 64


async def test_a_slow_query_does_not_block_a_concurrent_fast_one(pooled_db):
    await pooled_db(min_size=2, max_size=4)

    gather_start = time.monotonic()
    fast_finished_at = {}

    async def slow_task():
        async with db.acquire() as conn:
            await conn.execute("SELECT pg_sleep(1)")

    async def fast_task():
        await search_server.get_index_state(content_id=_CONTENT_ID, tenant="default")
        fast_finished_at["t"] = time.monotonic() - gather_start

    async with anyio.create_task_group() as tg:
        tg.start_soon(slow_task)
        tg.start_soon(fast_task)

    # The fast call must finish quickly, regardless of the slow query still running in the
    # background - proof the event loop was never blocked by the slow query's own I/O wait.
    assert fast_finished_at["t"] < 0.5
