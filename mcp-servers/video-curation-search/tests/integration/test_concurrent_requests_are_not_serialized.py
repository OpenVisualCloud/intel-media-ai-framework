# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A slow database call must not stall an unrelated, concurrent tool call on this single-worker
event loop. Before the async connection pool, every SQL call was synchronous psycopg run directly
inside an `async def` tool handler with no `await` point of its own - so a coroutine doing a slow
query held the event loop for its whole duration, and nothing else queued on that loop could even
start running until it finished. Needs a real Postgres: the failure mode is about the event loop
actually yielding control, which a fake connection has no way to exhibit either way.
"""

import anyio
from anyio.abc import TaskGroup

from search import db, search_server

_CONTENT_ID = "9" * 64

#: Long enough that no host is slow enough to finish the fast call after it, short enough that a
#: blocked loop fails the test in seconds. The test never waits it out: the slow query is cancelled
#: as soon as the fast call returns.
_SLOW_QUERY_S = 10


async def test_a_slow_query_does_not_block_a_concurrent_fast_one(pooled_db):
    await pooled_db(min_size=2, max_size=4)

    slow_finished = anyio.Event()
    slow_running_when_fast_returned: list[bool] = []

    async def slow_task():
        async with db.acquire() as conn:
            await conn.execute("SELECT pg_sleep(%s)", (_SLOW_QUERY_S,))
        slow_finished.set()

    async def fast_task(group: TaskGroup):
        await search_server.get_index_state(content_id=_CONTENT_ID, tenant="default")
        slow_running_when_fast_returned.append(not slow_finished.is_set())
        group.cancel_scope.cancel()

    # The slow task is started first, so it is inside its query before the fast call begins.
    async with anyio.create_task_group() as tg:
        tg.start_soon(slow_task)
        tg.start_soon(fast_task, tg)

    # Ordered, not timed: the fast call must return while the slow query is still running, which a
    # loop blocked by that query's I/O wait cannot do. A bound in seconds could fail on a loaded
    # host whose fast call was merely slow.
    assert slow_running_when_fast_returned == [True]
