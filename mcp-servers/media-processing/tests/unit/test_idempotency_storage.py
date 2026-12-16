# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""How much a retained result costs to keep, and that keeping it compactly changes no replay.

Measured on 2026-10-13 in the `media-processing-mcp:intel` image on 6 s segments: a live
`track_objects` reply held 2.0-2.8 MB of Python heap against 120-145 KB as level-1 compressed JSON,
and a digits `run_frame_ocr` reply 2.3-2.5 MB against 8-9 KB. The store keeps up to 4,096 terminal
records, so live models could pin about 10 GB, and compressed ones about 250 MB for that mix and
600 MB if every record were a tracking reply.
"""

import gc
import tracemalloc

import pytest
from anyio import Event, create_task_group
from pydantic import BaseModel

from media_mcp.idempotency.memory import IdempotencyScope, InMemoryIdempotencyRepository


class _Reply(BaseModel):
    status: str
    pts: list[int]
    x: list[float]


def _scope(key: str) -> IdempotencyScope:
    return IdempotencyScope(
        principal_id="principal",
        tenant_id="tenant",
        workspace_id="workspace",
        tool_contract="tool@0.1.0",
        key=key,
    )


def _large_reply() -> _Reply:
    count = 60_000
    return _Reply(
        status="ok",
        pts=[33_333_333 * i for i in range(count)],
        x=[round((i % 1920) / 1920 + 1e-7 * i, 6) for i in range(count)],
    )


@pytest.mark.anyio
async def test_a_replay_returns_an_equal_result_of_the_same_type() -> None:
    repository = InMemoryIdempotencyRepository()
    reply = _large_reply()
    first = await repository.reserve(_scope("k"), "hash", "op-1")
    await repository.complete(first, reply)

    again = await repository.reserve(_scope("k"), "hash", "op-2")
    replayed = await repository.wait(again)

    assert again.owner is False
    assert type(replayed) is _Reply  # pylint: disable=unidiomatic-typecheck  # the exact type, not a subclass
    assert replayed == reply


@pytest.mark.anyio
async def test_a_caller_waiting_on_a_running_record_gets_the_result_too() -> None:
    repository = InMemoryIdempotencyRepository()
    owner = await repository.reserve(_scope("k"), "hash", "op-1")
    waiter = await repository.reserve(_scope("k"), "hash", "op-2")
    received: list[object] = []
    waiting = Event()

    async def wait() -> None:
        waiting.set()
        received.append(await repository.wait(waiter))

    async with create_task_group() as group:
        group.start_soon(wait)
        await waiting.wait()
        await repository.complete(owner, _Reply(status="ok", pts=[1], x=[0.5]))

    assert received == [_Reply(status="ok", pts=[1], x=[0.5])]


@pytest.mark.anyio
async def test_a_retained_model_costs_a_fraction_of_the_live_result() -> None:
    """The store keeps a result's compressed serialization rather than the live object."""
    repository = InMemoryIdempotencyRepository()
    gc.collect()
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        reply = _large_reply()
        live, _ = tracemalloc.get_traced_memory()
        reservation = await repository.reserve(_scope("k"), "hash", "op-1")
        await repository.complete(reservation, reply)
        del reply, reservation
        gc.collect()
        retained, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    live_bytes = live - before
    retained_bytes = retained - before
    assert live_bytes > 4_000_000, "the fixture no longer builds a large live result"
    assert retained_bytes < live_bytes / 4, (retained_bytes, live_bytes)


@pytest.mark.anyio
async def test_a_result_that_is_not_a_model_is_kept_as_it_is() -> None:
    repository = InMemoryIdempotencyRepository()
    outcome = object()
    first = await repository.reserve(_scope("k"), "hash", "op-1")
    await repository.complete(first, outcome)

    assert await repository.wait(await repository.reserve(_scope("k"), "hash", "op-2")) is outcome
