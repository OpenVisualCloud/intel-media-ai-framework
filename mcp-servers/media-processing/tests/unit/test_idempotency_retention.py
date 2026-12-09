# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""How long the in-memory idempotency store keeps a record, and which records it may drop.

A live session makes a fresh key per segment, so a store that never forgets grows for as long as the
process runs. Retention bounds it two ways — a time-to-live after a record's last use, and a ceiling on
how many terminal records are kept — and both apply to **terminal records only**: a running record is
the one other callers are waiting on, so dropping it would let a second execution start beside the
first. The clock is injected so time passes without sleeping.

The replay protocol is driven through `run_idempotent_operation`, the helper every artifact-producing
tool uses, so "a fresh call runs" means what a caller would observe rather than a dictionary lookup.
"""

from dataclasses import dataclass

import pytest
from anyio import Event, create_task_group

from media_mcp.idempotency.memory import (
    IdempotencyScope,
    InMemoryIdempotencyRepository,
)
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.operation import (
    MediaOperationCancelled,
    OperationFailure,
    run_idempotent_operation,
)

TTL_SECONDS = 60.0


class _Clock:
    """A monotonic clock the test advances by hand."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@dataclass(frozen=True)
class _Outcome:
    operation_id: str
    code: str | None


class _Cancelled(MediaOperationCancelled):
    """The helper needs a cancellation class; these tests never raise one."""


def _scope(key: str) -> IdempotencyScope:
    return IdempotencyScope(
        principal_id="principal",
        tenant_id="tenant",
        workspace_id="workspace",
        tool_contract="tool@0.1.0",
        key=key,
    )


def _repository(clock: _Clock, *, max_terminal_records: int = 16) -> InMemoryIdempotencyRepository:
    return InMemoryIdempotencyRepository(
        retention_seconds=TTL_SECONDS,
        max_terminal_records=max_terminal_records,
        clock=clock,
    )


async def _run(
    repository: InMemoryIdempotencyRepository,
    key: str,
    executions: list[str],
    *,
    request_hash: str = "hash-1",
    release: Event | None = None,
    started: Event | None = None,
) -> _Outcome:
    async def execute(operation_id: str) -> _Outcome:
        executions.append(operation_id)
        if started is not None:
            started.set()
        if release is not None:
            await release.wait()
        return _Outcome(operation_id=operation_id, code=None)

    def error_result(operation_id: str, failure: OperationFailure) -> _Outcome:
        return _Outcome(operation_id=operation_id, code=failure.structured_error.code)

    return await run_idempotent_operation(
        repository=repository,
        scope=_scope(key),
        request_hash=request_hash,
        # Wide enough that the gate never decides an outcome here; retention is the subject.
        capacity=MediaOperationCapacity(8),
        execute=execute,
        error_result=error_result,
        cancelled_error_type=_Cancelled,
    )


@pytest.mark.anyio
async def test_a_completed_record_past_its_ttl_is_evicted_and_a_fresh_call_runs() -> None:
    clock = _Clock()
    repository = _repository(clock)
    executions: list[str] = []

    first = await _run(repository, "segment-1", executions)
    clock.advance(TTL_SECONDS + 1)
    second = await _run(repository, "segment-1", executions)

    assert second.operation_id != first.operation_id, "an expired record must not replay"
    assert executions == [first.operation_id, second.operation_id]


@pytest.mark.anyio
async def test_a_replay_within_the_ttl_still_returns_the_stored_result() -> None:
    clock = _Clock()
    repository = _repository(clock)
    executions: list[str] = []

    first = await _run(repository, "segment-1", executions)
    clock.advance(TTL_SECONDS - 1)
    replayed = await _run(repository, "segment-1", executions)

    assert replayed == first
    assert executions == [first.operation_id]


@pytest.mark.anyio
async def test_a_replay_restarts_the_ttl_because_it_counts_from_last_use() -> None:
    clock = _Clock()
    repository = _repository(clock)
    executions: list[str] = []

    first = await _run(repository, "segment-1", executions)
    clock.advance(TTL_SECONDS - 1)
    await _run(repository, "segment-1", executions)
    clock.advance(TTL_SECONDS - 1)
    replayed = await _run(repository, "segment-1", executions)

    assert replayed == first
    assert executions == [first.operation_id]


@pytest.mark.anyio
async def test_a_running_record_is_never_evicted_even_past_its_ttl() -> None:
    """The record a waiter shares must outlive any TTL, or a second execution starts beside it.

    Another key's completion is what triggers eviction, so it runs while the first is still going.
    """
    clock = _Clock()
    repository = _repository(clock, max_terminal_records=1)
    executions: list[str] = []
    started, release = Event(), Event()
    outcomes: list[_Outcome] = []

    async def run_long() -> None:
        outcomes.append(await _run(repository, "long", executions, started=started, release=release))

    async with create_task_group() as group:
        group.start_soon(run_long)
        await started.wait()
        clock.advance(TTL_SECONDS * 10)
        await _run(repository, "other-1", executions)
        await _run(repository, "other-2", executions)

        async def join_the_running_call() -> None:
            outcomes.append(await _run(repository, "long", executions))

        group.start_soon(join_the_running_call)
        release.set()

    owner, joined = outcomes  # pylint: disable=unbalanced-tuple-unpacking  # both tasks appended one outcome
    assert joined == owner, "a caller arriving late must share the running execution"
    assert executions.count(owner.operation_id) == 1
    assert len(executions) == 3, "the long call ran once and each other key ran once"


@pytest.mark.security
@pytest.mark.anyio
async def test_the_entry_bound_evicts_the_least_recently_used_terminal_record() -> None:
    clock = _Clock()
    repository = _repository(clock, max_terminal_records=2)
    executions: list[str] = []

    oldest = await _run(repository, "a", executions)
    kept = await _run(repository, "b", executions)
    await _run(repository, "c", executions)

    assert await _run(repository, "b", executions) == kept
    rerun = await _run(repository, "a", executions)
    assert rerun.operation_id != oldest.operation_id, "the oldest record was over the bound"


@pytest.mark.anyio
async def test_a_replay_counts_as_use_for_the_entry_bound() -> None:
    clock = _Clock()
    repository = _repository(clock, max_terminal_records=2)
    executions: list[str] = []

    replayed = await _run(repository, "a", executions)
    evicted = await _run(repository, "b", executions)
    await _run(repository, "a", executions)
    await _run(repository, "c", executions)

    assert await _run(repository, "a", executions) == replayed
    assert (await _run(repository, "b", executions)).operation_id != evicted.operation_id


@pytest.mark.anyio
async def test_an_expired_key_with_different_inputs_runs_instead_of_conflicting() -> None:
    """Once a record is gone its key is free; the conflict rule only covers retained records."""
    clock = _Clock()
    repository = _repository(clock)
    executions: list[str] = []

    await _run(repository, "segment-1", executions, request_hash="hash-1")
    clock.advance(TTL_SECONDS + 1)
    rerun = await _run(repository, "segment-1", executions, request_hash="hash-2")

    assert rerun.code is None
    assert len(executions) == 2


@pytest.mark.parametrize(
    ("retention_seconds", "max_terminal_records"),
    [(0, 1), (-1.0, 1), (float("nan"), 1), (float("inf"), 1), (1.0, 0), (1.0, -1)],
)
def test_retention_refuses_a_bound_that_is_not_finite_and_positive(
    retention_seconds: float, max_terminal_records: int
) -> None:
    with pytest.raises(ValueError):
        InMemoryIdempotencyRepository(retention_seconds=retention_seconds, max_terminal_records=max_terminal_records)
