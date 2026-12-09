# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The shared idempotency, capacity, and replay protocol every artifact-producing tool inherits.

`run_idempotent_operation` is the one place that decides which outcomes are recorded against a
caller's key and which leave it free, so a defect here reaches every tool at once. The doubles are
deliberately thin: the repository and the capacity gate are the real implementations, because the
behaviour under test is precisely how those two interact, and a fake of either would decide the
answer instead of revealing it.
"""

from dataclasses import dataclass

import pytest
from anyio import Event, create_task_group

from media_mcp.artifacts.workspace import ArtifactStoreError, ArtifactUnreadableError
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


@dataclass(frozen=True)
class _Outcome:
    """One operation's result, reduced to what these tests assert about it."""

    operation_id: str
    code: str | None
    retryable: bool
    ran: bool


class _Cancelled(MediaOperationCancelled):
    """A caller of the helper supplies its own cancellation class; these tests never raise one."""


def _scope(key: str = "key-1") -> IdempotencyScope:
    return IdempotencyScope(
        principal_id="principal",
        tenant_id="tenant",
        workspace_id="workspace",
        tool_contract="tool@0.1.0",
        key=key,
    )


def _error_result(operation_id: str, failure: OperationFailure) -> _Outcome:
    error = failure.structured_error
    return _Outcome(operation_id=operation_id, code=error.code, retryable=error.retryable, ran=False)


async def _run(
    repository: InMemoryIdempotencyRepository,
    capacity: MediaOperationCapacity,
    *,
    scope: IdempotencyScope,
    request_hash: str = "hash-1",
    executions: list[str] | None = None,
) -> _Outcome:
    async def execute(operation_id: str) -> _Outcome:
        if executions is not None:
            executions.append(operation_id)
        return _Outcome(operation_id=operation_id, code=None, retryable=False, ran=True)

    return await run_idempotent_operation(
        repository=repository,
        scope=scope,
        request_hash=request_hash,
        capacity=capacity,
        execute=execute,
        error_result=_error_result,
        cancelled_error_type=_Cancelled,
    )


@pytest.mark.security
@pytest.mark.anyio
async def test_a_capacity_refusal_leaves_the_key_free_for_a_retry() -> None:
    """The registry declares `CAPACITY_EXCEEDED` retryable, so the key must not hold the refusal.

    Recording it makes the promise false in the way a caller notices last: the retry returns the same
    refusal in microseconds, with the slot free and nothing having run, so a correct retry loop never
    makes progress and the failure looks like the server is still busy.

    The slot is held from a second task because that is how a refusal happens, and because the
    limiter is borrower-aware: admitting twice from one task raises rather than refusing, so holding
    it here would prove something about the test instead of about the gate.
    """
    repository = InMemoryIdempotencyRepository()
    capacity = MediaOperationCapacity(1)
    scope = _scope()
    executions: list[str] = []
    held, release = Event(), Event()

    async def hold_the_slot() -> None:
        async with capacity.admit():
            held.set()
            await release.wait()

    refused = None
    async with create_task_group() as holder:
        holder.start_soon(hold_the_slot)
        await held.wait()
        refused = await _run(repository, capacity, scope=scope, executions=executions)
        release.set()

    assert refused is not None

    assert refused.code == "CAPACITY_EXCEEDED"
    assert refused.retryable is True
    assert not executions, "the operation must not have run while the slot was held"

    retried = await _run(repository, capacity, scope=scope, executions=executions)

    assert retried.ran is True
    assert retried.code is None
    assert executions == [retried.operation_id]


@pytest.mark.anyio
async def test_a_completed_result_replays_for_the_same_key() -> None:
    """The other half of the same rule: a terminal result is recorded and replayed unchanged."""
    repository = InMemoryIdempotencyRepository()
    capacity = MediaOperationCapacity(1)
    scope = _scope()
    executions: list[str] = []

    first = await _run(repository, capacity, scope=scope, executions=executions)
    second = await _run(repository, capacity, scope=scope, executions=executions)

    assert first.ran is True
    assert second == first
    assert executions == [first.operation_id], "a replay must not run the operation again"


@pytest.mark.anyio
async def test_the_same_key_with_different_inputs_is_refused_before_running() -> None:
    """Reuse with a different request hash is a conflict, decided before any backend work."""
    repository = InMemoryIdempotencyRepository()
    capacity = MediaOperationCapacity(1)
    scope = _scope()
    executions: list[str] = []

    await _run(repository, capacity, scope=scope, request_hash="hash-1", executions=executions)
    conflicted = await _run(repository, capacity, scope=scope, request_hash="hash-2", executions=executions)

    assert conflicted.code == "IDEMPOTENCY_CONFLICT"
    assert conflicted.retryable is False
    assert len(executions) == 1, "the conflicting request must not have run"


@pytest.mark.anyio
async def test_a_distinct_key_is_a_distinct_operation() -> None:
    """Scoping is by key, so a fresh key runs even while another key holds a recorded result."""
    repository = InMemoryIdempotencyRepository()
    capacity = MediaOperationCapacity(1)
    executions: list[str] = []

    first = await _run(repository, capacity, scope=_scope("key-1"), executions=executions)
    second = await _run(repository, capacity, scope=_scope("key-2"), executions=executions)

    assert first.ran is True and second.ran is True
    assert first.operation_id != second.operation_id
    assert executions == [first.operation_id, second.operation_id]


def test_an_unreadable_publication_stays_non_retryable_through_the_failure() -> None:
    """An artifact nobody can open never becomes readable, so the caller must not be told to retry.

    `ARTIFACT_WRITE_FAILED` carries two outcomes. A transient write failure is worth retrying and
    keeps the retryable default; bytes published at a mode no consuming process can open do not.
    This reads retryability off the exception, so the store's own judgement reaches the caller
    instead of being flattened by the constructor.
    """
    transient = OperationFailure.artifact_write_error(ArtifactStoreError("volume was busy"))
    permanent = OperationFailure.artifact_write_error(ArtifactUnreadableError("mode 0o700 grants no consumer access"))

    assert transient.code == permanent.code == "ARTIFACT_WRITE_FAILED"
    assert transient.category == permanent.category == "artifact"
    assert transient.retryable is True
    assert permanent.retryable is False, "a permanently unreadable artifact must not invite a retry"
    assert permanent.structured_error.retryable is False, (
        "the caller reads retryability off the structured error, not off the failure"
    )


def test_an_oserror_without_declared_retryability_keeps_the_retryable_reading() -> None:
    """These handlers also catch bare `OSError`, which declares nothing, so nothing may change."""
    failure = OperationFailure.artifact_write_error(OSError("disk full"))

    assert failure.code == "ARTIFACT_WRITE_FAILED"
    assert failure.retryable is True


@pytest.mark.security
def test_an_oserrors_own_text_never_becomes_the_callers_message() -> None:
    """detect_objects, detect_video_events and transcribe_audio hand a bare `OSError` straight in, and its
    text names the container path; the artifact store's own fixed sentences still pass through."""
    leaked = OperationFailure.artifact_write_error(
        OSError(28, "No space left on device", "/workspace/artifacts/detections/abc.json")
    )
    kept = OperationFailure.artifact_write_error(ArtifactStoreError("The artifacts could not be finalized."))

    assert leaked.message == "The artifacts could not be written."
    assert "/workspace" not in leaked.message
    assert kept.message == "The artifacts could not be finalized."
