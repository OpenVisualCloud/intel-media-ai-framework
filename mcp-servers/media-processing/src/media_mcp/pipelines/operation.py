# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The shape every media operation shares: its failure vocabulary and its replay protocol.

Three things live here, and each was previously a per-service copy that had to be corrected
twice with nothing failing if only one copy was:

- The diagnostic exception bases. An operation that owns a pipeline reports its bus outcome and
  terminal state on the failure path, so those fields belong to the base rather than to each
  domain's copy of it. The port modules keep their distinct domain types as thin subclasses,
  because the service must be able to name exactly its own cancellation.
- `OperationFailure`, one description of a failing stage, so a service turns a domain exception
  into a typed result through a single narrow constructor instead of a twelve-parameter one.
- `run_idempotent_operation`, the reserve-in-a-loop, capacity-gated, cancellation-shielded
  protocol every artifact-producing operation follows.

Immediate read-only operations have no idempotency key, so nothing about them replays and they use
`OperationFailure` and the category table without the protocol helper. They still admit through the
capacity gate themselves — every operation that starts a native pipeline is bounded, whether or not
it produces an artifact.

The exception bases sit beside the protocol helper deliberately: `run_idempotent_operation`
needs the `cancelled` attribute and the diagnostics they carry, so it is that contract they are
part of.
"""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from secrets import token_urlsafe
from typing import Literal, Protocol, TypedDict, TypeVar, cast

from anyio import CancelScope, get_cancelled_exc_class

from media_mcp.artifacts.workspace import ArtifactRefusal
from media_mcp.contracts.common import ErrorCategory, StructuredError
from media_mcp.execution import LocalExecutionContext
from media_mcp.idempotency.memory import (
    IdempotencyConflict,
    IdempotencyRepository,
    IdempotencyReservationAbandoned,
    IdempotencyScope,
)
from media_mcp.pipelines.capacity import CapacityExceeded, MediaOperationCapacity

ResultT = TypeVar("ResultT")


class MediaOperationCancelled(BaseException):
    """Cancellation observed by an operation that owned a pipeline.

    Derives from `BaseException` so an ordinary `except Exception` cannot swallow it, and holds
    the *original* cancellation exception: the service records the cancelled outcome and then
    re-raises that one, never this wrapper, or the cancel scope never unwinds.

    A subclass names the domain and its message; nothing else differs.
    """

    message = "The media operation was cancelled."

    def __init__(
        self,
        cancelled: BaseException,
        *,
        bus_outcome: str | None = None,
        pipeline_final_state: str | None = None,
        gstreamer_version: str | None = None,
    ) -> None:
        super().__init__(self.message)
        self.cancelled = cancelled
        self.bus_outcome = bus_outcome
        self.pipeline_final_state = pipeline_final_state
        self.gstreamer_version = gstreamer_version


class MediaOperationError(RuntimeError):
    """A stable failure of a media operation, carrying a registered code and its diagnostics.

    `code` must be a row in `docs/using/error-codes.md`. The diagnostic fields stay optional
    because a failure decided from discovered metadata has no pipeline to report on.
    """

    # The code, the message and the diagnostic fields, all but the first two keyword-only.
    def __init__(  # pylint: disable=too-many-arguments
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        bus_outcome: str | None = None,
        pipeline_final_state: str | None = None,
        gstreamer_version: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.bus_outcome = bus_outcome
        self.pipeline_final_state = pipeline_final_state
        self.gstreamer_version = gstreamer_version


class CodedMediaError(Protocol):
    """What a service needs from any coded media exception to build a failure from it.

    Structural on purpose: media discovery raises its own coded exception that carries no
    pipeline diagnostics, and both shapes reach the same handler.
    """

    code: str
    retryable: bool


#: Named once, because two stages here report it and both must agree that a deadline is ours: the
#: table below reports it for a native media stage, and `OperationFailure.external_stage` reports it
#: for a bound we imposed on a hosted call.
DEADLINE_EXCEEDED = "DEADLINE_EXCEEDED"

#: A hosted call whose predicted time, from this model's measured speed on this machine, exceeds what the
#: caller allowed: refused before any work rather than run until it runs out of time.
DEADLINE_TOO_SHORT = "DEADLINE_TOO_SHORT"

MEDIA_STAGE_CATEGORY_BY_CODE: Mapping[str, ErrorCategory] = {
    "SOURCE_UNAVAILABLE": "source",
    "SOURCE_NOT_FOUND": "source",
    "SOURCE_CHECKSUM_MISMATCH": "source",
    "SOURCE_LIMIT_EXCEEDED": "source",
    "UNSUPPORTED_MEDIA": "media",
    "NO_VIDEO_STREAM": "media",
    "NO_AUDIO_STREAM": "media",
    "MEDIA_CORRUPT": "media",
    "FRAME_NOT_FOUND": "media",
    "CAPACITY_EXCEEDED": "execution",
    DEADLINE_EXCEEDED: "execution",
    "IDEMPOTENCY_CONFLICT": "execution",
    "ARTIFACT_WRITE_FAILED": "artifact",
}
DEFAULT_MEDIA_STAGE_CATEGORY: ErrorCategory = "media"


def media_stage_category(code: str) -> ErrorCategory:
    """The category a *native media stage* reports for `code`.

    `docs/using/error-codes.md` owns the vocabulary and states that a category describes the
    failing stage rather than the code, so this table is per stage and is not a global mapping:
    the local inference stage reports `FRAME_NOT_FOUND`, `MEDIA_CORRUPT` and `DEADLINE_EXCEEDED`
    as `inference`, which is why `extract_visual_entities` names its own category instead of
    calling this. Adding an entry here does not settle what another stage reports.

    An unregistered code cannot be raised at all, so the default only covers a registered code
    reaching a media stage it does not belong to: `media`, the coarsest honest answer for a
    stage whose subject is the media.
    """

    return MEDIA_STAGE_CATEGORY_BY_CODE.get(code, DEFAULT_MEDIA_STAGE_CATEGORY)


@dataclass(frozen=True)
class OperationFailure:
    """One failing stage, described once, for a service to render as its own result type.

    Every service builds its error result from this, so the twelve-parameter constructors the
    services used to carry apiece are now one four-parameter one plus this value.
    """

    code: str | None
    category: ErrorCategory
    message: str
    retryable: bool = False
    status: Literal["error", "cancelled"] = "error"
    bus_outcome: str | None = None
    pipeline_final_state: str | None = None
    gstreamer_version: str | None = None

    @property
    def structured_error(self) -> StructuredError:
        return StructuredError(
            code=self.code,
            category=self.category,
            message=self.message,
            retryable=self.retryable,
        )

    @classmethod
    def source_unavailable(cls) -> "OperationFailure":
        """A source the caller may not reach.

        The message is deliberately identical for a missing and an unauthorized source; the
        registry keeps that collapse because it is what stops a caller enumerating sources.
        """

        return cls(
            code="SOURCE_UNAVAILABLE",
            category="source",
            message="The requested source is unavailable.",
        )

    @classmethod
    def source_policy(cls, code: str, message: str) -> "OperationFailure":
        return cls(code=code, category="source", message=message)

    @classmethod
    def idempotency_conflict(cls, message: str) -> "OperationFailure":
        return cls(code="IDEMPOTENCY_CONFLICT", category="execution", message=message)

    @classmethod
    def capacity_exceeded(cls) -> "OperationFailure":
        return cls(
            code="CAPACITY_EXCEEDED",
            category="execution",
            message="Media operation capacity is exhausted.",
            retryable=True,
        )

    @classmethod
    def cancelled(cls, diagnostics: MediaOperationCancelled | None = None) -> "OperationFailure":
        """Cancellation, which is a status and carries no code at all."""

        return cls(
            code=None,
            category="execution",
            message="The operation was cancelled.",
            retryable=True,
            status="cancelled",
            **_diagnostics(diagnostics),
        )

    @classmethod
    def deadline_too_short(cls, message: str) -> "OperationFailure":
        """A hosted call refused before any model work, because its predicted time cannot fit its budget.

        Not retryable: the same request predicts the same time. The message says how much work would fit,
        so the caller retries with less work or a longer budget, under a new idempotency key.
        """
        return cls(code=DEADLINE_TOO_SHORT, category="execution", message=message, retryable=False)

    @classmethod
    def deadline_exceeded(cls, diagnostics: object | None = None) -> "OperationFailure":
        return cls(
            code=DEADLINE_EXCEEDED,
            category="execution",
            message="The operation exceeded its deadline.",
            retryable=True,
            **_diagnostics(diagnostics),
        )

    @classmethod
    def media_stage(cls, error: CodedMediaError) -> "OperationFailure":
        return cls(
            code=error.code,
            category=media_stage_category(error.code),
            message=str(error),
            retryable=error.retryable,
            **_diagnostics(error),
        )

    @classmethod
    def inference_stage(cls, error: CodedMediaError) -> "OperationFailure":
        """A failure of the local inference stage, which is `inference` whatever the code says.

        The registry records this as a deliberate divergence from the media stage above: the same
        `FRAME_NOT_FOUND`, `MEDIA_CORRUPT` or `DEADLINE_EXCEEDED` reported by a decode-only
        operation is a `media` or `execution` failure there, because the category names the stage
        that failed.
        """

        return cls(
            code=error.code,
            category="inference",
            message=str(error),
            retryable=error.retryable,
            **_diagnostics(error),
        )

    @classmethod
    def external_stage(cls, error: CodedMediaError) -> "OperationFailure":
        """A failure of the call to the hosted inference endpoint: `external`, except one code.

        The category names the stage that failed, which is why the local model stage reports every
        code as `inference` above — and it is also why **`DEADLINE_EXCEEDED` is not `external` here**.
        A deadline is one we imposed, either as the operation's budget or as the operator's
        per-request transport bound, and the registry insists those are a different fact from the
        endpoint failing because a caller acts on them differently. Reporting the transport's expired
        read as `external` while our own expired budget arrived as `execution` gave one
        caller-visible fact two categories, on the *default* path: the endpoint's own timeout is
        shorter than the contract's ceiling, so the transport bound is the one that fires unless a
        caller lowers its budget below it. Both are `execution`, and
        `docs/using/error-codes.md` already carries that pair — no other code diverges.

        Structural rather than typed, like `media_stage` above: the exception this translates is
        raised in `inference/client.py`, and a shared failure vocabulary that imported the client
        would put a provider-facing module underneath every media tool. The message is carried
        through because the client's messages are **ours** — a provider's own error text never
        reaches one, which is the whole reason forwarding it here is safe.

        No pipeline diagnostics: no GStreamer graph is built for a hosted call, so there is no bus
        outcome or terminal state to report and inventing null fields would suggest there might be.
        """

        return cls(
            code=error.code,
            category="execution" if error.code == DEADLINE_EXCEEDED else "external",
            message=str(error),
            retryable=error.retryable,
        )

    @classmethod
    def artifact_write_failed(
        cls,
        message: str,
        diagnostics: object | None = None,
        *,
        retryable: bool = True,
    ) -> "OperationFailure":
        """One code, two outcomes, so retryability is a parameter rather than a constant.

        A write that failed because the volume was momentarily unwritable is worth retrying. Bytes
        that landed at a mode no consuming process can open never become readable, and telling that
        caller to retry spends its budget on a misconfigured mount. Defaulting to the retryable
        reading keeps every transient case unchanged.
        """

        return cls(
            code="ARTIFACT_WRITE_FAILED",
            category="artifact",
            message=message,
            retryable=retryable,
            **_diagnostics(diagnostics),
        )

    @classmethod
    def artifact_write_error(
        cls,
        error: Exception,
        message: str | None = None,
        diagnostics: object | None = None,
    ) -> "OperationFailure":
        """Take retryability from the exception, so a permanent store failure stays permanent.

        Structural rather than typed, for the reason `CodedMediaError` is: these handlers also catch
        `OSError`, which declares no retryability at all, and anything that does not declare one
        keeps the retryable reading it had before.

        **An `OSError`'s own text is never the message.** It names the absolute path inside the
        container and the workspace layout behind it (`[Errno 28] No space left on device:
        '/workspace/artifacts/...'`), which tells a caller about this deployment rather than about its
        request. The artifact store's own errors carry fixed sentences and pass through.

        **A refusal keeps its own sentence**, over the tool's generic one: `ArtifactRefusal` is how the
        store says which permanent outcome this is (an artifact no consumer can read, different bytes
        under a published name). "The frame artifacts could not be written." hid exactly that from a
        caller that then retried in vain.
        """

        if isinstance(error, ArtifactRefusal):
            message = str(error)
        elif message is None:
            message = _ARTIFACT_OS_ERROR_MESSAGE if isinstance(error, OSError) else str(error)
        return cls.artifact_write_failed(
            message,
            diagnostics,
            retryable=getattr(error, "retryable", True),
        )


_ARTIFACT_OS_ERROR_MESSAGE = "The artifacts could not be written."


class _Diagnostics(TypedDict):
    """The pipeline diagnostics an `OperationFailure` carries; spread into its constructor."""

    bus_outcome: str | None
    pipeline_final_state: str | None
    gstreamer_version: str | None


def _diagnostics(source: object | None) -> _Diagnostics:
    """The pipeline diagnostics `source` gathered, or nothing when there are none.

    Read structurally because the three carriers — a cancellation, a coded error, and a
    completed operation's own outcome dataclass — share the field names but no base, and media
    discovery's coded error has none of them.
    """

    return _Diagnostics(
        bus_outcome=getattr(source, "bus_outcome", None),
        pipeline_final_state=getattr(source, "pipeline_final_state", None),
        gstreamer_version=getattr(source, "gstreamer_version", None),
    )


def request_scope(context: LocalExecutionContext, tool_contract: str, key: str) -> IdempotencyScope:
    """Who is asking which tool what, in this server's workspace: the identity one idempotency key names.

    Every tool checks that a request names this server's workspace before it runs, so the workspace here
    is the context's own.
    """
    return IdempotencyScope(
        principal_id=context.identity.principal_id,
        tenant_id=context.identity.tenant_id,
        workspace_id=context.workspace_handle.workspace_id,
        tool_contract=tool_contract,
        key=key,
    )


# Keyword-only collaborators, each injected by the tool that runs the operation.
async def run_idempotent_operation(  # pylint: disable=too-many-arguments
    *,
    repository: IdempotencyRepository,
    scope: IdempotencyScope,
    request_hash: str,
    capacity: MediaOperationCapacity,
    execute: Callable[[str], Awaitable[ResultT]],
    error_result: Callable[[str, OperationFailure], ResultT],
    cancelled_error_type: type[MediaOperationCancelled],
) -> ResultT:
    """Run `execute` once per request identity, under the capacity gate, and record the outcome.

    The protocol clauses every artifact-producing operation follows, each of which a caller of this
    helper inherits rather than reimplements:

    - **Reserve in a loop.** A waiter whose owner vanished is told the reservation was abandoned
      and reserves again with a fresh operation id, rather than inheriting a dead one.
    - **Shield every terminal write.** Completing and abandoning a reservation happen inside a
      shielded scope, which is what lets a cancelled operation be recorded and replayed while an
      unexpected crash leaves the key free for a genuine retry.
    - **Record only what actually ran.** A cancellation is a terminal outcome and is recorded; a
      refusal at the capacity gate is not, because nothing ran and the code is retryable, so it
      abandons the reservation exactly as an unexpected failure does.
    - **Re-raise the original cancellation.** The recorded result is the cancelled one, and the
      exception that leaves is the caller's, never a wrapper.

    `cancelled_error_type` is the operation's own cancellation class, so an operation still
    reports the bus outcome and terminal state its pipeline reached before it stopped.
    """

    while True:
        operation_id = token_urlsafe(18)
        try:
            reservation = await repository.reserve(scope, request_hash, operation_id)
        except IdempotencyConflict as error:
            return error_result(error.operation_id, OperationFailure.idempotency_conflict(str(error)))
        if reservation.owner:
            break
        try:
            return cast(ResultT, await repository.wait(reservation))
        except IdempotencyReservationAbandoned:
            continue

    try:
        async with capacity.admit():
            result = await execute(operation_id)
    except CapacityExceeded:
        # A refusal at the gate is not a terminal outcome: nothing ran, and the registry declares
        # the code retryable. Recording it would replay the refusal for the life of the key, so a
        # correct retry loop would never make progress while the slot sat free.
        with CancelScope(shield=True):
            await repository.abandon(reservation)
        return error_result(operation_id, OperationFailure.capacity_exceeded())
    except cancelled_error_type as error:
        result = error_result(operation_id, OperationFailure.cancelled(error))
        with CancelScope(shield=True):
            await repository.complete(reservation, result)
        raise error.cancelled
    except get_cancelled_exc_class():
        result = error_result(operation_id, OperationFailure.cancelled())
        with CancelScope(shield=True):
            await repository.complete(reservation, result)
        raise
    except BaseException:
        with CancelScope(shield=True):
            await repository.abandon(reservation)
        raise
    with CancelScope(shield=True):
        await repository.complete(reservation, result)
    return result
