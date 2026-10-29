"""The in-memory idempotency store, and how long it remembers a terminal result.

**Only a terminal record is ever evicted.** A running record is the one concurrent callers wait on,
so dropping it would let a second execution of the same request start beside the first. A terminal
record is kept for `retention_seconds` after its last use — its completion or its latest replay — and
at most `max_terminal_records` of them are kept, the least recently used going first. Both bounds are
needed: the time-to-live alone lets a live session that mints a fresh key per segment grow the store
for a whole day, and the count alone would let a quiet server hold a result forever.

Eviction is lazy and happens under the lock on `reserve` and `complete`, so there is no background
task to cancel and nothing blocks the event loop: the terminal records are kept in last-use order, so
each pass pops expired records off the front and stops at the first live one. The clock is monotonic
and injectable, so a test advances time instead of sleeping.

**A retained result is kept as its compressed JSON, not as the live model.** Measured on 2026-10-13 in
the `media-processing-mcp:intel` image: a server alternating `track_objects` and `run_frame_ocr` on 6 s
segments grew by about 2 MB per call while it retained replies and stayed flat within 4 MB over 80
calls when it did not. A live reply's floats and lists cost several times its serialization. A model
is therefore stored as `zlib` over `model_dump_json()` and rebuilt with `model_validate_json` on each
replay: an equal result of the same type, at the cost of a few milliseconds per completion and replay.
Anything that is not a pydantic model is kept as it is.

`docs/using/contract-semantics.md` owns the replay promise these bounds implement.
"""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
import zlib
from math import isfinite
from time import monotonic
from typing import Protocol

from anyio import Event, Lock
from pydantic import BaseModel

#: How long a terminal result replays after its last use: the workspace retention period
#: `docs/using/contract-semantics.md` documents, 24 hours.
DEFAULT_RETENTION_SECONDS = 24 * 60 * 60
#: How many terminal results are kept at once. A result is a typed record of references and
#: evidence and never carries media bytes; the soak's RSS gate is what measures the figure.
DEFAULT_MAX_TERMINAL_RECORDS = 4096


@dataclass(frozen=True)
class IdempotencyScope:
    principal_id: str
    tenant_id: str
    workspace_id: str
    tool_contract: str
    key: str


class IdempotencyConflict(RuntimeError):
    def __init__(self, operation_id: str) -> None:
        self.operation_id = operation_id
        super().__init__("The idempotency key conflicts with an existing request.")


class IdempotencyReservationAbandoned(RuntimeError):
    pass


@dataclass(frozen=True)
class _Stored:
    """A pydantic result as it is retained: its type and its compressed JSON."""

    model: type[BaseModel]
    payload: bytes

    @classmethod
    def of(cls, result: object) -> object:
        if not isinstance(result, BaseModel):
            return result
        # Level 1: replies are mostly repeated keys and grid digits, which compress well at once.
        return cls(type(result), zlib.compress(result.model_dump_json().encode("utf-8"), 1))

    def restore(self) -> BaseModel:
        return self.model.model_validate_json(zlib.decompress(self.payload))


@dataclass
class _Entry:
    request_hash: str
    operation_id: str
    completed: Event
    result: object | None = None


@dataclass(frozen=True)
class IdempotencyReservation:
    scope: IdempotencyScope
    request_hash: str
    operation_id: str
    owner: bool
    entry: _Entry


class IdempotencyRepository(Protocol):
    async def reserve(
        self,
        scope: IdempotencyScope,
        request_hash: str,
        operation_id: str,
    ) -> IdempotencyReservation: ...

    async def wait(self, reservation: IdempotencyReservation) -> object: ...

    async def complete(
        self, reservation: IdempotencyReservation, result: object
    ) -> None: ...

    async def abandon(self, reservation: IdempotencyReservation) -> None: ...


class InMemoryIdempotencyRepository:
    def __init__(
        self,
        *,
        retention_seconds: float = DEFAULT_RETENTION_SECONDS,
        max_terminal_records: int = DEFAULT_MAX_TERMINAL_RECORDS,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        # NaN fails every comparison, so it would expire every record on the next reserve.
        if not isfinite(retention_seconds) or retention_seconds <= 0:
            raise ValueError("retention_seconds must be finite and positive")
        if max_terminal_records <= 0:
            raise ValueError("max_terminal_records must be positive")
        self._entries: dict[IdempotencyScope, _Entry] = {}
        # Terminal records only, oldest last use first, valued by that last use.
        self._terminal: OrderedDict[IdempotencyScope, float] = OrderedDict()
        self._retention_seconds = retention_seconds
        self._max_terminal_records = max_terminal_records
        self._clock = clock
        self._lock = Lock()

    async def reserve(
        self,
        scope: IdempotencyScope,
        request_hash: str,
        operation_id: str,
    ) -> IdempotencyReservation:
        async with self._lock:
            now = self._clock()
            self._evict_expired(now)
            entry = self._entries.get(scope)
            if entry is None:
                entry = _Entry(
                    request_hash=request_hash,
                    operation_id=operation_id,
                    completed=Event(),
                )
                self._entries[scope] = entry
                return IdempotencyReservation(
                    scope, request_hash, operation_id, True, entry
                )
            if entry.request_hash != request_hash:
                raise IdempotencyConflict(entry.operation_id)
            if scope in self._terminal:
                self._mark_used(scope, now)
            return IdempotencyReservation(
                scope, request_hash, entry.operation_id, False, entry
            )

    async def wait(self, reservation: IdempotencyReservation) -> object:
        await reservation.entry.completed.wait()
        result = reservation.entry.result
        if result is None:
            raise IdempotencyReservationAbandoned
        return result.restore() if isinstance(result, _Stored) else result

    async def complete(
        self, reservation: IdempotencyReservation, result: object
    ) -> None:
        stored = _Stored.of(result)
        async with self._lock:
            reservation.entry.result = stored
            reservation.entry.completed.set()
            if self._entries.get(reservation.scope) is reservation.entry:
                now = self._clock()
                self._mark_used(reservation.scope, now)
                self._evict_expired(now)
                self._evict_over_bound()

    async def abandon(self, reservation: IdempotencyReservation) -> None:
        async with self._lock:
            if self._entries.get(reservation.scope) is reservation.entry:
                del self._entries[reservation.scope]
            reservation.entry.completed.set()

    def _mark_used(self, scope: IdempotencyScope, now: float) -> None:
        self._terminal[scope] = now
        self._terminal.move_to_end(scope)

    def _evict_expired(self, now: float) -> None:
        while self._terminal:
            scope, last_used = next(iter(self._terminal.items()))
            if now - last_used < self._retention_seconds:
                return
            self._evict(scope)

    def _evict_over_bound(self) -> None:
        while len(self._terminal) > self._max_terminal_records:
            self._evict(next(iter(self._terminal)))

    def _evict(self, scope: IdempotencyScope) -> None:
        del self._terminal[scope]
        del self._entries[scope]
