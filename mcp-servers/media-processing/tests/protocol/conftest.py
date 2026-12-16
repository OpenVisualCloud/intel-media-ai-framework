# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from contextlib import AbstractContextManager
from types import TracebackType

import anyio
import pytest


class _RecordedDeadline(AbstractContextManager[anyio.CancelScope]):
    """`anyio.fail_after` with no deadline of its own, keeping its scope where the test can expire it."""

    def __init__(self, scopes: list[anyio.CancelScope], shield: bool) -> None:
        self._manager = anyio.fail_after(None, shield)
        self._scopes = scopes

    def __enter__(self) -> anyio.CancelScope:
        scope = self._manager.__enter__()
        self._scopes.append(scope)
        return scope

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        self._scopes.pop()
        return self._manager.__exit__(exc_type, exc, traceback)


class NativeWorkDeadline:
    """Stands in for a service module's `fail_after`, and expires the service's own deadline when the test
    says native work has started.

    A fixed short budget also has to cover what the service does before native work, such as leasing and
    hashing the source in a worker thread, so on a slow or loaded host it can run out first. The test then
    sees a deadline from the wrong place, or none of the work it means to interrupt. Expiring the deadline
    from inside the fake adapter puts it within native work on any host, without waiting for a real one.
    """

    def __init__(self) -> None:
        self._scopes: list[anyio.CancelScope] = []

    def fail_after(self, _seconds: float | None, shield: bool = False) -> _RecordedDeadline:
        return _RecordedDeadline(self._scopes, shield)

    def expire(self) -> None:
        """Run out the service's deadline now: the next checkpoint inside its scope is cancelled."""
        assert len(self._scopes) == 1, "expire() belongs inside exactly one service deadline"
        self._scopes[0].deadline = anyio.current_time()


@pytest.fixture
def native_work_deadline() -> NativeWorkDeadline:
    return NativeWorkDeadline()
