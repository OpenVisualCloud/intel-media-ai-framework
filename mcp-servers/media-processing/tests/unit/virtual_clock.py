# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""An asyncio loop whose clock is virtual, so a test's timing cannot depend on how fast the host runs.

Every anyio deadline on the asyncio backend reads `loop.time()` and schedules with `loop.call_at`.
Here `time()` only moves when the loop would otherwise sleep with nothing to do: it then jumps
straight to the next timer instead of waiting for it. A process the host pauses cannot move that
clock, and a scripted "never answers" costs no real time.

Work in an anyio worker thread is the one thing the loop must really wait for, since only the thread
can finish it; while any is in flight the loop sleeps for real and the clock stands still.
"""

import asyncio
from typing import Any

import anyio.to_thread


class _JumpingSelector:
    """Wraps the loop's selector: a sleep with nothing to wait for becomes a jump of the clock."""

    def __init__(self, loop: "VirtualClockLoop", selector: Any) -> None:
        self._loop = loop
        self._selector = selector

    def select(self, timeout: float | None = None) -> Any:
        if timeout is None or timeout <= 0:
            return self._selector.select(timeout)
        events = self._selector.select(0)
        if events or anyio.to_thread.current_default_thread_limiter().borrowed_tokens:
            return events or self._selector.select(timeout)
        self._loop.advance(timeout)
        return events

    def __getattr__(self, name: str) -> Any:
        return getattr(self._selector, name)


class VirtualClockLoop(asyncio.SelectorEventLoop):
    """A selector loop on a clock that starts at zero and advances only by jumping to the next timer."""

    def __init__(self) -> None:
        super().__init__()
        self._now = 0.0
        self._selector = _JumpingSelector(self, self._selector)

    def time(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        """Move the clock forward; the next timer is then due."""
        self._now += seconds


#: The `anyio_backend` a test module returns to run on this loop.
BACKEND = ("asyncio", {"loop_factory": VirtualClockLoop})
