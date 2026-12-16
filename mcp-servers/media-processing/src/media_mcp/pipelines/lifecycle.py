# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from threading import Thread
from typing import Any

# The terminal transition drives every element through PAUSED and READY and joins the
# streaming threads on the way, so how long it takes is not this process's to decide. Fifteen
# seconds is far beyond any transition that is still making progress — the read-back of an
# already-completed one is bounded at a single second below — and short enough that a pipeline
# that will never reach NULL is reported rather than waited on for the life of the process.
_TRANSITION_TIMEOUT_SECONDS = 15.0


class GstPipelineLifecycle:
    def __init__(
        self,
        pipeline,
        gst,
        observer: Callable[[str], None] | None = None,
        *,
        transition_timeout_seconds: float = _TRANSITION_TIMEOUT_SECONDS,
    ) -> None:
        self._pipeline = pipeline
        self._gst = gst
        self._observer = observer
        self._handlers: list[tuple[Any, int]] = []
        self._probes: list[tuple[Any, int]] = []
        self._transition_timeout_seconds = transition_timeout_seconds
        self._closed = False
        self.final_state: str | None = None

    def track_handler(self, element, handler_id: int) -> None:
        self._handlers.append((element, handler_id))

    def track_probe(self, pad, probe_id: int) -> None:
        self._probes.append((pad, probe_id))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.final_state = self._reach_null_state()
        finally:
            for pad, probe_id in reversed(self._probes):
                pad.remove_probe(probe_id)
            for element, handler_id in reversed(self._handlers):
                element.disconnect(handler_id)
        if self.final_state is not None and self._observer is not None:
            self._observer(self.final_state)

    def _reach_null_state(self) -> str | None:
        """Reach NULL under a bound and read the state back, or report nothing.

        The read-back is only attempted once the request has returned: asking a pipeline for
        its state while its own transition is still in flight queues behind the same element
        state lock, so a bound placed there would be lost a second time.
        """
        if not self._request_null_state():
            return None
        state = self._pipeline.get_state(self._gst.SECOND).state
        return "NULL" if state == self._gst.State.NULL else None

    def _request_null_state(self) -> bool:
        """Request NULL from a separate thread, and report whether that request returned.

        `set_state` is itself unbounded, so a bound placed after it protects nothing: the
        only way to bound the step is to wait for it somewhere it is not running. The thread
        is a daemon because a pipeline that never terminates must not hold the process open,
        and it keeps its reference to that pipeline deliberately — the pipeline really is
        still alive, and `False` here is what says so.
        """
        transition = Thread(
            target=self._pipeline.set_state,
            args=(self._gst.State.NULL,),
            name="gst-null-transition",
            daemon=True,
        )
        transition.start()
        transition.join(self._transition_timeout_seconds)
        return not transition.is_alive()
