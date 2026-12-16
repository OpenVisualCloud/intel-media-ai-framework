# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from threading import Event, Thread
from types import SimpleNamespace

from media_mcp.pipelines.lifecycle import GstPipelineLifecycle


class FakeGst:
    SECOND = 1_000_000_000

    class State:
        NULL = "NULL"


class DeadlockedPipeline:
    """A pipeline whose terminal transition never returns.

    This is what a real one does when the transition cannot complete: it joins the streaming
    threads on the way to NULL and waits for one that will never finish. The whole native
    stack is substituted on purpose — the bound belongs to the controller, so proving it
    needs no GStreamer, no model, and no timing luck.
    """

    def __init__(self, released: Event) -> None:
        self._released = released
        self.requested_states: list[str] = []
        self.state_reads = 0

    def set_state(self, state):
        self.requested_states.append(state)
        self._released.wait()

    def get_state(self, timeout_ns):
        self.state_reads += 1
        return SimpleNamespace(state=FakeGst.State.NULL)


class ConnectedElement:
    def __init__(self) -> None:
        self.disconnected: list[int] = []

    def disconnect(self, handler_id):
        self.disconnected.append(handler_id)


class ProbedPad:
    def __init__(self) -> None:
        self.removed: list[int] = []

    def remove_probe(self, probe_id):
        self.removed.append(probe_id)


def test_close_bounds_a_terminal_transition_that_never_returns() -> None:
    released = Event()
    pipeline = DeadlockedPipeline(released)
    element = ConnectedElement()
    pad = ProbedPad()
    announced: list[str] = []
    lifecycle = GstPipelineLifecycle(
        pipeline,
        FakeGst,
        announced.append,
        transition_timeout_seconds=0.05,
    )
    lifecycle.track_handler(element, 7)
    lifecycle.track_probe(pad, 11)

    closing = Thread(target=lifecycle.close, name="close-under-test", daemon=True)
    closing.start()
    # A generous deadline is a deadlock breaker, not a promptness bound. A `close` with no
    # bound of its own never returns at all, and running it on a thread here is what turns
    # that into a failing assertion instead of a hung suite.
    closing.join(10)
    bounded = not closing.is_alive()
    # Everything the controller reported has to be read before the transition is released,
    # because an unbounded `close` finishes and reports a healthy teardown the moment it is,
    # and every assertion below would then hold for the defect too.
    observed = (
        lifecycle.final_state,
        list(announced),
        pipeline.state_reads,
        list(pad.removed),
        list(element.disconnected),
    )
    released.set()
    closing.join(10)

    assert bounded
    # The reported terminal state is the only proof of teardown: this pipeline never reached
    # NULL, so nothing is reported and the observer is never announced. The read-back is not
    # even attempted, because asking a pipeline for its state while its own transition is
    # still in flight queues behind the same state lock and loses the bound a second time.
    assert observed == (None, [], 0, [11], [7])
    # Handlers and probes are still released, and the transition is requested exactly once.
    assert pipeline.requested_states == [FakeGst.State.NULL]
