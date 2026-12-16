# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Which decoded frames `track_objects` analyses: inside the range, and no denser than 30 a second."""

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest

from media_mcp.contracts.tracks import MAX_TRACK_FRAMES, MAX_TRACK_RANGE_NS
from media_mcp.pipelines.gst_support import InferenceThreads
from media_mcp.pipelines.gst_tracks import _TrackingOperation, thinning_probe
from media_mcp.pipelines.lifecycle import GstPipelineLifecycle
from media_mcp.pipelines.tracks import (
    AnalysisRateGate,
    InferenceStage,
    TrackingAnalysisRequest,
    TrackingError,
)

SECOND = 1_000_000_000


def _admitted(gate: AnalysisRateGate, instants: list[int], end_ns: int) -> list[int]:
    return [pts for pts in instants if gate.admit(pts) and pts < end_ns]


def test_every_frame_of_a_30_fps_source_with_rounded_timestamps_is_analysed() -> None:
    """A 30 frames/s muxer rounds each timestamp, so neighbours sit 33,333,333 or 33,333,334 ns apart.
    Spacing them by the exact period would drop every third one."""
    for rounding in (round, int):
        instants = [rounding(index * SECOND / 30) for index in range(300)]
        gate = AnalysisRateGate(0, MAX_TRACK_RANGE_NS)

        assert _admitted(gate, instants, MAX_TRACK_RANGE_NS) == [pts for pts in instants if pts < MAX_TRACK_RANGE_NS]


def test_a_30_fps_source_fills_the_bounded_range_without_passing_the_frame_bound() -> None:
    for offset in (0, 1, 16_666_667, 33_333_332):
        instants = [offset + round(index * SECOND / 30) for index in range(400)]
        gate = AnalysisRateGate(offset, offset + MAX_TRACK_RANGE_NS)

        assert len(_admitted(gate, instants, offset + MAX_TRACK_RANGE_NS)) == MAX_TRACK_FRAMES


def test_a_60_fps_source_is_analysed_at_30() -> None:
    instants = [round(index * SECOND / 60) for index in range(120)]
    gate = AnalysisRateGate(0, 2 * SECOND)

    admitted = _admitted(gate, instants, 2 * SECOND)

    assert admitted == instants[::2]
    assert min(b - a for a, b in zip(admitted, admitted[1:])) >= SECOND // 30


def test_a_29_97_fps_source_keeps_every_frame() -> None:
    instants = [round(index * 1001 * SECOND / 30000) for index in range(90)]
    gate = AnalysisRateGate(0, 3 * SECOND + 100_000_000)

    assert _admitted(gate, instants, 3 * SECOND + 100_000_000) == instants


def test_frames_before_the_range_and_untimed_frames_are_never_analysed() -> None:
    gate = AnalysisRateGate(SECOND, 2 * SECOND)

    assert not gate.admit(None)
    assert not gate.admit(SECOND - 1)
    assert gate.admit(SECOND)


def test_a_frame_at_or_past_the_end_always_passes_so_the_range_can_complete() -> None:
    gate = AnalysisRateGate(0, SECOND)

    assert gate.admit(SECOND - 10)
    # Closer than one period to the last analysed frame, and still passed: it ends the range.
    assert gate.admit(SECOND)
    assert gate.admit(SECOND + 5)


def test_a_reset_forgets_the_frames_seen_before_a_seek() -> None:
    gate = AnalysisRateGate(0, SECOND)
    assert gate.admit(100)

    gate.reset()

    assert gate.admit(200)


def test_while_a_seek_is_pending_only_the_frame_the_pre_roll_needs_reaches_the_models() -> None:
    """Nothing may be inside the models when the seek's flush arrives.

    Measured on the B-frame fixture with three runs at once: frames admitted before the seek were
    still inside `gvadetect` at the flush, and it pushed their outputs afterwards, so the range was
    answered from frames decoded before the seek and began at 3.067 s, in 10 of 15 runs. Before the
    seek, the gate passes one frame, whatever its time, so the sink can pre-roll, and drops the rest.
    """
    gate = AnalysisRateGate(3 * SECOND, 4 * SECOND, awaiting_seek=True)

    assert gate.admit(66_666_666), "the sink needs one frame to pre-roll on"
    assert not any(gate.admit(pts) for pts in (100_000_000, 3 * SECOND, 3_033_333_333))

    gate.reset()  # the seek's flush reached the pad

    assert not gate.admit(2_966_666_666)
    assert gate.admit(3 * SECOND) and gate.admit(3_033_333_333)


class _Gst:
    CLOCK_TIME_NONE = 2**64 - 1

    class PadProbeType:
        BUFFER, EVENT_FLUSH = 16, 4096

    class PadProbeReturn:
        OK, DROP = "ok", "drop"

    class EventType:
        FLUSH_STOP, SEGMENT = "flush-stop", "segment"


class _Info:
    def __init__(self, *, pts: int | None = None, event: str | None = None) -> None:
        self.type = _Gst.PadProbeType.BUFFER if event is None else _Gst.PadProbeType.EVENT_FLUSH
        self._pts, self._event = pts, event

    def get_buffer(self):
        return None if self._event else type("Buffer", (), {"pts": self._pts})()

    def get_event(self):
        return type("Event", (), {"type": self._event})() if self._event else None


def test_the_thinning_probe_forgets_pre_seek_frames_when_the_seeks_flush_reaches_it() -> None:
    """Reset where the frames are, not from the application thread.

    Measured on the B-frame fixture under load: a frame decoded before the flushing seek crossed the
    probe after the application had reset the gate, so the seek's own frames at 3.000 s and 3.033 s
    were dropped as too close to it and the range began at 3.067 s, in 4 of 15 runs.
    """
    gate = AnalysisRateGate(3 * SECOND, 4 * SECOND)
    probe = thinning_probe(_Gst, gate)
    gate.reset()
    # A pre-seek frame crossing after the application's reset re-arms the spacing...
    assert probe(None, _Info(pts=3_033_333_333)) == "ok"
    # ...and the seek's flush, serialized after it on this pad, clears it again.
    assert probe(None, _Info(event=_Gst.EventType.FLUSH_STOP)) == "ok"

    assert probe(None, _Info(pts=3 * SECOND)) == "ok"
    assert probe(None, _Info(pts=3_033_333_333)) == "ok"
    assert probe(None, _Info(pts=3_040_000_000)) == "drop"
    assert probe(None, _Info(pts=_Gst.CLOCK_TIME_NONE)) == "drop"


class _Pad:
    def __init__(self) -> None:
        self.probes: list[tuple[int, Callable[[Any, Any], Any]]] = []

    def add_probe(self, mask: int, callback: Callable[[Any, Any], Any]) -> int:
        self.probes.append((mask, callback))
        return 1


class _Element:
    def __init__(self, pad: _Pad) -> None:
        self._pad = pad

    def get_static_pad(self, _name) -> _Pad:
        return self._pad


class _Lifecycle:
    def __init__(self) -> None:
        self.tracked: list[tuple[object, int]] = []

    def track_probe(self, pad, probe_id) -> None:
        self.tracked.append((pad, probe_id))


def _operation(start_ns: int) -> _TrackingOperation:
    stage = InferenceStage(Path("/m.xml"), None, "CPU", "auto", None)
    request = TrackingAnalysisRequest(
        source_path=Path("/s.mp4"),
        start_ns=start_ns,
        end_ns=start_ns + SECOND,
        detector=stage,
        reid=stage,
        camera_motion_exclusions=(),
        colour_every=3,
        corners_every=3,
        min_box_height_px=40.0,
    )
    return _TrackingOperation(request, InferenceThreads(), *(cast(Any, None),) * 3)


def test_the_adapter_wires_the_pending_seek_gate_onto_the_detector_with_flush_events() -> None:
    """The wiring, not only the decision: the probe the adapter registers sees flush events, its
    `reset` before the seek leaves the gate pending, and only the seek's own flush releases it."""
    pad, decoded = _Pad(), _Pad()
    lifecycle = _Lifecycle()
    operation = _operation(3 * SECOND)

    operation.attach(
        _Gst,
        {"detect": _Element(pad), "convert": _Element(decoded), "sink": object()},
        cast(GstPipelineLifecycle, lifecycle),
    )

    ((mask, probe),) = pad.probes  # pylint: disable=unbalanced-tuple-unpacking  # the adapter adds exactly one
    assert mask & _Gst.PadProbeType.BUFFER and mask & _Gst.PadProbeType.EVENT_FLUSH
    # The timestamp guard sits ahead of the thinning, where decoded frames enter the chain.
    assert len(decoded.probes) == 1
    assert lifecycle.tracked == [(pad, 1), (decoded, 1)]
    assert probe(pad, _Info(pts=66_666_666)) == "ok", "the pre-roll frame reaches the model"
    operation.reset()  # the runner's reset before the seek, on the worker thread
    assert probe(pad, _Info(pts=3 * SECOND)) == "drop", "still pending: a pre-seek frame stays out"
    assert probe(pad, _Info(event=_Gst.EventType.FLUSH_STOP)) == "ok"
    assert probe(pad, _Info(pts=3 * SECOND)) == "ok"


def test_a_range_from_the_start_needs_no_seek_and_gates_normally_from_the_first_frame() -> None:
    pad = _Pad()
    operation = _operation(0)

    operation.attach(
        _Gst,
        {"detect": _Element(pad), "convert": _Element(_Pad()), "sink": object()},
        cast(GstPipelineLifecycle, _Lifecycle()),
    )

    ((_, probe),) = pad.probes  # pylint: disable=unbalanced-tuple-unpacking  # the adapter adds exactly one
    assert probe(pad, _Info(pts=0)) == "ok"
    assert probe(pad, _Info(pts=10_000_000)) == "drop"
    assert probe(pad, _Info(pts=33_333_333)) == "ok"


class _Sink:
    """One sample waiting, which a refusal must not record."""

    def emit(self, _signal, _slice_ns):
        return object()


def _with_a_timestamp_defect(operation):
    operation._timestamps.observe(100_000_000, discontinuity=False)
    operation._timestamps.observe(100_000_000, discontinuity=False)
    return operation


def test_tracking_refuses_a_timestamp_defect_on_the_next_pull_and_when_the_source_runs_out() -> None:
    operation = _with_a_timestamp_defect(_operation(0))
    operation.attach(
        _Gst,
        {"detect": _Element(_Pad()), "convert": _Element(_Pad()), "sink": _Sink()},
        cast(GstPipelineLifecycle, _Lifecycle()),
    )

    for step in (lambda: operation.consume(1_000), operation.end_of_stream):
        with pytest.raises(TrackingError) as refused:
            step()
        assert refused.value.code == "UNSUPPORTED_MEDIA"
        assert str(refused.value) == "The video stream contains a timestamp discontinuity."
    assert operation.frames == []
