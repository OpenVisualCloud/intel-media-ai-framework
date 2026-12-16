# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`sample_frames`' pre-encode filter in interval mode, driven with fake pad-probe infos on a bare host.

The filter drops, on the streaming thread, the decoded frames no target needs before they are scaled
and encoded. A dropped frame never reaches the sink's timestamp check, so the filter applies that check
itself and records a break for the pumping thread to raise; the integration layer proves the kept
output is unchanged on clean sources, and these tests hold the paths no clean source reaches.
"""

from pathlib import Path
from typing import cast

import pytest

from media_mcp.pipelines.frames import FrameSamplingError, frame_selection
from media_mcp.pipelines.gst_frames import _IntervalFrameCapture
from media_mcp.pipelines.gst_graph import READ_THE_BUS
from media_mcp.pipelines.gst_support import TIMESTAMP_DISCONTINUITY
from media_mcp.pipelines.lifecycle import GstPipelineLifecycle

#: Interval mode over two seconds at one frame a second: targets at 0 and 1 s.
_SELECTION = frame_selection(mode="interval", start_ns=0, end_ns=2_000_000_000, interval_ns=1_000_000_000, max_frames=4)
_FRAME_NS = 40_000_000
_SECOND_NS = 1_000_000_000


class _Gst:
    """Only the toolkit surface the interval capture's `attach`, probe, and pull touch."""

    CLOCK_TIME_NONE = 2**64 - 1

    class BufferFlags:
        DISCONT = "discont"

    class PadProbeType:
        BUFFER = 1
        EVENT_DOWNSTREAM = 2
        EVENT_FLUSH = 4

    class EventType:
        SEGMENT = "segment"
        FLUSH_START = "flush-start"
        FLUSH_STOP = "flush-stop"

    class PadProbeReturn:
        OK = "ok"
        DROP = "drop"


class _Buffer:
    def __init__(self, pts: int, duration: int = _FRAME_NS) -> None:
        self.pts = pts
        self.duration = duration

    def has_flags(self, _flag: str) -> bool:
        return False


class _Event:
    def __init__(self, event_type: str) -> None:
        self.type = event_type


class _Info:
    def __init__(self, buffer: _Buffer | None = None, event: str | None = None) -> None:
        self._buffer = buffer
        self._event = None if event is None else _Event(event)
        self.type = _Gst.PadProbeType.BUFFER if event is None else _Gst.PadProbeType.EVENT_DOWNSTREAM

    def get_buffer(self) -> _Buffer | None:
        return self._buffer

    def get_event(self) -> _Event | None:
        return self._event


class _Pad:
    def add_probe(self, _probe_type: int, _callback: object) -> int:
        return 1


class _Element:
    """The scale element's pad, and an appsink with nothing waiting."""

    def get_static_pad(self, _name: str) -> _Pad:
        return _Pad()

    def emit(self, _signal: str, _timeout_ns: int) -> None:
        return None


class _Lifecycle:
    def track_probe(self, _pad: object, _probe_id: int) -> None:
        """The registry is asserted elsewhere; these tests drive the probe itself."""


class _Filter:
    """One attached capture and the probe it installed, called the way the streaming thread would."""

    def __init__(self, tmp_path: Path) -> None:
        self.capture = _IntervalFrameCapture(
            tmp_path / "source.mp4",
            tuple(tmp_path / f"frame-{index}.jpg" for index in range(2)),
            _SELECTION,
            320,
            240,
        )
        self.capture.attach(
            _Gst, {"scale": _Element(), "sink": _Element()}, lifecycle=cast(GstPipelineLifecycle, _Lifecycle())
        )

    def frames(self, *pts_ns: int) -> list[str]:
        return [self.capture._before_encode(None, _Info(_Buffer(pts))) for pts in pts_ns]

    def frame(self, buffer: _Buffer) -> str:
        return self.capture._before_encode(None, _Info(buffer))

    def event(self, event_type: str) -> None:
        assert self.capture._before_encode(None, _Info(event=event_type)) == _Gst.PadProbeReturn.OK


def test_the_filter_drops_the_frames_no_target_needs_and_counts_only_those(tmp_path) -> None:
    """The first frame after a segment and the first at or after each target pass; the rest drop."""
    probe = _Filter(tmp_path)
    probe.event(_Gst.EventType.SEGMENT)

    returns = probe.frames(0, _FRAME_NS, 2 * _FRAME_NS, _SECOND_NS, _SECOND_NS + _FRAME_NS)

    assert returns == ["ok", "drop", "drop", "ok", "drop"]
    assert probe.capture.dropped_before_encode_count == 3
    assert probe.capture.consume(100_000_000) is READ_THE_BUS


def test_a_repeated_timestamp_on_a_dropped_frame_still_refuses_the_run(tmp_path) -> None:
    """The probe cannot raise on the streaming thread: it records the break and passes that frame and
    every later one, and the pumping thread raises it from the next `consume` and again from `finish`,
    so a source with a repeat the filter would have dropped is refused as it is without the filter."""
    probe = _Filter(tmp_path)
    probe.event(_Gst.EventType.SEGMENT)

    returns = probe.frames(0, _FRAME_NS, _FRAME_NS, 2 * _FRAME_NS)

    assert returns == ["ok", "drop", "ok", "ok"]
    assert probe.capture.dropped_before_encode_count == 1
    with pytest.raises(FrameSamplingError) as in_consume:
        probe.capture.consume(100_000_000)
    assert (in_consume.value.code, str(in_consume.value)) == ("UNSUPPORTED_MEDIA", TIMESTAMP_DISCONTINUITY)
    with pytest.raises(FrameSamplingError) as in_finish:
        probe.capture.finish()
    assert (in_finish.value.code, str(in_finish.value)) == ("UNSUPPORTED_MEDIA", TIMESTAMP_DISCONTINUITY)


def test_the_seeks_flush_restarts_the_filter(tmp_path) -> None:
    """Pre-roll decodes from the start before the seek and the flush discards it, so after `FLUSH_STOP`
    the targets are owed again and the timestamps start over without counting as a repeat."""
    probe = _Filter(tmp_path)
    probe.event(_Gst.EventType.SEGMENT)
    assert probe.frames(0, _FRAME_NS, _SECOND_NS) == ["ok", "drop", "ok"]

    probe.event(_Gst.EventType.FLUSH_START)
    probe.event(_Gst.EventType.FLUSH_STOP)
    probe.event(_Gst.EventType.SEGMENT)
    # The same instants again: no repeat, and both targets are owed again.
    assert probe.frames(0, _FRAME_NS, _SECOND_NS) == ["ok", "drop", "ok"]

    assert probe.capture.dropped_before_encode_count == 2
    assert probe.capture.consume(100_000_000) is READ_THE_BUS


@pytest.mark.parametrize("duration", [_Gst.CLOCK_TIME_NONE, 0])
def test_a_dropped_frame_without_a_duration_still_refuses_the_run(tmp_path, duration: int) -> None:
    """The sink refuses a frame with no usable duration, so the filter refuses one it drops too, with
    the sink's own reason: a source in which only some frames lack a duration is not usable either."""
    probe = _Filter(tmp_path)
    probe.event(_Gst.EventType.SEGMENT)

    assert probe.frames(0) == ["ok"]
    assert probe.frame(_Buffer(_FRAME_NS, duration=duration)) == "ok", "passed, as every frame after a break"
    assert probe.frames(2 * _FRAME_NS) == ["ok"]

    with pytest.raises(FrameSamplingError) as refused:
        probe.capture.consume(100_000_000)
    assert (refused.value.code, str(refused.value)) == (
        "UNSUPPORTED_MEDIA",
        "The video stream does not provide frame durations.",
    )
