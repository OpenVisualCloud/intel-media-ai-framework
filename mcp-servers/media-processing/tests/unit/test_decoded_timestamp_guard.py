# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Which decoded timestamps break a range for `track_objects` and `detect_video_events`.

The guard watches frames ahead of the stage that would hide a break, records the first one, and lets
the pumping thread refuse the run with it. Its media boundary is proved by
`tests/integration/test_timestamp_discontinuity.py`; these cases prove the decision.
"""

from collections.abc import Callable
from typing import Any

from media_mcp.pipelines.gst_support import (
    TIMESTAMP_DISCONTINUITY,
    DecodedTimestampGuard,
    track_timestamp_guard,
)

SECOND = 1_000_000_000
FRAME = 33_333_333


def _observed(guard: DecodedTimestampGuard, *frames: int | tuple[int | None, bool]) -> str | None:
    for frame in frames:
        pts, flagged = frame if isinstance(frame, tuple) else (frame, False)
        guard.observe(pts, discontinuity=flagged)
    return guard.defect


def test_a_repeated_timestamp_inside_the_range_is_a_defect_and_stays_one() -> None:
    guard = DecodedTimestampGuard(0, SECOND)

    assert _observed(guard, 100_000_000, 100_000_000) == TIMESTAMP_DISCONTINUITY
    assert _observed(guard, 133_333_333, 166_666_666) == TIMESTAMP_DISCONTINUITY


def test_increasing_timestamps_with_a_variable_gap_are_continuous() -> None:
    guard = DecodedTimestampGuard(0, SECOND)

    assert _observed(guard, 0, FRAME, 2 * FRAME, 500_000_000, 500_000_001) is None


def test_the_first_frame_may_carry_the_discontinuity_flag_and_no_later_one_may() -> None:
    guard = DecodedTimestampGuard(0, SECOND)

    assert _observed(guard, (0, True), FRAME) is None
    assert _observed(guard, (2 * FRAME, True)) == TIMESTAMP_DISCONTINUITY


def test_a_break_among_the_frames_decoded_before_the_range_is_not_the_ranges() -> None:
    guard = DecodedTimestampGuard(3 * SECOND, 4 * SECOND)

    assert _observed(guard, 2 * SECOND, 2 * SECOND, 2 * SECOND + FRAME, 3 * SECOND) is None


def test_a_break_into_the_range_is_the_ranges() -> None:
    """The frames before the range are followed, so the first one inside is judged against them."""
    guard = DecodedTimestampGuard(3 * SECOND, 4 * SECOND)

    assert _observed(guard, 3 * SECOND + FRAME, 3 * SECOND) == TIMESTAMP_DISCONTINUITY


def test_a_frame_going_back_before_the_start_once_the_range_began_is_a_defect() -> None:
    guard = DecodedTimestampGuard(3 * SECOND, 4 * SECOND)

    assert _observed(guard, 3 * SECOND, 2 * SECOND) == TIMESTAMP_DISCONTINUITY


def test_nothing_after_the_first_frame_at_or_past_the_end_is_judged() -> None:
    guard = DecodedTimestampGuard(0, SECOND)

    assert _observed(guard, SECOND - FRAME, SECOND, SECOND, 0) is None


def test_a_frame_past_the_end_that_breaks_from_the_range_is_still_judged() -> None:
    guard = DecodedTimestampGuard(0, SECOND)

    assert _observed(guard, SECOND - FRAME, (SECOND, True)) == TIMESTAMP_DISCONTINUITY


def test_a_frame_with_no_timestamp_is_left_to_the_operation() -> None:
    guard = DecodedTimestampGuard(0, SECOND)

    assert _observed(guard, 0, (None, True), FRAME) is None


def test_nothing_is_judged_while_a_seek_is_pending_and_the_seeks_reset_starts_judging() -> None:
    """The pre-roll before the seek runs from the start of the source, and the flush discards it.

    Judged, it either opens the window and makes the seek's own first frame look like a step back,
    or runs past the end and closes the window before the seek; both were measured.
    """
    guard = DecodedTimestampGuard(SECOND // 5, 7 * SECOND // 10, awaiting_seek=True)

    assert _observed(guard, 100_000_000, 100_000_000, SECOND) is None
    guard.reset()
    assert _observed(guard, (FRAME, True), 2 * FRAME, 300_000_000) is None
    assert _observed(guard, 300_000_000) == TIMESTAMP_DISCONTINUITY


class _Gst:
    CLOCK_TIME_NONE = 2**64 - 1

    class PadProbeType:
        BUFFER, EVENT_FLUSH = 16, 4096

    class PadProbeReturn:
        OK, DROP = "ok", "drop"

    class EventType:
        FLUSH_STOP, SEGMENT = "flush-stop", "segment"

    class BufferFlags:
        DISCONT = "discont"


class _Buffer:
    def __init__(self, pts: int, flagged: bool) -> None:
        self.pts, self._flagged = pts, flagged

    def has_flags(self, flag: str) -> bool:
        return self._flagged and flag == _Gst.BufferFlags.DISCONT


class _Info:
    def __init__(self, *, pts: int = 0, flagged: bool = False, event: str | None = None) -> None:
        self.type = _Gst.PadProbeType.BUFFER if event is None else _Gst.PadProbeType.EVENT_FLUSH
        self._buffer = None if event else _Buffer(pts, flagged)
        self._event = event

    def get_buffer(self):
        return self._buffer

    def get_event(self):
        return type("Event", (), {"type": self._event})() if self._event else None


class _Pad:
    def __init__(self) -> None:
        self.probes: list[tuple[int, Callable[[Any, Any], Any]]] = []

    def add_probe(self, mask: int, callback: Callable[[Any, Any], Any]) -> int:
        self.probes.append((mask, callback))
        return len(self.probes)


class _Lifecycle:
    def __init__(self) -> None:
        self.tracked: list[tuple[_Pad, int]] = []

    def track_probe(self, pad: _Pad, probe_id: int) -> None:
        self.tracked.append((pad, probe_id))


def test_the_probe_is_registered_passes_every_frame_and_forgets_the_pre_roll_at_the_seeks_flush() -> None:
    """Reset where the frames are: `FLUSH_STOP` is serialized after every frame decoded before it.

    Passing every frame matters before a seek: one dropped after a break in the pre-roll would leave
    the sink with nothing to pre-roll on, and the run would wait out its deadline.
    """
    pad, lifecycle = _Pad(), _Lifecycle()
    guard = DecodedTimestampGuard(0, SECOND)
    track_timestamp_guard(_Gst, pad, lifecycle, guard)
    [(mask, probe)] = pad.probes  # pylint: disable=unbalanced-tuple-unpacking  # the guard adds exactly one probe

    assert mask == _Gst.PadProbeType.BUFFER | _Gst.PadProbeType.EVENT_FLUSH
    assert lifecycle.tracked == [(pad, 1)]
    assert probe(None, _Info(pts=100_000_000)) == "ok"
    assert probe(None, _Info(pts=100_000_000)) == "ok"
    assert guard.defect == TIMESTAMP_DISCONTINUITY

    assert probe(None, _Info(event=_Gst.EventType.FLUSH_STOP)) == "ok"
    assert guard.defect is None
    # The seek's first frame is flagged, as every flushing seek's is.
    assert probe(None, _Info(pts=0, flagged=True)) == "ok"
    assert probe(None, _Info(pts=_Gst.CLOCK_TIME_NONE)) == "ok"
    assert probe(None, _Info(pts=FRAME)) == "ok"
    assert guard.defect is None


def test_the_probe_ends_a_pending_seek_when_its_flush_arrives() -> None:
    pad, guard = _Pad(), DecodedTimestampGuard(0, SECOND, awaiting_seek=True)
    track_timestamp_guard(_Gst, pad, _Lifecycle(), guard)
    [(_, probe)] = pad.probes  # pylint: disable=unbalanced-tuple-unpacking  # the guard adds exactly one probe

    probe(None, _Info(pts=100_000_000))
    probe(None, _Info(pts=100_000_000))
    assert guard.defect is None
    probe(None, _Info(event=_Gst.EventType.FLUSH_STOP))
    probe(None, _Info(pts=100_000_000, flagged=True))
    probe(None, _Info(pts=100_000_000))
    assert guard.defect == TIMESTAMP_DISCONTINUITY
