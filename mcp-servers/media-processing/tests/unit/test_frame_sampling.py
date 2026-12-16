# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import pytest

from media_mcp.pipelines.frames import FrameSamplingError, frame_selection, sampling_targets
from media_mcp.pipelines.gst_frames import _KeyframeFrameCapture
from media_mcp.pipelines.gst_graph import READ_THE_BUS
from media_mcp.pipelines.gst_support import FrameTimestampTracker
from media_mcp.pipelines.lifecycle import GstPipelineLifecycle
from media_mcp.pipelines.sample_frames import SampleFramesService

KEYFRAME_SELECTION = frame_selection(
    mode="keyframe",
    start_ns=0,
    end_ns=2_000_000_000,
    interval_ns=None,
    max_frames=4,
)
_DELTA_UNIT, _DISCONT = "delta-unit", "discont"


@pytest.mark.parametrize("start_ns", [0, 1, 999_999_999])
@pytest.mark.parametrize("duration_ns", [1, 33_333_333, 2_000_000_000])
@pytest.mark.parametrize("interval_ns", [1, 100_000_000, 30_000_000_000])
@pytest.mark.parametrize("max_frames", [1, 2, 7, 32])
def test_sampling_targets_are_half_open_and_never_exceed_maximum(
    start_ns, duration_ns, interval_ns, max_frames
) -> None:
    end_ns = start_ns + duration_ns

    targets = sampling_targets(start_ns, end_ns, interval_ns, max_frames)

    assert len(targets) <= max_frames
    assert all(start_ns <= target < end_ns for target in targets)
    assert targets == tuple(start_ns + index * interval_ns for index in range(len(targets)))


def test_interval_selection_names_its_targets_and_reports_a_cut_list() -> None:
    """Interval mode decides everything before a pipeline exists, truncation included.

    The ceiling is knowable here because the targets are arithmetic: a target one interval past the
    last returned one that still falls inside the half-open range is a frame the caller did not get.
    """
    whole = frame_selection(
        mode="interval",
        start_ns=0,
        end_ns=2_000_000_000,
        interval_ns=500_000_000,
        max_frames=4,
    )
    assert whole.targets_ns == (0, 500_000_000, 1_000_000_000, 1_500_000_000)
    assert whole.truncated is False
    assert whole.output_count == 4

    cut = frame_selection(
        mode="interval",
        start_ns=0,
        end_ns=2_000_000_000,
        interval_ns=500_000_000,
        max_frames=2,
    )
    assert cut.targets_ns == (0, 500_000_000)
    assert cut.truncated is True
    assert cut.output_count == 2

    # The target that would sit exactly on the excluded end is outside the half-open range, so a
    # range whose last interval lands on `end_ns` is complete rather than truncated.
    exact = frame_selection(
        mode="interval",
        start_ns=0,
        end_ns=1_000_000_000,
        interval_ns=500_000_000,
        max_frames=2,
    )
    assert exact.targets_ns == (0, 500_000_000)
    assert exact.truncated is False


@pytest.mark.parametrize("max_frames", [1, 2, 7, 32, 128])
def test_keyframe_selection_names_no_instant_and_leaves_truncation_to_the_run(
    max_frames,
) -> None:
    """Keyframe mode cannot decide either question up front: only the source knows.

    So it requests no instant, and it stages room for the whole ceiling rather than for a target
    count — the number of access points in a range is a property of the encode, not of the request.
    """
    selection = frame_selection(
        mode="keyframe",
        start_ns=100,
        end_ns=2_000_000_000,
        interval_ns=None,
        max_frames=max_frames,
    )

    assert not selection.targets_ns
    assert selection.truncated is False
    assert selection.output_count == max_frames
    assert (selection.start_ns, selection.end_ns) == (100, 2_000_000_000)


@pytest.mark.parametrize(
    ("mode", "interval_ns"),
    [("interval", None), ("keyframe", 500_000_000)],
)
def test_frame_selection_refuses_a_mode_and_interval_that_disagree(mode, interval_ns) -> None:
    """The contract already refuses this pairing; the selector refuses it again rather than guess."""
    with pytest.raises(ValueError):
        frame_selection(
            mode=mode,
            start_ns=0,
            end_ns=2_000_000_000,
            interval_ns=interval_ns,
            max_frames=4,
        )


def test_frame_timestamp_tracker_accepts_vfr_gaps_and_rejects_discontinuity() -> None:
    tracker = FrameTimestampTracker()

    assert tracker.observe(0, discontinuity=True) is True
    assert tracker.observe(33_333_333) is True
    assert tracker.observe(1_000_000_000) is True
    assert tracker.observe(1_066_666_666, discontinuity=True) is False
    assert tracker.observe(1_000_000_000) is False
    assert tracker.observe(900_000_000) is False


@pytest.mark.parametrize(
    ("width", "height", "par_numerator", "par_denominator", "expected"),
    [
        (640, 360, 1, 1, (640, 360)),
        (1920, 1080, 1, 1, (1280, 720)),
        (720, 576, 16, 15, (720, 540)),
        (720, 576, 64, 45, (720, 405)),
        (720, 576, 3, 4, (540, 576)),
    ],
)
def test_frame_dimensions_preserve_display_aspect_without_upscale(
    width, height, par_numerator, par_denominator, expected
) -> None:
    assert SampleFramesService._bounded_dimensions(width, height, par_numerator, par_denominator) == expected


def test_frame_dimensions_reject_unknown_pixel_aspect_ratio() -> None:
    with pytest.raises(FrameSamplingError) as error:
        SampleFramesService._bounded_dimensions(720, 576, None, None)

    assert error.value.code == "UNSUPPORTED_MEDIA"


class _FakeBuffer:
    """One encoded buffer as the access-point probe reads it: timestamps and flags, nothing else."""

    def __init__(self, pts: int, *, delta_unit: bool) -> None:
        self.pts = pts
        self.dts = pts
        self.duration = 33_333_333
        self._flags = {_DELTA_UNIT} if delta_unit else set()

    def has_flags(self, flag: str) -> bool:
        return flag in self._flags


class _FakeEvent:
    def __init__(self, event_type: str) -> None:
        self.type = event_type


class _FakeProbeInfo:
    """A buffer probe's info, or with `event` a flush event's, as one combined probe receives them."""

    def __init__(self, buffer: _FakeBuffer | None = None, *, event: str | None = None) -> None:
        self._buffer = buffer
        self._event = None if event is None else _FakeEvent(event)
        self.type = _FakeGst.PadProbeType.BUFFER if event is None else _FakeGst.PadProbeType.EVENT_FLUSH

    def get_buffer(self) -> _FakeBuffer | None:
        return self._buffer

    def get_event(self) -> _FakeEvent | None:
        return self._event


class _FakePad:
    def __init__(self) -> None:
        self.probes: dict[int, tuple[object, object]] = {}

    def add_probe(self, probe_type, callback) -> int:
        probe_id = 7 + len(self.probes)
        self.probes[probe_id] = (probe_type, callback)
        return probe_id


class _FakeElement:
    def __init__(self) -> None:
        self._pads: dict[str, _FakePad] = {}
        self.properties: dict[str, object] = {}

    def get_static_pad(self, name: str) -> _FakePad:
        return self._pads.setdefault(name, _FakePad())

    def set_property(self, name: str, value) -> None:
        self.properties[name] = value

    def emit(self, _signal: str, _timeout_ns: int) -> None:
        """The appsink with nothing waiting, so `consume` reads no frame and reaches the bus."""
        return None


class _FakeGst:
    """Only the toolkit surface the keyframe capture's `attach` and probe actually touch."""

    CLOCK_TIME_NONE = 2**64 - 1

    class BufferFlags:
        DELTA_UNIT, DISCONT = _DELTA_UNIT, _DISCONT

    class PadProbeType:
        BUFFER = 1
        EVENT_FLUSH = 2
        EVENT_DOWNSTREAM = 4

    class EventType:
        FLUSH_START = "flush-start"
        FLUSH_STOP = "flush-stop"

    class PadProbeReturn:
        OK = "ok"


class _RecordingLifecycle:
    """The lifecycle controller's registry, recording only what was handed to it.

    Registration is the claim, and it has to be asserted where it happens: the controller can remove
    only a probe it was told about, and a leaked probe holds a reference to its callback rather than
    to the pipeline — so a run that registers nothing still reaches `NULL`, still reports it, and
    still shows a clean lifecycle sequence. Nothing the fault layer can observe distinguishes the two.
    """

    def __init__(self) -> None:
        self.probes: list[tuple[object, int]] = []

    def track_probe(self, pad, probe_id: int) -> None:
        self.probes.append((pad, probe_id))


def _attached_keyframe_capture(tmp_path):
    capture = _KeyframeFrameCapture(
        tmp_path / "source.mp4",
        tuple(tmp_path / f"frame-{index}.jpg" for index in range(4)),
        KEYFRAME_SELECTION,
        320,
        240,
    )
    elements = {name: _FakeElement() for name in ("parser", "parser_caps", "scale", "sink")}
    lifecycle = _RecordingLifecycle()
    # The recorder stands in for the lifecycle controller, and records only what is handed to it.
    capture.attach(_FakeGst, elements, cast(GstPipelineLifecycle, lifecycle))
    return capture, lifecycle, elements


def test_keyframe_capture_hands_its_pad_probe_to_the_lifecycle(tmp_path) -> None:
    """The probe has to be registered, and only the registry can say whether it was.

    A probe the controller never received leaks on every path — success, deadline, cancellation, bus
    error — and leaves every teardown observation intact, because it references the callback and not
    the pipeline. So this asserts the handover itself rather than inferring it from a terminal state.
    """
    capture, lifecycle, elements = _attached_keyframe_capture(tmp_path)

    parser_pad = elements["parser"].get_static_pad("src")
    scale_pad = elements["scale"].get_static_pad("sink")
    # Two probes, both handed over: the pre-encode filter, and the flag reader on the parser.
    assert [pad for pad, _ in lifecycle.probes] == [scale_pad, parser_pad]
    tracked_pad, probe_id = lifecycle.probes[1]
    assert tracked_pad is parser_pad
    assert parser_pad.probes[probe_id] == (
        _FakeGst.PadProbeType.BUFFER | _FakeGst.PadProbeType.EVENT_FLUSH,
        capture._observe,
    )


def test_keyframe_capture_binds_each_flag_to_its_own_timestamp(tmp_path) -> None:
    """The join is by presentation timestamp, and each parsed unit answers for its own frame."""
    capture, _, elements = _attached_keyframe_capture(tmp_path)
    pad = elements["parser"].get_static_pad("src")

    capture._observe(pad, _FakeProbeInfo(_FakeBuffer(0, delta_unit=False)))
    capture._observe(pad, _FakeProbeInfo(_FakeBuffer(33_333_333, delta_unit=True)))

    assert capture.consume(100_000_000) is READ_THE_BUS
    assert capture._access_point(0) is True
    assert capture._access_point(33_333_333) is False
    # A decoded timestamp with no parsed unit behind it is refused rather than guessed at.
    with pytest.raises(FrameSamplingError) as unmatched:
        capture._access_point(66_666_666)
    assert unmatched.value.code == "UNSUPPORTED_MEDIA"


def test_keyframe_capture_refuses_two_access_units_sharing_one_timestamp(tmp_path) -> None:
    """A timestamp bound twice is refused on the write side, where the ambiguity arrives.

    Last writer wins would report a delta unit as an access point — a caller uses that flag as a
    seek target — and the decoded-side monotonic guard cannot catch it: that guard fires only when
    the decoder emits *two* frames at one timestamp, and the wrong answer appears when it emits one.
    Reported for the run rather than for the frame, because the run's whole map is then in doubt.
    """
    capture, _, elements = _attached_keyframe_capture(tmp_path)
    pad = elements["parser"].get_static_pad("src")

    delta = capture._observe(pad, _FakeProbeInfo(_FakeBuffer(0, delta_unit=True)))
    repeat = capture._observe(pad, _FakeProbeInfo(_FakeBuffer(0, delta_unit=False)))

    # The probe runs on the streaming thread, where PyGObject prints an exception and swallows it,
    # so it records rather than raises and the pumping thread reports the refusal.
    assert (delta, repeat) == (_FakeGst.PadProbeReturn.OK, _FakeGst.PadProbeReturn.OK)
    with pytest.raises(FrameSamplingError) as repeated:
        capture.consume(100_000_000)
    assert repeated.value.code == "UNSUPPORTED_MEDIA"
    assert repeated.value.retryable is False
    # And again after the last pull, for a repeat that arrived with the final buffer of a run.
    with pytest.raises(FrameSamplingError) as at_finish:
        capture.finish()
    assert at_finish.value.code == "UNSUPPORTED_MEDIA"


def test_keyframe_capture_discards_a_repeat_seen_during_pre_roll(tmp_path) -> None:
    """Pre-roll runs the probe before the seek, so everything it recorded is discarded with it.

    The map is cleared for the accumulator rule; the refusal has to be cleared with it, or a pre-roll
    artifact would fail a run whose requested range is perfectly sound.
    """
    capture, _, elements = _attached_keyframe_capture(tmp_path)
    pad = elements["parser"].get_static_pad("src")
    capture._observe(pad, _FakeProbeInfo(_FakeBuffer(0, delta_unit=True)))
    capture._observe(pad, _FakeProbeInfo(_FakeBuffer(0, delta_unit=False)))

    capture.reset()

    capture._observe(pad, _FakeProbeInfo(_FakeBuffer(0, delta_unit=False)))
    assert capture.consume(100_000_000) is READ_THE_BUS
    assert capture._access_point(0) is True


def test_keyframe_capture_forgets_pre_roll_units_that_arrive_after_its_reset(tmp_path) -> None:
    """The map describes the seek's segment only, so it is cleared when the seek's flush arrives.

    The graph runner resets the capture on the pumping thread once PAUSED is reached and before it
    seeks, while the parser keeps pushing pre-roll units on the streaming thread until the seek's
    flush reaches it. A key-unit seek led two seconds early opens over timestamps those late pre-roll
    units already bound, so a map cleared only at PAUSED read the seek's own units as repeats: on
    `h264-bframes-4s.mp4`, keyframe mode at 3 s failed about once in fifteen runs in the pinned image
    with "repeats a presentation timestamp across access units". `FLUSH_STOP` is serialized after every
    unit parsed before the seek, so clearing there keeps exactly the seek's units.
    """
    capture, _, elements = _attached_keyframe_capture(tmp_path)
    pad = elements["parser"].get_static_pad("src")
    capture._observe(pad, _FakeProbeInfo(_FakeBuffer(0, delta_unit=False)))
    capture.reset()
    # Pre-roll still flowing after the reset, over timestamps the led seek will open on.
    capture._observe(pad, _FakeProbeInfo(_FakeBuffer(1_000_000_000, delta_unit=True)))
    capture._observe(pad, _FakeProbeInfo(event=_FakeGst.EventType.FLUSH_START))
    capture._observe(pad, _FakeProbeInfo(event=_FakeGst.EventType.FLUSH_STOP))

    capture._observe(pad, _FakeProbeInfo(_FakeBuffer(1_000_000_000, delta_unit=False)))

    assert capture.consume(100_000_000) is READ_THE_BUS
    assert capture._access_point(1_000_000_000) is True
