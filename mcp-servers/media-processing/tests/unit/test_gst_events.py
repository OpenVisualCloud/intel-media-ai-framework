# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What each of `detect_video_events`' two graphs decides about a frame, and about ending.

Both graphs stop before the source does, and each names its own terminal outcome, so these are the
decisions the shared graph runner asks them for: which frames belong to the requested range, when the
run is complete, and whether running out of source is success. All of it is pure — a buffer's
timestamp and a metadata string in, a verdict out — so it belongs here and runs on a bare host.

Real media, real inference metadata, and teardown are not claims this file makes. The adapter has no
integration node of its own today, which is why the pure half is pinned here rather than nowhere.
"""

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from media_mcp.pipelines.events import AnalysisProfile, Observation, VideoEventAnalysisError
from media_mcp.pipelines.gst_events import (
    _EventFrameAnalysis,
    _EventFrameCapture,
)
from media_mcp.pipelines.gst_graph import CONSUME_AGAIN, READ_THE_BUS
from media_mcp.pipelines.lifecycle import GstPipelineLifecycle

_CLOCK_TIME_NONE = 2**64 - 1
_ONE_VEHICLE = (
    # Shaped like a real `gvametaconvert` reply rather than the minimum this adapter reads: the
    # payload carries the normalized box and the class id too, and the pixel region as integers.
    '{"objects": [{"x": 10, "y": 20, "w": 30, "h": 40, '
    '"detection": {"label": "vehicle", "label_id": 2, "confidence": 0.75, '
    '"bounding_box": {"x_min": 0.1, "y_min": 0.2, "x_max": 0.4, "y_max": 0.6}}}]}'
)


class _FakeGst:
    """Only the surface these two operations touch: a sentinel, a mapped buffer, and caps."""

    CLOCK_TIME_NONE = _CLOCK_TIME_NONE

    class MapFlags:
        READ = "read"

    class PadProbeType:
        BUFFER, EVENT_FLUSH = 16, 4096

    class Caps:
        @staticmethod
        def from_string(text: str) -> str:
            return text


class _RecordingElement:
    """Records the properties set on it, which is all `configure` does to an element.

    A property never set is therefore distinguishable from one set to `None`, which is what the
    optional model-proc assertion below needs.
    """

    def __init__(self) -> None:
        self.properties: dict[str, object] = {}

    def set_property(self, name, value):
        self.properties[name] = value


class _FakeBuffer:
    def __init__(self, pts, payload: bytes = b"") -> None:
        self.pts = pts
        self._payload = payload
        self.unmapped = 0

    def map(self, _flags):
        return True, SimpleNamespace(data=self._payload)

    def unmap(self, _info) -> None:
        self.unmapped += 1


class _FakePad:
    """Keeps the probes added to it, so a test can feed the analysis's decoded frames through them."""

    def __init__(self) -> None:
        self.probes: list[object] = []

    def add_probe(self, _mask, callback) -> int:
        self.probes.append(callback)
        return len(self.probes)


class _FakeLifecycle:
    def __init__(self) -> None:
        self.tracked: list[tuple[object, int]] = []

    def track_probe(self, pad, probe_id) -> None:
        self.tracked.append((pad, probe_id))


class _FakeSink:
    """Hands out one buffer per pull, then reports nothing waiting."""

    def __init__(self, *buffers: _FakeBuffer) -> None:
        self._buffers = list(buffers)
        self.slices: list[int] = []

    def emit(self, signal: str, slice_ns: int):
        assert signal == "try-pull-sample"
        self.slices.append(slice_ns)
        if not self._buffers:
            return None
        buffer = self._buffers.pop(0)
        return SimpleNamespace(get_buffer=lambda: buffer)


_PROFILE = cast(
    AnalysisProfile,
    SimpleNamespace(
        analysis_fps=15,
        analysis_width=1280,
        analysis_height=720,
        threshold=0.5,
        labels=("vehicle",),
        network_path="/models/detector.xml",
        model_proc_path="/models/detector.json",
    ),
)


def _analysis(
    *buffers: _FakeBuffer,
    start_ns: int = 0,
    end_ns: int = 1_000_000_000,
    profile: AnalysisProfile = _PROFILE,
):
    operation = _EventFrameAnalysis(
        source_path=Path("/tmp/source.mp4"),
        profile=profile,
        requested_range_ns=(start_ns, end_ns),
        video_frame=lambda _buffer: SimpleNamespace(messages=lambda: [_ONE_VEHICLE]),
    )
    decoded = SimpleNamespace(get_static_pad=lambda _name: _FakePad())
    operation.attach(
        _FakeGst,
        {"sink": _FakeSink(*buffers), "convert": decoded},
        lifecycle=cast(GstPipelineLifecycle, _FakeLifecycle()),
    )
    return operation


def _configured(profile: AnalysisProfile = _PROFILE) -> dict[str, _RecordingElement]:
    """The element set after `configure`, for the properties a profile decides."""
    elements = {name: _RecordingElement() for name in ("source", "caps", "sink", "rate_caps", "detect", "metadata")}
    _analysis(profile=profile).configure(_FakeGst, elements)
    return elements


def _capture(*buffers: _FakeBuffer, source_pts_ns: int):
    operation = _EventFrameCapture(source_path=Path("/tmp/source.mp4"), profile=_PROFILE, source_pts_ns=source_pts_ns)
    operation.attach(_FakeGst, {"sink": _FakeSink(*buffers)}, lifecycle=cast(GstPipelineLifecycle, None))
    return operation


def _declared_instance_id() -> str:
    """The `model-instance-id` one short-lived analysis graph asks `gvadetect` for.

    The operation is not returned, so it is finalized before the caller builds the next one —
    which is the condition under which an address-derived identity repeats.
    """
    return cast(str, _configured()["detect"].properties["model-instance-id"])


def test_each_request_declares_its_own_inference_instance_id() -> None:
    """`gvadetect` shares inference state between elements declaring the same id.

    This operation has no long-lived owner for an inference instance, so its identity has to be
    one that cannot repeat within the process. An object address is not: the previous operation
    is finalized before the next is built, so CPython hands the same address out again and
    consecutive requests declare the same instance.
    """
    declared = [_declared_instance_id() for _ in range(8)]

    assert len(set(declared)) == 8


def test_analysis_records_only_the_frames_inside_the_requested_range() -> None:
    """A frame before the requested start is decoded and discarded, not reported.

    The seek snaps back to the access point at or before the start, so frames ahead of the request
    genuinely arrive — reporting them would publish an analysed range starting earlier than asked.
    """
    operation = _analysis(
        _FakeBuffer(pts=100_000_000),
        _FakeBuffer(pts=500_000_000),
        start_ns=400_000_000,
        end_ns=1_000_000_000,
    )

    assert operation.consume(slice_ns=7) is READ_THE_BUS
    assert operation.consume(slice_ns=7) is READ_THE_BUS
    assert operation.consume(slice_ns=7) is READ_THE_BUS

    assert [frame.source_pts_ns for frame in operation.frames] == [500_000_000]
    assert operation.frames[0].observations == (
        Observation(label="vehicle", confidence=0.75, x=25.0, y=40.0, w=30.0, h=40.0),
    )


def test_analysis_completes_at_the_end_of_the_requested_range() -> None:
    """The range is covered, so the run stops on its own outcome rather than on the source's.

    A frame at the end is not analysed and the rest of the source is not read. `range-complete` is
    the word the tool's contract seals for this, and it is the operation's to say: the source has
    more to give, and a runner that could only end on an end of stream would take all of it.
    """
    operation = _analysis(_FakeBuffer(pts=1_000_000_000), end_ns=1_000_000_000)

    verdict = operation.consume(slice_ns=7)

    assert verdict.completed_as == "range-complete"
    assert verdict.more_waiting is False
    assert operation.frames == []


def test_analysis_skips_a_frame_with_no_timestamp_of_its_own() -> None:
    """An unknown native timestamp is a sentinel, not a time, so such a frame is unplaceable."""
    operation = _analysis(_FakeBuffer(pts=_CLOCK_TIME_NONE))

    assert operation.consume(slice_ns=7) is READ_THE_BUS
    assert operation.frames == []


def test_analysis_accepts_the_source_running_out() -> None:
    """A requested range reaching past the source is served by what is there, not refused."""
    assert _analysis().end_of_stream() is None


def test_analysis_guards_the_decoded_frames_ahead_of_the_rate_converter() -> None:
    """One probe, registered, on the converter's sink pad: where decoded frames enter the chain."""
    pad, lifecycle = _FakePad(), _FakeLifecycle()
    operation = _EventFrameAnalysis(
        source_path=Path("/tmp/source.mp4"),
        profile=_PROFILE,
        requested_range_ns=(0, 1_000_000_000),
        video_frame=lambda _buffer: SimpleNamespace(messages=lambda: []),
    )
    decoded = SimpleNamespace(get_static_pad=lambda _name: pad)

    operation.attach(
        _FakeGst, {"convert": decoded, "sink": _FakeSink()}, lifecycle=cast(GstPipelineLifecycle, lifecycle)
    )

    assert len(pad.probes) == 1
    assert lifecycle.tracked == [(pad, 1)]


def _with_a_timestamp_defect(operation):
    operation._timestamps.observe(100_000_000, discontinuity=False)
    operation._timestamps.observe(100_000_000, discontinuity=False)
    return operation


def test_analysis_refuses_a_timestamp_defect_on_the_next_pull() -> None:
    """Even with a frame waiting: it may be the range's end, reached only after the break."""
    operation = _with_a_timestamp_defect(_analysis(_FakeBuffer(2_000_000_000)))

    with pytest.raises(VideoEventAnalysisError) as refused:
        operation.consume(1_000)

    assert refused.value.code == "UNSUPPORTED_MEDIA"
    assert str(refused.value) == "The video stream contains a timestamp discontinuity."
    assert operation.frames == []


def test_analysis_refuses_a_timestamp_defect_when_the_source_runs_out() -> None:
    with pytest.raises(VideoEventAnalysisError) as refused:
        _with_a_timestamp_defect(_analysis()).end_of_stream()

    assert refused.value.code == "UNSUPPORTED_MEDIA"


@pytest.mark.parametrize("start_ns", [0, 400_000_000])
def test_both_graphs_seek_without_a_stop(start_ns: int) -> None:
    """A stop would end the run before either graph could declare its own outcome.

    With one, the segment runs out at the requested end and the bus posts an end of stream first —
    so the analysis graph's `range-complete` and the capture graph's found frame would both be
    replaced by `eos`. A seek from zero is skipped entirely: there is nothing to snap back to.
    """
    for operation in (
        _analysis(start_ns=start_ns, end_ns=900_000_000),
        _capture(source_pts_ns=start_ns),
    ):
        seek = operation.seek(_FakeGst)
        if start_ns == 0:
            assert seek is None
            continue
        assert seek is not None
        assert seek.start_ns == start_ns
        assert seek.stop_ns is None
        assert seek.accurate is False


def test_capture_encodes_the_first_frame_at_or_after_the_event() -> None:
    """The thumbnail is one frame: earlier ones are decoded past, and the run ends on it."""
    wanted = _FakeBuffer(pts=500_000_000, payload=b"jpeg-bytes")
    operation = _capture(_FakeBuffer(pts=100_000_000), wanted, source_pts_ns=500_000_000)

    assert operation.consume(slice_ns=7) is READ_THE_BUS
    verdict = operation.consume(slice_ns=7)

    assert verdict.completed_as == "range-complete"
    assert operation.encoded == b"jpeg-bytes"
    # The buffer is unmapped whatever the read produced, or the mapping outlives the pipeline.
    assert wanted.unmapped == 1


def test_capture_reports_a_source_that_ran_out_before_the_event() -> None:
    """Here the source ending is a failure: there is no frame at the timestamp asked for."""
    operation = _capture(source_pts_ns=500_000_000)

    with pytest.raises(VideoEventAnalysisError) as missing:
        operation.end_of_stream()

    assert missing.value.code == "FRAME_NOT_FOUND"
    assert str(missing.value) == "No frame was decoded at the event's timestamp."
    assert missing.value.retryable is False


def test_neither_graph_ever_asks_for_another_pass_without_reading_the_bus() -> None:
    """Both pull one buffer per slice, so nothing here can starve the bus of a read.

    `CONSUME_AGAIN` exists for an operation draining a queue it has to empty before the bus is
    worth reading, and choosing it here would let a long source defer the deadline check.
    """
    verdicts = [
        _analysis(_FakeBuffer(pts=0)).consume(slice_ns=7),
        _capture(_FakeBuffer(pts=0), source_pts_ns=0).consume(slice_ns=7),
    ]

    assert CONSUME_AGAIN not in verdicts


def test_analysis_keeps_only_the_labels_the_profile_declares() -> None:
    """The label filter comes from the profile, and dropping everything is a real outcome of it.

    This is the gate for the defect that motivated moving the vocabulary onto `AnalysisProfile`: the
    analyzer used to carry `("ball", "rim")` as a constructor default, so any profile whose detector
    emitted anything else had every observation discarded and reported an empty analysis with no
    error. Both directions are asserted here, because a filter that passed everything would satisfy
    the first assertion alone.
    """
    matching = _analysis(_FakeBuffer(pts=0))
    matching.consume(slice_ns=7)

    other_vocabulary = cast(AnalysisProfile, SimpleNamespace(**{**vars(_PROFILE), "labels": ("ball", "rim")}))
    mismatched = _analysis(_FakeBuffer(pts=0), profile=other_vocabulary)
    mismatched.consume(slice_ns=7)

    assert [observation.label for observation in matching.frames[0].observations] == ["vehicle"]
    # The frame is still recorded, so `analysed_frame_count` stays honest about what was decoded;
    # only the observations are gone. That is what made the old default so hard to diagnose.
    assert mismatched.frames[0].observations == ()


def test_analysis_configures_the_detector_from_the_profile() -> None:
    detector = _configured(_PROFILE)["detect"]

    assert detector.properties["model"] == "/models/detector.xml"
    assert detector.properties["model-proc"] == "/models/detector.json"
    assert detector.properties["threshold"] == 0.5
    assert detector.properties["device"] == "CPU"


def test_analysis_passes_no_model_proc_where_the_profile_has_none() -> None:
    """Not set at all, rather than set to a stringified `None`.

    Passing nothing is the correct setup for a network carrying its own post-processing metadata, and
    an explicit model-proc can suppress that metadata rather than add to it. `"None"` would be a
    path the element tries to open, so the assertion is on absence from the recorded properties.
    """
    embedded = cast(AnalysisProfile, SimpleNamespace(**{**vars(_PROFILE), "model_proc_path": None}))

    detector = _configured(embedded)["detect"]

    assert "model-proc" not in detector.properties
    assert detector.properties["model"] == "/models/detector.xml"
