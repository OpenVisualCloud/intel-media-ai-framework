# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Control-flow claims about the shared graph runner, provable without the media runtime.

What is tested here is `GraphRunner`'s own sequencing — that cleanup happens on a path where the
lifecycle controller itself fails — not GStreamer's behaviour. Real teardown against real media is
the fault layer's claim (`tests/fault/test_pipeline_cleanup.py`,
`tests/fault/test_sample_frames_cleanup.py`), and this file is not evidence about it.

The bindings are scripted rather than mocked away as a boundary: the boundary this proves is the
runner's `finally`, and the toolkit is the *input* to it.
"""

# pylint: disable=too-many-lines  # one fake toolkit and the runner's whole sequencing claims share it

from dataclasses import replace
from typing import NamedTuple

import pytest

from media_mcp.pipelines.gst_events import _ANALYSIS_GRAPH, _CAPTURE_GRAPH
from media_mcp.pipelines.gst_graph import (
    KEY_UNIT_SEEK_LEAD_NS,
    READ_THE_BUS,
    Consumption,
    DecodedBranch,
    GraphDiagnostics,
    GraphRunner,
    GraphSpec,
    SeekGate,
    SeekRequest,
    completed_with,
)
from media_mcp.pipelines.gst_support import StateWaitDiagnostics, run_native
from media_mcp.pipelines.operation import MediaOperationCancelled, MediaOperationError


class _StubError(MediaOperationError):
    """A coded failure standing in for one operation's own, so nothing here imports a tool."""


class _StubCancelled(MediaOperationCancelled):
    message = "The stub operation was cancelled."


_SPEC = GraphSpec(
    name="stub-graph",
    elements=(
        ("source", "filesrc"),
        ("demux", "qtdemux"),
        ("decoder", "decodebin3"),
        ("convert", "identity"),
        ("sink", "fakesink"),
    ),
    static_links=(("convert", "sink"),),
    demux_media_prefix="video/",
    demux_downstream="decoder",
    decoded=DecodedBranch(decoder="decoder", media_prefix="video/x-raw", downstream="convert"),
)
_REMUX_SPEC = GraphSpec(
    name="stub-remux",
    elements=(
        ("source", "filesrc"),
        ("demux", "qtdemux"),
        ("parser", "h264parse"),
        ("mux", "mp4mux"),
        ("sink", "filesink"),
    ),
    static_links=(("parser", "mux"), ("mux", "sink")),
    demux_media_prefix="video/",
    demux_downstream="parser",
    decoded=None,
)
_STILL_SPEC = GraphSpec(
    name="stub-still",
    elements=(
        ("source", "filesrc"),
        ("decoder", "identity"),
        ("convert", "identity"),
        ("sink", "fakesink"),
    ),
    static_links=(("decoder", "convert"), ("convert", "sink")),
    source_downstream="decoder",
)
_DIAGNOSTICS = GraphDiagnostics(
    state_wait=StateWaitDiagnostics(
        error_type=_StubError,
        deadline_message="The stub graph exceeded its deadline.",
        startup_message="The stub graph failed to start.",
        missing_stream_code="NO_VIDEO_STREAM",
        missing_stream_message="The stub graph has no such stream.",
        reports_observed_bus_outcome=False,
    ),
    cancellation_type=_StubCancelled,
    unavailable_code="MEDIA_CORRUPT",
    unavailable_message="The stub graph is unavailable.",
    link_code="MEDIA_CORRUPT",
    link_message="The stub graph cannot be linked.",
    seek_code="MEDIA_CORRUPT",
    seek_message="The stub range is unavailable.",
    incomplete_code="MEDIA_CORRUPT",
    incomplete_message="The stub graph did not complete.",
)


def test_graph_spec_rejects_an_alias_it_does_not_declare() -> None:
    """A mistyped alias must fail at construction, because it cannot fail anywhere useful later.

    The downstream aliases are resolved inside a `pad-added` handler on the streaming thread,
    where PyGObject prints the `KeyError` and swallows it: the link silently never happens and
    the run reports a startup or missing-stream failure instead of the coding error it is.
    """
    with pytest.raises(ValueError, match="downstream"):
        _replace_spec(decoded=DecodedBranch(decoder="decoder", media_prefix="video/x-raw", downstream="converter"))
    with pytest.raises(ValueError, match="decoder"):
        _replace_spec(decoded=DecodedBranch(decoder="decode", media_prefix="video/x-raw", downstream="convert"))
    with pytest.raises(ValueError, match="demux_downstream"):
        _replace_spec(demux_downstream="decode")
    with pytest.raises(ValueError, match="static_links"):
        _replace_spec(static_links=(("convert", "output"),))
    with pytest.raises(ValueError, match="demux"):
        _replace_spec(
            elements=(("decoder", "decodebin3"), ("convert", "identity")),
            static_links=(),
            demux_downstream="convert",
        )


def test_graph_spec_allows_a_graph_that_decodes_nothing() -> None:
    """A remux has no decoder at all, and not decoding is the point of one, not a gap."""
    assert _REMUX_SPEC.decoded is None


def test_graph_spec_allows_a_graph_with_no_container_boundary() -> None:
    """A still image has one stream, known before the pipeline exists, so it has no demuxer.

    `detect_objects` reads a published JPEG: `filesrc ! jpegdec ! ...`. There is no container to
    demultiplex, no dynamic pad to wait for, and therefore no stream index to select. The runner has
    to admit that shape, or the only alternative is a second pipeline outside it — which would opt
    out of the bounded teardown and the final-state read-back every other operation is held to.
    """
    assert _STILL_SPEC.demux_downstream is None
    assert _STILL_SPEC.source_downstream == "decoder"


def test_graph_spec_requires_exactly_one_way_to_link_its_source() -> None:
    """Naming both boundaries, or neither, is a coding error with no useful later failure."""
    with pytest.raises(ValueError, match="source_downstream"):
        GraphSpec(
            name="both",
            # Declares a demuxer, so it reaches the exactly-one check rather than the alias check.
            elements=(*_STILL_SPEC.elements, ("demux", "qtdemux")),
            static_links=_STILL_SPEC.static_links,
            demux_media_prefix="video/",
            demux_downstream="decoder",
            source_downstream="decoder",
        )
    with pytest.raises(ValueError, match="source_downstream"):
        GraphSpec(
            name="neither",
            elements=_STILL_SPEC.elements,
            static_links=_STILL_SPEC.static_links,
        )
    with pytest.raises(ValueError, match="source_downstream"):
        GraphSpec(
            name="undeclared",
            elements=_STILL_SPEC.elements,
            static_links=_STILL_SPEC.static_links,
            source_downstream="decode",
        )
    # A graph that names a container boundary still has to declare the demuxer itself.
    with pytest.raises(ValueError, match="demux"):
        GraphSpec(
            name="container-without-demuxer",
            elements=_STILL_SPEC.elements,
            static_links=_STILL_SPEC.static_links,
            demux_media_prefix="video/",
            demux_downstream="decoder",
        )


def _replace_spec(**changes) -> GraphSpec:
    fields = {
        "name": _SPEC.name,
        "elements": _SPEC.elements,
        "static_links": _SPEC.static_links,
        "demux_media_prefix": _SPEC.demux_media_prefix,
        "demux_downstream": _SPEC.demux_downstream,
        "decoded": _SPEC.decoded,
    }
    return GraphSpec(**{**fields, **changes})


_ERROR, _WARNING, _EOS = 1, 2, 4
_NULL, _PAUSED, _PLAYING = 0, 1, 2
_FLUSH, _ACCURATE, _KEY_UNIT = 1, 2, 4
_PROBE_BUFFER, _PROBE_EVENT_DOWNSTREAM = 16, 32
_SEGMENT = "segment"


class _StateResult(NamedTuple):
    """Both shapes the real return value is read through: unpacked, and by `.state`."""

    change: int | str  # the fake's changes are the strings the runner compares against
    state: int
    pending: int


class _FakePad:
    def __init__(self, *, removal_fails: bool = False) -> None:
        self._removal_fails = removal_fails
        self.probes_removed = 0
        #: Every probe callback added, so a scripted seek can deliver what a real pad would.
        self.callbacks: list = []

    def add_probe(self, _probe_type, callback) -> int:
        self.callbacks.append(callback)
        return 7

    def remove_probe(self, _probe_id) -> None:
        self.probes_removed += 1
        if self._removal_fails:
            raise RuntimeError("the native probe could not be removed")


class _FakeElement:
    def __init__(self, name: str, pad: _FakePad, recorder) -> None:
        self.name = name
        self._pad = pad
        self._recorder = recorder
        self.disconnected: list[int] = []

    def set_property(self, _name, _value) -> None:
        return None

    def link(self, _downstream) -> bool:
        return True

    def connect(self, signal, _handler) -> int:
        if signal == "pad-added":
            self._recorder.pad_added_handlers += 1
        return 11

    def disconnect(self, handler_id: int) -> None:
        self.disconnected.append(handler_id)

    def get_static_pad(self, _name) -> _FakePad:
        return self._pad

    def emit(self, signal, _timeout_ns):
        """An appsink pulled directly, as the drain does once nothing may reach the operation."""
        assert signal == "try-pull-sample"
        self._recorder.sink_pulls.append(self.name)
        pipeline = self._recorder.pipeline
        if hasattr(pipeline, "drained"):
            pipeline.drained = True


class _FakeBus:
    """Posts one end-of-stream message, then nothing."""

    def __init__(self) -> None:
        self._posted = False

    @property
    def has_pending_end_of_stream(self) -> bool:
        """Whether the run ended without ever taking the message the source posted."""
        return not self._posted

    def timed_pop_filtered(self, _timeout_ns, _mask):
        if self._posted:
            return None
        self._posted = True
        return _FakeMessage(_EOS)

    def pop_filtered(self, _mask):
        return None


class _FakeMessage:
    def __init__(self, message_type: int) -> None:
        self.type = message_type


class _FakeSegment:
    def __init__(self, start: int) -> None:
        self.start = start


class _FakeEvent:
    def __init__(self, segment_start: int) -> None:
        self.type = _SEGMENT
        self._segment = _FakeSegment(segment_start)

    def parse_segment(self) -> _FakeSegment:
        return self._segment


class _FakeBuffer:
    def __init__(self, pts: int) -> None:
        self.pts = pts


class _FakeProbeInfo:
    """A buffer or a segment event, as the pad hands either to a probe."""

    def __init__(self, *, buffer: _FakeBuffer | None = None, event: _FakeEvent | None = None) -> None:
        self.type = _PROBE_BUFFER if buffer is not None else _PROBE_EVENT_DOWNSTREAM
        self._buffer = buffer
        self._event = event

    def get_buffer(self) -> _FakeBuffer | None:
        return self._buffer

    def get_event(self) -> _FakeEvent | None:
        return self._event


class _FakePipeline:
    def __init__(self, journal: list[str], *, seek_succeeds: bool = True) -> None:
        self.state = _NULL
        self.states_requested: list[int] = []
        self.seeks: list[tuple] = []
        #: The states already requested when the seek was issued, which is the only way to
        #: place the seek between reaching PAUSED and playing from one recorded log.
        self.states_when_seeked: list[int] = []
        self._journal = journal
        self._seek_succeeds = seek_succeeds
        self._bus = _FakeBus()
        #: What the scripted flush delivers to the probes after a seek: a segment start, then
        #: buffer timestamps. Empty delivers nothing, as a pipeline with no probe would see.
        self.after_seek: tuple[int, tuple[int, ...]] | None = None
        self.pad: _FakePad | None = None
        #: The verdict each delivered buffer received, in order.
        self.verdicts: list[str] = []

    def add(self, _element) -> None:
        return None

    def set_state(self, state: int) -> str:
        self.states_requested.append(state)
        self.state = state
        return "ok"

    def get_state(self, _timeout_ns) -> _StateResult:
        return _StateResult(change="ok", state=self.state, pending=self.state)

    def get_bus(self) -> _FakeBus:
        return self._bus

    def seek(self, *args) -> bool:
        self._journal.append("pipeline.seek")
        self.seeks.append(args)
        self.states_when_seeked = list(self.states_requested)
        if self.after_seek is not None and self.pad is not None:
            segment_start, timestamps = self.after_seek
            infos = [_FakeProbeInfo(event=_FakeEvent(segment_start))] + [
                _FakeProbeInfo(buffer=_FakeBuffer(pts)) for pts in timestamps
            ]
            for info in infos:
                for callback in self.pad.callbacks:
                    if callback is not None:
                        verdict = callback(self.pad, info)
                        if info.get_buffer() is not None:
                            self.verdicts.append(verdict)
        return self._seek_succeeds


class _FakeGst:
    """Only the surface `GraphRunner`, `wait_for_state`, and the lifecycle actually touch."""

    SECOND = 1_000_000_000
    CLOCK_TIME_NONE = 2**64 - 1

    class State:
        NULL, PAUSED, PLAYING = _NULL, _PAUSED, _PLAYING

    class StateChangeReturn:
        FAILURE = "failure"

    class MessageType:
        ERROR, WARNING, EOS = _ERROR, _WARNING, _EOS

    class SeekFlags:
        FLUSH, ACCURATE, KEY_UNIT = 1, 2, 4

    class Format:
        TIME = "time"

    class SeekType:
        SET = "set"
        NONE = "none"

    class PadProbeType:
        BUFFER, EVENT_DOWNSTREAM = _PROBE_BUFFER, _PROBE_EVENT_DOWNSTREAM

    class PadProbeReturn:
        OK, DROP = "ok", "drop"

    class EventType:
        SEGMENT = _SEGMENT

    class PadLinkReturn:
        OK = "ok"

    def __init__(
        self,
        pad: _FakePad,
        *,
        journal: list[str] | None = None,
        seek_succeeds: bool = True,
    ) -> None:
        self.pipeline = _FakePipeline([] if journal is None else journal, seek_succeeds=seek_succeeds)
        self.pipeline.pad = pad
        self.pad_added_handlers = 0
        #: Every direct pull of an appsink, by element name.
        self.sink_pulls: list[str] = []
        self._pad = pad
        outer = self

        class _Pipeline:
            @staticmethod
            def new(_name):
                return outer.pipeline

        class _ElementFactory:
            @staticmethod
            def make(_factory, name):
                return _FakeElement(name, outer._pad, outer)

        self.Pipeline = _Pipeline  # pylint: disable=invalid-name  # mirrors the toolkit's attribute
        self.ElementFactory = _ElementFactory  # pylint: disable=invalid-name  # mirrors the toolkit's attribute

    @staticmethod
    def version_string() -> str:
        return "GStreamer 1.28.2"


class _RecordingOperation:
    """Registers one probe, consumes nothing, and records every hook the runner called."""

    waits_for_output = False

    def __init__(self, *, seek: SeekRequest | None = None, journal: list[str] | None = None) -> None:
        self._seek = seek
        self.elements: dict[str, object] | None = None
        #: Shared with the fake pipeline when a test passes one, so a single ordered log
        #: places the operation's hooks against the native calls they must surround.
        self.calls: list[str] = [] if journal is None else journal
        self.released = 0

    def configure(self, _gst, _elements) -> None:
        self.calls.append("configure")

    def attach(self, gst, elements, lifecycle) -> None:
        self.calls.append("attach")
        self.elements = elements
        # `sink` is the one alias both the decoding and the remux stub graphs declare.
        pad = elements["sink"].get_static_pad("sink")
        lifecycle.track_probe(pad, pad.add_probe(gst.SeekFlags.FLUSH, None))

    def seek(self, _gst) -> SeekRequest | None:
        self.calls.append("seek")
        return self._seek

    def reset(self) -> None:
        self.calls.append("reset")

    def consume(self, _slice_ns) -> Consumption:
        self.calls.append("consume")
        return READ_THE_BUS

    def end_of_stream(self) -> None:
        self.calls.append("end_of_stream")

    def finish(self) -> None:
        self.calls.append("finish")

    def release(self) -> None:
        self.calls.append("release")
        self.released += 1


class _CompletingOperation(_RecordingOperation):
    """Declares itself complete on its first slice, the way a search for one frame does.

    It also records the states the pipeline had been asked for at the moment `finish` ran, which
    is the claim an operation reading inference metadata off a buffer depends on and cannot make
    for itself.
    """

    def __init__(self, pipeline: _FakePipeline, outcome: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self._pipeline = pipeline
        self._outcome = outcome
        self.states_at_finish: list[int] = []

    def consume(self, _slice_ns) -> Consumption:
        self.calls.append("consume")
        return completed_with(self._outcome)

    def finish(self) -> None:
        super().finish()
        self.states_at_finish = list(self._pipeline.states_requested)


class _SearchingOperation(_RecordingOperation):
    """An operation for which running out of source is a failure, not a completed run."""

    def end_of_stream(self) -> None:
        self.calls.append("end_of_stream")
        raise _StubError("FRAME_NOT_FOUND", "The stub frame was not in the source.")


@pytest.mark.anyio
async def test_graph_runner_drives_a_graph_with_no_decoder() -> None:
    """A remux graph links one dynamic pad, not two, and must not look for a decoder.

    The whole reason `clip_video` exists in this shape is that it never decodes, so requiring a
    decoder element would have forced either a second skeleton or a pointless decode.
    """
    pad = _FakePad()
    gst = _FakeGst(pad)
    operation = _RecordingOperation()

    outcome, lifecycle = await _run(gst, operation, spec=_REMUX_SPEC)

    assert outcome.bus_outcome == "eos"
    assert outcome.pipeline_final_state == "NULL"
    assert lifecycle == ["PLAYING", "NULL"]
    # One `pad-added` handler, for the demuxer. There is no decoder to listen to.
    assert gst.pad_added_handlers == 1


async def _run(
    gst: _FakeGst,
    operation: _RecordingOperation,
    *,
    spec: GraphSpec = _SPEC,
    diagnostics: GraphDiagnostics = _DIAGNOSTICS,
):
    """Drive the runner the way an adapter does — on the worker thread `run_native` owns.

    The runner polls for cancellation between slices, and that check is only answerable from
    inside that thread, so calling `run` directly would report every run as cancelled.
    """
    lifecycle: list[str] = []
    runner = GraphRunner(spec, diagnostics, clock=lambda: 0, observer=lifecycle.append)

    def worker(toolkit, graph_operation, interruptions):
        return runner.run(
            toolkit,
            graph_operation,
            stream_index=0,
            timeout_seconds=10,
            interruptions=interruptions,
        )

    outcome = await run_native(worker, gst, operation, interruptions=[])
    return outcome, lifecycle


@pytest.mark.anyio
async def test_graph_runner_completes_and_reports_the_state_it_reached() -> None:
    pad = _FakePad()
    gst = _FakeGst(pad)
    operation = _RecordingOperation()

    outcome, lifecycle = await _run(gst, operation)

    assert outcome.bus_outcome == "eos"
    assert outcome.pipeline_final_state == "NULL"
    assert outcome.gstreamer_version == "1.28.2"
    assert lifecycle == ["PLAYING", "NULL"]
    # No seek was requested, so the graph goes straight to PLAYING and nothing is reset.
    assert gst.pipeline.states_requested == [_PLAYING, _NULL]
    assert "reset" not in operation.calls
    assert operation.released == 1
    assert operation.elements == {}


@pytest.mark.anyio
async def test_graph_runner_stops_on_the_outcome_the_operation_declares() -> None:
    """Completion is the operation's to declare, and the outcome is its own word for it.

    Without this the skeleton could only serve operations that end when the source does, and the
    two that end early each kept a private copy of the whole build, start, bus, and teardown
    sequence instead — which is what made a teardown fix a three-file change.
    """
    pad = _FakePad()
    gst = _FakeGst(pad)
    operation = _CompletingOperation(gst.pipeline, "selected-frame")

    outcome, lifecycle = await _run(gst, operation)

    assert outcome.bus_outcome == "selected-frame"
    assert outcome.pipeline_final_state == "NULL"
    assert lifecycle == ["PLAYING", "NULL"]
    # The bus still holds an undelivered end of stream: the run stopped because the operation
    # said so, not because the source ran out.
    assert gst.pipeline.get_bus().has_pending_end_of_stream is True
    assert "end_of_stream" not in operation.calls
    # `finish` runs after the terminal transition and before the references are dropped, which
    # is the only order in which inference metadata may be read off a buffer.
    assert operation.states_at_finish == [_PLAYING, _NULL]
    assert operation.calls[-2:] == ["finish", "release"]


@pytest.mark.anyio
async def test_graph_runner_reports_end_of_stream_as_the_operations_own_failure() -> None:
    """For an operation searching for one frame, the source running out is a failure.

    The runner records the outcome before asking, so the failure carries the `"eos"` that caused
    it — and `finish` never runs, because there is nothing complete to finish.
    """
    pad = _FakePad()
    gst = _FakeGst(pad)
    operation = _SearchingOperation()

    with pytest.raises(_StubError, match="The stub frame was not in the source.") as missing:
        await _run(gst, operation)

    assert missing.value.code == "FRAME_NOT_FOUND"
    assert missing.value.bus_outcome == "eos"
    assert missing.value.pipeline_final_state == "NULL"
    assert "finish" not in operation.calls
    assert operation.released == 1


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("accurate", "expected_flags"),
    [
        pytest.param(False, _FLUSH | _KEY_UNIT, id="key-unit"),
        pytest.param(True, _FLUSH | _ACCURATE, id="accurate"),
    ],
)
async def test_graph_runner_seeks_with_the_flags_the_operation_asked_for(accurate: bool, expected_flags: int) -> None:
    """The two flag pairs are not interchangeable, so both directions need pinning here.

    `KEY_UNIT` snaps to the access point at or before the start and decodes forward, which is
    what an operation reporting per-frame timestamps must do; `ACCURATE` starts the segment
    mid-frame, so the first buffer is clipped to the request and reports back exactly the time
    that was asked for — hiding the one error a reported actual timestamp exists to expose. The
    real-media suites do catch an inverted ternary, but the choice is a pure decision and its
    node belongs where it runs on a bare host.
    """
    journal: list[str] = []
    pad = _FakePad()
    gst = _FakeGst(pad, journal=journal)
    operation = _RecordingOperation(
        seek=SeekRequest(start_ns=2_500_000_000, stop_ns=3_500_000_000, accurate=accurate),
        journal=journal,
    )

    outcome, lifecycle = await _run(gst, operation)

    assert outcome.bus_outcome == "eos"
    assert lifecycle == ["PLAYING", "NULL"]
    # A key-unit seek is aimed one lead early (`KEY_UNIT_SEEK_LEAD_NS`); an accurate one is not.
    issued_ns = 2_500_000_000 - (0 if accurate else KEY_UNIT_SEEK_LEAD_NS)
    assert gst.pipeline.seeks == [(1.0, "time", expected_flags, "set", issued_ns, "set", 3_500_000_000)]
    # PAUSED first so the seek has a pre-rolled pipeline to flush, then PLAYING, then the
    # controller's terminal transition.
    assert gst.pipeline.states_requested == [_PAUSED, _PLAYING, _NULL]
    assert gst.pipeline.states_when_seeked == [_PAUSED]
    # Reaching PAUSED has already run the operation's probes, so everything counted by then
    # describes buffers before the requested range and has to be discarded before the seek.
    assert journal[:5] == ["configure", "attach", "seek", "reset", "pipeline.seek"]


@pytest.mark.anyio
async def test_graph_runner_reports_a_refused_seek_with_the_state_it_reached() -> None:
    """A seek the pipeline refuses is the operation's own failure, not a silent full decode."""
    journal: list[str] = []
    pad = _FakePad()
    gst = _FakeGst(pad, journal=journal, seek_succeeds=False)
    operation = _RecordingOperation(
        seek=SeekRequest(start_ns=0, stop_ns=1_000_000_000, accurate=False),
        journal=journal,
    )

    with pytest.raises(_StubError, match="The stub range is unavailable.") as refused:
        await _run(gst, operation)

    assert refused.value.code == "MEDIA_CORRUPT"
    # Nothing was read off the bus before the seek, so there is no outcome to report — and the
    # pipeline was still driven to its terminal state and released.
    assert refused.value.bus_outcome is None
    assert refused.value.pipeline_final_state == "NULL"
    assert refused.value.gstreamer_version == "1.28.2"
    assert gst.pipeline.states_requested == [_PAUSED, _NULL]
    assert operation.released == 1
    assert "consume" not in journal


@pytest.mark.anyio
async def test_graph_runner_drops_native_references_when_the_controller_fails() -> None:
    """A controller fault must not also cost the operation its cleanup.

    One surviving native reference keeps the pipeline alive past its terminal state, so the
    reference drops have to happen even when `lifecycle.close()` raises on the way out.
    """
    pad = _FakePad(removal_fails=True)
    gst = _FakeGst(pad)
    operation = _RecordingOperation()

    with pytest.raises(RuntimeError, match="probe could not be removed"):
        await _run(gst, operation)

    assert pad.probes_removed == 1
    assert operation.released == 1, "operation.release() was skipped by the failing close()"
    assert operation.elements == {}, "the element dictionary was never cleared"


def test_a_key_unit_seek_leads_its_instant_and_never_aims_before_zero() -> None:
    """The lead is what keeps a B-frame keyframe from presenting after the instant; zero bounds it."""
    assert KEY_UNIT_SEEK_LEAD_NS >= 1_000_000_000
    assert SeekRequest(start_ns=5_000_000_000, stop_ns=None, accurate=False).issued_start_ns == (
        5_000_000_000 - KEY_UNIT_SEEK_LEAD_NS
    )
    assert SeekRequest(start_ns=500_000_000, stop_ns=None, accurate=False).issued_start_ns == 0
    assert SeekRequest(start_ns=500_000_000, stop_ns=None, accurate=True).issued_start_ns == 500_000_000


def test_the_seek_gate_passes_pre_roll_and_the_first_frame_then_drops_the_lead() -> None:
    gate = SeekGate(start_ns=3_000, drops=True, guards=True)

    # Before the seek's segment: the pre-roll the flush discards, untouched and uncounted.
    assert gate.admits(10)
    gate.segment(1_066)
    gate.segment(9_999)  # a later segment is the stream's own, not the seek's
    # The first frame after the seek passes whatever its time: the sink pre-rolls on it.
    assert gate.admits(1_066)
    assert [gate.admits(pts) for pts in (1_100, 2_966, 3_000, None, 3_033)] == [
        False,
        False,
        True,
        True,
        True,
    ]
    assert gate.dropped_frame_count == 2
    assert gate.segment_start_ns == 1_066 and not gate.refused


def test_the_seek_gate_refuses_a_segment_opening_after_its_instant_only_when_the_lead_applied() -> None:
    late = SeekGate(start_ns=3_000, drops=True, guards=True)
    late.segment(3_067)
    assert late.refused

    # Aimed at zero: nothing earlier exists to lose, so a source starting after the instant is fine.
    from_zero = SeekGate(start_ns=50, drops=True, guards=False)
    from_zero.segment(67)
    assert not from_zero.refused


def test_the_seek_gate_on_undecoded_units_checks_but_never_drops() -> None:
    """A remux survey reads the units before the instant on purpose, to find where it may open."""
    gate = SeekGate(start_ns=3_000, drops=False, guards=True)
    gate.segment(2_000)

    assert all(gate.admits(pts) for pts in (2_000, 2_500, 3_000))
    assert gate.dropped_frame_count == 0


def test_graph_spec_rejects_a_seek_gate_it_does_not_declare() -> None:
    with pytest.raises(ValueError, match="seek_gate"):
        _replace_spec(seek_gate="detect")
    assert _replace_spec(seek_gate="sink").seek_gate_element == "sink"
    assert _SPEC.seek_gate_element == "convert"
    assert _REMUX_SPEC.seek_gate_element == "parser"


@pytest.mark.anyio
async def test_graph_runner_reports_what_the_seek_gate_dropped() -> None:
    pad = _FakePad()
    gst = _FakeGst(pad)
    gst.pipeline.after_seek = (1_066_666_666, (1_066_666_666, 2_000_000_000, 3_000_000_000))
    operation = _RecordingOperation(seek=SeekRequest(start_ns=3_000_000_000, stop_ns=None, accurate=False))

    outcome, lifecycle = await _run(gst, operation)

    assert gst.pipeline.verdicts == ["ok", "drop", "ok"]
    assert outcome.dropped_before_start_count == 1
    assert lifecycle == ["PLAYING", "NULL"]
    # The gate is a probe like any other: registered, and removed at teardown with the operation's.
    assert pad.probes_removed == 2


@pytest.mark.anyio
async def test_graph_runner_refuses_a_key_unit_seek_that_landed_after_its_instant() -> None:
    """Measured on a B-frame source: the segment opened at the late keyframe, past the instant."""
    pad = _FakePad()
    gst = _FakeGst(pad)
    gst.pipeline.after_seek = (3_066_666_666, (3_066_666_666,))
    operation = _RecordingOperation(seek=SeekRequest(start_ns=3_000_000_000, stop_ns=None, accurate=False))
    lifecycle: list[str] = []

    with pytest.raises(_StubError, match="without losing frames") as refused:
        runner = GraphRunner(_SPEC, _DIAGNOSTICS, clock=lambda: 0, observer=lifecycle.append)
        await run_native(
            lambda toolkit, op, interruptions: runner.run(
                toolkit, op, stream_index=0, timeout_seconds=10, interruptions=interruptions
            ),
            gst,
            operation,
            interruptions=[],
        )

    assert refused.value.code == "UNSUPPORTED_MEDIA"
    assert refused.value.pipeline_final_state == "NULL"
    # It did start, so the sequence says so; nothing was consumed from a segment that lost frames.
    assert lifecycle == ["PLAYING", "NULL"]
    assert "consume" not in operation.calls
    assert operation.released == 1


@pytest.mark.anyio
async def test_an_accurate_seek_gets_no_gate() -> None:
    pad = _FakePad()
    gst = _FakeGst(pad)
    gst.pipeline.after_seek = (3_066_666_666, (3_066_666_666,))
    operation = _RecordingOperation(seek=SeekRequest(start_ns=3_000_000_000, stop_ns=3_500_000_000, accurate=True))

    outcome, _ = await _run(gst, operation)

    assert outcome.dropped_before_start_count == 0
    assert pad.probes_removed == 1


class _ErrorBus(_FakeBus):
    """Posts one error message, as an element failing mid-run does, then nothing."""

    def timed_pop_filtered(self, _timeout_ns, _mask):
        if self._posted:
            return None
        self._posted = True
        return _FakeMessage(_ERROR)


@pytest.mark.anyio
@pytest.mark.parametrize("code", [None, "MODEL_PROFILE_UNAVAILABLE"])
async def test_a_bus_error_mid_run_carries_the_graphs_own_code(code) -> None:
    """Corrupt media by default; a graph that reads no media names its own stage's code instead."""
    gst = _FakeGst(_FakePad())
    gst.pipeline._bus = _ErrorBus()
    diagnostics = _DIAGNOSTICS if code is None else replace(_DIAGNOSTICS, bus_error_code=code)

    with pytest.raises(_StubError) as failed:
        await _run(gst, _RecordingOperation(), diagnostics=diagnostics)

    assert failed.value.code == (code or "MEDIA_CORRUPT")
    assert (failed.value.bus_outcome, failed.value.pipeline_final_state) == ("error", "NULL")


def test_the_event_analysis_graph_gates_its_lead_after_the_rate_converter_and_before_the_detector() -> None:
    """Gated where decoded frames enter, `videorate` would fill the lead with copies of the pre-roll
    frame, and every copy would still reach `gvadetect`. The capture graph has no rate converter."""
    order = [alias for alias, _ in _ANALYSIS_GRAPH.elements]
    assert _ANALYSIS_GRAPH.seek_gate_element == "detect"
    assert order.index("rate") < order.index("detect")
    assert dict(_ANALYSIS_GRAPH.elements)["detect"] == "gvadetect"
    assert _CAPTURE_GRAPH.seek_gate_element == "convert"


# ------------------------------------------------- draining the sink while PLAYING is reached


class _SinkBoundPipeline(_FakePipeline):
    """Reaches PLAYING only once the application has pulled from the sink, as a full sink forces.

    Measured in the pinned image on `track_objects` after a flushing seek (2026-10-12): `gvadetect`
    pushes its finished outputs from inside its own PAUSED-to-PLAYING state change, so with an appsink
    already holding its `max-buffers` and the queues behind it full, that push blocks and the
    pipeline never reaches PLAYING unless somebody pulls.
    """

    def __init__(self, journal: list[str]) -> None:
        super().__init__(journal)
        self.drained = False

    def set_state(self, state: int) -> str:
        self.states_requested.append(state)
        if state != _PLAYING:
            self.state = state
        elif self.state == _NULL:
            # Played from NULL with no seek: the bin pre-rolls in PAUSED on its way.
            self.state = _PAUSED
        return "async" if state == _PLAYING else "ok"

    def get_state(self, _timeout_ns) -> _StateResult:
        waiting = self.state == _PAUSED and self.states_requested[-1] == _PLAYING
        if waiting and self.drained:
            self.state = _PLAYING
        return _StateResult(change="async", state=self.state, pending=_PLAYING)


class _PullingOperation(_RecordingOperation):
    """An appsink operation: its consume pulls, which is what frees the sink."""

    waits_for_output = True

    def __init__(self, pipeline: _SinkBoundPipeline, *, completes_as: str | None = None, **kwargs):
        super().__init__(**kwargs)
        self._pipeline = pipeline
        self._completes_as = completes_as
        self.states_at_consume: list[int] = []

    def consume(self, _slice_ns) -> Consumption:
        self.calls.append("consume")
        self.states_at_consume.append(self._pipeline.state)
        self._pipeline.drained = True
        if self._completes_as is not None:
            return completed_with(self._completes_as)
        # Once playing, the pumping loop's first pull finds the range covered.
        return completed_with("range-complete") if self._pipeline.state == _PLAYING else READ_THE_BUS


#: The decoding stub graph, ending in an appsink: what the drain pulls from directly.
_APPSINK_SPEC = GraphSpec(
    name="stub-appsink-graph",
    elements=(
        ("source", "filesrc"),
        ("demux", "qtdemux"),
        ("decoder", "decodebin3"),
        ("convert", "identity"),
        ("sink", "appsink"),
    ),
    static_links=(("convert", "sink"),),
    demux_media_prefix="video/",
    demux_downstream="decoder",
    decoded=DecodedBranch(decoder="decoder", media_prefix="video/x-raw", downstream="convert"),
)


async def _run_with_advancing_clock(
    gst: _FakeGst, operation, *, timeout_seconds: float = 2, spec: GraphSpec = _APPSINK_SPEC
):
    """A clock that moves a tenth of a second per read, so a run that never drains ends as a
    deadline rather than hanging the suite."""
    ticks = iter(range(0, 10**12, 100_000_000))
    lifecycle: list[str] = []
    runner = GraphRunner(spec, _DIAGNOSTICS, clock=lambda: next(ticks), observer=lifecycle.append)

    def worker(toolkit, graph_operation, interruptions):
        return runner.run(
            toolkit,
            graph_operation,
            stream_index=0,
            timeout_seconds=timeout_seconds,
            interruptions=interruptions,
        )

    return await run_native(worker, gst, operation, interruptions=[]), lifecycle


def _sink_bound_gst() -> tuple[_FakeGst, _SinkBoundPipeline, list[str]]:
    journal: list[str] = []
    gst = _FakeGst(_FakePad(), journal=journal)
    pipeline = _SinkBoundPipeline(journal)
    pipeline.pad = gst.pipeline.pad
    gst.pipeline = pipeline
    return gst, pipeline, journal


@pytest.mark.anyio
@pytest.mark.parametrize("seek", [None, SeekRequest(start_ns=3_000_000_000, stop_ns=None, accurate=False)])
async def test_the_sink_is_drained_while_the_pipeline_is_reaching_playing(seek) -> None:
    gst, pipeline, journal = _sink_bound_gst()
    operation = _PullingOperation(pipeline, seek=seek, journal=journal)

    outcome, lifecycle = await _run_with_advancing_clock(gst, operation)

    assert (outcome.bus_outcome, outcome.pipeline_final_state) == ("range-complete", "NULL")
    assert lifecycle == ["PLAYING", "NULL"]
    # Pulled while still PAUSED: that pull is what let the transition finish.
    assert operation.states_at_consume[0] == _PAUSED
    assert operation.states_at_consume[-1] == _PLAYING


@pytest.mark.anyio
async def test_a_completion_seen_while_draining_ends_the_run_with_that_outcome() -> None:
    gst, pipeline, journal = _sink_bound_gst()
    operation = _PullingOperation(pipeline, completes_as="range-complete", journal=journal)

    outcome, lifecycle = await _run_with_advancing_clock(gst, operation)

    assert outcome.bus_outcome == "range-complete"
    assert lifecycle == ["PLAYING", "NULL"]
    # The completion was taken during the wait; the operation is not asked to consume again...
    assert journal.count("consume") == 1
    # ...but the sink keeps being emptied, straight from the appsink, so frames past the range
    # cannot refill it and stall the element still on its way to PLAYING.
    assert gst.sink_pulls and set(gst.sink_pulls) == {"sink"}


@pytest.mark.anyio
async def test_a_completion_seen_while_draining_still_meets_the_pumps_deadline_check() -> None:
    """Completing during the wait must not skip the checks every run makes once it is playing.

    `detect_objects`' still image and `detect_video_events`' cancellation node each depend on it:
    the first advances its clock past the deadline when PLAYING is announced, the second cancels
    there, and both found their run already over when a drained completion returned without them.
    """
    gst, pipeline, journal = _sink_bound_gst()
    operation = _PullingOperation(pipeline, completes_as="range-complete", journal=journal)
    reads = iter([0, *([0] * 50)])
    lifecycle: list[str] = []
    expired = {"now": False}

    def clock() -> int:
        return 10 * 1_000_000_000 if expired["now"] else next(reads)

    def observe(state: str) -> None:
        lifecycle.append(state)
        if state == "PLAYING":
            expired["now"] = True

    runner = GraphRunner(_SPEC, _DIAGNOSTICS, clock=clock, observer=observe)

    def worker(toolkit, graph_operation, interruptions):
        return runner.run(toolkit, graph_operation, stream_index=0, timeout_seconds=2, interruptions=interruptions)

    with pytest.raises(_StubError, match="deadline"):
        await run_native(worker, gst, operation, interruptions=[])
    assert lifecycle == ["PLAYING", "NULL"]


@pytest.mark.anyio
async def test_a_late_landing_seek_is_never_consumed_while_draining() -> None:
    """A refused seek's frames must not reach the operation, even while the sink is being freed.

    Reproduced in review: with the wait for PLAYING slowed, a refused `sample_frames` run wrote three
    JPEGs from the late segment before the runner raised. Staging removed them, but the operation had
    still handled frames from a segment that lost some.
    """
    gst, pipeline, journal = _sink_bound_gst()
    pipeline.after_seek = (3_066_666_666, (3_066_666_666,))
    operation = _PullingOperation(
        pipeline,
        seek=SeekRequest(start_ns=3_000_000_000, stop_ns=None, accurate=False),
        journal=journal,
    )

    with pytest.raises(_StubError, match="without losing frames") as refused:
        await _run_with_advancing_clock(gst, operation)

    assert refused.value.code == "UNSUPPORTED_MEDIA"
    assert "consume" not in journal
    # Still drained, so the transition could finish and the refusal be reported from PLAYING.
    assert gst.sink_pulls


@pytest.mark.anyio
async def test_an_operation_that_does_not_pull_is_never_consumed_during_the_wait() -> None:
    """A probe-fed operation's consume reads the bus side, not a sink; calling it early means
    nothing, so the wait leaves it alone."""
    pad = _FakePad()
    gst = _FakeGst(pad)
    operation = _RecordingOperation()
    calls_before_playing: list[list[str]] = []
    original = gst.pipeline.set_state

    def set_state(state):
        if state == _PLAYING:
            calls_before_playing.append(list(operation.calls))
        return original(state)

    gst.pipeline.set_state = set_state

    await _run(gst, operation)

    assert calls_before_playing and "consume" not in calls_before_playing[-1]
