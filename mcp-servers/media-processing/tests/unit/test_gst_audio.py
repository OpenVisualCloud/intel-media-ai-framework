# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=too-many-lines  # one adapter, and the scripted toolkit its cases share
"""What the multi-piece audio adapter decides, provable without the media runtime.

`gi` is not importable outside the pinned container, so the toolkit is scripted here the way
`tests/unit/test_graph_runner.py` scripts it: the fake is the *input* to the code under test, and the
real `GraphRunner`, the real `_AudioWriter`, the real lifecycle controller and the real per-piece
sequencing all run against it. What lives here is therefore the adapter's own arithmetic and
ordering — how many pipelines a set runs and in what order, which range each seeks to, which staged
slot each piece lands in, how the tiling is re-derived from the origin the first run measured, which
drift is refused, and how one deadline is shared.

**This file is not evidence about GStreamer.** Whether an accurate seek really delivers its first
sample at exactly the requested nanosecond is the media integration layer's claim, and the scripted
source below *asserts* it rather than proving it. If real media drifts off the sample it was asked
for, the adapter refuses the set — see `test_an_interior_piece_that_drifts_off_its_span_is_refused`
— and that refusal is the observable the container run has to check.

The scripted source delivers one pre-roll buffer whenever a pipeline reaches PAUSED, exactly as
real pre-roll runs the probes before a seek. That is what makes the accumulator reset load-bearing
here rather than assumed: a run that kept what pre-roll counted reports a piece starting at the
source origin instead of at the range it was seeked to, and every span assertion below would move.
"""

import sys
import wave
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from types import ModuleType
from typing import NamedTuple

import anyio
import pytest
from anyio import to_thread

from media_mcp.pipelines.audio import (
    AudioExtractionCancelled,
    AudioExtractionError,
    AudioPiecePlan,
)
from media_mcp.pipelines.gst_audio import (
    AUDIO_GAP_TOLERANCE_NS,
    AudioTimestampTracker,
    GstAudioExtractor,
    fit_to_samples,
)

_SECOND = 1_000_000_000
_NS_PER_SAMPLE = 62_500
_SAMPLES_PER_BUFFER = 1_000
_ERROR, _WARNING, _EOS = 1, 2, 4
_NULL, _PAUSED, _PLAYING = 0, 1, 2
_FLUSH, _ACCURATE, _KEY_UNIT = 1, 2, 4
_GAP_FLAG = 8
_PROBE_BUFFER, _PROBE_EVENT_DOWNSTREAM = 16, 32
_CLOCK_TIME_NONE = 2**64 - 1
#: The rate `audiorate` works at, ahead of the resampler, and so the unit of its counters.
_DECODED_RATE_HZ = 48_000
#: The committed fixture's own declared duration, which is deliberately not a whole number of 16 kHz
#: samples: a bare request publishes the span it measured, not the one the container reported.
_FIXTURE_DURATION_NS = 2_021_333_333
#: Where that fixture's *audio* actually ends, measured in the pinned image on 2026-09-04 — 21 ms
#: before the duration the container declares. The two are separate facts, and the gap between them
#: is the ordinary case a set has to publish rather than refuse.
_FIXTURE_AUDIO_END_NS = 2_000_062_500


def _write_silence(path: Path, samples: int, *, first_sample: int = 0) -> None:
    """A staged piece as the sink would have left it: mono 16 kHz S16LE, `samples` frames long.

    The samples count up from `first_sample` so a trim can be shown to keep the *head* of the file
    rather than any four frames of it.
    """
    with closing(wave.open(str(path), "wb")) as staged:
        staged.setnchannels(1)
        staged.setsampwidth(2)
        staged.setframerate(16_000)
        staged.writeframes(
            b"".join(((first_sample + index) % 30_000).to_bytes(2, "little") for index in range(samples))
        )


def test_the_audio_timestamp_tracker_preserves_rounding_and_rejects_discontinuity() -> None:
    tracker = AudioTimestampTracker()

    assert tracker.observe(0, 1_024) is True
    assert tracker.observe(64_062_500, 1_024) is True
    assert tracker.observe(128_000_000, 1_024) is True

    discontinuous = AudioTimestampTracker()
    assert discontinuous.observe(0, 1_024) is True
    assert discontinuous.observe(65_000_000, 1_024) is False

    missing_timestamp = AudioTimestampTracker()
    assert missing_timestamp.observe(None, 1_024) is False


class _FakeBuffer:
    def __init__(self, pts: int, sample_count: int, *, duration: int = 0, flags: int = 0) -> None:
        self.pts = pts
        self.duration = duration
        self.flags = flags
        self._size = sample_count * 2

    def get_size(self) -> int:
        return self._size

    def has_flags(self, flags: int) -> bool:
        return self.flags & flags == flags

    def unset_flags(self, flags: int) -> None:
        self.flags &= ~flags


class _FakeSegment(NamedTuple):
    """A TIME segment as qtdemux opens it: `start` and `stop` on the buffers' clock, `time` the
    source time `start` stands for."""

    time: int
    start: int
    stop: int

    def to_stream_time_full(self, _format, position: int) -> tuple[int, int]:
        """`gst_segment_to_stream_time_full` at rate 1: past the stop too, and nothing for "none"."""
        if position == _CLOCK_TIME_NONE:
            return 0, _CLOCK_TIME_NONE
        stream_time = self.time + position - self.start
        return (1, stream_time) if stream_time >= 0 else (-1, -stream_time)

    def copy(self) -> "_FakeSegment":
        return self


class _FakeEvent:
    type = "segment"

    def __init__(self, segment: _FakeSegment) -> None:
        self._segment = segment

    def parse_segment(self) -> _FakeSegment:
        return self._segment


class _FakeProbeInfo:
    def __init__(self, buffer: _FakeBuffer | None = None, event: _FakeEvent | None = None) -> None:
        self.type = _PROBE_BUFFER if event is None else _PROBE_EVENT_DOWNSTREAM
        self._buffer = buffer
        self._event = event

    def get_buffer(self) -> _FakeBuffer | None:
        return self._buffer

    def get_event(self) -> _FakeEvent | None:
        return self._event


class _FakeCaps:
    """What `audiorate`'s source pad carries: the decoded rate its counters are in."""

    def get_structure(self, _index):
        return self

    def get_int(self, field: str) -> tuple[bool, int]:
        assert field == "rate"
        return True, _DECODED_RATE_HZ


class _FakePad:
    """One probe at a time, which is what a released probe means for the writer that owns it."""

    def __init__(self) -> None:
        self._callback = None
        self.probes_removed = 0

    def add_probe(self, _probe_type, callback) -> int:
        assert self._callback is None, "a probe was added while an earlier one was still registered"
        self._callback = callback
        return 7

    def remove_probe(self, _probe_id) -> None:
        self._callback = None
        self.probes_removed += 1

    def deliver(self, buffer: _FakeBuffer) -> None:
        assert self._callback is not None, "a buffer arrived with no probe registered"
        self._callback(self, _FakeProbeInfo(buffer))

    def deliver_segment(self, segment: _FakeSegment) -> None:
        assert self._callback is not None, "a segment arrived with no probe registered"
        self._callback(self, _FakeProbeInfo(event=_FakeEvent(segment)))

    @staticmethod
    def get_current_caps() -> _FakeCaps:
        return _FakeCaps()


def _decoded_samples(duration_ns: int) -> int:
    return duration_ns * _DECODED_RATE_HZ // _SECOND


@dataclass(frozen=True)
class _FakeSource:
    """The audio a scripted run delivers, sample by sample, as the pinned runtime delivers it.

    Every time a field names is **source time** — where the sample is heard. What reaches a probe is
    stamped on the buffers' own clock and carried with the segment that maps one onto the other, as
    qtdemux does, so the writer has to read it through the segment to get source time back.

    `first_pts_ns` is where the stream really begins, which is not always where a seek asked it to:
    an audio stream can start after the instant requested, and that is the case the adapter has to
    re-derive its whole tiling from. `end_ns` is the half-open end of the audio itself, which is not
    the duration the container declares. `drift_ns` scripts the failure — a seek that lands off the
    sample it asked for — and is keyed by the start it asked for, because a correction that seeks
    somewhere new has to be able to drift there too.

    `media_offset_ns` is how far the buffers' clock runs ahead of source time, which is an edit list's
    doing and not a failure. Measured in the pinned image on 2026-12-14: the admitted basketball
    footage, whose AAC track carries an encoder-delay edit list, stamps the sample heard at 0.5 s as
    521 333 333 ns, one 1024-sample frame at 48 kHz on, and opens the segment with `time` 0.5 s and
    `start` 521 333 333 ns; an AAC track behind a 0.5 s empty edit stamps the sample heard at 0.5 s
    as 0, with `time` 0.5 s and `start` 0. Read raw, the first source lands every seek one frame late
    and the second half a second early.

    `end_overshoot_ns` scripts the residue a run leaves at its stop, keyed by requested start for
    `drift_ns`'s reason. A positive one is a piece one 16 kHz sample long: the 48 kHz frame grid and
    the 16 kHz sample grid are incommensurate — 21 333 333⅓ ns against 62 500 ns — so where the
    segment stop falls inside a frame decides whether one more output sample rounds in (measured
    2026-09-04: pieces 1 and 2 of a six-piece set overshot, pieces 0, 3 and 4 did not). **A negative
    one is a piece that ends early by that much** with no fill, which is what a gap `audiorate`
    leaves alone does: `audioresample` ignores input timestamps, so measured on 2026-12-14 a gap of 3
    to 96 ticks of 48 kHz shortened its piece by exactly its own length.

    `declared_end_ns` is where the track itself says it ends, which qtdemux reports as the stop of the
    segment it opens: a seek's stop, or the track's end where that comes first. It defaults to
    `end_ns`, because for every committed fixture, every remuxed and edit-listed file tried, and a
    two-second AAC track inside a three-second video, the two were the same instant (measured
    2026-12-14). Setting it later than `end_ns` is a stream that stops before the end its track
    declares — a file cut off inside its media data — and then, as `audiorate` does at end of
    stream, the run is filled with silence from the last sample to the segment's stop whenever that
    is more than its tolerance (measured 2026-12-14 on a truncated copy of the committed fixture: a
    piece whose audio stopped 193 ms before its stop reached the stop as one GAP buffer).

    `silence_ns` and `dropped_ns` are what `audiorate` fills into a gap and throws away from an
    overlap inside a run, keyed by requested start: a GAP buffer followed by audio on its source pad,
    and its `add` and `drop` counters, in samples of the decoded rate. `pre_roll_silence_ns` is a fill
    reaching PAUSED already made, which a flushing seek does not take off those counters.
    `tail_silence_ns` is a gap running past a run's stop, keyed the same way: no audio follows it in
    that run, so `audiorate` fills it at end of stream exactly as it fills a stream that stopped.
    `hole_ns` is a stretch of the track that delivers no buffers at all, a gap longer than a piece: a
    run that starts inside it delivers from its end, and one that lies wholly inside it delivers nothing.

    **A segment stop is inclusive here, because it is inclusive in the pinned runtime.** Measured on
    2026-09-04: a seek to `[1_000_000_000, 2_000_000_000]` over `tests/media/h264-aac-2s.mp4`
    delivered 16 001 samples, the last of them *at* the stop. Scripting the stop as exclusive would
    have made the adapter's own boundary correction untestable here and left it to be discovered in
    the container, which is exactly what happened.
    """

    first_pts_ns: int
    end_ns: int
    drift_ns: tuple[tuple[int, int], ...] = ()
    media_offset_ns: int = 0
    end_overshoot_ns: tuple[tuple[int, int], ...] = ()
    declared_end_ns: int | None = None
    silence_ns: tuple[tuple[int, int], ...] = ()
    dropped_ns: tuple[tuple[int, int], ...] = ()
    pre_roll_silence_ns: int = 0
    tail_silence_ns: tuple[tuple[int, int], ...] = ()
    hole_ns: tuple[int, int] | None = None

    def _requested_start_ns(self, seek_range) -> int:
        return self.first_pts_ns if seek_range is None else seek_range[0]

    def delivered_span(self, seek_range) -> tuple[int, int]:
        """The first and last sample this run delivers, in source time, both inclusive."""
        requested_start_ns = self._requested_start_ns(seek_range)
        start_ns = max(requested_start_ns, self.first_pts_ns) + dict(self.drift_ns).get(requested_start_ns, 0)
        if self.hole_ns is not None and self.hole_ns[0] <= start_ns < self.hole_ns[1]:
            start_ns = self.hole_ns[1]
        overshoot_ns = dict(self.end_overshoot_ns).get(requested_start_ns, 0)
        last_ns = self.end_ns - _NS_PER_SAMPLE
        if seek_range is None:
            return start_ns, last_ns + overshoot_ns
        return start_ns, min(last_ns, seek_range[1] + overshoot_ns)

    def segment(self, seek_range) -> _FakeSegment:
        """The segment the demuxer opens for this run: on the buffers' clock, stopped by the track."""
        declared_end_ns = self.end_ns if self.declared_end_ns is None else self.declared_end_ns
        time_ns = self.first_pts_ns if seek_range is None else max(seek_range[0], self.first_pts_ns)
        stop_ns = declared_end_ns if seek_range is None else min(seek_range[1], declared_end_ns)
        return _FakeSegment(time=time_ns, start=time_ns + self.media_offset_ns, stop=stop_ns + self.media_offset_ns)

    def emit(self, pipeline: "_FakePipeline") -> int:
        """Everything one run delivers past its seek, and how many samples reached the sink."""
        seek_range, rate_pad = pipeline.seek_range, pipeline.other_pads.setdefault("rate", _FakePad())
        requested_start_ns = self._requested_start_ns(seek_range)
        segment = self.segment(seek_range)
        pipeline.pad.deliver_segment(segment)
        start_ns, last_ns = self.delivered_span(seek_range)
        total = max(0, (last_ns - start_ns) // _NS_PER_SAMPLE + 1)
        if total == 0:
            # `skip-to-first`: with no first buffer `audiorate` fills nothing either.
            return 0
        silence_ns = dict(self.silence_ns).get(requested_start_ns, 0)
        if silence_ns:
            fill = _FakeBuffer(start_ns + self.media_offset_ns, 0, duration=silence_ns, flags=_GAP_FLAG)
            rate_pad.deliver(fill)
            assert not fill.has_flags(_GAP_FLAG), "the fill reached the resampler still flagged GAP"
            pipeline.counters["add"] += _decoded_samples(silence_ns)
        pipeline.counters["drop"] += _decoded_samples(dict(self.dropped_ns).get(requested_start_ns, 0))
        rate_pad.deliver(_FakeBuffer(start_ns + self.media_offset_ns, _SAMPLES_PER_BUFFER))
        tail_ns = dict(self.tail_silence_ns).get(requested_start_ns, 0)
        if tail_ns:
            gap_start_ns = last_ns + _NS_PER_SAMPLE - tail_ns + self.media_offset_ns
            rate_pad.deliver(_FakeBuffer(gap_start_ns, 0, duration=tail_ns, flags=_GAP_FLAG))
            pipeline.counters["add"] += _decoded_samples(tail_ns)
        # Where the stream itself ran out against where its segment stops: `audiorate` fills a
        # shortfall past its tolerance with silence when the stream ends, and leaves a smaller one.
        # A residue scripted at the stop is not the stream ending, so it is never filled.
        unfilled_ns = segment.to_stream_time_full(None, segment.stop)[1] + 1 - self.end_ns
        if last_ns + _NS_PER_SAMPLE != self.end_ns or unfilled_ns <= AUDIO_GAP_TOLERANCE_NS:
            unfilled_ns = 0
        else:
            rate_pad.deliver(_FakeBuffer(self.end_ns + self.media_offset_ns, 0, duration=unfilled_ns, flags=_GAP_FLAG))
            pipeline.counters["add"] += _decoded_samples(unfilled_ns)
        total += unfilled_ns // _NS_PER_SAMPLE
        emitted = 0
        while emitted < total:
            count = min(_SAMPLES_PER_BUFFER, total - emitted)
            pipeline.pad.deliver(_FakeBuffer(start_ns + emitted * _NS_PER_SAMPLE + self.media_offset_ns, count))
            emitted += count
        return total

    def emit_pre_roll(self, pipeline: "_FakePipeline") -> None:
        """The whole track's segment and one buffer from its head: what reaching PAUSED already costs."""
        pipeline.pad.deliver_segment(self.segment(None))
        pipeline.pad.deliver(_FakeBuffer(self.first_pts_ns + self.media_offset_ns, _SAMPLES_PER_BUFFER))
        pipeline.counters["add"] += _decoded_samples(self.pre_roll_silence_ns)


class _StateResult(NamedTuple):
    change: str
    state: int
    pending: int


class _FakeMessage:
    def __init__(self, message_type: int) -> None:
        self.type = message_type


class _FakeBus:
    """Delivers the seeked range on the first read, then reports the source running out."""

    def __init__(self, pipeline: "_FakePipeline") -> None:
        self._pipeline = pipeline
        self._delivered = False

    def timed_pop_filtered(self, _timeout_ns, _mask) -> _FakeMessage:
        if not self._delivered:
            self._delivered = True
            self._pipeline.deliver_the_range()
        return _FakeMessage(_EOS)

    def pop_filtered(self, _mask) -> None:
        return None


class _FakePipeline:
    def __init__(self, source: _FakeSource, observed_states: list[int]) -> None:
        self.state = _NULL
        #: The `caps` source pad, where the writer counts samples and every scripted buffer arrives.
        self.pad = _FakePad()
        #: Every other element's pad. The source models what reaches the counting probe, already past
        #: the elements upstream of it, plus what `audiorate`'s source pad sees: its fills, GAP-flagged.
        self.other_pads: dict[str, _FakePad] = {}
        #: `audiorate`'s `add` and `drop` counters, which a flushing seek does not clear.
        self.counters = {"add": 0, "drop": 0}
        self.states_requested: list[int] = []
        self.seek_range: tuple[int, int] | None = None
        self.seek_flags: int | None = None
        self.sink_location: str | None = None
        self.pre_rolls = 0
        self._source = source
        self._observed_states = observed_states
        self._bus = _FakeBus(self)

    def add(self, _element) -> None:
        return None

    def set_state(self, state: int) -> str:
        self.states_requested.append(state)
        self.state = state
        self._observed_states.append(state)
        if state == _PAUSED:
            self.pre_rolls += 1
            self._source.emit_pre_roll(self)
        return "ok"

    def get_state(self, _timeout_ns) -> _StateResult:
        return _StateResult(change="ok", state=self.state, pending=self.state)

    def get_bus(self) -> _FakeBus:
        return self._bus

    def seek(self, *args) -> bool:
        self.seek_flags = args[2]
        self.seek_range = (args[4], args[6])
        return True

    def deliver_the_range(self) -> None:
        samples = self._source.emit(self)
        if self.sink_location is not None:
            # What the filesink would have left: every sample that reached it, and nothing from
            # pre-roll, which the seek flushed.
            _write_silence(Path(self.sink_location), samples)


class _FakeElement:
    def __init__(self, name: str, pipeline: _FakePipeline) -> None:
        self.name = name
        self._pipeline = pipeline

    def set_property(self, name: str, value) -> None:
        if self.name == "sink" and name == "location":
            self._pipeline.sink_location = value

    def get_property(self, name: str) -> int:
        assert self.name == "rate", f"{self.name} has no counters"
        return self._pipeline.counters[name]

    def link(self, _downstream) -> bool:
        return True

    def connect(self, _signal, _handler) -> int:
        return 11

    def disconnect(self, _handler_id) -> None:
        return None

    def get_static_pad(self, _name) -> _FakePad:
        if self.name == "caps":
            return self._pipeline.pad
        return self._pipeline.other_pads.setdefault(self.name, _FakePad())


class _FakeGst:
    """Only the surface the audio adapter, the runner and the lifecycle controller touch."""

    SECOND = _SECOND
    CLOCK_TIME_NONE = _CLOCK_TIME_NONE

    class State:
        NULL, PAUSED, PLAYING = _NULL, _PAUSED, _PLAYING

    class StateChangeReturn:
        FAILURE = "failure"

    class MessageType:
        ERROR, WARNING, EOS = _ERROR, _WARNING, _EOS

    class SeekFlags:
        FLUSH, ACCURATE, KEY_UNIT = _FLUSH, _ACCURATE, _KEY_UNIT

    class Format:
        TIME = "time"

    class SeekType:
        NONE, SET = "none", "set"

    class PadLinkReturn:
        OK = "ok"

    class PadProbeType:
        BUFFER, EVENT_DOWNSTREAM = _PROBE_BUFFER, _PROBE_EVENT_DOWNSTREAM

    class EventType:
        SEGMENT = "segment"

    class BufferFlags:
        GAP = _GAP_FLAG

    class PadProbeReturn:
        OK, DROP = "ok", "drop"

    class Caps:
        @staticmethod
        def from_string(text: str) -> str:
            return text

    def __init__(self, source: _FakeSource) -> None:
        self.pipelines: list[_FakePipeline] = []
        #: Every state request in the order it was made, across pipelines, so an interleaving
        #: cannot hide behind per-pipeline logs that each look sequential.
        self.observed_states: list[int] = []
        outer = self

        class _Pipeline:
            @staticmethod
            def new(_name) -> _FakePipeline:
                assert all(built.state == _NULL for built in outer.pipelines), (
                    "a pipeline was built while an earlier one was still alive"
                )
                pipeline = _FakePipeline(source, outer.observed_states)
                outer.pipelines.append(pipeline)
                return pipeline

        class _ElementFactory:
            @staticmethod
            def make(_factory, name) -> _FakeElement:
                return _FakeElement(name, outer.pipelines[-1])

        # Named as the bindings name them, because the adapter reaches them as `Gst.Pipeline`.
        self.Pipeline = _Pipeline  # pylint: disable=invalid-name
        self.ElementFactory = _ElementFactory  # pylint: disable=invalid-name

    @staticmethod
    def init(_argv) -> None:
        return None

    @staticmethod
    def version_string() -> str:
        return "GStreamer 1.28.2"


def _install_the_toolkit(monkeypatch, gst: _FakeGst) -> None:
    """Substitute the native bindings the worker body imports.

    The adapter imports them inside that body precisely so a bare host can put something else
    there, so this is the boundary the module's own contract offers rather than a hole in it.
    """
    gi = ModuleType("gi")
    gi.require_version = lambda *_: None  # type: ignore[attr-defined]
    repository = ModuleType("gi.repository")
    repository.Gst = gst  # type: ignore[attr-defined]
    gi.repository = repository  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gi", gi)
    monkeypatch.setitem(sys.modules, "gi.repository", repository)


def _plan(
    tmp_path,
    *,
    slots: int = 1,
    requested_range: tuple[int, int] | None = None,
    source_duration_ns: int = _FIXTURE_DURATION_NS,
    piece_duration_ns: int | None = None,
    overlap_ns: int = 0,
    timeout_seconds: float = 10,
) -> AudioPiecePlan:
    return AudioPiecePlan(
        source_path=tmp_path / "source.mp4",
        output_paths=tuple(tmp_path / f"piece-{index}.wav" for index in range(slots)),
        requested_range=requested_range,
        source_duration_ns=source_duration_ns,
        piece_duration_ns=piece_duration_ns,
        overlap_ns=overlap_ns,
        stream_index=0,
        timeout_seconds=timeout_seconds,
    )


def _spans(extraction) -> list[tuple[int, int]]:
    return [(piece.actual_start_ns, piece.actual_end_ns) for piece in extraction.pieces]


@pytest.mark.anyio
async def test_a_bare_request_extracts_one_piece_with_no_seek_at_all(tmp_path, monkeypatch) -> None:
    """The default request shape: no range, no split, no seek.

    A seek here would be both pointless and a behaviour change — the graph ends in `wavenc`, and the
    span this publishes is the one it measured rather than the duration the container reported, which
    is why the fixture's declared duration and its real audio end are both used here and differ.
    """
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=_FIXTURE_AUDIO_END_NS))
    _install_the_toolkit(monkeypatch, gst)
    lifecycle: list[str] = []

    extraction = await GstAudioExtractor(lifecycle.append).extract(_plan(tmp_path))

    assert len(gst.pipelines) == 1
    assert gst.pipelines[0].seek_range is None
    assert gst.pipelines[0].states_requested == [_PLAYING, _NULL]
    assert gst.pipelines[0].pre_rolls == 0
    assert lifecycle == ["PLAYING", "NULL"]
    assert extraction.bus_outcome == "eos"
    assert extraction.pipeline_final_state == "NULL"
    assert extraction.gstreamer_version == "1.28.2"
    assert _spans(extraction) == [(0, _FIXTURE_AUDIO_END_NS)]
    assert extraction.pieces[0].output_index == 0
    assert extraction.pieces[0].sample_count == 32_001


@pytest.mark.anyio
async def test_one_piece_over_a_requested_range_seeks_accurately_to_it(tmp_path, monkeypatch) -> None:
    """A range is a seek even for a single piece, because its boundary is the sample.

    The stop asked for is one nanosecond short of the range's end, and the span measured back is the
    range exactly. A segment stop is inclusive in the pinned runtime, so asking for the range's own
    end keeps the sample sitting on it — the sample a half-open range places in whatever comes next.
    """
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=_FIXTURE_AUDIO_END_NS))
    _install_the_toolkit(monkeypatch, gst)

    extraction = await GstAudioExtractor().extract(_plan(tmp_path, requested_range=(500_000_000, 1_500_000_000)))

    assert len(gst.pipelines) == 1
    assert gst.pipelines[0].seek_range == (500_000_000, 1_499_999_999)
    assert gst.pipelines[0].seek_flags == _FLUSH | _ACCURATE
    assert gst.pipelines[0].states_requested == [_PAUSED, _PLAYING, _NULL]
    # Reaching PAUSED already ran the probe over the head of the stream. The piece still starts
    # where it was seeked to, which is only true because the accumulators were reset.
    assert gst.pipelines[0].pre_rolls == 1
    assert _spans(extraction) == [(500_000_000, 1_500_000_000)]
    assert extraction.pieces[0].sample_count == 16_000


@pytest.mark.anyio
async def test_each_piece_runs_its_own_pipeline_into_its_own_slot_in_source_order(tmp_path, monkeypatch) -> None:
    """The whole point of the change: N pieces, one graph run each, one after another.

    The spans are the ones `ExtractAudioResult.validate_the_pieces_tile_the_range_as_described`
    accepts — every interior piece exactly one length long, every adjacent pair overlapping by
    exactly the overlap, the last piece stopping at the end of the range — and they are asserted as
    literal nanoseconds rather than recomputed, so an arithmetic change has to be read here.
    """
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=15 * _SECOND))
    _install_the_toolkit(monkeypatch, gst)
    lifecycle: list[str] = []

    extraction = await GstAudioExtractor(lifecycle.append).extract(
        _plan(
            tmp_path,
            slots=4,
            source_duration_ns=15 * _SECOND,
            piece_duration_ns=6 * _SECOND,
            overlap_ns=3 * _SECOND,
        )
    )

    assert _spans(extraction) == [
        (0, 6 * _SECOND),
        (3 * _SECOND, 9 * _SECOND),
        (6 * _SECOND, 12 * _SECOND),
        (9 * _SECOND, 15 * _SECOND),
    ]
    assert [piece.output_index for piece in extraction.pieces] == [0, 1, 2, 3]
    assert [piece.sample_count for piece in extraction.pieces] == [96_000] * 4
    assert len(gst.pipelines) == 4
    # Each seek stops one nanosecond short of its span, and each piece measures the span exactly:
    # the runtime's stop is inclusive and the published range is half-open.
    assert [pipeline.seek_range for pipeline in gst.pipelines] == [
        (start_ns, end_ns - 1) for start_ns, end_ns in _spans(extraction)
    ]
    assert [pipeline.sink_location for pipeline in gst.pipelines] == [
        str(tmp_path / f"piece-{index}.wav") for index in range(4)
    ]
    # One lifecycle at a time: every run reached its terminal state before the next was built.
    assert lifecycle == ["PLAYING", "NULL"] * 4
    assert gst.observed_states == [_PAUSED, _PLAYING, _NULL] * 4
    assert [pipeline.pre_rolls for pipeline in gst.pipelines] == [1, 1, 1, 1]
    # The last pipeline's, which is the only terminal state an envelope can carry.
    assert extraction.bus_outcome == "eos"
    assert extraction.pipeline_final_state == "NULL"


@pytest.mark.anyio
async def test_the_tiling_is_re_derived_from_the_origin_the_first_run_measured(tmp_path, monkeypatch) -> None:
    """An audio stream that starts late moves the whole set, and costs it its tail.

    Planned from the requested origin the first piece would be short — it was asked for 0 to 6 s and
    the stream begins at 4 s — and a short first piece is exactly what the geometry validator
    refuses. So the tiling is re-derived from the measured origin and the first piece extracted once
    more against the corrected stop. Four slots were staged from the arithmetic; three pieces are
    published, because the tail now folds back inside its predecessor and covers nothing new.
    """
    gst = _FakeGst(_FakeSource(first_pts_ns=4 * _SECOND, end_ns=15 * _SECOND))
    _install_the_toolkit(monkeypatch, gst)
    lifecycle: list[str] = []

    extraction = await GstAudioExtractor(lifecycle.append).extract(
        _plan(
            tmp_path,
            slots=4,
            source_duration_ns=15 * _SECOND,
            piece_duration_ns=6 * _SECOND,
            overlap_ns=3 * _SECOND,
        )
    )

    assert _spans(extraction) == [
        (4 * _SECOND, 10 * _SECOND),
        (7 * _SECOND, 13 * _SECOND),
        (10 * _SECOND, 15 * _SECOND),
    ]
    assert [piece.output_index for piece in extraction.pieces] == [0, 1, 2]
    # Four runs for three pieces: the first was extracted again against the corrected stop, and
    # the second attempt overwrote the same staged slot rather than taking a new one.
    assert len(gst.pipelines) == 4
    assert [pipeline.seek_range for pipeline in gst.pipelines] == [
        (0, 6 * _SECOND - 1),
        (4 * _SECOND, 10 * _SECOND - 1),
        (7 * _SECOND, 13 * _SECOND - 1),
        (10 * _SECOND, 15 * _SECOND - 1),
    ]
    assert [pipeline.sink_location for pipeline in gst.pipelines] == [
        str(tmp_path / "piece-0.wav"),
        str(tmp_path / "piece-0.wav"),
        str(tmp_path / "piece-1.wav"),
        str(tmp_path / "piece-2.wav"),
    ]
    assert lifecycle == ["PLAYING", "NULL"] * 4
    assert not (tmp_path / "piece-3.wav").exists()


@pytest.mark.anyio
async def test_an_audio_track_ending_inside_a_span_publishes_that_piece_short_and_stops(tmp_path, monkeypatch) -> None:
    """The container's duration is the video's, and an audio track shorter than it is ordinary.

    The tiling is planned against 15 s because that is all the container declares, but the audio
    stops at 10.5 s inside the third piece. That piece is published covering what it measured — the
    last piece is the one the contract allows to be short, and `actual_source_range` is derived from
    its measured end — and the fourth span is never run, because it lies past the end of the audio
    and would come back as a missing stream for a source that is merely shorter than its container
    claims.
    """
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=10_500_000_000))
    _install_the_toolkit(monkeypatch, gst)
    lifecycle: list[str] = []

    extraction = await GstAudioExtractor(lifecycle.append).extract(
        _plan(
            tmp_path,
            slots=4,
            source_duration_ns=15 * _SECOND,
            piece_duration_ns=6 * _SECOND,
            overlap_ns=3 * _SECOND,
        )
    )

    assert _spans(extraction) == [
        (0, 6 * _SECOND),
        (3 * _SECOND, 9 * _SECOND),
        (6 * _SECOND, 10_500_000_000),
    ]
    # The short tail still satisfies the published geometry: it covers less than one piece, and it
    # ends after the piece before it.
    assert extraction.pieces[-1].actual_end_ns - extraction.pieces[-1].actual_start_ns < 6 * _SECOND
    assert extraction.pieces[-1].actual_end_ns > extraction.pieces[-2].actual_end_ns
    assert [piece.output_index for piece in extraction.pieces] == [0, 1, 2]
    assert len(gst.pipelines) == 3
    assert lifecycle == ["PLAYING", "NULL"] * 3


@pytest.mark.anyio
async def test_a_measured_tail_that_covers_nothing_new_is_dropped_rather_than_refusing_the_set(
    tmp_path, monkeypatch
) -> None:
    """Trap 4 applies to the tail the audio produced, not only to the tail the arithmetic planned.

    Here the audio ends exactly where the second piece ends, so the third piece measures 6 s to 9 s —
    entirely inside the 3 s to 9 s piece it repeats. Publishing it would make `actual_source_range`
    name an end the set had already reached, and it ends no later than its predecessor, which is the
    endpoint check the result validator would fail on. So the piece is discarded and its staged slot
    goes unused. The run still had to happen: how far the audio reaches is measured, not declared.
    """
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=9 * _SECOND))
    _install_the_toolkit(monkeypatch, gst)

    extraction = await GstAudioExtractor().extract(
        _plan(
            tmp_path,
            slots=4,
            source_duration_ns=15 * _SECOND,
            piece_duration_ns=6 * _SECOND,
            overlap_ns=3 * _SECOND,
        )
    )

    assert _spans(extraction) == [(0, 6 * _SECOND), (3 * _SECOND, 9 * _SECOND)]
    assert [piece.output_index for piece in extraction.pieces] == [0, 1]
    assert len(gst.pipelines) == 3
    assert gst.pipelines[-1].sink_location == str(tmp_path / "piece-2.wav")


@pytest.mark.anyio
async def test_a_final_span_that_is_not_a_whole_number_of_samples_keeps_its_last_sample(tmp_path, monkeypatch) -> None:
    """The last span ends where the range does, and a range end need not sit on the sample grid.

    These are the numbers the pinned image produced on 2026-09-04 for the committed fixture: the
    container declares 2 021 333 333 ns, the last sample whose timestamp is *inside* that opens at
    2 021 312 500 ns, and a sample is 62 500 ns long — so the piece holding it ends at 2 021 375 000
    ns, two thirds of a sample past the declared duration. Refusing that overshoot cost a real set its
    publication; dropping the sample instead would leave the file without audio the caller's own range
    contains. Every interior piece here still ends exactly on its span, which is the half that matters.
    """
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=2_021_375_000))
    _install_the_toolkit(monkeypatch, gst)

    extraction = await GstAudioExtractor().extract(
        _plan(
            tmp_path,
            slots=4,
            piece_duration_ns=_SECOND,
            overlap_ns=500_000_000,
        )
    )

    assert _spans(extraction) == [
        (0, _SECOND),
        (500_000_000, 1_500_000_000),
        (_SECOND, 2 * _SECOND),
        (1_500_000_000, 2_021_375_000),
    ]
    # The overshoot is under one sample, and it is the *last* piece alone that has one.
    assert extraction.pieces[-1].actual_end_ns - _FIXTURE_DURATION_NS == 41_667
    assert extraction.pieces[-1].actual_end_ns - extraction.pieces[-1].actual_start_ns < _SECOND
    assert gst.pipelines[-1].seek_range == (1_500_000_000, _FIXTURE_DURATION_NS - 1)


@pytest.mark.anyio
async def test_an_interior_piece_that_drifts_off_its_span_is_refused(tmp_path, monkeypatch) -> None:
    """A set that the result's geometry validator would reject never leaves the adapter.

    One sample of drift on one piece breaks the exact overlap the published set promises, so it is a
    coded media failure naming the piece and the drift — not a `ValidationError` escaping as an
    untyped transport error after the files were written. The pieces before it were still torn down.
    """
    gst = _FakeGst(
        _FakeSource(
            first_pts_ns=0,
            end_ns=15 * _SECOND,
            drift_ns=((6 * _SECOND, _NS_PER_SAMPLE),),
        )
    )
    _install_the_toolkit(monkeypatch, gst)
    lifecycle: list[str] = []

    with pytest.raises(AudioExtractionError) as drifted:
        await GstAudioExtractor(lifecycle.append).extract(
            _plan(
                tmp_path,
                slots=4,
                source_duration_ns=15 * _SECOND,
                piece_duration_ns=6 * _SECOND,
                overlap_ns=3 * _SECOND,
            )
        )

    assert drifted.value.code == "UNSUPPORTED_MEDIA"
    assert drifted.value.retryable is False
    assert "piece 2" in str(drifted.value)
    assert str(_NS_PER_SAMPLE) in str(drifted.value)
    assert len(gst.pipelines) == 3
    assert lifecycle == ["PLAYING", "NULL"] * 3


@pytest.mark.anyio
async def test_an_encoder_delay_edit_list_is_read_through_the_segment_so_every_seek_lands_on_its_span(
    tmp_path, monkeypatch
) -> None:
    """Ordinary AAC stamps its samples one codec frame late, and the segment says by how much.

    **This is the case that made splitting unusable.** Against the admitted footage in the pinned
    image on 2026-09-04, every split extraction was refused with `UNSUPPORTED_MEDIA` naming a
    21 333 333 ns drift — one 1024-sample frame at 48 kHz — at every range start tried. The footage's
    audio carries an encoder-delay edit list, and the buffers are stamped on the media's clock: a seek
    to 0.5 s opens a segment with `time` 0.5 s and `start` 521 333 333 ns, and the sample heard at
    0.5 s is the one stamped 521 333 333 ns (measured 2026-12-14). Read through the segment, that is
    0.5 s, so the seek landed exactly where it was aimed.

    So no seek is led and no run is repeated: one pipeline per piece, each seeking to its own span and
    measuring it exactly. An earlier design measured the frame as a "skip" and led every later seek
    by it, which published every piece 21 ms late against the video.
    """
    frame_ns = 21_333_333
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=15 * _SECOND, media_offset_ns=frame_ns))
    _install_the_toolkit(monkeypatch, gst)
    lifecycle: list[str] = []

    extraction = await GstAudioExtractor(lifecycle.append).extract(
        _plan(
            tmp_path,
            slots=4,
            source_duration_ns=15 * _SECOND,
            piece_duration_ns=6 * _SECOND,
            overlap_ns=3 * _SECOND,
        )
    )

    assert _spans(extraction) == [
        (0, 6 * _SECOND),
        (3 * _SECOND, 9 * _SECOND),
        (6 * _SECOND, 12 * _SECOND),
        (9 * _SECOND, 15 * _SECOND),
    ]
    assert [pipeline.seek_range for pipeline in gst.pipelines] == [
        (start_ns, end_ns - 1) for start_ns, end_ns in _spans(extraction)
    ]
    assert lifecycle == ["PLAYING", "NULL"] * 4


@pytest.mark.anyio
async def test_a_track_behind_an_empty_edit_is_placed_where_it_is_heard(tmp_path, monkeypatch) -> None:
    """An empty edit stamps a late track's first sample 0, and the segment says it is heard later.

    Measured in the pinned image on 2026-12-14 on a three-second clip whose AAC track sits behind a
    0.5 s empty edit: a seek to 0 opened a segment with `time` 0.5 s and `start` 0, and its first
    buffer was stamped 0. Read raw, that piece claimed 0 to 0.5 s for audio heard from 0.5 s to 1 s,
    and the set ended there with half a second of a two-second track. Read through the segment, the
    track starts late, and the tiling moves to where it starts exactly as for any late stream.
    """
    gst = _FakeGst(_FakeSource(first_pts_ns=4 * _SECOND, end_ns=15 * _SECOND, media_offset_ns=-4 * _SECOND))
    _install_the_toolkit(monkeypatch, gst)

    extraction = await GstAudioExtractor().extract(
        _plan(
            tmp_path,
            slots=4,
            source_duration_ns=15 * _SECOND,
            piece_duration_ns=6 * _SECOND,
            overlap_ns=3 * _SECOND,
        )
    )

    assert _spans(extraction) == [
        (4 * _SECOND, 10 * _SECOND),
        (7 * _SECOND, 13 * _SECOND),
        (10 * _SECOND, 15 * _SECOND),
    ]
    assert len(gst.pipelines) == 4


@pytest.mark.anyio
async def test_a_track_beginning_after_the_whole_first_span_starts_the_tiling_where_pre_roll_heard_it(
    tmp_path, monkeypatch
) -> None:
    """A first span that ends before the audio begins holds no audio, which is not a missing stream.

    The first run finds nothing to measure an origin from, but reaching PAUSED before its seek already
    decoded the head of the track, and that buffer is where the audio begins. The tiling moves there.
    """
    gst = _FakeGst(_FakeSource(first_pts_ns=7 * _SECOND, end_ns=15 * _SECOND, media_offset_ns=-7 * _SECOND))
    _install_the_toolkit(monkeypatch, gst)

    extraction = await GstAudioExtractor().extract(
        _plan(
            tmp_path,
            slots=4,
            source_duration_ns=15 * _SECOND,
            piece_duration_ns=6 * _SECOND,
            overlap_ns=3 * _SECOND,
        )
    )

    assert _spans(extraction) == [(7 * _SECOND, 13 * _SECOND), (10 * _SECOND, 15 * _SECOND)]
    assert [pipeline.seek_range for pipeline in gst.pipelines] == [
        (0, 6 * _SECOND - 1),
        (7 * _SECOND, 13 * _SECOND - 1),
        (10 * _SECOND, 15 * _SECOND - 1),
    ]


@pytest.mark.anyio
async def test_a_first_piece_that_drifts_off_its_corrected_origin_is_refused(tmp_path, monkeypatch) -> None:
    """The correction is one measurement, not a search: a second landing off the span is a coded failure.

    The first run finds where the audio starts and the second asks for exactly that. A source whose
    seek then lands somewhere else again would either loop or publish a set that cannot be serialized,
    and the piece the caller cannot have is the honest answer.
    """
    gst = _FakeGst(
        _FakeSource(first_pts_ns=1 * _SECOND, end_ns=15 * _SECOND, drift_ns=((1 * _SECOND, _NS_PER_SAMPLE),))
    )
    _install_the_toolkit(monkeypatch, gst)

    with pytest.raises(AudioExtractionError) as drifted:
        await GstAudioExtractor().extract(
            _plan(
                tmp_path,
                slots=4,
                source_duration_ns=15 * _SECOND,
                piece_duration_ns=6 * _SECOND,
                overlap_ns=3 * _SECOND,
            )
        )

    assert drifted.value.code == "UNSUPPORTED_MEDIA"
    assert "piece 0" in str(drifted.value)
    # The run that found the origin and the one that asked for it. No third.
    assert len(gst.pipelines) == 2


@pytest.mark.anyio
async def test_a_piece_landing_inside_one_sample_of_its_span_is_quantised_onto_it(tmp_path, monkeypatch) -> None:
    """A nanosecond is not drift: it is the timestamp grid the set is tiled on, seen from the side.

    Measured in the pinned image on 2026-09-04, with the seek lead in place: pieces 0 to 2 of a set
    over the admitted footage tiled exactly and piece 3 landed at 9 088 000 000 ns against a planned
    9 087 999 999 — **one nanosecond**, because the tiling is integer arithmetic from an origin the
    runtime reported truncated, while the samples sit on the track's own fractional grid. One sample is
    62 500 ns, so a nanosecond is 1/62 500 of the resolution either the format or the contract can
    express, and refusing a set for it means refusing every set over ordinary media.

    So a landing inside one sample is reported as the sample the tiling names, and the count of samples
    is untouched. A landing a whole sample out is still a refusal — `AUDIO_PTS_TOLERANCE_NS` is the same
    bound the timestamp tracker uses for the same reason, and
    `test_an_interior_piece_that_drifts_off_its_span_is_refused` holds that end of it.
    """
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=15 * _SECOND, drift_ns=((3 * _SECOND, 1),)))
    _install_the_toolkit(monkeypatch, gst)

    extraction = await GstAudioExtractor().extract(
        _plan(
            tmp_path,
            slots=4,
            source_duration_ns=15 * _SECOND,
            piece_duration_ns=6 * _SECOND,
            overlap_ns=3 * _SECOND,
        )
    )

    assert _spans(extraction)[:3] == [
        (0, 6 * _SECOND),
        (3 * _SECOND, 9 * _SECOND),
        (6 * _SECOND, 12 * _SECOND),
    ]
    assert extraction.pieces[1].sample_count == 6 * _SECOND // _NS_PER_SAMPLE
    assert len(extraction.pieces) == 4


@pytest.mark.anyio
async def test_a_piece_one_sample_past_its_span_is_trimmed_to_it(tmp_path, monkeypatch) -> None:
    """The residue of a compensated seek is one sample, and one sample breaks the tiling.

    Measured in the same container run: with every seek led by the skip, pieces 1 and 2 of a six-piece
    set came back one 16 kHz sample long while pieces 0, 3 and 4 came back exact. The 48 kHz frame grid
    and the 16 kHz sample grid are incommensurate, so where a segment stop falls inside a frame decides
    whether one more output sample rounds in — nothing a stop can be nudged to avoid for every piece at
    once.

    So the overshoot is **taken off the file** rather than refused or reported: the piece then covers
    exactly the span it claims, and the samples inside it are the samples that span holds. The scripted
    pipeline writes the staged file the way the filesink would, and the assertion is that the file and
    the reported span agree afterwards.
    """
    span_samples = 6 * _SECOND // _NS_PER_SAMPLE
    staged = tmp_path / "piece-1.wav"
    gst = _FakeGst(
        _FakeSource(
            first_pts_ns=0,
            end_ns=15 * _SECOND,
            end_overshoot_ns=((3 * _SECOND, _NS_PER_SAMPLE),),
        )
    )
    _install_the_toolkit(monkeypatch, gst)

    extraction = await GstAudioExtractor().extract(
        _plan(
            tmp_path,
            slots=4,
            source_duration_ns=15 * _SECOND,
            piece_duration_ns=6 * _SECOND,
            overlap_ns=3 * _SECOND,
        )
    )

    assert _spans(extraction)[1] == (3 * _SECOND, 9 * _SECOND)
    assert extraction.pieces[1].sample_count == span_samples
    with closing(wave.open(str(staged), "rb")) as trimmed:
        assert trimmed.getnframes() == span_samples
        assert (trimmed.getnchannels(), trimmed.getframerate(), trimmed.getsampwidth()) == (
            1,
            16_000,
            2,
        )


@pytest.mark.anyio
async def test_a_piece_further_past_its_span_than_the_gap_tolerance_is_still_refused(tmp_path, monkeypatch) -> None:
    """Fitting absorbs the timeline's residues, and nothing else. Past them is a stop not honoured.

    The bound is what the measurements support: one sample of grid phase on top of the
    `AUDIO_GAP_TOLERANCE_NS` that jitter and an unfilled gap can move a piece's end by. A piece that
    overshot by more than that came from a segment the pipeline ignored — which is a media failure to
    report rather than audio to quietly discard.
    """
    gst = _FakeGst(
        _FakeSource(
            first_pts_ns=0,
            end_ns=15 * _SECOND,
            end_overshoot_ns=((3 * _SECOND, AUDIO_GAP_TOLERANCE_NS + 2 * _NS_PER_SAMPLE),),
        )
    )
    _install_the_toolkit(monkeypatch, gst)

    with pytest.raises(AudioExtractionError) as overshot:
        await GstAudioExtractor().extract(
            _plan(
                tmp_path,
                slots=4,
                source_duration_ns=15 * _SECOND,
                piece_duration_ns=6 * _SECOND,
                overlap_ns=3 * _SECOND,
            )
        )

    assert overshot.value.code == "UNSUPPORTED_MEDIA"
    assert "piece 1" in str(overshot.value)
    assert "past the last sample" in str(overshot.value)


def _frames(path: Path) -> bytes:
    with closing(wave.open(str(path), "rb")) as staged:
        return staged.readframes(staged.getnframes())


@pytest.mark.anyio
async def test_a_piece_cut_short_before_the_track_ends_is_padded_and_the_set_continues(tmp_path, monkeypatch) -> None:
    """A short piece is not the end of the audio when the track says it goes on.

    This is the yt-dlp case: a millisecond gap in the timestamps that `audiorate` leaves alone, because
    it is inside the tolerance jitter needs, and that `audioresample` then closes up — so piece 1 ends a
    millisecond early. Read from the sample count alone that was the end of the audio, and the set
    stopped there with `status: ok`. The demuxer's segment says the track runs on past the span, so the
    piece is padded with silence to exactly its span and the set goes on to the range's end.
    """
    span_samples = 6 * _SECOND // _NS_PER_SAMPLE
    short_samples = span_samples - 1_000_000 // _NS_PER_SAMPLE
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=15 * _SECOND, end_overshoot_ns=((3 * _SECOND, -1_000_000),)))
    _install_the_toolkit(monkeypatch, gst)

    extraction = await GstAudioExtractor().extract(
        _plan(tmp_path, slots=4, source_duration_ns=15 * _SECOND, piece_duration_ns=6 * _SECOND, overlap_ns=3 * _SECOND)
    )

    assert _spans(extraction) == [
        (0, 6 * _SECOND),
        (3 * _SECOND, 9 * _SECOND),
        (6 * _SECOND, 12 * _SECOND),
        (9 * _SECOND, 15 * _SECOND),
    ]
    assert extraction.pieces[1].sample_count == span_samples
    frames = _frames(tmp_path / "piece-1.wav")
    assert len(frames) == 2 * span_samples
    # The samples the run delivered stay at the head, and only the missing tail is silence.
    assert frames[2:4] == (1).to_bytes(2, "little")
    assert frames[2 * short_samples :] == bytes(2 * (span_samples - short_samples))
    # A gap too small to fill is not reported: it is inside what a coarse clock's jitter explains.
    assert [piece.silence_ns for piece in extraction.pieces] == [0, 0, 0, 0]


@pytest.mark.anyio
async def test_a_track_that_really_ends_inside_a_span_ends_the_set_without_padding(tmp_path, monkeypatch) -> None:
    """The same millisecond, missing for the other reason: the track ends there.

    Piece 2 is exactly as short as the gapped piece above, and the samples cannot tell the two apart.
    The segment can: here the track itself ends a millisecond inside the span, so padding would put
    silence past the end of the audio and the next span would come back with no stream at all. The
    piece is published as it measured and is the last one, inside a container that declares 15 s.
    """
    track_end_ns = 12 * _SECOND - 1_000_000
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=track_end_ns))
    _install_the_toolkit(monkeypatch, gst)

    extraction = await GstAudioExtractor().extract(
        _plan(tmp_path, slots=4, source_duration_ns=15 * _SECOND, piece_duration_ns=6 * _SECOND, overlap_ns=3 * _SECOND)
    )

    assert _spans(extraction) == [(0, 6 * _SECOND), (3 * _SECOND, 9 * _SECOND), (6 * _SECOND, track_end_ns)]
    assert len(_frames(tmp_path / "piece-2.wav")) == 2 * (track_end_ns - 6 * _SECOND) // _NS_PER_SAMPLE
    assert len(gst.pipelines) == 3


@pytest.mark.parametrize(
    ("overlap_ns", "spans", "runs"),
    [
        pytest.param(
            3 * _SECOND,
            [(0, 6 * _SECOND), (3 * _SECOND, 9 * _SECOND), (6 * _SECOND, 10_500_000_000)],
            4,
            id="overlapping",
        ),
        # The empty span after the filled piece, and one look past it for audio that follows.
        pytest.param(0, [(0, 6 * _SECOND), (6 * _SECOND, 10_500_000_000)], 4, id="abutting"),
    ],
)
@pytest.mark.anyio
async def test_a_stream_that_stops_before_the_end_its_track_declares_ends_the_set_where_its_audio_does(
    tmp_path, monkeypatch, overlap_ns, spans, runs
) -> None:
    """A track that declares more than it delivers ends where its audio does, not as filled silence.

    The track declares 15 s and its samples stop at 10.5 s, as in a file cut off inside its media data.
    `audiorate` fills every run that reaches that point up to its stop, so the pieces measure whole:
    measured on 2026-12-14 on such a copy of the committed fixture, the piece came back full with
    193 ms of "gap" silence, and the next span delivered nothing and failed the whole request as a
    missing stream. Silence that no later run hears audio after is the end of the audio, so it is cut
    off the file and is not reported, and the set ends there. With abutting pieces it is the empty
    span after the filled one that says so; with overlapping ones, the piece after it stopped too.
    """
    gst = _FakeGst(
        _FakeSource(first_pts_ns=0, end_ns=10_500_000_000, declared_end_ns=15 * _SECOND, media_offset_ns=21_333_333)
    )
    _install_the_toolkit(monkeypatch, gst)

    extraction = await GstAudioExtractor().extract(
        _plan(tmp_path, slots=4, source_duration_ns=15 * _SECOND, piece_duration_ns=6 * _SECOND, overlap_ns=overlap_ns)
    )

    assert _spans(extraction) == spans
    assert len(gst.pipelines) == runs
    assert [piece.silence_ns for piece in extraction.pieces] == [0] * len(spans)
    last = extraction.pieces[-1]
    assert len(_frames(tmp_path / f"piece-{last.output_index}.wav")) == 2 * last.sample_count


@pytest.mark.anyio
async def test_silence_after_the_last_audio_of_a_run_is_a_gap_when_a_later_run_hears_audio(
    tmp_path, monkeypatch
) -> None:
    """A gap that runs past a piece's stop looks exactly like the end of the audio, from that run.

    The piece's audio stops 50 ms before its stop and `audiorate` fills the rest, as it would for a
    stream that ended there. The next run hears audio after it, so it was a gap: the piece keeps its
    silence and says so, and the set goes on to the end of the range.
    """
    gst = _FakeGst(
        _FakeSource(
            first_pts_ns=0,
            end_ns=15 * _SECOND,
            tail_silence_ns=((3 * _SECOND, 50_000_000),),
            silence_ns=((6 * _SECOND, 50_000_000),),
        )
    )
    _install_the_toolkit(monkeypatch, gst)

    extraction = await GstAudioExtractor().extract(
        _plan(tmp_path, slots=4, source_duration_ns=15 * _SECOND, piece_duration_ns=6 * _SECOND, overlap_ns=3 * _SECOND)
    )

    assert len(extraction.pieces) == 4
    assert _spans(extraction)[1] == (3 * _SECOND, 9 * _SECOND)
    assert [piece.silence_ns for piece in extraction.pieces] == [0, 50_000_000, 50_000_000, 0]


@pytest.mark.anyio
async def test_audio_that_ends_on_a_piece_boundary_ends_the_set_there(tmp_path, monkeypatch) -> None:
    """The span after the last complete piece holds nothing, and nothing follows it: the audio ended.

    The track declares 15 s and its samples stop exactly where the second 6 s piece does. The empty
    third span alone cannot tell the end of the audio from a gap, so one more run looks at the rest of
    the range, finds nothing, and the set ends with the two whole pieces, not as a missing stream.
    """
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=12 * _SECOND, declared_end_ns=15 * _SECOND))
    _install_the_toolkit(monkeypatch, gst)

    extraction = await GstAudioExtractor().extract(
        _plan(tmp_path, slots=3, source_duration_ns=15 * _SECOND, piece_duration_ns=6 * _SECOND)
    )

    assert _spans(extraction) == [(0, 6 * _SECOND), (6 * _SECOND, 12 * _SECOND)]
    assert [pipeline.seek_range for pipeline in gst.pipelines][2:] == [
        (12 * _SECOND, 15 * _SECOND - 1),
        (12 * _SECOND, 15 * _SECOND - 1),
    ]


@pytest.mark.anyio
async def test_a_gap_longer_than_a_piece_is_refused_rather_than_taken_for_the_end(tmp_path, monkeypatch) -> None:
    """A whole span without audio, with audio after it, is a gap no piece can carry, not the end.

    Taking the empty span for the end of the audio returned `ok` with every piece after the gap missing
    (measured 2026-12-14: a 1.2 s gap with 0.5 s pieces left 2.5 s of audio out). The look past the
    empty span hears the audio that resumes, and the request is refused instead.
    """
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=15 * _SECOND, hole_ns=(6 * _SECOND, 13_500_000_000)))
    _install_the_toolkit(monkeypatch, gst)

    with pytest.raises(AudioExtractionError) as refused:
        await GstAudioExtractor().extract(
            _plan(tmp_path, slots=3, source_duration_ns=15 * _SECOND, piece_duration_ns=6 * _SECOND)
        )

    assert refused.value.code == "UNSUPPORTED_MEDIA"
    assert "gap longer than a piece" in str(refused.value)


@pytest.mark.anyio
async def test_the_silence_audiorate_fills_and_the_audio_it_drops_are_measured_per_piece(tmp_path, monkeypatch) -> None:
    """A gap past the tolerance is filled, an overlap past it is dropped, and each piece says how much.

    `audiorate` marks its fill GAP, and `audioresample` miscounts GAP buffers — a 20 ms fill came out
    as 24 ms of samples (pinned image, 2026-12-14) — so the flag is cleared before the resampler sees
    it (the scripted source asserts that). How much it filled and dropped is read from its own `add`
    and `drop` counters, because dropped samples reach no pad a probe could count them on, and from
    where they stood when the seek was issued, because a flush does not clear them. The result turns
    both into warnings.
    """
    gst = _FakeGst(
        _FakeSource(
            first_pts_ns=0,
            end_ns=15 * _SECOND,
            silence_ns=((3 * _SECOND, 50_000_000),),
            dropped_ns=((6 * _SECOND, 5_000_000),),
            pre_roll_silence_ns=20_000_000,
        )
    )
    _install_the_toolkit(monkeypatch, gst)

    extraction = await GstAudioExtractor().extract(
        _plan(tmp_path, slots=4, source_duration_ns=15 * _SECOND, piece_duration_ns=6 * _SECOND, overlap_ns=3 * _SECOND)
    )

    assert [piece.silence_ns for piece in extraction.pieces] == [0, 50_000_000, 0, 0]
    assert [piece.dropped_ns for piece in extraction.pieces] == [0, 0, 5_000_000, 0]


@pytest.mark.parametrize(
    "residue_ns",
    [
        pytest.param(-(AUDIO_GAP_TOLERANCE_NS + _NS_PER_SAMPLE), id="short"),
        pytest.param(AUDIO_GAP_TOLERANCE_NS + _NS_PER_SAMPLE, id="long"),
    ],
)
@pytest.mark.anyio
async def test_a_piece_off_its_end_by_the_gap_tolerance_and_one_sample_is_fitted_to_its_span(
    tmp_path, monkeypatch, residue_ns
) -> None:
    """The bound is inclusive: the tolerance `audiorate` leaves alone, plus one sample of grid phase.

    What `audiorate` does not fill moves a piece's end by up to its tolerance, and where the stop falls
    inside a 48 kHz frame adds one 16 kHz sample either way, so a piece that far off is the span's
    audio and is cut or padded onto it. One more sample is past both: short, it is refused below;
    long, `test_a_piece_further_past_its_span_than_the_gap_tolerance_is_still_refused`.
    """
    span_samples = 6 * _SECOND // _NS_PER_SAMPLE
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=15 * _SECOND, end_overshoot_ns=((3 * _SECOND, residue_ns),)))
    _install_the_toolkit(monkeypatch, gst)

    extraction = await GstAudioExtractor().extract(
        _plan(tmp_path, slots=4, source_duration_ns=15 * _SECOND, piece_duration_ns=6 * _SECOND, overlap_ns=3 * _SECOND)
    )

    assert _spans(extraction)[1] == (3 * _SECOND, 9 * _SECOND)
    assert len(extraction.pieces) == 4
    assert len(_frames(tmp_path / "piece-1.wav")) == 2 * span_samples


@pytest.mark.anyio
async def test_a_piece_cut_short_while_its_track_continues_is_refused_rather_than_ending_the_set(
    tmp_path, monkeypatch
) -> None:
    """Short past anything fitting absorbs, on a track that runs on: samples and timestamps disagree.

    `audiorate` fills a shortfall past its tolerance when the stream ends, so a piece read in source
    time cannot come back this short while its segment runs to the stop. Ending the set there, which
    is what a short piece used to mean, would hand back part of the audio as all of it with `ok`.
    """
    gst = _FakeGst(
        _FakeSource(
            first_pts_ns=0,
            end_ns=15 * _SECOND,
            end_overshoot_ns=((3 * _SECOND, -(AUDIO_GAP_TOLERANCE_NS + 2 * _NS_PER_SAMPLE)),),
        )
    )
    _install_the_toolkit(monkeypatch, gst)

    with pytest.raises(AudioExtractionError) as refused:
        await GstAudioExtractor().extract(
            _plan(
                tmp_path,
                slots=4,
                source_duration_ns=15 * _SECOND,
                piece_duration_ns=6 * _SECOND,
                overlap_ns=3 * _SECOND,
            )
        )

    assert refused.value.code == "UNSUPPORTED_MEDIA"
    assert "piece 1" in str(refused.value)
    assert "continues past it" in str(refused.value)
    assert len(gst.pipelines) == 2


@pytest.mark.anyio
async def test_whether_the_track_continues_is_read_in_source_time(tmp_path, monkeypatch) -> None:
    """The segment's stop is on the buffers' clock too, so it is mapped before it is compared.

    The track ends a millisecond inside the third span, behind an encoder-delay edit list that puts the
    buffers' clock a frame ahead. Compared raw, its stop would sit past the span's end, the short piece
    would be padded as a gap, and the fourth span would find a track said to continue and no audio.
    """
    track_end_ns = 12 * _SECOND - 1_000_000
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=track_end_ns, media_offset_ns=21_333_333))
    _install_the_toolkit(monkeypatch, gst)

    extraction = await GstAudioExtractor().extract(
        _plan(tmp_path, slots=4, source_duration_ns=15 * _SECOND, piece_duration_ns=6 * _SECOND, overlap_ns=3 * _SECOND)
    )

    assert _spans(extraction) == [(0, 6 * _SECOND), (3 * _SECOND, 9 * _SECOND), (6 * _SECOND, track_end_ns)]
    assert len(gst.pipelines) == 3


@pytest.mark.anyio
async def test_a_bare_request_on_a_track_that_runs_to_the_declared_end_is_fitted_to_it(tmp_path, monkeypatch) -> None:
    """With no seek, the span is the declared duration, and the segment's stop is the track's end.

    A gap `audiorate` leaves alone makes a whole-source piece end that much early, as it does a
    piece of a set, and the track's segment running to the declared end says it is not the end of the
    audio. `test_a_bare_request_extracts_one_piece_with_no_seek_at_all` is the other side: a track
    that stops before the duration is published as it measured.
    """
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=15 * _SECOND, end_overshoot_ns=((0, -1_000_000),)))
    _install_the_toolkit(monkeypatch, gst)

    extraction = await GstAudioExtractor().extract(_plan(tmp_path, source_duration_ns=15 * _SECOND))

    assert gst.pipelines[0].seek_range is None
    assert _spans(extraction) == [(0, 15 * _SECOND)]
    assert len(_frames(tmp_path / "piece-0.wav")) == 2 * 15 * _SECOND // _NS_PER_SAMPLE


def test_fitting_a_staged_piece_keeps_the_samples_its_span_holds(tmp_path) -> None:
    """The fit itself: fewer frames, the same format, and the rest of the file left alone.

    Read and rewritten through the standard library rather than by editing the two size fields by
    hand, for `wave_format_of`'s reason — a chunk layout is a format somebody else already implemented
    correctly, and an offset assumed here would corrupt a file whose header is not where it was
    guessed to be.
    """
    staged = tmp_path / "piece.wav"
    _write_silence(staged, 10, first_sample=7)

    fit_to_samples(staged, 4)

    with closing(wave.open(str(staged), "rb")) as trimmed:
        assert trimmed.getnframes() == 4
        assert trimmed.readframes(4) == b"".join((7 + index).to_bytes(2, "little") for index in range(4))
        assert (trimmed.getnchannels(), trimmed.getframerate(), trimmed.getsampwidth()) == (
            1,
            16_000,
            2,
        )


def test_fitting_a_short_staged_piece_pads_it_with_silence(tmp_path) -> None:
    staged = tmp_path / "piece.wav"
    _write_silence(staged, 3, first_sample=7)

    fit_to_samples(staged, 5)

    with closing(wave.open(str(staged), "rb")) as padded:
        assert padded.readframes(10) == b"".join((7 + index).to_bytes(2, "little") for index in range(3)) + bytes(4)
        assert (padded.getnchannels(), padded.getframerate(), padded.getsampwidth()) == (1, 16_000, 2)


@pytest.mark.security
@pytest.mark.anyio
async def test_the_whole_set_shares_one_deadline(tmp_path, monkeypatch) -> None:
    """One budget for the set, taken once, so a later piece cannot start with a fresh copy of it.

    The exhausted budget reports the failure the shared state wait already names, decorated with the
    diagnostics of the pipeline that did run: a caller shown no terminal state here would be told no
    pipeline ever ran, which would be untrue.
    """
    now_ns = 0
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=15 * _SECOND))
    _install_the_toolkit(monkeypatch, gst)
    lifecycle: list[str] = []

    def clock() -> int:
        return now_ns

    def observe(state: str) -> None:
        nonlocal now_ns
        lifecycle.append(state)
        if state == "NULL":
            now_ns = 20 * _SECOND

    with pytest.raises(AudioExtractionError) as expired:
        await GstAudioExtractor(observe, clock=clock).extract(
            _plan(
                tmp_path,
                slots=4,
                source_duration_ns=15 * _SECOND,
                piece_duration_ns=6 * _SECOND,
                overlap_ns=3 * _SECOND,
                timeout_seconds=10,
            )
        )

    assert expired.value.code == "DEADLINE_EXCEEDED"
    assert expired.value.retryable is True
    assert expired.value.bus_outcome == "eos"
    assert expired.value.pipeline_final_state == "NULL"
    assert expired.value.gstreamer_version == "1.28.2"
    # The second piece never opened a pipeline: the budget is checked before one is built.
    assert len(gst.pipelines) == 1
    assert lifecycle == ["PLAYING", "NULL"]


@pytest.mark.anyio
async def test_a_tiling_that_outgrew_its_staged_slots_is_refused_before_any_pipeline(tmp_path, monkeypatch) -> None:
    """Nothing may be written anywhere but a slot the service staged, so the set is refused.

    Unreachable through the service, which stages from this same arithmetic and can only ever have
    staged too many — moving the origin later drops pieces rather than adding them. It is a coded
    failure rather than an `IndexError` in the run loop because that is the difference between a
    typed result and an untyped error reaching the transport.
    """
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=15 * _SECOND))
    _install_the_toolkit(monkeypatch, gst)

    with pytest.raises(AudioExtractionError) as refused:
        await GstAudioExtractor().extract(
            _plan(
                tmp_path,
                slots=2,
                source_duration_ns=15 * _SECOND,
                piece_duration_ns=6 * _SECOND,
                overlap_ns=3 * _SECOND,
            )
        )

    assert refused.value.code == "UNSUPPORTED_MEDIA"
    assert "4 pieces" in str(refused.value)
    assert not gst.pipelines


@pytest.mark.anyio
async def test_a_piece_that_produced_no_samples_is_still_the_missing_stream_evidence(tmp_path, monkeypatch) -> None:
    """Per-piece failure behaviour is unchanged: an end of stream that produced nothing."""
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=0))
    _install_the_toolkit(monkeypatch, gst)

    with pytest.raises(AudioExtractionError) as missing:
        await GstAudioExtractor().extract(_plan(tmp_path))

    assert missing.value.code == "NO_AUDIO_STREAM"
    assert missing.value.bus_outcome == "eos"
    assert missing.value.pipeline_final_state == "NULL"


@pytest.mark.anyio
async def test_a_cancellation_between_pieces_stops_the_set_before_the_next_pipeline(tmp_path, monkeypatch) -> None:
    """Cancellation is observed between pieces, so no pipeline is built to be cancelled.

    The worker is held inside the first run's terminal callback until the scope is cancelled, which
    is the only point the set is provably between two pieces. The cancellation carries that
    pipeline's own diagnostics, and it is the operation's own exception rather than the bare
    cancellation, so a service can record the cancelled outcome and re-raise the original.
    """
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=15 * _SECOND))
    _install_the_toolkit(monkeypatch, gst)
    reached_teardown = Event()
    release_after_cancellation = Event()
    lifecycle: list[str] = []

    def observe(state: str) -> None:
        lifecycle.append(state)
        if state == "NULL" and len(lifecycle) == 2:
            reached_teardown.set()
            release_after_cancellation.wait()

    plan = _plan(
        tmp_path,
        slots=4,
        source_duration_ns=15 * _SECOND,
        piece_duration_ns=6 * _SECOND,
        overlap_ns=3 * _SECOND,
    )
    extractor = GstAudioExtractor(observe)
    scope_ready = anyio.Event()
    finished = anyio.Event()
    cancel_scope: anyio.CancelScope | None = None
    cancellations: list[AudioExtractionCancelled] = []

    async def run_extraction() -> None:
        nonlocal cancel_scope
        with anyio.CancelScope() as scope:
            cancel_scope = scope
            scope_ready.set()
            try:
                await extractor.extract(plan)
            except AudioExtractionCancelled as cancelled:
                cancellations.append(cancelled)
        finished.set()

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run_extraction)
        try:
            await scope_ready.wait()
            # A generous deadline is a deadlock breaker, not a promptness bound: `reached_teardown`
            # is set from inside the worker thread, so a run that never got there would otherwise
            # block this thread forever and the task group could never unwind.
            assert await to_thread.run_sync(reached_teardown.wait, 30)
            assert cancel_scope is not None
            cancel_scope.cancel()
        finally:
            release_after_cancellation.set()
        await finished.wait()

    assert len(cancellations) == 1
    assert cancellations[0].bus_outcome == "eos"
    assert cancellations[0].pipeline_final_state == "NULL"
    assert len(gst.pipelines) == 1
    assert lifecycle == ["PLAYING", "NULL"]
