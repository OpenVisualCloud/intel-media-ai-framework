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

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sys
from threading import Event
from types import ModuleType
from typing import NamedTuple
import wave

import anyio
import pytest

from media_mcp.pipelines.audio import (
    AudioExtractionCancelled,
    AudioExtractionError,
    AudioPiecePlan,
)
from media_mcp.pipelines.gst_audio import (
    AudioTimestampTracker,
    GstAudioExtractor,
    trim_to_samples,
)

_SECOND = 1_000_000_000
_NS_PER_SAMPLE = 62_500
_SAMPLES_PER_BUFFER = 1_000
_ERROR, _WARNING, _EOS = 1, 2, 4
_NULL, _PAUSED, _PLAYING = 0, 1, 2
_FLUSH, _ACCURATE, _KEY_UNIT = 1, 2, 4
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
            b"".join(
                ((first_sample + index) % 30_000).to_bytes(2, "little")
                for index in range(samples)
            )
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
    def __init__(self, pts: int, sample_count: int) -> None:
        self.pts = pts
        self._size = sample_count * 2

    def get_size(self) -> int:
        return self._size


class _FakeProbeInfo:
    def __init__(self, buffer: _FakeBuffer) -> None:
        self._buffer = buffer

    def get_buffer(self) -> _FakeBuffer:
        return self._buffer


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


@dataclass(frozen=True)
class _FakeSource:
    """The audio a scripted run delivers, sample by sample.

    `first_pts_ns` is where the stream really begins, which is not always where a seek asked it to:
    an audio stream can start after the instant requested, and that is the case the adapter has to
    re-derive its whole tiling from. `end_ns` is the half-open end of the audio itself, which is not
    the duration the container declares. `drift_ns` scripts the other failure — a seek that lands off
    the sample it asked for — and is keyed by the start it asked for, because a correction that seeks
    somewhere new has to be able to drift there too.

    `seek_skip_ns` is the **uniform** form of that, and it is not a failure: it is what ordinary AAC
    does. Measured on 2026-09-04 in the pinned image against an internally admitted clip,
    `basketball_demo_small_g60.mp4`, that this repository does not carry, whose audio track
    carries an encoder-delay edit list: **every** seek delivered its first sample exactly 21 333 333 ns
    — one 1024-sample frame at 48 kHz — after the instant it asked for, at six different targets, and
    the whole delivered window moved with it. The committed two-second fixture shows none of that, and
    both are ordinary media, so the adapter has to measure the skip rather than assume either.

    `end_overshoot_ns` scripts the residue of the same thing: with the seek pre-compensated, a piece
    ends one 16 kHz sample past its span on some positions and exactly on it at others, because the
    48 kHz frame grid and the 16 kHz sample grid are incommensurate — 21 333 333⅓ ns against
    62 500 ns — so where the segment stop falls inside a frame decides whether one more output sample
    rounds in. Measured in the same run: pieces 1 and 2 of a six-piece set overshot, pieces 0, 3 and 4
    did not. It is keyed by requested start for `drift_ns`'s reason.

    **A segment stop is inclusive here, because it is inclusive in the pinned runtime.** Measured on
    2026-09-04: a seek to `[1_000_000_000, 2_000_000_000]` over `tests/media/h264-aac-2s.mp4`
    delivered 16 001 samples, the last of them *at* the stop. Scripting the stop as exclusive would
    have made the adapter's own boundary correction untestable here and left it to be discovered in
    the container, which is exactly what happened.
    """

    first_pts_ns: int
    end_ns: int
    drift_ns: tuple[tuple[int, int], ...] = ()
    seek_skip_ns: int = 0
    end_overshoot_ns: tuple[tuple[int, int], ...] = ()

    def delivered_span(self, seek_range) -> tuple[int, int]:
        """The first and last sample timestamps this run delivers, both inclusive.

        A skip moves the whole delivered window rather than only its start, which is what the segment
        being satisfied one frame late means: the run that asked for `[S, E]` delivers `[S + skip,
        E + skip]`, so a caller wanting `[S, E]` has to ask one skip earlier at both ends.
        """
        requested_start_ns = self.first_pts_ns if seek_range is None else seek_range[0]
        skip_ns = self.seek_skip_ns if seek_range is not None else 0
        # The skip lands inside the track rather than before it: a seek aimed at the head of a file
        # whose audio starts late delivers that start and nothing earlier, which is the case measured
        # at target 0, while a seek past it delivers one skip late.
        start_ns = max(requested_start_ns + skip_ns, self.first_pts_ns) + dict(
            self.drift_ns
        ).get(requested_start_ns, 0)
        last_ns = self.end_ns - _NS_PER_SAMPLE
        if seek_range is not None:
            last_ns = min(
                last_ns,
                seek_range[1]
                + skip_ns
                + dict(self.end_overshoot_ns).get(requested_start_ns, 0),
            )
        return start_ns, last_ns

    def emit(self, pad: _FakePad, seek_range) -> None:
        start_ns, last_ns = self.delivered_span(seek_range)
        total = max(0, (last_ns - start_ns) // _NS_PER_SAMPLE + 1)
        emitted = 0
        while emitted < total:
            count = min(_SAMPLES_PER_BUFFER, total - emitted)
            pad.deliver(_FakeBuffer(start_ns + emitted * _NS_PER_SAMPLE, count))
            emitted += count

    def emit_pre_roll(self, pad: _FakePad) -> None:
        """One buffer from the head of the stream, which is what reaching PAUSED already costs."""
        pad.deliver(_FakeBuffer(self.first_pts_ns, _SAMPLES_PER_BUFFER))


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
        self.pad = _FakePad()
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
            self._source.emit_pre_roll(self.pad)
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
        self._source.emit(self.pad, self.seek_range)


class _FakeElement:
    def __init__(self, name: str, pipeline: _FakePipeline) -> None:
        self.name = name
        self._pipeline = pipeline

    def set_property(self, name: str, value) -> None:
        if self.name == "sink" and name == "location":
            self._pipeline.sink_location = value

    def link(self, _downstream) -> bool:
        return True

    def connect(self, _signal, _handler) -> int:
        return 11

    def disconnect(self, _handler_id) -> None:
        return None

    def get_static_pad(self, _name) -> _FakePad:
        return self._pipeline.pad


class _FakeGst:
    """Only the surface the audio adapter, the runner and the lifecycle controller touch."""

    SECOND = _SECOND
    CLOCK_TIME_NONE = 2**64 - 1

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
        BUFFER = "buffer"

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

        self.Pipeline = _Pipeline
        self.ElementFactory = _ElementFactory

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
async def test_a_bare_request_extracts_one_piece_with_no_seek_at_all(
    tmp_path, monkeypatch
) -> None:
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
async def test_one_piece_over_a_requested_range_seeks_accurately_to_it(
    tmp_path, monkeypatch
) -> None:
    """A range is a seek even for a single piece, because its boundary is the sample.

    The stop asked for is one nanosecond short of the range's end, and the span measured back is the
    range exactly. A segment stop is inclusive in the pinned runtime, so asking for the range's own
    end keeps the sample sitting on it — the sample a half-open range places in whatever comes next.
    """
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=_FIXTURE_AUDIO_END_NS))
    _install_the_toolkit(monkeypatch, gst)

    extraction = await GstAudioExtractor().extract(
        _plan(tmp_path, requested_range=(500_000_000, 1_500_000_000))
    )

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
async def test_each_piece_runs_its_own_pipeline_into_its_own_slot_in_source_order(
    tmp_path, monkeypatch
) -> None:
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
async def test_the_tiling_is_re_derived_from_the_origin_the_first_run_measured(
    tmp_path, monkeypatch
) -> None:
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
async def test_an_audio_track_ending_inside_a_span_publishes_that_piece_short_and_stops(
    tmp_path, monkeypatch
) -> None:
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
async def test_a_final_span_that_is_not_a_whole_number_of_samples_keeps_its_last_sample(
    tmp_path, monkeypatch
) -> None:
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
async def test_an_interior_piece_that_drifts_off_its_span_is_refused(
    tmp_path, monkeypatch
) -> None:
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
async def test_a_uniform_seek_skip_is_measured_and_compensated_rather_than_refused(
    tmp_path, monkeypatch
) -> None:
    """Ordinary AAC delivers every seek one codec frame late, and a refused set is no answer at all.

    **This is the case that made splitting unusable.** Against the admitted footage in the pinned
    image on 2026-09-04, every split extraction was refused with `UNSUPPORTED_MEDIA` naming a
    21 333 333 ns drift — one 1024-sample frame at 48 kHz — at every range start tried, including a
    range starting at zero and a whole-source split. The footage's audio carries an encoder-delay edit
    list, so a seek to any instant inside the track delivers its first sample one frame later, and the
    adapter's own correction re-seeks to the origin it measured and drifts there too.

    A uniform skip is not media the tool should refuse: the audio is exactly where the container says
    it is, and asking one skip earlier delivers the sample that was wanted. So the adapter measures the
    skip on the first piece — the difference between where its corrected seek asked and what that run
    delivered — and leads every seek by it. What is asserted here is the pair that matters: the seeks
    the runs issue, one skip early, and the spans the pieces cover, exactly on the tiling.

    The skip is measured rather than assumed because the committed two-second fixture shows none of it,
    and `test_a_ranged_request_seeks_to_the_range_and_publishes_one_piece` is what holds that unchanged.
    """
    frame_ns = 21_333_333
    gst = _FakeGst(
        _FakeSource(
            first_pts_ns=frame_ns, end_ns=15 * _SECOND, seek_skip_ns=frame_ns
        )
    )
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

    # Exactly the tiling, from the origin the first run measured — no drift anywhere in the set.
    assert _spans(extraction)[:3] == [
        (frame_ns, frame_ns + 6 * _SECOND),
        (frame_ns + 3 * _SECOND, frame_ns + 9 * _SECOND),
        (frame_ns + 6 * _SECOND, frame_ns + 12 * _SECOND),
    ]
    assert extraction.pieces[3].actual_start_ns == frame_ns + 9 * _SECOND
    assert len(extraction.pieces) == 4
    # Three runs of piece 0: the first finds the origin, the second finds the skip, the third
    # delivers the span. Every seek after that is issued one skip early and lands exactly.
    assert [pipeline.seek_range for pipeline in gst.pipelines] == [
        (0, 6 * _SECOND - 1),
        (frame_ns, frame_ns + 6 * _SECOND - 1),
        (0, 6 * _SECOND - 1),
        (3 * _SECOND, 9 * _SECOND - 1),
        (6 * _SECOND, 12 * _SECOND - 1),
        # The tail's stop is the end of the *range* rather than a whole piece past its start, so the
        # lead moves it off the round second the interior stops sit on.
        (9 * _SECOND, 15 * _SECOND - frame_ns - 1),
    ]
    assert lifecycle == ["PLAYING", "NULL"] * 6


@pytest.mark.anyio
async def test_a_first_piece_that_drifts_again_after_the_skip_is_compensated_is_refused(
    tmp_path, monkeypatch
) -> None:
    """The correction is two measurements, not a search: a third landing is a coded failure.

    A uniform skip is compensated, which is the case above. What is refused is a source whose seeks
    keep moving: retrying while the measurement changes would either loop or publish a set that cannot
    be serialized, and the piece the caller cannot have is the honest answer.
    """
    gst = _FakeGst(
        _FakeSource(
            first_pts_ns=1 * _SECOND,
            end_ns=15 * _SECOND,
            drift_ns=(
                (1 * _SECOND, _NS_PER_SAMPLE),
                (1 * _SECOND - _NS_PER_SAMPLE, 2 * _NS_PER_SAMPLE),
            ),
        )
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
    # The first run, the one that measures the skip, and the compensated one. No fourth.
    assert len(gst.pipelines) == 3


@pytest.mark.anyio
async def test_a_piece_landing_inside_one_sample_of_its_span_is_quantised_onto_it(
    tmp_path, monkeypatch
) -> None:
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
    gst = _FakeGst(
        _FakeSource(first_pts_ns=0, end_ns=15 * _SECOND, drift_ns=((3 * _SECOND, 1),))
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

    assert _spans(extraction)[:3] == [
        (0, 6 * _SECOND),
        (3 * _SECOND, 9 * _SECOND),
        (6 * _SECOND, 12 * _SECOND),
    ]
    assert extraction.pieces[1].sample_count == 6 * _SECOND // _NS_PER_SAMPLE
    assert len(extraction.pieces) == 4


@pytest.mark.anyio
async def test_a_piece_one_sample_past_its_span_is_trimmed_to_it(
    tmp_path, monkeypatch
) -> None:
    """The residue of a compensated seek is one sample, and one sample breaks the tiling.

    Measured in the same container run: with every seek led by the skip, pieces 1 and 2 of a six-piece
    set came back one 16 kHz sample long while pieces 0, 3 and 4 came back exact. The 48 kHz frame grid
    and the 16 kHz sample grid are incommensurate, so where a segment stop falls inside a frame decides
    whether one more output sample rounds in — nothing a stop can be nudged to avoid for every piece at
    once.

    So the overshoot is **taken off the file** rather than refused or reported: the piece then covers
    exactly the span it claims, and the samples inside it are the samples that span holds. The staged
    file is written here because the scripted toolkit has no filesink — what the run would have written
    is the input to the trim, and the assertion is that the file and the reported span agree afterwards.
    """
    span_samples = 6 * _SECOND // _NS_PER_SAMPLE
    staged = tmp_path / "piece-1.wav"
    _write_silence(staged, span_samples + 1)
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
async def test_a_piece_further_past_its_span_than_one_sample_is_still_refused(
    tmp_path, monkeypatch
) -> None:
    """Trimming absorbs the grid, and nothing else. Two samples is a stop that was not honoured.

    The bound is what the measurement supports: one sample is the phase artefact, and a set that
    overshot by more than that came from a segment the pipeline ignored — which is a media failure to
    report rather than audio to quietly discard.
    """
    gst = _FakeGst(
        _FakeSource(
            first_pts_ns=0,
            end_ns=15 * _SECOND,
            end_overshoot_ns=((3 * _SECOND, 2 * _NS_PER_SAMPLE),),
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


def test_trimming_a_staged_piece_keeps_the_samples_its_span_holds(tmp_path) -> None:
    """The trim itself: fewer frames, the same format, and the rest of the file left alone.

    Read and rewritten through the standard library rather than by editing the two size fields by
    hand, for `wave_format_of`'s reason — a chunk layout is a format somebody else already implemented
    correctly, and an offset assumed here would corrupt a file whose header is not where it was
    guessed to be.
    """
    staged = tmp_path / "piece.wav"
    _write_silence(staged, 10, first_sample=7)

    trim_to_samples(staged, 4)

    with closing(wave.open(str(staged), "rb")) as trimmed:
        assert trimmed.getnframes() == 4
        assert trimmed.readframes(4) == b"".join(
            (7 + index).to_bytes(2, "little") for index in range(4)
        )
        assert (trimmed.getnchannels(), trimmed.getframerate(), trimmed.getsampwidth()) == (
            1,
            16_000,
            2,
        )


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
async def test_a_tiling_that_outgrew_its_staged_slots_is_refused_before_any_pipeline(
    tmp_path, monkeypatch
) -> None:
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
    assert gst.pipelines == []


@pytest.mark.anyio
async def test_a_piece_that_produced_no_samples_is_still_the_missing_stream_evidence(
    tmp_path, monkeypatch
) -> None:
    """Per-piece failure behaviour is unchanged: an end of stream that produced nothing."""
    gst = _FakeGst(_FakeSource(first_pts_ns=0, end_ns=0))
    _install_the_toolkit(monkeypatch, gst)

    with pytest.raises(AudioExtractionError) as missing:
        await GstAudioExtractor().extract(_plan(tmp_path))

    assert missing.value.code == "NO_AUDIO_STREAM"
    assert missing.value.bus_outcome == "eos"
    assert missing.value.pipeline_final_state == "NULL"


@pytest.mark.anyio
async def test_a_cancellation_between_pieces_stops_the_set_before_the_next_pipeline(
    tmp_path, monkeypatch
) -> None:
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
            assert await anyio.to_thread.run_sync(reached_teardown.wait, 30)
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
