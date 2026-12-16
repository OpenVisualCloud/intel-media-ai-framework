# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The GStreamer adapter for `extract_audio`: one stream, resampled to the transcription format.

The graph, the properties, and the sample-counting probe live here. The build, start, bus, and
teardown sequence lives in `gst_graph.py`, which every demuxing operation shares.

**A set of pieces is one seeked run per piece, sequentially — not one pass that splits.** The pinned
image offers the other mechanism: `audiobuffersplit` emits buffers of an exact
`output-buffer-duration`, which would cut
a whole set in a single decode and is what an unbuilt `prepare_audio` would reach for. It is the wrong
tool for *this* contract, for two reasons that are properties of the published set rather than of the
element:

- **The pieces overlap, and a linear pass emits each sample once.** A published set repeats
  `overlap_ns` of source time in the piece after it, so serving the overlap from one pass means
  holding every sample of the shared span until the next piece opens — a reorder buffer this
  operation would have to size, bound and diagnose itself, in place of a seek the demuxer already
  implements. This is the decisive reason: it holds for every single-pass mechanism, not just this
  element.
- **Every piece is its own WAV.** One `wavenc` writes one header describing the samples that
  followed it, so a single pass also needs a muxer that opens a file per fragment. That is
  `splitmuxsink`, which `gst_chunk.py` uses — and which must never be seeked, cannot overlap its
  fragments either, and decides its own boundaries from the stream rather than taking the ones the
  published geometry names.

Seek-per-piece pays for that with a decode per piece: N pipelines built, pre-rolled and torn down
where one would do, and a source read once per piece rather than once. That is the price, and it is
paid deliberately — the alternative buys back decode time with a hand-written reorder buffer and a
branched graph, and `MAX_AUDIO_PIECES_PER_RESULT` already bounds how often it can be paid in one call.
The runs are strictly sequential: each reaches its terminal state and drops its references before the
next is built, so a set holds one lifecycle and one capacity slot however many pieces it publishes.

**Every timestamp is read in source time, through the segment that carries it.** A buffer's own
timestamp is on the clock of the track's media, and an edit list moves that clock away from the
source's: qtdemux maps one onto the other in the segment it sends, and its stream time is the
mapping. Measured in the pinned image on 2026-12-14: a seek to 0.5 s of the admitted basketball
footage, whose AAC track carries an encoder-delay edit list, opened a segment with `time` 0.5 s and
`start` 521 333 333 ns, and its first buffer was stamped 521 333 333 ns; an AAC track behind a 0.5 s
empty edit stamped the sample heard at 0.5 s as 0. Read raw, the first source has every piece 21 ms
late and the second has them half a second early, so a seek "lands late" or a set is cut at a piece
that only looks short. Read through the segment, both land exactly where they were seeked.

**The tiling is re-derived from the origin the first run measured**, because an audio stream can begin
after the instant a seek asked for. Planned from the requested origin, the first piece would then be
short — and a short *first* piece is exactly what the result's geometry validator refuses — so the
whole tiling moves to the measured origin and the first piece is extracted once more against the
corrected stop. Where the audio begins after the whole first span, that run finds nothing at all,
and the origin is where the pre-roll before its seek found the track beginning (`_PieceRuns`).

**Residues of the timeline are then absorbed rather than refused**, because none of them is drift.
`_quantised_to_span` puts a start that landed within one 16 kHz sample onto the instant the tiling
names — integer arithmetic from a truncated origin against the track's own fractional grid produces a
nanosecond either way, deep in a set — and `_fitted_to_span` cuts or pads a piece that ended within
the gap tolerance of its span, which jitter, a gap too small to fill, and the 48 kHz frame against the
16 kHz sample all produce. Padding is only for a piece whose track goes on past its span, and the
demuxer's segment is what says so: how many samples a piece produced cannot tell a gap from the end.

**Silence after the last audio of a run is a question the next run answers.** `audiorate` fills to
the segment's stop when the stream ends, so a stream that stops early — a file cut off inside its
media data — reaches every stop as silence, exactly as a gap that runs past the stop does. Only
whether audio follows tells the two apart, and that is what the next span's run measures: audio
there makes the tail a gap, published and reported, and a run with no audio at all makes it the end
of the audio, cut off so the set ends where the sound did (`_cut_where_the_audio_stops`).

**Past those two, the boundaries of a measured piece are held to different rules**, and
`_piece_verdict` owns the difference: a start must be where it was seeked to within one sample, because
the starts carry the arithmetic the whole set promises, while an end inside its span means the audio ran
out there and that piece is the last one. A set the validator would reject must never leave this module —
by then the files are written and the rejection arrives as an untyped error rather than a typed result —
but a short tail is not such a set. It is the one exception the geometry has always had.
"""

import wave
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic_ns
from typing import Any, Literal, TypeVar, cast

from media_mcp.pipelines.audio import (
    AudioExtraction,
    AudioExtractionCancelled,
    AudioExtractionError,
    AudioPieceOutput,
    AudioPiecePlan,
    audio_piece_spans,
)
from media_mcp.pipelines.gst_graph import (
    READ_THE_BUS,
    Consumption,
    DecodedBranch,
    GraphDiagnostics,
    GraphOutcome,
    GraphRunner,
    GraphSpec,
    SeekRequest,
)
from media_mcp.pipelines.gst_support import (
    StateWaitDiagnostics,
    initialize_gst,
    raise_on_cancellation,
    run_native,
)
from media_mcp.pipelines.lifecycle import GstPipelineLifecycle

#: Any failure raised between two runs, which is decorated with the diagnostics of the run before
#: it. Cancellation derives from `BaseException` and the coded failure from `RuntimeError`, and both
#: carry the same three diagnostic fields from `pipelines/operation.py`.
_FailureT = TypeVar("_FailureT", AudioExtractionError, AudioExtractionCancelled)
#: What a measured piece turned out to be. `_piece_verdict` owns which is which, and the two that
#: are not `"tiles"` both end the set — one by publishing the piece and one by discarding it.
PieceVerdict = Literal["tiles", "ends-the-set", "covers-nothing-new"]

AUDIO_SAMPLE_RATE_HZ = 16_000
#: How much source time one output sample occupies. Exact at this rate, so every boundary the tiling
#: computes is an integer and nothing here rounds.
_NS_PER_AUDIO_SAMPLE = 1_000_000_000 // AUDIO_SAMPLE_RATE_HZ
# One output sample absorbs integer timestamp quantization without masking edits or gaps.
AUDIO_PTS_TOLERANCE_NS = _NS_PER_AUDIO_SAMPLE
#: How far a source timestamp may sit from its samples before `audiorate` treats the difference as a
#: gap or an overlap. A clock rounded to the millisecond — WebM's, and so every MP4 yt-dlp merges from
#: YouTube — moves each packet by up to half a millisecond either way, so two packets can disagree by
#: a whole one while no sample is missing; a filler acting on that splices nearly every packet. Twice
#: that is left alone, and a gap past it is filled. What stays unfilled moves the audio after it by at
#: most this much and is made up where the piece ends (`_fitted_to_span`).
AUDIO_GAP_TOLERANCE_NS = 2_000_000
# S16LE mono, so two bytes carry one sample.
_BYTES_PER_SAMPLE = 2

_MISSING_AUDIO_MESSAGE = "The media source does not contain the requested audio stream."
_STATE_WAIT = StateWaitDiagnostics(
    error_type=AudioExtractionError,
    deadline_message="Audio extraction exceeded its deadline.",
    startup_message="The audio pipeline failed to start.",
    missing_stream_code="NO_AUDIO_STREAM",
    missing_stream_message=_MISSING_AUDIO_MESSAGE,
    reports_observed_bus_outcome=False,
)
_GRAPH = GraphSpec(
    name="extract-audio",
    elements=(
        ("source", "filesrc"),
        ("demux", "qtdemux"),
        ("decoder", "decodebin3"),
        ("convert", "audioconvert"),
        ("rate", "audiorate"),
        ("resample", "audioresample"),
        ("caps", "capsfilter"),
        ("encoder", "wavenc"),
        ("sink", "filesink"),
    ),
    static_links=(
        ("convert", "rate"),
        ("rate", "resample"),
        ("resample", "caps"),
        ("caps", "encoder"),
        ("encoder", "sink"),
    ),
    demux_media_prefix="audio/",
    demux_downstream="decoder",
    decoded=DecodedBranch(decoder="decoder", media_prefix="audio/x-raw", downstream="convert"),
)
_DIAGNOSTICS = GraphDiagnostics(
    state_wait=_STATE_WAIT,
    cancellation_type=AudioExtractionCancelled,
    unavailable_code="MEDIA_CORRUPT",
    unavailable_message="The audio pipeline is unavailable.",
    link_code="MEDIA_CORRUPT",
    link_message="The audio pipeline cannot be linked.",
    seek_code="MEDIA_CORRUPT",
    seek_message="The requested audio range is unavailable.",
    incomplete_code="MEDIA_CORRUPT",
    incomplete_message="Audio extraction did not complete.",
)


@dataclass
class AudioTimestampTracker:
    first_pts_ns: int | None = None
    emitted_samples: int = 0

    def observe(self, pts_ns: int | None, sample_count: int) -> bool:
        if pts_ns is None:
            return False
        if self.first_pts_ns is None:
            self.first_pts_ns = pts_ns
        else:
            expected_pts_ns = self.first_pts_ns + self.emitted_samples * 1_000_000_000 // AUDIO_SAMPLE_RATE_HZ
            if abs(pts_ns - expected_pts_ns) > AUDIO_PTS_TOLERANCE_NS:
                return False
        self.emitted_samples += sample_count
        return True


class _AudioWriter:
    """Counts the samples the filesink is writing, from a probe on the resampled pad.

    The artifact is produced by the sink rather than pulled, so there is nothing to consume: the
    probe is the whole observation and the runner's bus read is what waits.

    **One of these per piece, never reused across runs.** Its accumulators describe one file, and a
    pre-rolled buffer has already touched them by the time a seek is issued: a survivor would report
    a piece that starts before the sample it was seeked to. `reset` handles the pre-roll inside one
    run; a fresh instance is what handles the run before it.
    """

    waits_for_output = False

    def __init__(
        self,
        source_path: Path,
        output_path: Path,
        span: tuple[int, int],
        seek_range: tuple[int, int] | None,
        *,
        fills_from_start: bool,
    ) -> None:
        self._fills_from_start = fills_from_start
        self._source_path = source_path
        self._output_path = output_path
        self._span = span
        self._seek_range = seek_range
        self._gst: Any = None
        self._rate: Any = None
        self._tracker = AudioTimestampTracker()
        self._discontinuity = False
        self.sample_count = 0
        self.first_pts_ns: int | None = None
        #: Where the track's audio begins, in source time: the first sample this run saw at all,
        #: pre-roll included, which `reset` deliberately keeps.
        self.track_start_ns: int | None = None
        #: The segment the counted samples are stamped against, which maps them onto source time.
        self._segment: Any = None
        #: `audiorate`'s `add` and `drop` counters when this run's own samples began.
        self._counted_from = (0, 0)
        #: How much silence `audiorate` put in this piece, and how much overlapping audio it threw
        #: away, both in source time. The result reports each.
        self.silence_ns = 0
        self.dropped_ns = 0
        #: The raw timestamp of the fill no audio followed, while the newest buffer is a fill.
        self._tail_fill_pts: int | None = None
        #: Where this run's audio stopped, in source time, when silence runs from there to the stop.
        self.filled_from_ns: int | None = None
        #: Whether the track declares audio to the end of this run's span (`_track_reaches_span_end`).
        self.track_continues = False

    def configure(self, gst: Any, elements: dict[str, Any]) -> None:
        elements["source"].set_property("location", str(self._source_path))
        # **The source's own timeline, kept sample for sample, before anything resamples it.**
        # `audioresample` ignores input timestamps, so a gap in them (1 ms in every clip yt-dlp merges
        # from YouTube's WebM audio, measured 2026-12-14) used to vanish there: the samples after it
        # moved early by the gap, and the piece ended short and was taken for the end of the audio.
        # `audiorate` fills every gap past `AUDIO_GAP_TOLERANCE_NS` with silence and drops overlaps
        # past it, and leaves timestamp jitter alone.
        #
        # The first run starts where the audio starts, so it leaves the start to the seek: its first
        # sample is the origin the tiling is derived from. Every later run fills from its segment's
        # start, so a gap across a piece boundary is silence in that piece, as it is anywhere else,
        # rather than a first sample that lands late and is refused as drift.
        elements["rate"].set_property("tolerance", AUDIO_GAP_TOLERANCE_NS)
        elements["rate"].set_property("skip-to-first", not self._fills_from_start)
        elements["caps"].set_property(
            "caps",
            gst.Caps.from_string("audio/x-raw,format=S16LE,rate=16000,channels=1,layout=interleaved"),
        )
        elements["sink"].set_property("location", str(self._output_path))
        elements["sink"].set_property("sync", False)

    def attach(self, gst: Any, elements: dict[str, Any], lifecycle: GstPipelineLifecycle) -> None:
        self._gst = gst
        self._rate = elements["rate"]
        # `audiorate` marks its silence GAP, and `audioresample` then miscounts it: a 20 ms fill came
        # out as 24 ms of samples stamped as 20 (pinned image, 2026-12-14). The fill is real zeros, so
        # it is passed on as ordinary samples.
        filled_pad = elements["rate"].get_static_pad("src")
        lifecycle.track_probe(filled_pad, filled_pad.add_probe(gst.PadProbeType.BUFFER, self._as_samples))
        sample_pad = elements["caps"].get_static_pad("src")
        lifecycle.track_probe(
            sample_pad,
            sample_pad.add_probe(gst.PadProbeType.BUFFER | gst.PadProbeType.EVENT_DOWNSTREAM, self._count_samples),
        )

    def _as_samples(self, _pad: Any, info: Any) -> Any:
        buffer = info.get_buffer()
        if buffer.has_flags(self._gst.BufferFlags.GAP):
            buffer.unset_flags(self._gst.BufferFlags.GAP)
            if self._tail_fill_pts is None:
                self._tail_fill_pts = int(buffer.pts)
        else:
            self._tail_fill_pts = None
        return self._gst.PadProbeReturn.OK

    def _source_time_ns(self, position: int) -> int | None:
        """`position` on the buffers' clock as source time, or None where it stands for no such time.

        `to_stream_time_full` rather than `to_stream_time`, because the second answers "none" for any
        position past the segment's stop — measured in the pinned image on 2026-12-14 — and a buffer
        that starts on the stop's last nanosecond and carries a sample past it is still on the
        timeline. A position of "none", such as a segment's open stop, maps to nothing.
        """
        gst = self._gst
        if self._segment is None or position == gst.CLOCK_TIME_NONE:
            return None
        sign, stream_time = self._segment.to_stream_time_full(gst.Format.TIME, position)
        return int(stream_time) if sign == 1 else None

    def _track_reaches_span_end(self) -> bool:
        """Whether the audio track declares samples up to the end of the span this run measured.

        **The demuxer says so in the segment it sends**, and nothing else in the graph does: qtdemux
        clips a seek's stop to the end of the track's own edit, so the segment stops early exactly
        when the track does. Measured in the pinned image on 2026-12-14: a three-second video carrying
        two seconds of AAC opened a 2.5 s to 3.5 s seek with a segment stopping at 2 021 333 333 ns,
        while the container, the discoverer and a duration query on the audio pad all report the
        video's three seconds. How many samples a piece produced cannot say it — an unfilled gap
        costs samples too — which is what made a 1 ms gap end a set.

        A run that seeked nowhere has the same segment, stopping at the end of the track, so it is
        held to the span it stands for. A segment with no stop declares no end and so promises
        nothing.
        """
        stop_ns = None if self._segment is None else self._source_time_ns(int(self._segment.stop))
        return stop_ns is not None and stop_ns >= self._span[1] - 1

    def _count_samples(self, _pad: Any, info: Any) -> Any:
        gst = self._gst
        if not info.type & gst.PadProbeType.BUFFER:
            event = info.get_event()
            if event is not None and event.type == gst.EventType.SEGMENT:
                self._segment = event.parse_segment().copy()
            return gst.PadProbeReturn.OK
        buffer = info.get_buffer()
        if buffer is None:
            return gst.PadProbeReturn.OK
        buffer_sample_count = buffer.get_size() // _BYTES_PER_SAMPLE
        pts_ns = self._source_time_ns(int(buffer.pts))
        if self.track_start_ns is None:
            self.track_start_ns = pts_ns
        if not self._tracker.observe(pts_ns, buffer_sample_count):
            self._discontinuity = True
            return gst.PadProbeReturn.DROP
        if self.first_pts_ns is None:
            self.first_pts_ns = pts_ns
        self.sample_count += buffer_sample_count
        return gst.PadProbeReturn.OK

    def seek(self, gst: Any) -> SeekRequest | None:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        """A sample-accurate seek to the piece's span, stopping one nanosecond short of its end.

        **A segment stop is inclusive and our ranges are half-open, and that nanosecond is the whole
        difference.** Measured in the pinned image on 2026-09-04 against `tests/media/h264-aac-2s.mp4`
        by tracing every buffer this probe saw: a seek to `[1_000_000_000, 2_000_000_000]` delivered
        **16 001** samples ending at `2_000_062_500`, because the sample whose timestamp *equals* the
        stop is kept — and under half-open ranges that sample belongs to the next piece, so the piece
        overshot its own span by one sample. The same seek with the stop at `1_999_999_999` delivered
        exactly **16 000** samples ending exactly at `2_000_000_000`, and the WAV held 16 000 frames.

        **The correction cannot be made in the probe**, which is why it is made here. The overshooting
        sample arrives inside a buffer that straddles the boundary — the last buffer of that run was
        `pts=1_998_062_500` with 32 samples, 31 of them inside the stop — so dropping the buffer would
        lose 31 samples the piece must have, and keeping it would need the probe to splice a native
        buffer on the streaming thread. Moving the stop lets the element that owns the segment do the
        clipping it already does, on the sample grid, and one nanosecond can never cost a wanted
        sample: the last one a half-open span admits sits a whole sample below its end.

        Nothing about this is taken on trust. `_piece_verdict` requires every interior piece to end
        *exactly* at its span, so a clip that stopped behaving this way refuses the set at the next
        run rather than publishing a span the bytes do not fill.

        None is the one run that plays the whole source: no range asked for and no split, which is
        the default request. Every piece of a set carries its own span instead.
        """
        if self._seek_range is None:
            return None
        start_ns, end_ns = self._seek_range
        return SeekRequest(start_ns=start_ns, stop_ns=end_ns - 1, accurate=True)

    def reset(self) -> None:
        self.sample_count = 0
        self.first_pts_ns = None
        self._tracker = AudioTimestampTracker()
        self._discontinuity = False
        self._tail_fill_pts = None
        # Pre-roll ran through `audiorate` too, and a flushing seek does not clear its counters.
        self._counted_from = self._rate_counters()

    def _rate_counters(self) -> tuple[int, int]:
        return int(self._rate.get_property("add")), int(self._rate.get_property("drop"))

    def consume(self, slice_ns: int) -> Consumption:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        """Nothing to take: the probe above already ran on the streaming thread."""
        return READ_THE_BUS

    def end_of_stream(self) -> None:
        """Read what `audiorate` and the segment say while the pipeline still holds them.

        **The counters are `audiorate`'s own, in samples of the decoded rate.** Every fill and every
        drop it makes is counted there, which no probe can do for a drop: the samples it throws away
        never reach a pad. The source has ended by the time the bus says so, so nothing is still in
        flight through the element, and its source pad still carries the caps that name the rate.
        """
        added, dropped = (now - then for now, then in zip(self._rate_counters(), self._counted_from, strict=True))
        if added or dropped:
            _, rate_hz = self._rate.get_static_pad("src").get_current_caps().get_structure(0).get_int("rate")
            self.silence_ns = added * 1_000_000_000 // rate_hz
            self.dropped_ns = dropped * 1_000_000_000 // rate_hz
        if self._tail_fill_pts is not None:
            self.filled_from_ns = self._source_time_ns(self._tail_fill_pts)
        self.track_continues = self._track_reaches_span_end()

    def finish(self) -> None:
        if self._discontinuity:
            raise AudioExtractionError("UNSUPPORTED_MEDIA", "The audio stream contains a timestamp discontinuity.")
        # An end of stream that produced nothing is the only missing-stream evidence this side
        # of the running state, and it subsumes the linker: a stream that never linked delivers
        # no buffers to the probe either.
        if self.sample_count == 0 or self.first_pts_ns is None:
            raise _STATE_WAIT.missing_stream()

    def release(self) -> None:
        self._gst = None
        self._rate = None
        self._segment = None


def _piece_spans(plan: AudioPiecePlan, *, origin_ns: int | None = None) -> tuple[tuple[int, int], ...]:
    """The spans this plan asks for, tiled from `origin_ns` when a run has measured one.

    The arithmetic itself is `audio_piece_spans`, shared with the service so the set staged and the
    set extracted cannot disagree by a sample. What this adds is the plan's own reading of it: the
    range to tile is the caller's range when there is one and the whole discovered source otherwise,
    and the origin is the one a first run measured rather than the one it was asked for.

    A tiling that does not fit the staged slots is refused rather than truncated. Moving the origin
    later can only drop pieces, so this cannot fire for a set the service planned — which is exactly
    why it is a coded failure and not an `IndexError` in the loop below.
    """
    requested = plan.requested_range
    start_ns, end_ns = (0, plan.source_duration_ns) if requested is None else requested
    spans = audio_piece_spans(
        start_ns=start_ns if origin_ns is None else origin_ns,
        end_ns=end_ns,
        piece_duration_ns=plan.piece_duration_ns,
        overlap_ns=plan.overlap_ns,
    )
    if not 0 < len(spans) <= len(plan.output_paths):
        raise AudioExtractionError(
            "UNSUPPORTED_MEDIA",
            f"The audio from {start_ns if origin_ns is None else origin_ns} ns tiles into "
            f"{len(spans)} pieces and {len(plan.output_paths)} were staged for it.",
        )
    return spans


def _highest_admissible_end_ns(span: tuple[int, int]) -> int:
    """The first sample boundary at or after the span's end, measured from the span's own start.

    **A sample is indivisible and 62 500 ns long, so a span whose length is not a whole number of
    them cannot be filled exactly by any file.** Only one span in a set can be in that position: the
    last, whose end is clamped to the end of the range rather than computed from the stride — and that
    end comes from the caller's range or, failing that, the duration the container declares, neither
    of which is obliged to land on the grid. Measured in the pinned image on 2026-09-04:
    `tests/media/h264-aac-2s.mp4` declares 2 021 333 333 ns, whose last admissible sample opens at
    2 021 312 500 ns and therefore ends at 2 021 375 000 ns, 41 667 ns past the declared duration and
    two thirds of one sample.

    Dropping that sample instead would leave the file without audio whose timestamp lies *inside* the
    range the caller asked for, which is the one thing worse than a range ending a fraction of a
    sample late — and `requested_source_range` and `actual_source_range` are separate fields exactly
    so the second can say where the samples really reached.

    **For every interior piece this returns the span end unchanged**, because the stride is a whole
    number of samples: both the piece length and the overlap are quantized before they reach the
    adapter, and the starts are all one stride apart from a measured origin on the same grid. So this
    relaxes nothing where the arithmetic is exact, which is everywhere the tiling is load-bearing.
    """
    samples = -(-(span[1] - span[0]) // _NS_PER_AUDIO_SAMPLE)
    return span[0] + samples * _NS_PER_AUDIO_SAMPLE


def fit_to_samples(path: Path, samples: int) -> None:
    """Make a staged WAV exactly `samples` frames long, in place: cut past them, or pad with silence.

    Read and rewritten through the standard library rather than by editing the two size fields, for
    `wave_format_of`'s reason: a chunk layout is a format somebody else already implemented correctly,
    and an assumed offset would corrupt a file whose header sits somewhere else. The file is a private
    staging file at this point — publication is what makes an artifact immutable — so rewriting it is
    not a rewrite of anything a caller has seen.
    """
    with closing(wave.open(str(path), "rb")) as staged:
        parameters = staged.getparams()
        frames = staged.readframes(samples)
    with closing(wave.open(str(path), "wb")) as rewritten:
        rewritten.setnchannels(parameters.nchannels)
        rewritten.setsampwidth(parameters.sampwidth)
        rewritten.setframerate(parameters.framerate)
        frame_bytes = parameters.nchannels * parameters.sampwidth
        rewritten.writeframes(frames + bytes(samples * frame_bytes - len(frames)))


def _quantised_to_span(span: tuple[int, int], measured: AudioPieceOutput) -> AudioPieceOutput:
    """The piece on the grid the set is tiled on, where it landed inside one sample of it.

    **A nanosecond is not drift.** The tiling is integer arithmetic from an origin the runtime reports
    truncated, while the samples sit on the track's own grid, so a piece deep in a set can land a
    nanosecond either side of the instant its span names: measured in the pinned image on 2026-09-04,
    piece 3 of a set over the admitted footage landed at 9 088 000 000 ns against a planned
    9 087 999 999. One sample is 62 500 ns, so that difference is 1/62 500 of the finest time either
    this format or this contract can express — and refusing a set for it refuses every set over
    ordinary media.

    So a landing inside one sample is reported as the instant the tiling names, and the sample count is
    untouched: the bytes are the bytes, and the span they are published under is the one the set
    promises. `AUDIO_PTS_TOLERANCE_NS` is the bound, the same one the timestamp tracker uses against
    the same quantization, and `_piece_verdict` still refuses a whole sample or more.
    """
    offset_ns = measured.actual_start_ns - span[0]
    if offset_ns == 0 or abs(offset_ns) >= AUDIO_PTS_TOLERANCE_NS:
        return measured
    return replace(
        measured, actual_start_ns=span[0], actual_end_ns=span[0] + measured.sample_count * _NS_PER_AUDIO_SAMPLE
    )


def _fitted_to_span(
    path: Path, span: tuple[int, int], measured: AudioPieceOutput, *, track_continues: bool
) -> AudioPieceOutput:
    """The piece as its span holds it, where it ended within the gap tolerance of the span's end.

    **Why a piece misses its end at all.** `audioresample` ignores input timestamps, so what reaches
    the file is the samples the decoder delivered, not the time they were stamped across. A gap
    `audiorate` leaves alone — jitter, or a real gap under the tolerance — therefore ends the piece
    early by up to that much, and a millisecond-rounded clock also moves the segment stop's sample
    either way. The 48 kHz codec frame and the 16 kHz sample also share no grid (21 333 333⅓ ns
    against 62 500 ns), so where a stop falls inside a frame decides whether one more sample rounds
    in: measured on 2026-09-04, pieces 1 and 2 of a six-piece set came back one sample long and
    pieces 0, 3 and 4 exact.

    **A long piece is cut and a short one is padded with silence, but only while the track goes on.**
    The tiling promises every interior piece ends exactly at its span, and the next piece starts
    there from its own seek, so the samples are the span's either way. A short piece whose track
    ends inside its span is the end of the audio, not a gap, and stays as it measured: padding it
    would put silence past the end of the track. `_AudioWriter.track_continues` says which.

    **Nothing past the tolerance and that one sample is touched.** Measured in the pinned image on
    2026-12-14, an unfilled gap shortened its piece by exactly its own length, 3 to 96 ticks of 48 kHz
    alike, and a millisecond-rounded copy of a clip by at most 312 500 ns. Anything longer came from a
    stop the pipeline did not honour, which `_piece_verdict` refuses. Anything shorter does not reach
    here while the track runs on, because `audiorate` fills a shortfall past its tolerance itself when
    the stream ends; `GstAudioExtractor._run_piece` refuses a piece that is short anyway.
    """
    target_end_ns = _highest_admissible_end_ns(span)
    excess_ns = measured.actual_end_ns - target_end_ns
    if (
        measured.actual_start_ns != span[0]
        or excess_ns == 0
        or abs(excess_ns) > AUDIO_GAP_TOLERANCE_NS + _NS_PER_AUDIO_SAMPLE
        or (excess_ns < 0 and not track_continues)
    ):
        return measured
    samples = (target_end_ns - span[0]) // _NS_PER_AUDIO_SAMPLE
    fit_to_samples(path, samples)
    return replace(measured, sample_count=samples, actual_end_ns=target_end_ns)


def _piece_verdict(
    index: int,
    span: tuple[int, int],
    piece: AudioPieceOutput,
    previous_end_ns: int | None,
) -> PieceVerdict:
    """What one measured piece is: part of the tiling, the end of it, or nothing new.

    The two boundaries are held to different rules, because the published set asks different things
    of them.

    **A start must be exact.** Every piece's start carries the arithmetic — piece `i` opens one
    stride after piece `i - 1`, and one sample of drift breaks the exact overlap the whole set
    promises. That is a coded refusal, and refusing it here is what keeps it a typed result: past
    this module the files are written and the model's own rejection arrives as a `ValidationError`
    on the way to the transport rather than as a failure a caller can read.

    **An end may reach past its span by less than one sample, and only where the span itself is not
    a whole number of samples** — which is the last span alone, whose end is clamped to the end of
    the range. `_highest_admissible_end_ns` owns that bound, and for every interior piece it is the
    span end exactly, so nothing about the tiling is relaxed.

    **An end may fall short, once, and that piece is the last one.** The container's declared
    duration is the video's, and an audio track that stops before it is ordinary rather than
    damaged. A piece whose track goes on has already been fitted to its span (`_fitted_to_span`), so
    a measured end still inside it means the audio ran out there: the track ends inside the span, or
    the silence after a stream that stopped early has been cut (`_cut_where_the_audio_stops`). The
    contract already admits exactly that: the last piece covers no more than `piece_duration_ns`, and
    `actual_source_range` is derived from what was measured. The spans after it lie past the end of
    the audio and would come back as a missing stream for a source that is merely shorter than its
    container claims, so the set stops here.

    **A tail no longer than the overlap is dropped instead**, for the reason the result validator
    refuses one: it ends at or before the piece it repeats, so it covers nothing new and publishing
    it would make `actual_source_range` name an end the set already reached. This is the measured
    form of the same rule `audio_piece_spans` applies to a planned tail.

    An end past *that* bound stays a refusal — a whole sample or more beyond what the span can hold,
    which nothing legitimate produces from a stop the seek asked for.
    """
    if piece.actual_start_ns != span[0]:
        raise AudioExtractionError(
            "UNSUPPORTED_MEDIA",
            f"Audio piece {index} starts at {piece.actual_start_ns} ns rather than the {span[0]} ns "
            f"it was seeked to, a drift of {piece.actual_start_ns - span[0]} ns. The pieces of a set "
            "have to tile exactly, so a drifted piece cannot be published.",
        )
    admissible_end_ns = _highest_admissible_end_ns(span)
    if piece.actual_end_ns > admissible_end_ns:
        raise AudioExtractionError(
            "UNSUPPORTED_MEDIA",
            f"Audio piece {index} ends at {piece.actual_end_ns} ns, "
            f"{piece.actual_end_ns - admissible_end_ns} ns past the last sample the "
            f"{span[0]} to {span[1]} ns it was extracted for can hold.",
        )
    if piece.actual_end_ns >= span[1]:
        return "tiles"
    if previous_end_ns is not None and piece.actual_end_ns <= previous_end_ns:
        return "covers-nothing-new"
    return "ends-the-set"


def _measured_piece(index: int, writer: _AudioWriter) -> AudioPieceOutput:
    """One run's own measurement, with its span derived from the samples the probe counted.

    `finish` has already refused a run that produced nothing, so the first timestamp is present
    here; a covered span and a sample count stay one fact rather than two that have to agree.
    """
    start_ns = writer.first_pts_ns
    if start_ns is None:
        raise _DIAGNOSTICS.incomplete()
    return AudioPieceOutput(
        output_index=index,
        sample_count=writer.sample_count,
        actual_start_ns=start_ns,
        actual_end_ns=start_ns + writer.sample_count * 1_000_000_000 // AUDIO_SAMPLE_RATE_HZ,
        silence_ns=writer.silence_ns,
        dropped_ns=writer.dropped_ns,
    )


@dataclass(frozen=True)
class _Run:
    """One run's piece, with where its own audio stopped short of the end the piece was given.

    A stop like that is the end of the audio or a gap, and one run cannot say which: the runs after it
    can (`_cut_where_the_audio_stops`).
    """

    piece: AudioPieceOutput
    path: Path
    #: Where this run's audio stopped when `audiorate` filled the rest of the span with silence.
    filled_from_ns: int | None


def _cut_where_the_audio_stops(measured: list[_Run]) -> list[AudioPieceOutput]:
    """The pieces with the silence after the end of the audio taken back off.

    **The end of the audio is the furthest any run reached**, so a run whose audio stopped there,
    within the gap tolerance, stopped at the end, and whatever it holds after that instant is silence
    no source sample stands behind: cut, and no longer reported as a gap. A run that stopped earlier
    stopped at a gap, because a later one heard audio after it, and keeps its silence.

    **The last piece's fill is cut as well, by choice.** From inside the requested range, a stream
    that ends and a gap that runs past the range's end look the same, and the caller asked for nothing
    after it, so the result ends where the audio inside the range does. What `_fitted_to_span` padded
    stays: it is the timestamp residue the gap tolerance admits everywhere else.
    """
    stops = [run.filled_from_ns for run in measured]
    reach_ns = max(run.piece.actual_end_ns if stop is None else stop for run, stop in zip(measured, stops, strict=True))
    pieces = []
    for run, stop_ns in zip(measured, stops, strict=True):
        piece = run.piece
        if stop_ns is not None and stop_ns >= reach_ns - AUDIO_GAP_TOLERANCE_NS:
            samples = -(-(stop_ns - piece.actual_start_ns) // _NS_PER_AUDIO_SAMPLE)
            if 0 < samples < piece.sample_count:
                fit_to_samples(run.path, samples)
                # The fill is counted at the decoded rate and cut at the output rate, so what leaves
                # the count is the fill's own length rather than the samples that held it.
                filled_ns = 0 if run.filled_from_ns is None else piece.actual_end_ns - run.filled_from_ns
                piece = replace(
                    piece,
                    sample_count=samples,
                    actual_end_ns=piece.actual_start_ns + samples * _NS_PER_AUDIO_SAMPLE,
                    silence_ns=max(0, piece.silence_ns - filled_ns),
                )
        pieces.append(piece)
    return pieces


@dataclass
class _PieceRuns:
    """What every run of one extraction shares: the toolkit, the plan, one budget, one outcome.

    The budget is taken once, when the extraction begins, and each piece is handed what is left of
    it: a set of pieces is one operation with one deadline, so a later piece must not start with a
    fresh copy of the caller's timeout. `outcome` is the last pipeline's, which is the only terminal
    state an envelope can carry and the one a failure between pieces is decorated with.
    """

    gst: Any
    plan: AudioPiecePlan
    clock: Callable[[], int]
    began_ns: int
    interruptions: list[AudioExtractionCancelled]
    outcome: GraphOutcome | None = None
    #: Where the last run's pre-roll found the track beginning, in source time. Reaching PAUSED
    #: decodes the head of the track before any seek, so even a run whose span holds no audio has
    #: seen where the audio starts.
    track_start_ns: int | None = None

    def remaining_seconds(self) -> float:
        """What is left of the caller's budget, or the deadline failure the state wait names."""
        spent = (self.clock() - self.began_ns) / 1_000_000_000
        remaining = self.plan.timeout_seconds - spent
        if remaining > 0:
            return remaining
        # `_STATE_WAIT` builds its failures as `AudioExtractionError`; `deadline()` is typed for every tool.
        raise self._decorated(cast(AudioExtractionError, _STATE_WAIT.deadline()))

    def check_cancelled(self) -> None:
        """Between two pieces there is no pipeline, so this is where a cancel is seen promptly.

        The interruption is recorded the way the runner records its own, because `run_native` raises
        the recorded one in place of the bare cancellation: without it the caller's cancel scope
        unwinds with no bus outcome and no terminal state, which reads as an operation that never
        opened a pipeline.
        """
        try:
            raise_on_cancellation(AudioExtractionCancelled)
        except AudioExtractionCancelled as interruption:
            self.interruptions.append(self._decorated(interruption))
            raise

    def seek_range(self, span: tuple[int, int]) -> tuple[int, int] | None:
        """The range this piece seeks to, or None for the one run that plays the whole source.

        No range asked for and one piece covering everything is the default request and the primary
        use case, and it seeks not at all. Any range, and every piece of a split, carries its own span:
        timestamps are read in source time, so a seek lands where it is aimed and needs no lead.
        """
        if self.plan.requested_range is None and span == (0, self.plan.source_duration_ns):
            return None
        return span

    def extraction(self, pieces: tuple[AudioPieceOutput, ...]) -> AudioExtraction:
        outcome = self.outcome
        if outcome is None:
            # A set has run at least one pipeline by the time it is published, so this is a
            # contradiction rather than an outcome.
            raise _DIAGNOSTICS.incomplete()
        return AudioExtraction(
            pieces=pieces,
            bus_outcome=outcome.bus_outcome,
            pipeline_final_state=outcome.pipeline_final_state,
            gstreamer_version=outcome.gstreamer_version,
        )

    def _decorated(self, failure: _FailureT) -> _FailureT:
        """Attach the last pipeline's diagnostics to a failure raised between two runs."""
        if self.outcome is not None:
            failure.bus_outcome = self.outcome.bus_outcome
            failure.pipeline_final_state = self.outcome.pipeline_final_state
            failure.gstreamer_version = self.outcome.gstreamer_version
        return failure


def _no_audio(error: AudioExtractionError) -> bool:
    return error.code == "NO_AUDIO_STREAM"


class GstAudioExtractor:
    """Extracts a set of uniform pieces, one graph run per piece, in source order.

    One runner, reused across every piece and every request: it holds only the pinned graph and the
    diagnostics, and all per-request state lives in `_PieceRuns` or in the writer.
    """

    def __init__(
        self,
        lifecycle_observer: Callable[[str], None] | None = None,
        clock: Callable[[], int] = monotonic_ns,
    ) -> None:
        self._clock = clock
        self._runner = GraphRunner(_GRAPH, _DIAGNOSTICS, clock=clock, observer=lifecycle_observer)

    async def extract(self, plan: AudioPiecePlan) -> AudioExtraction:
        interruptions: list[AudioExtractionCancelled] = []
        return await run_native(self._extract_sync, plan, interruptions=interruptions)

    def _extract_sync(self, plan: AudioPiecePlan, interruptions: list[AudioExtractionCancelled]) -> AudioExtraction:
        """Every piece the plan admits, in source order, sharing one budget and one lifecycle.

        The native bindings are imported here rather than at module scope, so the fast test layers
        keep running on a bare host and can put something else behind this import.
        """
        initialize_gst()
        # Imported here, on the native thread and after initialize_gst(); each gi.require_version must
        # precede the module it versions.
        # pylint: disable=import-outside-toplevel
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        runs = _PieceRuns(
            gst=Gst,
            plan=plan,
            clock=self._clock,
            began_ns=self._clock(),
            interruptions=interruptions,
        )
        spans = _piece_spans(plan)
        try:
            first = self._run_piece(runs, 0, spans[0])
        except AudioExtractionError as missing:
            # A set whose first span lies wholly before a late-starting track: the pre-roll heard
            # where it begins, so the tiling starts there instead of the set failing for no audio.
            start_ns = runs.track_start_ns
            if not _no_audio(missing) or plan.piece_duration_ns is None or start_ns is None:
                raise
            if not spans[0][1] <= start_ns < spans[-1][1]:
                raise
            spans = _piece_spans(plan, origin_ns=start_ns)
            return runs.extraction(self._tiled_pieces(runs, spans, self._run_piece(runs, 0, spans[0])))
        if plan.piece_duration_ns is None:
            # One piece whose measured span *is* the applied length, which is what a request naming
            # no length asks for. There is no planned geometry for it to drift from.
            return runs.extraction(tuple(_cut_where_the_audio_stops([first])))
        # Re-derived from the origin the run measured rather than the one it was asked for, and
        # extracted again only when that moves the span it should have covered. Both sides of the
        # comparison are *planned* spans: a first piece that merely ended early has nothing to
        # correct, because its own stop is where the audio stopped.
        planned = spans[0]
        spans = _piece_spans(plan, origin_ns=first.piece.actual_start_ns)
        if spans[0] != planned:
            first = self._run_piece(runs, 0, spans[0])
        return runs.extraction(self._tiled_pieces(runs, spans, first))

    def _tiled_pieces(
        self, runs: _PieceRuns, spans: tuple[tuple[int, int], ...], first: _Run
    ) -> tuple[AudioPieceOutput, ...]:
        """Every piece the audio actually reaches, in source order, and no span past it.

        The set ends at the first piece that measured short, because that is where the audio ran out
        — the spans after it would return no samples at all and report a missing stream for a source
        that is merely shorter than its container claims. Whether that piece is published or dropped
        is `_piece_verdict`'s call, and a dropped one leaves its staged slot unused, which the plan
        already admits. A run is still needed to find out: how far the audio reaches is measured, not
        declared.

        **A span with no audio at all ends the set too, unless audio follows it.** The piece before it
        was filled to its stop, so it measured whole, and only a look past the empty span can say
        whether that silence was the end of the audio or a gap longer than a piece: one more run, over
        the rest of the range (`_audio_after`). A gap like that is refused, because a whole span of
        silence has no first sample to place the audio after it by. Either way the verdicts are taken
        again once the silence past the end is cut, so the set the result sees is one `_piece_verdict`
        accepted.
        """
        measured = [first]
        if _piece_verdict(0, spans[0], first.piece, None) == "tiles":
            for index, span in enumerate(spans[1:], start=1):
                runs.check_cancelled()
                try:
                    run = self._run_piece(runs, index, span)
                except AudioExtractionError as missing:
                    if not _no_audio(missing):
                        raise
                    if self._audio_after(runs, index, (span[0], spans[-1][1])):
                        raise AudioExtractionError(
                            "UNSUPPORTED_MEDIA",
                            f"Audio piece {index} has no audio between {span[0]} and {span[1]} ns, and the "
                            "audio resumes after it: a gap longer than a piece cannot be placed.",
                        ) from missing
                    break
                verdict = _piece_verdict(index, span, run.piece, measured[-1].piece.actual_end_ns)
                if verdict == "covers-nothing-new":
                    break
                measured.append(run)
                if verdict == "ends-the-set":
                    break
        pieces: list[AudioPieceOutput] = []
        for index, piece in enumerate(_cut_where_the_audio_stops(measured)):
            verdict = _piece_verdict(index, spans[index], piece, pieces[-1].actual_end_ns if pieces else None)
            if verdict == "covers-nothing-new":
                break
            pieces.append(piece)
            if verdict == "ends-the-set":
                break
        return tuple(pieces)

    def _audio_after(self, runs: _PieceRuns, index: int, rest: tuple[int, int]) -> bool:
        """Whether any audio follows an empty span: a gap if so, the end of the audio if not.

        The run writes into the empty span's own staged slot, which that span left unused.
        """
        try:
            self._run_piece(runs, index, rest)
        except AudioExtractionError as missing:
            if _no_audio(missing):
                return False
            raise
        return True

    def _run_piece(self, runs: _PieceRuns, index: int, span: tuple[int, int]) -> _Run:
        """One piece: a fresh writer, one whole pipeline lifecycle, and its own measurement.

        The writer is per run and never reused. Its accumulators are what a pre-rolled buffer has
        already touched, so a survivor would report a piece starting before the sample it was seeked
        to — and `reset` only clears what one run counted before its own seek.

        **A piece cut short while its track runs on is refused.** `audiorate` fills a piece to its
        segment's stop and `_fitted_to_span` pads what it leaves, so on a timeline read in source time
        nothing legitimate leaves such a piece short. One that is anyway has samples and timestamps
        that disagree, and ending the set there would hand back part of the audio as all of it.
        """
        output_path = runs.plan.output_paths[index]
        writer = _AudioWriter(
            runs.plan.source_path, output_path, span, runs.seek_range(span), fills_from_start=index > 0
        )
        try:
            runs.outcome = self._runner.run(
                runs.gst,
                writer,
                stream_index=runs.plan.stream_index,
                timeout_seconds=runs.remaining_seconds(),
                interruptions=runs.interruptions,
            )
        finally:
            runs.track_start_ns = writer.track_start_ns
        measured = _quantised_to_span(span, _measured_piece(index, writer))
        piece = _fitted_to_span(output_path, span, measured, track_continues=writer.track_continues)
        if writer.track_continues and piece.actual_start_ns == span[0] and piece.actual_end_ns < span[1]:
            raise AudioExtractionError(
                "UNSUPPORTED_MEDIA",
                f"Audio piece {index} ends at {piece.actual_end_ns} ns, inside the {span[0]} to {span[1]} ns "
                "it was extracted for, while the source's audio track continues past it. Its samples and "
                "its timestamps disagree, so the rest of the audio cannot be placed.",
            )
        return _Run(piece, output_path, writer.filled_from_ns)
