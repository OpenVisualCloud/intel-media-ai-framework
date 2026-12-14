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

**The tiling is re-derived from the origin the first run measured**, because an audio stream can begin
after the instant a seek asked for. Planned from the requested origin, the first piece would then be
short — and a short *first* piece is exactly what the result's geometry validator refuses — so the
whole tiling moves to the measured origin and the first piece is extracted once more against the
corrected stop.

**A seek then has to be led, because ordinary AAC does not land where it is aimed.** A track carrying
an encoder-delay edit list delivers its first sample one codec frame after any instant a seek asks for
— 21 333 333 ns for the 1024-sample frame of a 48 kHz track, measured in the pinned image on
2026-09-04 against the admitted basketball footage at six different targets, where it was the same
figure every time and the whole delivered window moved with it. Refusing that is refusing to split
ordinary media, so the skip is *measured* on the corrected first run, where it is the only thing left
between what the seek asked for and what arrived, and every seek after it is issued that much early.
The committed two-second fixture shows none of it, which is why the figure is measured rather than
assumed: `_measured_seek_lead_ns` owns that reasoning.

**Two residues of the same grid are then quantized rather than refused**, because neither is drift and
both are below anything the contract can express. `_quantised_to_span` puts a start that landed within
one 16 kHz sample onto the instant the tiling names — integer arithmetic from a truncated origin
against the track's own fractional grid produces a nanosecond either way, deep in a set — and
`_trimmed_to_span` takes one sample off a piece that ended long, which happens where a segment stop
falls inside a codec frame and the 48 kHz frame and the 16 kHz sample share no grid.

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
from dataclasses import dataclass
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
        ("resample", "audioresample"),
        ("caps", "capsfilter"),
        ("encoder", "wavenc"),
        ("sink", "filesink"),
    ),
    static_links=(
        ("convert", "resample"),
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
        seek_range: tuple[int, int] | None,
    ) -> None:
        self._source_path = source_path
        self._output_path = output_path
        self._seek_range = seek_range
        self._gst: Any = None
        self._tracker = AudioTimestampTracker()
        self._discontinuity = False
        self.sample_count = 0
        self.first_pts_ns: int | None = None

    def configure(self, gst: Any, elements: dict[str, Any]) -> None:
        elements["source"].set_property("location", str(self._source_path))
        elements["caps"].set_property(
            "caps",
            gst.Caps.from_string("audio/x-raw,format=S16LE,rate=16000,channels=1,layout=interleaved"),
        )
        elements["sink"].set_property("location", str(self._output_path))
        elements["sink"].set_property("sync", False)

    def attach(self, gst: Any, elements: dict[str, Any], lifecycle: GstPipelineLifecycle) -> None:
        self._gst = gst
        sample_pad = elements["caps"].get_static_pad("src")
        lifecycle.track_probe(sample_pad, sample_pad.add_probe(gst.PadProbeType.BUFFER, self._count_samples))

    def _count_samples(self, _pad: Any, info: Any) -> Any:
        gst = self._gst
        buffer = info.get_buffer()
        if buffer is None:
            return gst.PadProbeReturn.OK
        buffer_sample_count = buffer.get_size() // _BYTES_PER_SAMPLE
        pts_ns = None if buffer.pts == gst.CLOCK_TIME_NONE else int(buffer.pts)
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

    def consume(self, slice_ns: int) -> Consumption:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        """Nothing to take: the probe above already ran on the streaming thread."""
        return READ_THE_BUS

    def end_of_stream(self) -> None:
        """The sink writes until the source ends, so the source ending is how this succeeds."""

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


def _measured_seek_lead_ns(span: tuple[int, int], measured: AudioPieceOutput) -> int:
    """How far past its seek a run's first sample landed, which is what a later seek must lead by.

    **Ordinary AAC lands late, and the amount is a property of the source rather than of this tool.**
    An encoder-delay edit list makes a seek to any instant inside the track deliver its first sample
    one codec frame later — 21 333 333 ns for the 1024-sample frame of a 48 kHz track, measured in the
    pinned image on 2026-09-04 against `basketball_demo_small_g60.mp4` at six different targets, where
    it was the same figure every time and the whole delivered window moved with it. The committed
    two-second fixture shows none of it. So neither zero nor one frame can be assumed, and the figure
    is read off a run that asked for a sample it had already seen delivered.

    Negative is impossible from a seek — nothing earlier than the instant asked for is delivered, and a
    track that begins later moves the *origin* rather than this — so a landing at or before the seek
    means there is nothing to compensate.
    """
    return max(0, measured.actual_start_ns - span[0])


def trim_to_samples(path: Path, keep_samples: int) -> None:
    """Drop everything past `keep_samples` frames from a staged WAV, in place.

    Read and rewritten through the standard library rather than by editing the two size fields, for
    `wave_format_of`'s reason: a chunk layout is a format somebody else already implemented correctly,
    and an assumed offset would corrupt a file whose header sits somewhere else. The file is a private
    staging file at this point — publication is what makes an artifact immutable — so rewriting it is
    not a rewrite of anything a caller has seen.
    """
    with closing(wave.open(str(path), "rb")) as staged:
        parameters = staged.getparams()
        frames = staged.readframes(keep_samples)
    with closing(wave.open(str(path), "wb")) as rewritten:
        rewritten.setnchannels(parameters.nchannels)
        rewritten.setsampwidth(parameters.sampwidth)
        rewritten.setframerate(parameters.framerate)
        rewritten.writeframes(frames)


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
    return AudioPieceOutput(
        output_index=measured.output_index,
        sample_count=measured.sample_count,
        actual_start_ns=span[0],
        actual_end_ns=span[0] + measured.sample_count * _NS_PER_AUDIO_SAMPLE,
    )


def _trimmed_to_span(path: Path, span: tuple[int, int], measured: AudioPieceOutput) -> AudioPieceOutput:
    """The piece as its span holds it, with a one-sample overshoot taken off the file.

    **Why an overshoot happens at all, once the seek is led.** The 48 kHz codec frame and the 16 kHz
    output sample do not share a grid — 21 333 333⅓ ns against 62 500 ns — so where a segment stop
    falls inside a frame decides whether one more output sample rounds in. Measured in the same
    container run as the skip: pieces 1 and 2 of a six-piece set came back one sample long and pieces
    0, 3 and 4 came back exact, from stops computed the same way. No stop avoids it for every piece at
    once, so the sample is removed rather than the set refused.

    **Only one sample, and only past the admissible end.** Anything further came from a segment the
    pipeline did not honour, which `_piece_verdict` still reports: audio nobody asked for is a media
    failure worth naming, not bytes to discard quietly.
    """
    overshoot_ns = measured.actual_end_ns - _highest_admissible_end_ns(span)
    drop_samples = overshoot_ns // _NS_PER_AUDIO_SAMPLE
    if drop_samples != 1:
        # Nothing to drop below a whole sample — `_quantised_to_span` has already put the start on the
        # grid, so what is left is under the resolution of the format. More than one is a segment the
        # pipeline did not honour, which `_piece_verdict` reports rather than this discarding quietly.
        return measured
    keep_samples = measured.sample_count - drop_samples
    trim_to_samples(path, keep_samples)
    return AudioPieceOutput(
        output_index=measured.output_index,
        sample_count=keep_samples,
        actual_start_ns=measured.actual_start_ns,
        actual_end_ns=measured.actual_start_ns + keep_samples * _NS_PER_AUDIO_SAMPLE,
    )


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
    damaged — so a piece whose measured end is inside its span means the audio ran out there. The
    contract already admits exactly that: the last piece covers no more than `piece_duration_ns`,
    and `actual_source_range` is derived from what was measured. The spans after it lie past the end
    of the audio and would come back as a missing stream for a source that is merely shorter than
    its container claims, so the set stops here.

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
    )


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
    #: How much earlier than the span it must deliver every seek is issued, measured rather than
    #: assumed. `_measured_seek_lead_ns` explains what it compensates for and why it cannot be a
    #: constant; zero is a source whose seeks land where they were aimed, which is most of them.
    seek_lead_ns: int = 0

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
        use case, and it seeks not at all. Any range, and every piece of a split, carries its own span.

        **Both ends move by the measured lead, and neither by anything else.** A seek satisfied one
        codec frame late delivers the whole window that late, so leading only the start would buy an
        exact start and a piece a frame too long.
        """
        if self.plan.requested_range is None and span == (
            0,
            self.plan.source_duration_ns,
        ):
            return None
        if self.seek_lead_ns == 0:
            return span
        return max(0, span[0] - self.seek_lead_ns), max(0, span[1] - self.seek_lead_ns)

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
        first = self._run_piece(runs, 0, spans[0])
        if plan.piece_duration_ns is None:
            # One piece whose measured span *is* the applied length, which is what a request naming
            # no length asks for. There is no planned geometry for it to drift from.
            return runs.extraction((first,))
        # Re-derived from the origin the run measured rather than the one it was asked for, and
        # extracted again only when that moves the span it should have covered. Both sides of the
        # comparison are *planned* spans: a first piece that merely ended early has nothing to
        # correct, because its own stop is where the audio stopped.
        planned = spans[0]
        spans = _piece_spans(plan, origin_ns=first.actual_start_ns)
        if spans[0] != planned:
            first = self._run_piece(runs, 0, spans[0])
            first = self._led_first_piece(runs, spans[0], first)
        return runs.extraction(self._tiled_pieces(runs, spans, first))

    def _led_first_piece(self, runs: _PieceRuns, span: tuple[int, int], measured: AudioPieceOutput) -> AudioPieceOutput:
        """The first piece again, with the seek led by the skip this source turns out to have.

        **Measured on the corrected run rather than on the first one**, and that is the whole reason
        there are two. The first run's landing conflates two different facts — an audio track that
        begins after the instant asked for, and a seek that is satisfied late — and leading by their
        sum would over-correct every piece of a track that merely starts late. The corrected run asks
        for the origin it just measured, so whatever it misses it by is the skip alone.

        A skip of zero is the ordinary case and costs nothing: the piece already covers its span.
        """
        lead_ns = _measured_seek_lead_ns(span, measured)
        if lead_ns == 0:
            return measured
        runs.seek_lead_ns = lead_ns
        return self._run_piece(runs, 0, span)

    def _tiled_pieces(
        self, runs: _PieceRuns, spans: tuple[tuple[int, int], ...], first: AudioPieceOutput
    ) -> tuple[AudioPieceOutput, ...]:
        """Every piece the audio actually reaches, in source order, and no span past it.

        The set ends at the first piece that measured short, because that is where the audio ran out
        — the spans after it would return no samples at all and report a missing stream for a source
        that is merely shorter than its container claims. Whether that piece is published or dropped
        is `_piece_verdict`'s call, and a dropped one leaves its staged slot unused, which the plan
        already admits. A run is still needed to find out: how far the audio reaches is measured, not
        declared.
        """
        pieces = [first]
        if _piece_verdict(0, spans[0], first, None) != "tiles":
            return tuple(pieces)
        for index, span in enumerate(spans[1:], start=1):
            runs.check_cancelled()
            piece = self._run_piece(runs, index, span)
            verdict = _piece_verdict(index, span, piece, pieces[-1].actual_end_ns)
            if verdict == "covers-nothing-new":
                break
            pieces.append(piece)
            if verdict == "ends-the-set":
                break
        return tuple(pieces)

    def _run_piece(self, runs: _PieceRuns, index: int, span: tuple[int, int]) -> AudioPieceOutput:
        """One piece: a fresh writer, one whole pipeline lifecycle, and its own measurement.

        The writer is per run and never reused. Its accumulators are what a pre-rolled buffer has
        already touched, so a survivor would report a piece starting before the sample it was seeked
        to — and `reset` only clears what one run counted before its own seek.
        """
        output_path = runs.plan.output_paths[index]
        writer = _AudioWriter(runs.plan.source_path, output_path, runs.seek_range(span))
        runs.outcome = self._runner.run(
            runs.gst,
            writer,
            stream_index=runs.plan.stream_index,
            timeout_seconds=runs.remaining_seconds(),
            interruptions=runs.interruptions,
        )
        measured = _quantised_to_span(span, _measured_piece(index, writer))
        return _trimmed_to_span(output_path, span, measured)
