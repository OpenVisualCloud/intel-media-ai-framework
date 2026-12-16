# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The GStreamer adapter for `clip_video`: one source range, one playable MP4.

Three graphs and two alignments, and the difference between the alignments is the whole cost model. A
keyframe-aligned clip **decodes nothing** — the parser hands compressed access units straight to the
muxer — so it is near-instant and lossless, and its start moves back to an access point at or before
the request. A frame-exact clip decodes, drops the frames before the requested start, and re-encodes
from there, so it is slower and lossy.

The third graph is the keyframe alignment's first phase. Two things cannot be decided one buffer at a
time — **which** access point the clip may open at, and whether the stream arrives in presentation
order at all — so both are resolved first, in a graph that ends in `fakesink` and may therefore be
seeked. `ClipSourceSurvey` owns those two decisions and `ClipGate` the copying one.

**No graph that ends in a muxer is ever seeked.** A flushing seek there returns success, reaches a
clean end of stream, and writes a plausible file that will not open — at every placement, differently
each time, so a header or byte-prefix check passes two of the three broken files. The range
is gated on a pad instead, and the produced artifact is proved by opening it.

The build, start, bus, and teardown sequence lives in `gst_graph.py`, which every demuxing
operation shares.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic_ns
from typing import Any

from media_mcp.pipelines.clip import (
    ClipPlan,
    ClipWindow,
    VideoClip,
    VideoClipCancelled,
    VideoClipError,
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
    AccessUnit,
    StateWaitDiagnostics,
    access_unit,
    initialize_gst,
    run_native,
)
from media_mcp.pipelines.lifecycle import GstPipelineLifecycle
from media_mcp.pipelines.mp4_timestamps import normalise_mp4_timestamps

VIDEO_ENCODER_ELEMENT = "openh264enc"
_MISSING_VIDEO_MESSAGE = "The media source does not contain a video stream to clip."
_STATE_WAIT = StateWaitDiagnostics(
    error_type=VideoClipError,
    deadline_message="Video clipping exceeded its deadline.",
    startup_message="The clip pipeline failed to start.",
    missing_stream_code="NO_VIDEO_STREAM",
    missing_stream_message=_MISSING_VIDEO_MESSAGE,
    reports_observed_bus_outcome=False,
)
# The first phase of a remux: survey the requested range before copying it, with no muxer in the
# graph so a seek is safe here. A `KEY_UNIT` seek to that range delivers the access units the copy
# is about to make, starting at the access point at or before the requested start, and nothing is
# decoded — so the survey costs a parse of the range rather than a second copy of it.
LOCATE_ELEMENTS = ("filesrc", "qtdemux", "h264parse", "fakesink")
_LOCATE_GRAPH = GraphSpec(
    name="clip-video-locate-access-point",
    elements=(
        ("source", "filesrc"),
        ("demux", "qtdemux"),
        ("parse", "h264parse"),
        ("sink", "fakesink"),
    ),
    static_links=(("parse", "sink"),),
    demux_media_prefix="video/",
    demux_downstream="parse",
    decoded=None,
)
# The remux graph: nothing decodes, so `decoded` is None and the runner links one dynamic pad.
REMUX_ELEMENTS = ("filesrc", "qtdemux", "h264parse", "mp4mux", "filesink")
_REMUX_GRAPH = GraphSpec(
    name="clip-video-remux",
    elements=(
        ("source", "filesrc"),
        ("demux", "qtdemux"),
        ("parse", "h264parse"),
        ("mux", "mp4mux"),
        ("sink", "filesink"),
    ),
    static_links=(("parse", "mux"), ("mux", "sink")),
    demux_media_prefix="video/",
    demux_downstream="parse",
    decoded=None,
)
# The re-encoding graph. `openh264enc` is named explicitly because it is the pinned runtime's only
# H.264 encoder and its rank is marginal, so nothing would auto-plug it — and a pinned graph is
# what lets the element set travel as lineage.
REENCODE_ELEMENTS = (
    "filesrc",
    "qtdemux",
    "decodebin3",
    "videoconvert",
    VIDEO_ENCODER_ELEMENT,
    "h264parse",
    "mp4mux",
    "filesink",
)
_REENCODE_GRAPH = GraphSpec(
    name="clip-video-reencode",
    elements=(
        ("source", "filesrc"),
        ("demux", "qtdemux"),
        ("decoder", "decodebin3"),
        ("convert", "videoconvert"),
        ("encoder", VIDEO_ENCODER_ELEMENT),
        ("parse", "h264parse"),
        ("mux", "mp4mux"),
        ("sink", "filesink"),
    ),
    static_links=(
        ("convert", "encoder"),
        ("encoder", "parse"),
        ("parse", "mux"),
        ("mux", "sink"),
    ),
    demux_media_prefix="video/",
    demux_downstream="decoder",
    decoded=DecodedBranch(decoder="decoder", media_prefix="video/x-raw", downstream="convert"),
)
_DIAGNOSTICS = GraphDiagnostics(
    state_wait=_STATE_WAIT,
    cancellation_type=VideoClipCancelled,
    unavailable_code="MEDIA_CORRUPT",
    unavailable_message="The clip pipeline is unavailable.",
    link_code="MEDIA_CORRUPT",
    link_message="The clip pipeline cannot be linked.",
    seek_code="MEDIA_CORRUPT",
    seek_message="The requested clip range is unavailable.",
    incomplete_code="MEDIA_CORRUPT",
    incomplete_message="Video clipping did not complete.",
)


@dataclass
class ClipSourceSurvey:
    """What the copying pass has to be told before it sees a single buffer.

    Two facts, and neither can be decided one buffer at a time downstream, which is the reason a
    remux has two phases:

    - **Where it may open** — the latest access point at or before the requested start. A pad gate
      cannot know whether a later access point still precedes the request, so a single-pass gate
      opens at the *file's* first one and hands back a clip covering everything up to the requested
      end. Measured in the pinned image: a request at 1.2 s of `h264-aac-2s.mp4` produced a clip
      starting at 0, which is not the preceding access point.
    - **Whether the stream reorders** — whether presentation order differs from decode order, which
      decides how the end may close. This one cannot be detected in time to act on either: with
      `I(0) P(3) B(1) B(2)` and an end at 2.5 s, `P(3)` is already dropped for its high
      presentation timestamp by the time `B(1)` shows the timestamps running backwards, and `B(1)`
      references it.

    Pure, and the whole first-phase decision: `observe` takes one `AccessUnit`.
    """

    requested_start_ns: int
    located_ns: int | None = None
    reordered: bool = False
    observed_frame_count: int = 0
    _greatest_pts_ns: int | None = field(default=None, init=False)

    def observe(self, unit: AccessUnit) -> None:
        self.observed_frame_count += 1
        self._observe_order(unit)
        pts_ns = unit.pts_ns
        if pts_ns is None or not unit.access_point or pts_ns > self.requested_start_ns:
            return
        if self.located_ns is None or pts_ns > self.located_ns:
            self.located_ns = pts_ns

    def _observe_order(self, unit: AccessUnit) -> None:
        """Either of two signals proves the buffers do not arrive in presentation order.

        A decode timestamp differing from the presentation timestamp is the earlier of the two: it
        is set on the first reordered buffer, before any timestamp has run backwards. A
        presentation timestamp below one already seen is the direct evidence, and it is read too
        because the seeked window may end before the buffer that would run backwards arrives.

        A stream whose every timestamp is delayed by the same constant would be reported as
        reordered although its order is preserved. That direction is the safe one — the end then
        closes on an access point instead of mid-group, which costs a longer clip and no
        correctness — and the opposite mistake writes a clip whose trailing frames cannot be
        decoded.
        """

        pts_ns = unit.pts_ns
        if pts_ns is None:
            return
        if (unit.dts_ns is not None and unit.dts_ns != pts_ns) or (
            self._greatest_pts_ns is not None and pts_ns < self._greatest_pts_ns
        ):
            self.reordered = True
        if self._greatest_pts_ns is None or pts_ns > self._greatest_pts_ns:
            self._greatest_pts_ns = pts_ns

    def reset(self) -> None:
        self.located_ns = None
        self.reordered = False
        self.observed_frame_count = 0
        self._greatest_pts_ns = None


@dataclass
class ClipGate:
    """Which buffers belong in the clip, and where it actually starts and ends.

    Pure over the three facts a buffer carries — its access-point flag, its presentation timestamp,
    and its duration — plus where the clip is to open and where it must stop, so the whole cutting
    policy is provable with no media. The adapter's pad probe only translates a native buffer into
    those values.

    `open_at_ns` is the resolved start rather than the caller's request: the located access point
    for a remux, the requested nanosecond for a re-encode. `require_access_point` is what keeps a
    remux legal — opening on a delta unit would write a clip whose first frame cannot be decoded.
    `reordered` is the survey's verdict on the source and decides how the end may close; it is
    always false for a re-encode, whose gate sits on decoded frames in presentation order.

    **The actual start and end are measured, never echoed**: the least and the greatest
    presentation extent among the copied access units. A remux's start may be well before the
    requested one and its end after it, and the result reports both rather than capping either.

    One limit is recorded rather than assumed away: the access-point flag cannot say whether a group
    of pictures is *open*, so the start boundary of a reordered source that references across an
    access point stays unproven, a residual risk this module accepts.
    """

    open_at_ns: int
    stop_ns: int
    require_access_point: bool
    reordered: bool = False
    frame_count: int = 0
    observed_frame_count: int = 0
    actual_start_ns: int | None = None
    lost_unstamped_frame: bool = False
    lost_unmeasured_frame: bool = False
    discontinuous: bool = False
    _end_ns: int | None = field(default=None, init=False)
    _previous_decode_ns: int | None = field(default=None, init=False)
    _closed: bool = field(default=False, init=False)

    def admit(self, unit: AccessUnit) -> bool:
        """Whether this buffer is copied into the clip."""

        # Counted before any verdict, because "no buffer ever arrived" and "no buffer belonged in
        # the range" are different failures and only positive evidence separates them.
        self.observed_frame_count += 1
        if self._closed:
            # What a copied stream must be is a **prefix in decode order**. Once the clip has
            # closed, a later buffer is not a candidate again however it is timestamped — which is
            # the whole difference between this and comparing every buffer against the end.
            return False
        pts_ns = unit.pts_ns
        if pts_ns is None:
            # Unplaceable on the timeline. Before the clip opens it is simply not the frame being
            # waited for; inside the clip it would be a hole nothing else could report.
            self.lost_unstamped_frame = self.lost_unstamped_frame or self.is_open
            return False
        if not self.is_open and not self._opens_at(pts_ns, unit.access_point):
            return False
        if self._closes_at(pts_ns, unit.access_point):
            self._closed = True
            return False
        self._record(unit, pts_ns)
        return True

    @property
    def is_open(self) -> bool:
        return self.actual_start_ns is not None

    @property
    def actual_end_ns(self) -> int | None:
        """Where the copied bytes really end: the greatest admitted presentation extent.

        **This describes the bytes and not the request, so it is never clamped to the requested
        end.** Clamping published a range the artifact itself outlasted — the frame presenting just
        inside the requested end still occupies its own duration past it — and a caller comparing
        the file's duration against the range it was given would have found the file longer than
        its own contract. Two things can therefore put it after the requested end, both reported
        rather than hidden: that final frame's duration in either alignment, and a whole group of
        pictures in `keyframe` alignment on a reordered source.

        It is the greatest extent rather than the last arriving one because a reordered stream's
        final admitted buffer is not the one that presents last.
        """

        return self._end_ns

    def _opens_at(self, pts_ns: int, access_point: bool) -> bool:
        if self.require_access_point and not access_point:
            return False
        return pts_ns >= self.open_at_ns

    def _closes_at(self, pts_ns: int, access_point: bool) -> bool:
        """Where the copied prefix stops, which is not the same question in both orders.

        In presentation order the clip ends at the first buffer at or after the requested end, and
        that is frame-exact. In decode order it cannot be: the buffer presenting past the end may
        be the reference for buffers that present *inside* it and arrive later, so dropping it
        writes frames that cannot be decoded. A group of pictures beginning at an access point
        depends on nothing before it, so the next access point at or after the requested end is the
        first place a reordered stream can close without breaking a reference — and the clip then
        really does end there, which `actual_end_ns` reports.
        """

        if pts_ns < self.stop_ns:
            return False
        return access_point or not self.reordered

    def _record(self, unit: AccessUnit, pts_ns: int) -> None:
        self.frame_count += 1
        if self.actual_start_ns is None or pts_ns < self.actual_start_ns:
            self.actual_start_ns = pts_ns
        self._observe_continuity(unit)
        duration_ns = unit.duration_ns
        if duration_ns is None or duration_ns <= 0:
            # Where the clip ends would otherwise be unmeasurable, and the requested end is the
            # request rather than a measurement. `finish` refuses the clip, as frame sampling
            # refuses a frame with no duration.
            self.lost_unmeasured_frame = True
            return
        end_ns = pts_ns + duration_ns
        if self._end_ns is None or end_ns > self._end_ns:
            self._end_ns = end_ns

    def _observe_continuity(self, unit: AccessUnit) -> None:
        """A gap in the copied stream, told apart from ordinary reordering.

        Monotonicity is judged on decode timestamps where the stream provides them: presentation
        timestamps run backwards on every reordered stream, and reordering is not a gap. The first
        admitted unit's flag is ignored, exactly as `FrameTimestampTracker` ignores it — a stream's
        first buffer always carries it.
        """

        decode_ns = unit.pts_ns if unit.dts_ns is None else unit.dts_ns
        if self._previous_decode_ns is not None and (
            unit.discontinuity or (decode_ns is not None and decode_ns <= self._previous_decode_ns)
        ):
            self.discontinuous = True
        if decode_ns is not None:
            self._previous_decode_ns = decode_ns

    def reset(self) -> None:
        self.frame_count = 0
        self.observed_frame_count = 0
        self.actual_start_ns = None
        self.lost_unstamped_frame = False
        self.lost_unmeasured_frame = False
        self.discontinuous = False
        self._end_ns = None
        self._previous_decode_ns = None
        self._closed = False


class _ClipSurveyReader:
    """Reads the range about to be copied and reports the two facts the copy cannot decide itself.

    A seek is legitimate here and nowhere else in this module: this graph ends in `fakesink`, and
    the same seek was measured writing an unopenable file once
    a muxer is downstream. `KEY_UNIT` snaps to an access point at or before the requested time, and
    the buffers it then delivers carry their own timestamps and flags, so both answers are read off
    the stream rather than inferred from what was asked for.
    """

    waits_for_output = False

    def __init__(self, source_path: Path, window: ClipWindow) -> None:
        self._source_path = source_path
        self._window = window
        self._gst: Any = None
        self.survey = ClipSourceSurvey(window.start_ns)

    def configure(self, gst: Any, elements: dict[str, Any]) -> None:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        elements["source"].set_property("location", str(self._source_path))
        elements["sink"].set_property("sync", False)

    def attach(self, gst: Any, elements: dict[str, Any], lifecycle: GstPipelineLifecycle) -> None:
        self._gst = gst
        parse_pad = elements["parse"].get_static_pad("src")
        lifecycle.track_probe(parse_pad, parse_pad.add_probe(gst.PadProbeType.BUFFER, self._observe))

    def _observe(self, _pad: Any, info: Any) -> Any:
        gst = self._gst
        buffer = info.get_buffer()
        if buffer is not None:
            self.survey.observe(access_unit(gst, buffer))
        return gst.PadProbeReturn.OK

    def seek(self, gst: Any) -> SeekRequest | None:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        """The requested range, snapped back to the access point at or before its start.

        The window is the range the copying pass is about to write, and not a narrower one, because
        the reordering verdict has to hold over all of it: a stream whose presentation order breaks
        near the requested end is exactly the case a clip must survive, and a window ending earlier
        would report on a region the end boundary is not in. Nothing decodes, so this costs a parse
        of the range rather than a second copy of it.

        The runner aims the seek a lead before the start (`gst_graph.KEY_UNIT_SEEK_LEAD_NS`): aimed at
        the start itself, on a B-frame source it opens at the keyframe presenting *after* the start,
        and the survey then finds no access point at or before it. This graph decodes nothing, so the
        lead's units are all read rather than gated.
        """

        return SeekRequest(
            start_ns=self._window.start_ns,
            stop_ns=self._window.stop_ns,
            accurate=False,
        )

    def reset(self) -> None:
        self.survey.reset()

    def consume(self, slice_ns: int) -> Consumption:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        return READ_THE_BUS

    def end_of_stream(self) -> None:
        """The seek bounds the survey, so the segment ending is how this phase succeeds."""

    def finish(self) -> None:
        if self.survey.observed_frame_count == 0:
            raise _STATE_WAIT.missing_stream()
        if self.survey.located_ns is None:
            raise VideoClipError(
                "UNSUPPORTED_MEDIA",
                "The video stream has no access point at or before the requested start.",
            )

    def release(self) -> None:
        self._gst = None


class _ClipWriter:
    """Gates the resolved range onto the muxer, from a probe on the pad ahead of it.

    The artifact is produced by the sink rather than pulled, so there is nothing to consume: the
    probe is the whole observation and the runner's bus read is what waits.
    """

    waits_for_output = False

    def __init__(
        self,
        plan: ClipPlan,
        *,
        gate_element: str,
        open_at_ns: int,
        reordered: bool,
    ) -> None:
        self._plan = plan
        self._gate_element = gate_element
        self._gst: Any = None
        self.gate = ClipGate(
            open_at_ns=open_at_ns,
            stop_ns=plan.window.stop_ns,
            require_access_point=plan.window.align_start_to_access_point,
            reordered=reordered,
        )

    def configure(self, gst: Any, elements: dict[str, Any]) -> None:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        elements["source"].set_property("location", str(self._plan.source_path))
        elements["sink"].set_property("location", str(self._plan.output_path))
        elements["sink"].set_property("sync", False)
        if self._plan.encoder is not None:
            elements["encoder"].set_property("bitrate", self._plan.encoder.bitrate_bps)

    def attach(self, gst: Any, elements: dict[str, Any], lifecycle: GstPipelineLifecycle) -> None:
        self._gst = gst
        gate_pad = elements[self._gate_element].get_static_pad("src")
        lifecycle.track_probe(gate_pad, gate_pad.add_probe(gst.PadProbeType.BUFFER, self._gate))

    def _gate(self, _pad: Any, info: Any) -> Any:
        gst = self._gst
        buffer = info.get_buffer()
        if buffer is None:
            return gst.PadProbeReturn.DROP
        admitted = self.gate.admit(access_unit(gst, buffer))
        return gst.PadProbeReturn.OK if admitted else gst.PadProbeReturn.DROP

    def seek(self, gst: Any) -> SeekRequest | None:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        """Never. Both graphs end in a muxer, and a seek there corrupts the container."""

        return None

    def reset(self) -> None:
        self.gate.reset()

    def consume(self, slice_ns: int) -> Consumption:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        """Nothing to take: the probe above already ran on the streaming thread."""

        return READ_THE_BUS

    def end_of_stream(self) -> None:
        """The muxer needs the whole source read, so the source ending is how this succeeds."""

    def finish(self) -> None:
        if self.gate.lost_unstamped_frame:
            raise VideoClipError(
                "UNSUPPORTED_MEDIA",
                "The video stream contains an access unit with no presentation timestamp.",
            )
        if self.gate.lost_unmeasured_frame:
            # Without a duration on every copied unit, where the clip ends is unmeasurable, and the
            # requested end is the caller's own request rather than an observation of the media.
            # Refused for the same reason frame sampling refuses a frame with no duration.
            raise VideoClipError(
                "UNSUPPORTED_MEDIA",
                "The video stream does not provide access unit durations.",
            )
        if self.gate.frame_count == 0:
            # Which of the two it is has to come from positive evidence: a buffer that arrived and
            # fell outside the window is a range the media cannot serve, while no buffer at all is
            # the only missing-stream evidence this side of the running state. The service refuses a
            # source with no video stream from discovered metadata long before here, so that branch
            # is the pipeline's own backstop rather than the route a caller takes.
            if self.gate.observed_frame_count > 0:
                raise VideoClipError(
                    "UNSUPPORTED_MEDIA",
                    "The requested clip range contains no video frames.",
                )
            raise _STATE_WAIT.missing_stream()

    def release(self) -> None:
        self._gst = None


@dataclass(frozen=True)
class _SurveyedSource:
    """The first phase's whole result: where to open, how to close, and what it proved.

    The `GraphOutcome` is kept rather than discarded because a budget exhausted between the two
    phases still has a pipeline to report on — one that was built, reached end of stream, and was
    driven to `NULL`. A failure reporting nothing there is indistinguishable from a deadline that
    expired before any pipeline existed, which is a different event.
    """

    open_at_ns: int
    reordered: bool
    outcome: GraphOutcome


class GstVideoClipper:
    """Cuts one range, in one phase for a re-encode and two for a remux.

    The remux runs a seeked, muxer-free phase first to survey the range — which access point it may
    open at, and whether the stream arrives in presentation order — then the muxing phase with
    those answers. The two phases are sequential and each is one pipeline
    with its own lifecycle driven to `NULL` before the next begins, so one clip never has two live
    pipelines and one capacity slot still bounds the whole operation. A caller's lifecycle observer
    therefore sees two `PLAYING`/`NULL` cycles for a keyframe-aligned clip and one for an exact one.
    """

    def __init__(
        self,
        lifecycle_observer: Callable[[str], None] | None = None,
        clock: Callable[[], int] = monotonic_ns,
    ) -> None:
        self._clock = clock
        self._locate_runner = GraphRunner(_LOCATE_GRAPH, _DIAGNOSTICS, clock=clock, observer=lifecycle_observer)
        self._remux_runner = GraphRunner(_REMUX_GRAPH, _DIAGNOSTICS, clock=clock, observer=lifecycle_observer)
        self._reencode_runner = GraphRunner(_REENCODE_GRAPH, _DIAGNOSTICS, clock=clock, observer=lifecycle_observer)

    async def clip(self, plan: ClipPlan) -> VideoClip:
        interruptions: list[VideoClipCancelled] = []
        return await run_native(self._clip_sync, plan, interruptions=interruptions)

    def _clip_sync(self, plan: ClipPlan, interruptions: list[VideoClipCancelled]) -> VideoClip:
        initialize_gst()
        # pylint: disable=import-outside-toplevel  # the bindings load only on the native thread, after `initialize_gst`
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        began_ns = self._clock()
        remuxing = plan.window.align_start_to_access_point
        surveyed = self._survey_source(Gst, plan, interruptions) if remuxing else None
        writer = _ClipWriter(
            plan,
            gate_element="parse" if remuxing else "convert",
            open_at_ns=(plan.window.start_ns if surveyed is None else surveyed.open_at_ns),
            # A re-encode gates decoded frames, which arrive in presentation order however the
            # source was encoded, so its end stays frame-exact on a reordered source too.
            reordered=surveyed is not None and surveyed.reordered,
        )
        runner = self._remux_runner if remuxing else self._reencode_runner
        outcome = runner.run(
            Gst,
            writer,
            stream_index=0,
            timeout_seconds=self._remaining_seconds(plan, began_ns, surveyed),
            interruptions=interruptions,
        )
        # The muxer stamps the wall clock into the file's header boxes, and the store names a clip from
        # its request rather than its content, so without this a second identical call collided with the
        # first. Both graphs get it here, while the bytes are still staged. A file with no header is left
        # alone: the muxer writes one last, so that is a cut that did not finish, and the artifact
        # verification downstream reports it as UNSUPPORTED_MEDIA.
        normalise_mp4_timestamps(plan.output_path)
        return self._observed_clip(plan, writer, outcome)

    def _survey_source(self, gst: Any, plan: ClipPlan, interruptions: list[VideoClipCancelled]) -> _SurveyedSource:
        reader = _ClipSurveyReader(plan.source_path, plan.window)
        outcome = self._locate_runner.run(
            gst,
            reader,
            stream_index=0,
            timeout_seconds=plan.timeout_seconds,
            interruptions=interruptions,
        )
        located_ns = reader.survey.located_ns
        if located_ns is None:
            # `finish` raises for every route that locates nothing, so reaching here would be a
            # contradiction rather than an outcome.
            raise _DIAGNOSTICS.incomplete()
        return _SurveyedSource(
            open_at_ns=located_ns,
            reordered=reader.survey.reordered,
            outcome=outcome,
        )

    def _remaining_seconds(self, plan: ClipPlan, began_ns: int, surveyed: _SurveyedSource | None) -> float:
        """What is left of the caller's budget once the first phase has spent part of it.

        Both phases are the caller's one deadline, so the second cannot start with a fresh copy of
        it. An exhausted budget is the same registered deadline failure the runner reports itself,
        decorated with the first phase's own diagnostics — a caller who sees no bus outcome and no
        terminal state here is being told no pipeline ever ran, which would be untrue.
        """

        remaining = plan.timeout_seconds - (self._clock() - began_ns) / 1_000_000_000
        if remaining > 0:
            return remaining
        failure = _STATE_WAIT.deadline()
        if surveyed is not None:
            failure.bus_outcome = surveyed.outcome.bus_outcome
            failure.pipeline_final_state = surveyed.outcome.pipeline_final_state
            failure.gstreamer_version = surveyed.outcome.gstreamer_version
        raise failure

    @staticmethod
    def _observed_clip(plan: ClipPlan, writer: _ClipWriter, outcome: Any) -> VideoClip:
        actual_start_ns = writer.gate.actual_start_ns
        actual_end_ns = writer.gate.actual_end_ns
        if actual_start_ns is None or actual_end_ns is None:
            # `finish` already raised for every route that admits no frame, so this is a
            # contradiction rather than an outcome, and it must not reach a caller as a range.
            raise _DIAGNOSTICS.incomplete()
        if plan.window.align_start_to_access_point and (actual_start_ns > plan.window.start_ns):
            # The located access point was not where the copying pass found one, so this clip would
            # begin after the range the caller asked for. A remux may only ever start early.
            raise VideoClipError(
                "MEDIA_CORRUPT",
                "The located access point was not present when the clip was copied.",
            )
        return VideoClip(
            frame_count=writer.gate.frame_count,
            actual_start_ns=actual_start_ns,
            actual_end_ns=actual_end_ns,
            discontinuous=writer.gate.discontinuous,
            bus_outcome=outcome.bus_outcome,
            pipeline_final_state=outcome.pipeline_final_state,
            gstreamer_version=outcome.gstreamer_version,
        )
