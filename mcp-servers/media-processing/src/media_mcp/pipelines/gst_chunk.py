# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The GStreamer adapter for `chunk_video`: one source, many independently playable MP4s.

One graph, and it **decodes nothing** — the parser hands compressed access units straight to
`splitmuxsink`, which starts a new file at a codec access point. That is why chunking is near-instant
and lossless, and also why a requested duration is only a request.

**The requested duration is a maximum, and the group of pictures is the atom.** Measured in the
pinned image on 2026-08-20 against `h264-aac-2s.mp4`, whose access points are at 0 and 1 s: a
`max-size-time` of 0.5 s, 1 s, 1.1 s, 1.2 s or 1.9 s all produce **two** one-second fragments, and
only 2 s or more produces one. So a fragment packs whole groups while they fit inside the maximum and
never fewer than one — it is routinely *shorter* than the request and never longer, unless a single
group exceeds it. Two consequences the rest of this module is built on: the achieved boundary can
only be measured rather than computed, and the number of fragments follows the source's own group
structure, so `ceil(duration / requested)` is a lower bound on it and never an upper one.

**Two configuration facts decide whether this element splits at all.** `splitmuxsink` produces
exactly one file unless it is told a size to split at, and it needs somewhere to write each fragment.
The sibling Intel implementation sets neither and silently yields a single segment. Here the split
threshold is `max-size-time` and the destination comes from `format-location-full`, which is emitted
per fragment and hands back the staged path the service allocated — so no fragment can ever be
written outside a private staging file, and a `location` pattern is deliberately never set.

**That same signal is how each boundary is measured rather than computed.** It carries the first
sample of the fragment being opened, so the fragment's start is read off the buffer the muxer really
put first. `ChunkLedger` owns everything derived from those two observations, which makes the whole
boundary policy provable with no media.

**No seek, ever.** This graph ends in a muxer, and a flushing seek there returns success, reaches a
clean end of stream, and writes a plausible file that will not open, at each of the three seek
placements measured for `clip_video`. The produced artifacts are proved by opening them.

The build, start, bus, and teardown sequence lives in `gst_graph.py`, which every demuxing operation
shares.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic_ns
from typing import Any

from media_mcp.pipelines.chunk import (
    ChunkPlan,
    ObservedChunk,
    VideoChunking,
    VideoChunkingCancelled,
    VideoChunkingError,
)
from media_mcp.pipelines.gst_graph import (
    READ_THE_BUS,
    Consumption,
    GraphDiagnostics,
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

_MISSING_VIDEO_MESSAGE = "The media source does not contain a video stream to chunk."
_STATE_WAIT = StateWaitDiagnostics(
    error_type=VideoChunkingError,
    deadline_message="Video chunking exceeded its deadline.",
    startup_message="The chunk pipeline failed to start.",
    missing_stream_code="NO_VIDEO_STREAM",
    missing_stream_message=_MISSING_VIDEO_MESSAGE,
    reports_observed_bus_outcome=False,
)
# Six elements for four declared ones: `splitmuxsink` builds the muxer named by its
# `muxer-factory` property and a `filesink` per fragment internally, and lineage has to name the
# muxer that wrote the bytes rather than only the bin that owns it.
CHUNK_ELEMENTS = ("filesrc", "qtdemux", "h264parse", "splitmuxsink", "mp4mux", "filesink")
MUXER_FACTORY = "mp4mux"
_CHUNK_GRAPH = GraphSpec(
    name="chunk-video-remux",
    elements=(
        ("source", "filesrc"),
        ("demux", "qtdemux"),
        ("parse", "h264parse"),
        ("sink", "splitmuxsink"),
    ),
    # `splitmuxsink`'s video pad is a request pad, and linking by element asks for it: measured in
    # the pinned image, `h264parse.link(splitmuxsink)` returns True and the fragments carry video.
    static_links=(("parse", "sink"),),
    demux_media_prefix="video/",
    demux_downstream="parse",
    decoded=None,
)
_DIAGNOSTICS = GraphDiagnostics(
    state_wait=_STATE_WAIT,
    cancellation_type=VideoChunkingCancelled,
    unavailable_code="MEDIA_CORRUPT",
    unavailable_message="The chunk pipeline is unavailable.",
    link_code="MEDIA_CORRUPT",
    link_message="The chunk pipeline cannot be linked.",
    seek_code="MEDIA_CORRUPT",
    seek_message="The requested chunk range is unavailable.",
    incomplete_code="MEDIA_CORRUPT",
    incomplete_message="Video chunking did not complete.",
)


@dataclass
class _Group:
    """One group of pictures: the frames from one access point up to the next.

    Fragments are unions of consecutive groups, because a fragment always opens on an access point.
    Accumulating per group instead of per frame keeps the ledger's memory proportional to the
    source's access points rather than to its frames, and it is what lets a fragment's extent be
    resolved after the run instead of while the boundary is still unknown.
    """

    frame_count: int = 0
    end_ns: int | None = None
    discontinuous: bool = False


@dataclass
class ChunkLedger:
    """Where the fragments really started and ended, and whether the set can be published.

    Pure over two observations, so the whole boundary policy is provable with no media:

    - `open_fragment`, once per fragment, carrying the presentation timestamp and access-point flag
      of the first access unit the muxer put in it. That timestamp **is** the fragment's start.
    - `observe`, once per access unit crossing the parser's source pad, carrying its timestamp,
      duration, and flags.

    **Every chunk's range describes its own bytes**, as `clip_video`'s actual range does: its end is
    the greatest presentation extent among the access units in it, so it may fall past a nominal
    boundary by the final frame's own duration. It is never the next fragment's start, because that
    would publish a range the file itself does not fill for a source with a hole in its timeline.

    **Adjacent chunks must then meet exactly, and a set that does not is refused rather than
    published.** The whole value of a chunk set is that it covers the source once, so a source whose
    timeline has a gap — or whose groups of pictures are open, letting a frame after an access point
    present before it — cannot be described by this contract at all. `finish` says so with a
    registered code. The direction is the safe one: nothing wrong is published, and no committed
    fixture reaches it.

    **Frames are attributed to a fragment by presentation timestamp, not by arrival.** The signal and
    the pad probe run on different threads with the muxer's queues between them, so arrival order
    cannot say which fragment a frame went into; a timestamp can. It is exact wherever presentation
    order is decode order, which every committed fixture is. On a source that reorders across an
    access point — an open group of pictures — a frame adjacent to a boundary may be attributed to the
    neighbouring fragment; that shifts a reported frame count and, where it leaves the extents no
    longer meeting, the set is refused by the rule above rather than published with a wrong mapping.
    The bytes the muxer wrote are unaffected either way. The pinned runtime's only H.264 encoder
    cannot produce such a fixture, so this limit is stated rather than tested.
    """

    fragment_limit: int
    groups: dict[int, _Group] = field(default_factory=dict)
    fragment_starts_ns: list[int] = field(default_factory=list)
    observed_frame_count: int = 0
    overflowed: bool = False
    unmeasured_fragment: bool = False
    delta_unit_fragment: bool = False
    lost_unstamped_frame: bool = False
    lost_unmeasured_frame: bool = False
    unopened_frame: bool = False
    _open_group_ns: int | None = field(default=None, init=False)
    _previous_decode_ns: int | None = field(default=None, init=False)

    def open_fragment(self, index: int, unit: AccessUnit | None) -> bool:
        """Record a fragment's measured start. Returns whether it may be written.

        Three refusals are decided here and raised by `finish`, because a signal handler on the
        streaming thread is the one place an exception cannot be reported: a fragment past the staged
        set has nowhere private to be written and could not be published anyway, a fragment whose
        first unit carries no timestamp cannot be described, and one opening on a delta unit would
        not be independently decodable at all.
        """

        if index >= self.fragment_limit:
            self.overflowed = True
            return False
        if unit is None or unit.pts_ns is None:
            self.unmeasured_fragment = True
            return False
        if not unit.access_point:
            self.delta_unit_fragment = True
        self.fragment_starts_ns.append(unit.pts_ns)
        return True

    def observe(self, unit: AccessUnit) -> None:
        self.observed_frame_count += 1
        pts_ns = unit.pts_ns
        if pts_ns is None:
            # Unplaceable on the timeline, so no chunk could report where it sits.
            self.lost_unstamped_frame = True
            return
        if unit.access_point:
            self._open_group_ns = pts_ns
            self.groups.setdefault(pts_ns, _Group())
        if self._open_group_ns is None:
            # An encoded stream begins at an access point, so a frame arriving before one belongs to
            # a group of pictures nothing in the file describes.
            self.unopened_frame = True
            return
        group = self.groups[self._open_group_ns]
        group.frame_count += 1
        self._observe_continuity(group, unit)
        duration_ns = unit.duration_ns
        if duration_ns is None or duration_ns <= 0:
            # Where the final chunk ends would be unmeasurable, and a requested boundary is the
            # request rather than an observation. `finish` refuses, as clipping does.
            self.lost_unmeasured_frame = True
            return
        end_ns = pts_ns + duration_ns
        if group.end_ns is None or end_ns > group.end_ns:
            group.end_ns = end_ns

    def _observe_continuity(self, group: _Group, unit: AccessUnit) -> None:
        """A gap in the copied stream, told apart from ordinary reordering.

        Monotonicity is judged on decode timestamps where the stream provides them: presentation
        timestamps run backwards on every reordered stream, and reordering is not a gap. The first
        observed unit's flag is ignored, because a stream's first buffer always carries it.
        """

        decode_ns = unit.pts_ns if unit.dts_ns is None else unit.dts_ns
        if self._previous_decode_ns is not None and (
            unit.discontinuity or (decode_ns is not None and decode_ns <= self._previous_decode_ns)
        ):
            group.discontinuous = True
        if decode_ns is not None:
            self._previous_decode_ns = decode_ns

    def chunks(self) -> tuple[ObservedChunk, ...]:
        """The measured chunk set, in source order."""

        starts_ns = sorted(self.fragment_starts_ns)
        tallies = [_Group() for _ in starts_ns]
        for group_start_ns, group in sorted(self.groups.items()):
            index = self._fragment_of(starts_ns, group_start_ns)
            if index is None:
                continue
            tally = tallies[index]
            tally.frame_count += group.frame_count
            tally.discontinuous = tally.discontinuous or group.discontinuous
            if group.end_ns is not None and (tally.end_ns is None or group.end_ns > tally.end_ns):
                tally.end_ns = group.end_ns
        return tuple(self._chunk(index, start_ns, tallies[index]) for index, start_ns in enumerate(starts_ns))

    @staticmethod
    def _fragment_of(starts_ns: list[int], group_start_ns: int) -> int | None:
        """Which fragment a group of pictures was written into, by presentation time."""

        index = None
        for candidate, start_ns in enumerate(starts_ns):
            if start_ns <= group_start_ns:
                index = candidate
        return index

    @staticmethod
    def _chunk(index: int, start_ns: int, tally: _Group) -> ObservedChunk:
        if tally.end_ns is None:
            # Only reachable for a fragment whose every unit lacked a duration, which
            # `lost_unmeasured_frame` already refuses before this is read.
            raise _DIAGNOSTICS.incomplete()
        return ObservedChunk(
            output_index=index,
            start_ns=start_ns,
            end_ns=tally.end_ns,
            frame_count=tally.frame_count,
            discontinuous=tally.discontinuous,
        )

    def reset(self) -> None:
        self.groups.clear()
        self.fragment_starts_ns.clear()
        self.observed_frame_count = 0
        self.overflowed = False
        self.unmeasured_fragment = False
        self.delta_unit_fragment = False
        self.lost_unstamped_frame = False
        self.lost_unmeasured_frame = False
        self.unopened_frame = False
        self._open_group_ns = None
        self._previous_decode_ns = None


class _ChunkWriter:
    """Feeds `splitmuxsink` staged destinations and records where it cut.

    The artifacts are produced by the sink rather than pulled, so there is nothing to consume: the
    signal and the pad probe are the whole observation and the runner's bus read is what waits.
    """

    waits_for_output = False

    def __init__(self, plan: ChunkPlan) -> None:
        self._plan = plan
        self._gst: Any = None
        self.ledger = ChunkLedger(fragment_limit=len(plan.output_paths))

    def configure(self, gst: Any, elements: dict[str, Any]) -> None:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        elements["source"].set_property("location", str(self._plan.source_path))
        sink = elements["sink"]
        # Both of these, or there is no split: a threshold to cut at, and a destination per
        # fragment. `location` stays unset on purpose — every fragment's path comes from the signal
        # below, so nothing can be written outside the staged set.
        sink.set_property("max-size-time", self._plan.requested_chunk_duration_ns)
        sink.set_property("muxer-factory", MUXER_FACTORY)

    def attach(self, gst: Any, elements: dict[str, Any], lifecycle: GstPipelineLifecycle) -> None:
        self._gst = gst
        sink = elements["sink"]
        lifecycle.track_handler(sink, sink.connect("format-location-full", self._open_fragment))
        parse_pad = elements["parse"].get_static_pad("src")
        lifecycle.track_probe(parse_pad, parse_pad.add_probe(gst.PadProbeType.BUFFER, self._observe))

    def _open_fragment(self, _sink: Any, fragment_id: int, sample: Any) -> str | None:
        """Where fragment `fragment_id` is written, and where it starts.

        Returning `None` withholds the destination for a fragment this operation cannot describe or
        store. Measured in the pinned image with fewer staged paths than the source needed: the run
        still reaches a clean end of stream and `NULL`, **nothing is written outside the staged set**
        — no `location` property means no fallback path — and `finish` is what turns the withheld
        fragment into a typed refusal. That is why the flags set here are read there rather than
        raised from this thread.
        """

        buffer = None if sample is None else sample.get_buffer()
        unit = None if buffer is None else access_unit(self._gst, buffer)
        index = int(fragment_id)
        if not self.ledger.open_fragment(index, unit):
            return None
        return str(self._plan.output_paths[index])

    def _observe(self, _pad: Any, info: Any) -> Any:
        gst = self._gst
        buffer = info.get_buffer()
        if buffer is not None:
            self.ledger.observe(access_unit(gst, buffer))
        return gst.PadProbeReturn.OK

    def seek(self, gst: Any) -> SeekRequest | None:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        """Never. This graph ends in a muxer, and a seek there corrupts every fragment."""

        return None

    def reset(self) -> None:
        self.ledger.reset()

    def consume(self, slice_ns: int) -> Consumption:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        """Nothing to take: the observations above already ran on the streaming thread."""

        return READ_THE_BUS

    def end_of_stream(self) -> None:
        """The muxer needs the whole source read, so the source ending is how this succeeds."""

    def finish(self) -> None:
        if self.ledger.observed_frame_count == 0:
            raise _STATE_WAIT.missing_stream()
        self._refuse_undescribable_output()
        if not self.ledger.fragment_starts_ns:
            # Buffers crossed the parser and the muxer opened no file, so nothing was written and
            # nothing can be published.
            raise _DIAGNOSTICS.incomplete()
        self._refuse_a_set_that_does_not_cover_the_source_once()

    def _refuse_a_set_that_does_not_cover_the_source_once(self) -> None:
        """Every chunk holds frames, and each one's bytes end where the next one's begin.

        Both are the contract's own promises, and both are checked here so a violation is a typed
        failure with this pipeline's diagnostics rather than a `ValidationError` escaping the service
        as an untyped error on the way to a caller.
        """

        chunks = self.ledger.chunks()
        for chunk in chunks:
            if chunk.frame_count == 0 or chunk.end_ns <= chunk.start_ns:
                raise VideoChunkingError("MEDIA_CORRUPT", "A chunk was written with no measurable content.")
        for earlier, later in zip(chunks, chunks[1:]):
            if earlier.end_ns != later.start_ns:
                raise VideoChunkingError(
                    "UNSUPPORTED_MEDIA",
                    "The video stream's chunks do not cover it once: adjacent chunks "
                    "leave a source-time gap or overlap.",
                )

    def _refuse_undescribable_output(self) -> None:
        """Refuse a run whose output cannot be described, rather than publishing a guess."""

        ledger = self.ledger
        if ledger.delta_unit_fragment:
            raise VideoChunkingError(
                "MEDIA_CORRUPT",
                "A chunk began on a frame that is not a codec access point.",
            )
        if ledger.overflowed:
            # The source's groups of pictures are short enough, against the requested maximum, to
            # force more chunks than one response can carry. Actionable rather than fatal: a longer
            # requested duration packs more groups into each chunk.
            raise VideoChunkingError(
                "UNSUPPORTED_MEDIA",
                "This source's groups of pictures are short enough that the requested chunk "
                "duration splits it into more chunks than one response can carry. Retry with a "
                "larger target_chunk_duration_ns, which packs more groups into each chunk.",
            )
        if ledger.unmeasured_fragment:
            raise VideoChunkingError(
                "MEDIA_CORRUPT",
                "The video stream produced a chunk with no measurable start.",
            )
        if ledger.lost_unstamped_frame or ledger.unopened_frame:
            raise VideoChunkingError(
                "UNSUPPORTED_MEDIA",
                "The video stream contains an access unit with no presentation timestamp.",
            )
        if ledger.lost_unmeasured_frame:
            raise VideoChunkingError(
                "UNSUPPORTED_MEDIA",
                "The video stream does not provide access unit durations.",
            )

    def release(self) -> None:
        self._gst = None


class GstVideoChunker:
    """Splits one source into fragments cut at its own access points, in one pipeline.

    No seek and no encoder: the parser's compressed output goes straight into `splitmuxsink`, so a
    caller's lifecycle observer sees exactly one `PLAYING`/`NULL` cycle however many fragments the
    run produces.
    """

    def __init__(
        self,
        lifecycle_observer: Callable[[str], None] | None = None,
        clock: Callable[[], int] = monotonic_ns,
    ) -> None:
        self._runner = GraphRunner(_CHUNK_GRAPH, _DIAGNOSTICS, clock=clock, observer=lifecycle_observer)

    async def chunk(self, plan: ChunkPlan) -> VideoChunking:
        interruptions: list[VideoChunkingCancelled] = []
        return await run_native(self._chunk_sync, plan, interruptions=interruptions)

    def _chunk_sync(self, plan: ChunkPlan, interruptions: list[VideoChunkingCancelled]) -> VideoChunking:
        initialize_gst()
        # Imported here, on the native thread and after initialize_gst(); each gi.require_version must
        # precede the module it versions.
        # pylint: disable=import-outside-toplevel
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        writer = _ChunkWriter(plan)
        outcome = self._runner.run(
            Gst,
            writer,
            stream_index=0,
            timeout_seconds=plan.timeout_seconds,
            interruptions=interruptions,
        )
        # The same header times `clip_video` zeroes, for the same reason: the store names a chunk from
        # its request, so a muxer stamping the wall clock made every repeat of a request a conflict.
        for chunk in writer.ledger.chunks():
            normalise_mp4_timestamps(plan.output_paths[chunk.output_index])
        return VideoChunking(
            chunks=writer.ledger.chunks(),
            bus_outcome=outcome.bus_outcome,
            pipeline_final_state=outcome.pipeline_final_state,
            gstreamer_version=outcome.gstreamer_version,
        )
