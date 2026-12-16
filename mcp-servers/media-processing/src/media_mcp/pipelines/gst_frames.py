# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The GStreamer adapter for `sample_frames`: decode a bounded range, keep the selected frames.

The graph, the properties, and what to do with each decoded frame live here. The build, start,
bus, and teardown sequence lives in `gst_graph.py`, which every demuxing operation shares.

**Two selection rules, and a graph each.** `interval` mode keeps the first frame at or after each
requested instant and reads no flags, so it keeps the graph it has always had. `keyframe` mode keeps
the frames the codec marks as access points, and that flag is only readable on an *encoded* buffer —
a decoder consumes it without propagating it — so its graph pins `h264parse` ahead of the decoder
rather than auto-plugging off the demuxer, because whichever element supplies the flag decides
whether it means "the container's index says so" or "the bitstream says so".

**The parser is in one graph and not the other on purpose, and the reason is measured.** With it in
front of the decoder, a truncated source whose header survives but whose media data is gone stops
posting an error and simply stalls, so it reports a retryable `DEADLINE_EXCEEDED` where the same
input used to report `MEDIA_CORRUPT`. Sending an interval caller to retry a file that will never
decode is a real regression, and the element list is reported as lineage per mode for the same
reason `clip_video` reports one per alignment: the graph that ran is the graph the result must name.

**The flag and the image meet on opposite sides of the decoder, and PTS is what joins them.** The
probe sees each encoded access unit before its decoded frame reaches the appsink, so by the time a
frame is pulled its timestamp is already in the map. Both sides of that join are guarded, and they
guard different things: the decoded side refuses a non-monotonic timestamp and any discontinuity,
while the probe side refuses to bind one timestamp twice. Neither guard covers the other's route —
the decoded one fires only when the decoder emits *two* frames at one timestamp, and the answer that
matters is wrong when it emits one. The graph pins access-unit alignment downstream of the parser for
the same reason, because under NAL alignment one access unit becomes several buffers all carrying its
timestamp.
"""

from collections.abc import Callable
from pathlib import Path
from time import monotonic_ns
from typing import Any

import numpy as np

from media_mcp.pipelines.frames import (
    FrameSampler,
    FrameSampling,
    FrameSamplingCancelled,
    FrameSamplingError,
    FrameSelection,
    SampledFrameOutput,
)
from media_mcp.pipelines.gst_graph import (
    CONSUME_AGAIN,
    READ_THE_BUS,
    Consumption,
    DecodedBranch,
    GraphDiagnostics,
    GraphRunner,
    GraphSpec,
    SeekRequest,
)
from media_mcp.pipelines.gst_support import (
    TIMESTAMP_DISCONTINUITY,
    AccessUnit,
    FrameTimestampTracker,
    StateWaitDiagnostics,
    access_unit,
    initialize_gst,
    run_native,
)
from media_mcp.pipelines.jpeg import encode_jpeg
from media_mcp.pipelines.lifecycle import GstPipelineLifecycle

MAX_JPEG_BYTES = 2 * 1024 * 1024
NO_FRAME_DURATIONS = "The video stream does not provide frame durations."

_STATE_WAIT = StateWaitDiagnostics(
    error_type=FrameSamplingError,
    deadline_message="Frame sampling exceeded its deadline.",
    startup_message="The frame sampling pipeline failed to start.",
    missing_stream_code="NO_VIDEO_STREAM",
    missing_stream_message="The requested video stream is unavailable.",
    reports_observed_bus_outcome=False,
)
#: What both graphs share downstream of the decoder: bound the frame in its decoded format, then
#: convert to the BGR the encoder takes. The conversion comes after `scale`, whose sink pad drops the
#: frames no target needs, so only the frames that are kept pay for it.
_ENCODE_ELEMENTS = (
    ("convert", "videoconvert"),
    ("scale", "videoscale"),
    ("caps", "capsfilter"),
    ("to_bgr", "videoconvert"),
    ("bgr", "capsfilter"),
    ("sink", "appsink"),
)
_ENCODE_LINKS = (
    ("convert", "scale"),
    ("scale", "caps"),
    ("caps", "to_bgr"),
    ("to_bgr", "bgr"),
    ("bgr", "sink"),
)
_DECODED_BRANCH = DecodedBranch(decoder="decoder", media_prefix="video/x-raw", downstream="convert")
_INTERVAL_GRAPH = GraphSpec(
    name="sample-frames",
    elements=(
        ("source", "filesrc"),
        ("demux", "qtdemux"),
        ("decoder", "decodebin3"),
        *_ENCODE_ELEMENTS,
    ),
    static_links=_ENCODE_LINKS,
    demux_media_prefix="video/",
    demux_downstream="decoder",
    decoded=_DECODED_BRANCH,
)
_KEYFRAME_GRAPH = GraphSpec(
    name="sample-frames-access-points",
    elements=(
        ("source", "filesrc"),
        ("demux", "qtdemux"),
        ("parser", "h264parse"),
        # Pins the alignment the access-point flag is read under, rather than inheriting whatever
        # `decodebin3` negotiates with the decoder it auto-plugs. See `configure` below.
        ("parser_caps", "capsfilter"),
        ("decoder", "decodebin3"),
        *_ENCODE_ELEMENTS,
    ),
    static_links=(("parser", "parser_caps"), ("parser_caps", "decoder"), *_ENCODE_LINKS),
    demux_media_prefix="video/",
    demux_downstream="parser",
    decoded=_DECODED_BRANCH,
)
_DIAGNOSTICS = GraphDiagnostics(
    state_wait=_STATE_WAIT,
    cancellation_type=FrameSamplingCancelled,
    unavailable_code="MEDIA_CORRUPT",
    unavailable_message="The frame sampling pipeline is unavailable.",
    link_code="MEDIA_CORRUPT",
    link_message="The frame sampling pipeline cannot be linked.",
    seek_code="MEDIA_CORRUPT",
    seek_message="The requested frame range is unavailable.",
    incomplete_code="MEDIA_CORRUPT",
    incomplete_message="Frame sampling did not complete.",
)


class _PendingJpeg:
    """A decoded frame, encoded the first time a selection keeps it, and once however often it is kept.

    Keyframe mode decodes every frame to read the access-point flag and keeps only the access points,
    and interval mode can keep one frame for several targets, so encoding on selection rather than on
    arrival is what keeps the encoder's work to the frames actually published.
    """

    def __init__(self, encode: Callable[[], bytes]) -> None:
        self._encode = encode
        self._jpeg: bytes | None = None

    def jpeg(self) -> bytes:
        if self._jpeg is None:
            self._jpeg = self._encode()
        return self._jpeg


class _FrameCapture:
    """Pulls encoded frames off the appsink and keeps the ones this run's selection rule wants.

    Subclassed rather than parameterised, following `gst_events.py`: the two modes differ in exactly
    one decision — which decoded frames to keep and what to report about each — and everything
    around that decision is identical. Nothing in this base reads the mode.
    """

    #: The pull is what waits, so the runner reads the bus without blocking.
    waits_for_output = True

    def __init__(
        self,
        source_path: Path,
        output_paths: tuple[Path, ...],
        selection: FrameSelection,
        output_width: int,
        output_height: int,
    ) -> None:
        self._source_path = source_path
        self._output_paths = output_paths
        self._selection = selection
        self._range_end_ns = selection.end_ns
        self._output_width = output_width
        self._output_height = output_height
        self._gst: Any = None
        self._sink: Any = None
        self._tracker = FrameTimestampTracker()
        self.decoded_frame_count = 0
        #: Decoded frames a mode's own filter dropped before encoding; still decoded, so still counted.
        self.dropped_before_encode_count = 0
        # The pre-encode filter's state: whether a buffer has passed since the last segment (one always
        # passes, to pre-roll on), and, because a dropped frame never reaches the sink's timing checks,
        # its own copy of them and the first refusal, for the pumping thread to raise.
        self._passed_since_segment = False
        self._filter_tracker = FrameTimestampTracker()
        self._timing_refused: str | None = None
        self.selected: list[SampledFrameOutput] = []
        self.truncated = False

    def configure(self, gst: Any, elements: dict[str, Any]) -> None:
        elements["source"].set_property("location", str(self._source_path))
        elements["caps"].set_property(
            "caps",
            gst.Caps.from_string(
                f"video/x-raw,format=I420,width={self._output_width},height={self._output_height},pixel-aspect-ratio=1/1"
            ),
        )
        elements["bgr"].set_property("caps", gst.Caps.from_string("video/x-raw,format=BGR"))
        elements["sink"].set_property("sync", False)
        elements["sink"].set_property("max-buffers", 2)
        elements["sink"].set_property("drop", False)

    def _raise_if_timing_refused(self) -> None:
        if self._timing_refused is not None:
            raise FrameSamplingError("UNSUPPORTED_MEDIA", self._timing_refused)

    def attach(self, gst: Any, elements: dict[str, Any], lifecycle: GstPipelineLifecycle) -> None:
        """Drop the frames no target needs before they are scaled and encoded.

        Every decoded frame reaches here, and most are not published: at 1 fps from a 24 fps source, 23
        of 24 in interval mode, and every frame that is not an access point in keyframe mode. Dropping
        them before they are scaled, converted and encoded is what keeps sampling a long source quick.
        The filter sits on `scale`'s sink pad, downstream of the seek gate on `convert`, so a frame is
        never dropped and counted twice. Each mode says which frames it could keep (`_could_keep`); the
        timing rules and the segment handling here are the same for both.
        """
        self._gst = gst
        self._sink = elements["sink"]
        pad = elements["scale"].get_static_pad("sink")
        lifecycle.track_probe(
            pad,
            pad.add_probe(
                gst.PadProbeType.BUFFER | gst.PadProbeType.EVENT_DOWNSTREAM | gst.PadProbeType.EVENT_FLUSH,
                self._before_encode,
            ),
        )

    def seek(self, gst: Any) -> SeekRequest:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        """Snap to an access point before the range start and decode forward.

        The runner aims the seek a lead earlier than the start and drops the lead's frames before
        conversion (`gst_graph.SeekGate`); the first of them still reaches the appsink, where it falls
        before every target and is counted rather than kept.
        """
        return SeekRequest(
            start_ns=self._selection.start_ns,
            stop_ns=self._range_end_ns,
            accurate=False,
        )

    def _before_encode(self, _pad: Any, info: Any) -> Any:
        """Pass a decoded frame only when the sink side could keep it or must see it.

        Runs on the streaming thread, so it decides and counts and never raises. It passes the first
        buffer after every segment (pre-roll, and the first frame after the seek), any buffer without
        a timestamp and any at or past the range end (the sink side owns refusing or ignoring those),
        and every frame the mode's `_could_keep` admits.

        **It applies the sink's timing rules to every frame it sees**, dropped or not: a repeated or
        out-of-order timestamp, or a missing duration, on a dropped frame would otherwise go unrefused.

        **The seek's flush restarts it.** Pre-roll decodes from the start of the source before the
        seek and the flush discards what it decoded, so whatever a pre-roll frame satisfied here must
        be satisfied again by the frame decoded after the seek (`_restart_selection`).
        """
        gst = self._gst
        if not info.type & gst.PadProbeType.BUFFER:
            event = info.get_event()
            if event is not None and event.type == gst.EventType.FLUSH_STOP:
                self._restart_selection()
                self._passed_since_segment = False
                self._filter_tracker = FrameTimestampTracker()
            elif event is not None and event.type == gst.EventType.SEGMENT:
                self._passed_since_segment = False
            return gst.PadProbeReturn.OK
        buffer = info.get_buffer()
        if buffer is None or buffer.pts == gst.CLOCK_TIME_NONE:
            return gst.PadProbeReturn.OK
        pts_ns = int(buffer.pts)
        # The sink side would have refused such a frame; record why, and pass it and every later one
        # so nothing past the break is decided on timing already known to be unusable.
        if self._timing_refused is None and (buffer.duration == gst.CLOCK_TIME_NONE or int(buffer.duration) <= 0):
            self._timing_refused = NO_FRAME_DURATIONS
        if not self._filter_tracker.observe(pts_ns, discontinuity=buffer.has_flags(gst.BufferFlags.DISCONT)):
            self._timing_refused = self._timing_refused or TIMESTAMP_DISCONTINUITY
        if self._timing_refused is not None:
            return gst.PadProbeReturn.OK
        needed = self._could_keep(pts_ns)
        first = not self._passed_since_segment
        self._passed_since_segment = True
        if needed or first or pts_ns >= self._range_end_ns:
            return gst.PadProbeReturn.OK
        self.dropped_before_encode_count += 1
        return gst.PadProbeReturn.DROP

    def reset(self) -> None:
        """Nothing accumulates before the seek: every counter here is fed by the pull below."""

    def consume(self, slice_ns: int) -> Consumption:
        self._raise_if_timing_refused()
        sample = self._sink.emit("try-pull-sample", slice_ns)
        if sample is None:
            return READ_THE_BUS
        buffer = sample.get_buffer()
        source_pts_ns, source_duration_ns = self._frame_timing(buffer)
        self.decoded_frame_count += 1
        if source_pts_ns >= self._range_end_ns:
            # Past the requested range, so there is nothing to publish — but the appsink may
            # still hold frames, and draining it matters more than reading the bus this pass.
            return CONSUME_AGAIN
        self._select(_PendingJpeg(lambda: self._encoded_bytes(sample)), source_pts_ns, source_duration_ns)
        return READ_THE_BUS

    def _restart_selection(self) -> None:
        """Forget what the frames before the seek's flush admitted. The one per-mode reset."""

    def _could_keep(self, pts_ns: int) -> bool:
        """Whether `_select` could keep the frame at `pts_ns`, asked of every decoded frame in order."""
        raise NotImplementedError

    def _select(self, frame: "_PendingJpeg", source_pts_ns: int, source_duration_ns: int) -> None:
        """Keep this frame however many times this run's rule says to. The one per-mode decision."""
        raise NotImplementedError

    def end_of_stream(self) -> None:
        """The bounded seek ends the segment, so the source running out is how this succeeds."""

    def _frame_timing(self, buffer: Any) -> tuple[int, int]:
        """The buffer's source PTS and duration, refusing every form of unusable timing."""
        gst = self._gst
        if buffer is None or buffer.pts == gst.CLOCK_TIME_NONE:
            raise FrameSamplingError(
                "UNSUPPORTED_MEDIA",
                "The video stream does not provide continuous source PTS.",
            )
        source_pts_ns = int(buffer.pts)
        source_duration_ns = None if buffer.duration == gst.CLOCK_TIME_NONE else int(buffer.duration)
        if source_duration_ns is None or source_duration_ns <= 0:
            raise FrameSamplingError("UNSUPPORTED_MEDIA", NO_FRAME_DURATIONS)
        if not self._tracker.observe(source_pts_ns, discontinuity=buffer.has_flags(gst.BufferFlags.DISCONT)):
            raise FrameSamplingError("UNSUPPORTED_MEDIA", TIMESTAMP_DISCONTINUITY)
        return source_pts_ns, source_duration_ns

    def _encoded_bytes(self, sample: Any) -> bytes:
        """The frame as a JPEG, from the pixels of the picture alone (`jpeg.py` says why not `jpegenc`)."""
        # pylint: disable=import-outside-toplevel  # required, with Gst, on the native thread
        from gi.repository import GstVideo

        info = GstVideo.VideoInfo.new_from_caps(sample.get_caps())
        buffer = sample.get_buffer()
        rows = np.frombuffer(buffer.extract_dup(0, buffer.get_size()), dtype=np.uint8)
        pixels = rows[: info.stride[0] * info.height].reshape(info.height, info.stride[0])
        encoded = encode_jpeg(pixels[:, : info.width * 3].reshape(info.height, info.width, 3))
        if len(encoded) > MAX_JPEG_BYTES:
            raise FrameSamplingError("SOURCE_LIMIT_EXCEEDED", "A sampled frame exceeds the artifact size limit.")
        return encoded

    def _keep(
        self,
        frame: "_PendingJpeg",
        *,
        target_pts_ns: int | None,
        source_pts_ns: int,
        source_duration_ns: int,
        is_access_point: bool | None,
    ) -> None:
        """Write one image and record it, in the next staged slot."""
        output_index = len(self.selected)
        self._output_paths[output_index].write_bytes(frame.jpeg())
        self.selected.append(
            SampledFrameOutput(
                target_pts_ns=target_pts_ns,
                source_pts_ns=source_pts_ns,
                source_duration_ns=source_duration_ns,
                width=self._output_width,
                height=self._output_height,
                output_index=output_index,
                is_access_point=is_access_point,
            )
        )

    def finish(self) -> None:
        """Raise unless this run kept everything its rule promised."""
        raise NotImplementedError

    def release(self) -> None:
        self._sink = None
        self._gst = None


class _IntervalFrameCapture(_FrameCapture):
    """Keeps the first decoded frame at or after each requested instant."""

    def __init__(
        self,
        source_path: Path,
        output_paths: tuple[Path, ...],
        selection: FrameSelection,
        output_width: int,
        output_height: int,
    ) -> None:
        super().__init__(source_path, output_paths, selection, output_width, output_height)
        self._targets_ns = selection.targets_ns
        self._target_index = 0
        # The pre-encode filter's view of the targets: which one the next kept frame must satisfy.
        self._admit_index = 0

    def _restart_selection(self) -> None:
        self._admit_index = 0

    def _could_keep(self, pts_ns: int) -> bool:
        """The first frame at or after each target, which is exactly what `_select` keeps."""
        needed = self._admit_index < len(self._targets_ns) and pts_ns >= self._targets_ns[self._admit_index]
        while self._admit_index < len(self._targets_ns) and pts_ns >= self._targets_ns[self._admit_index]:
            self._admit_index += 1
        return needed

    def _select(self, frame: "_PendingJpeg", source_pts_ns: int, source_duration_ns: int) -> None:
        """Write this frame once per target it satisfied.

        One decoded frame can satisfy several targets, and each still gets its own record and
        its own artifact — identical bytes under distinct identities, never one shared record.
        """
        while self._target_index < len(self._targets_ns) and source_pts_ns >= self._targets_ns[self._target_index]:
            self._keep(
                frame,
                target_pts_ns=self._targets_ns[self._target_index],
                source_pts_ns=source_pts_ns,
                source_duration_ns=source_duration_ns,
                # Selection never consulted the access-point flag here, so the honest report is
                # that nobody looked rather than a false that reads as "not seekable".
                is_access_point=None,
            )
            self._target_index += 1

    def finish(self) -> None:
        self._raise_if_timing_refused()
        if self._target_index != len(self._targets_ns):
            raise FrameSamplingError(
                "FRAME_NOT_FOUND",
                "A requested frame target was not found before the range end.",
            )


class _KeyframeFrameCapture(_FrameCapture):
    """Keeps every decoded frame the codec marked as an access point, up to the ceiling.

    The access-point flag arrives on the parser's source pad, ahead of the decoder, and this class is
    the join: the probe records the flag against its buffer's presentation timestamp, and each
    decoded frame is looked up by its own. Both ways that join can fail to be one are refused rather
    than guessed at: a decoded timestamp with no parsed buffer behind it, and a timestamp two parsed
    buffers both claim. Reporting either frame either way would be inventing a seekability claim,
    which is the one thing this mode exists to state.
    """

    def __init__(
        self,
        source_path: Path,
        output_paths: tuple[Path, ...],
        selection: FrameSelection,
        output_width: int,
        output_height: int,
    ) -> None:
        super().__init__(source_path, output_paths, selection, output_width, output_height)
        self._access_point_by_pts: dict[int, bool] = {}
        self._repeated_pts_ns: int | None = None

    def configure(self, gst: Any, elements: dict[str, Any]) -> None:
        super().configure(gst, elements)
        # Access-unit alignment is what makes one buffer one frame, and therefore what makes the
        # join below a join. `h264parse` also advertises `alignment=nal`, under which every NAL of
        # one access unit is its own buffer carrying that unit's timestamp — so the flag would be
        # written several times per frame and the answer would depend on which NAL came last. The
        # parser links straight into `decodebin3`, so without this the alignment is whatever the
        # auto-plugged decoder happens to negotiate, and it is not this graph's to inherit.
        elements["parser_caps"].set_property("caps", gst.Caps.from_string("video/x-h264,alignment=au"))

    def attach(self, gst: Any, elements: dict[str, Any], lifecycle: GstPipelineLifecycle) -> None:
        super().attach(gst, elements, lifecycle)
        parser_pad = elements["parser"].get_static_pad("src")
        lifecycle.track_probe(
            parser_pad,
            parser_pad.add_probe(gst.PadProbeType.BUFFER | gst.PadProbeType.EVENT_FLUSH, self._observe),
        )

    def _observe(self, _pad: Any, info: Any) -> Any:
        gst = self._gst
        if not info.type & gst.PadProbeType.BUFFER:
            # The seek's `FLUSH_STOP` is serialized after every unit parsed before the seek, and the
            # runner's reset at PAUSED is not: pre-roll keeps flowing on this thread until the flush,
            # over timestamps a led seek opens on again, so the map restarts here.
            event = info.get_event()
            if event is not None and event.type == gst.EventType.FLUSH_STOP:
                self.reset()
            return gst.PadProbeReturn.OK
        buffer = info.get_buffer()
        if buffer is not None:
            self._record(access_unit(gst, buffer))
        return gst.PadProbeReturn.OK

    def _record(self, unit: AccessUnit) -> None:
        """Bind one parsed unit's flag to its timestamp, refusing to bind a timestamp twice.

        The write side needs its own refusal. Last writer wins would report a delta unit as an
        access point, which is the one claim this mode exists to make, and the decoded side's
        monotonic guard cannot see it: that guard fires only when the decoder emits *two* frames at
        one timestamp, and the wrong answer appears when it emits one. Recorded rather than raised
        because this runs on the streaming thread, where PyGObject prints an exception and swallows
        it; the pumping thread raises it below.

        **Repetition, and deliberately not order.** These buffers arrive in decode order, so on a
        stream with B-frames a presentation timestamp legitimately goes backwards here — the
        monotonic check the decoded side makes would refuse a stream this mode can describe. All the
        join needs is that one timestamp names one unit.
        """
        if unit.pts_ns is None:
            return
        if unit.pts_ns in self._access_point_by_pts:
            self._repeated_pts_ns = unit.pts_ns
            return
        self._access_point_by_pts[unit.pts_ns] = unit.access_point

    def reset(self) -> None:
        """Reaching PAUSED already ran the probe, so pre-roll flags describe frames before the seek.

        Harmless on their own — they would only ever be looked up by a frame at the same timestamp —
        but a surviving map is exactly the accumulator the pipeline rules require be cleared, and
        keeping it would grow with every pre-roll for no reason. The refusal is discarded with the
        map it describes, or a pre-roll artifact would fail a sound range.
        """
        self._access_point_by_pts.clear()
        self._repeated_pts_ns = None

    def consume(self, slice_ns: int) -> Consumption:
        """Report an ambiguous map before pulling anything it would be used to describe."""
        self._raise_if_ambiguous()
        return super().consume(slice_ns)

    def _raise_if_ambiguous(self) -> None:
        if self._repeated_pts_ns is None:
            return
        raise FrameSamplingError(
            "UNSUPPORTED_MEDIA",
            "The video stream repeats a presentation timestamp across access units.",
        )

    def _select(self, frame: "_PendingJpeg", source_pts_ns: int, source_duration_ns: int) -> None:
        if source_pts_ns < self._selection.start_ns:
            # The seek snapped back to the access point at or before the range start, so the
            # frames decoded to get there are outside what the caller asked about.
            return
        if not self._access_point(source_pts_ns):
            return
        if len(self.selected) >= self._selection.max_frames:
            # One more access point than the ceiling admits is all it takes to know the returned
            # list is a prefix. The rest of the range still decodes; the reply just stops growing.
            self.truncated = True
            return
        self._keep(
            frame,
            target_pts_ns=None,
            source_pts_ns=source_pts_ns,
            source_duration_ns=source_duration_ns,
            is_access_point=True,
        )

    def _could_keep(self, pts_ns: int) -> bool:
        """An access point in the range, or a frame whose flag is unknown, which `_select` must refuse."""
        return pts_ns >= self._selection.start_ns and self._access_point_by_pts.get(pts_ns) is not False

    def _access_point(self, source_pts_ns: int) -> bool:
        access_point = self._access_point_by_pts.get(source_pts_ns)
        if access_point is None:
            raise FrameSamplingError(
                "UNSUPPORTED_MEDIA",
                "A decoded frame could not be matched to an encoded access unit.",
            )
        return access_point

    def finish(self) -> None:
        # Checked again here, for a repeat that arrived with the last buffer of a run: the pumping
        # loop may reach the end of stream without another slice in which to report it.
        self._raise_if_ambiguous()
        if not self.selected:
            raise FrameSamplingError(
                "FRAME_NOT_FOUND",
                "The requested range contains no codec access point.",
            )

    def release(self) -> None:
        super().release()
        self._access_point_by_pts.clear()
        self._repeated_pts_ns = None


#: Which graph and which capture each mode runs. A table rather than a conditional: the selection
#: already decided, and this is the last place the mode is named.
_MODES: dict[str, tuple[GraphSpec, type[_FrameCapture]]] = {
    "interval": (_INTERVAL_GRAPH, _IntervalFrameCapture),
    "keyframe": (_KEYFRAME_GRAPH, _KeyframeFrameCapture),
}


class GstFrameSampler(FrameSampler):
    def __init__(
        self,
        lifecycle_observer: Callable[[str], None] | None = None,
        clock: Callable[[], int] = monotonic_ns,
    ) -> None:
        self._runners = {
            mode: GraphRunner(graph, _DIAGNOSTICS, clock=clock, observer=lifecycle_observer)
            for mode, (graph, _) in _MODES.items()
        }

    async def sample(  # pylint: disable=too-many-arguments,too-many-positional-arguments  # FrameSampler.sample's
        self,
        source_path: Path,
        output_paths: tuple[Path, ...],
        selection: FrameSelection,
        stream_index: int,
        output_width: int,
        output_height: int,
        timeout_seconds: float,
    ) -> FrameSampling:
        interruptions: list[FrameSamplingCancelled] = []
        return await run_native(
            self._sample_sync,
            source_path,
            output_paths,
            selection,
            stream_index,
            output_width,
            output_height,
            timeout_seconds,
            interruptions=interruptions,
        )

    def _sample_sync(  # pylint: disable=too-many-arguments,too-many-positional-arguments  # sample()'s
        self,
        source_path: Path,
        output_paths: tuple[Path, ...],
        selection: FrameSelection,
        stream_index: int,
        output_width: int,
        output_height: int,
        timeout_seconds: float,
        interruptions: list[FrameSamplingCancelled],
    ) -> FrameSampling:
        initialize_gst()
        # Imported here, on the native thread and after initialize_gst(); each gi.require_version must
        # precede the module it versions.
        # pylint: disable=import-outside-toplevel
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstVideo", "1.0")
        from gi.repository import Gst

        _, capture_type = _MODES[selection.mode]
        capture = capture_type(
            source_path,
            output_paths,
            selection,
            output_width,
            output_height,
        )
        outcome = self._runners[selection.mode].run(
            Gst,
            capture,
            stream_index=stream_index,
            timeout_seconds=timeout_seconds,
            interruptions=interruptions,
        )
        return FrameSampling(
            frames=tuple(capture.selected),
            # The seek's gate dropped the lead's frames, and interval mode's filter the unneeded ones,
            # before the appsink could count them.
            decoded_frame_count=capture.decoded_frame_count
            + capture.dropped_before_encode_count
            + outcome.dropped_before_start_count,
            bus_outcome=outcome.bus_outcome,
            pipeline_final_state=outcome.pipeline_final_state,
            gstreamer_version=outcome.gstreamer_version,
            truncated=capture.truncated,
        )
