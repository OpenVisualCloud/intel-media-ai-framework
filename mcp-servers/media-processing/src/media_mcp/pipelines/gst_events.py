# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The DL Streamer adapter for `detect_video_events`: dense analysis, and one captured frame.

Two graphs, one profile. The analysis graph decodes the requested range at the profile's analysis
rate and reports every frame's observations with its own source timestamp; the capture graph
decodes to one frame's timestamp and encodes it. Both snap to a keyframe and decode forward, so the
range a caller asked for and the range actually analysed stay separate facts.

The build, start, bus, and teardown sequence lives in `gst_graph.py`, which every demuxing
operation shares. What stays here is each graph's element set, its properties, what it does with a
frame — and **what completion means to it**, because neither graph ends when the source does. The
analysis graph stops at the end of the requested range and publishes `range-complete`; the capture
graph stops on the frame it was sent for, and running out of source before that frame is a failure
rather than a completed run.
"""

from collections.abc import Callable
from pathlib import Path
from time import monotonic_ns
from typing import Any

from pydantic import ValidationError

from media_mcp.pipelines.events import (
    AnalysisProfile,
    EventAnalysis,
    Observation,
    ObservedFrame,
    VideoEventAnalysisCancelled,
    VideoEventAnalysisError,
)
from media_mcp.pipelines.gst_graph import (
    READ_THE_BUS,
    Consumption,
    DecodedBranch,
    GraphDiagnostics,
    GraphRunner,
    GraphSpec,
    SeekRequest,
    completed_with,
)
from media_mcp.pipelines.gst_metadata import parse_frames
from media_mcp.pipelines.gst_support import (
    DecodedTimestampGuard,
    InferenceThreads,
    StateWaitDiagnostics,
    configure_inference_threads,
    inference_instance_id,
    initialize_gst,
    run_native,
    track_timestamp_guard,
)
from media_mcp.pipelines.lifecycle import GstPipelineLifecycle

_ANALYSIS_GRAPH = GraphSpec(
    name="video-event-analysis",
    elements=(
        ("source", "filesrc"),
        ("demux", "qtdemux"),
        ("parser", "h264parse"),
        ("decoder", "decodebin3"),
        ("convert", "videoconvert"),
        ("scale", "videoscale"),
        ("caps", "capsfilter"),
        ("rate", "videorate"),
        ("rate_caps", "capsfilter"),
        ("detect", "gvadetect"),
        ("metadata", "gvametaconvert"),
        ("sink", "appsink"),
    ),
    static_links=(
        ("parser", "decoder"),
        ("convert", "scale"),
        ("scale", "caps"),
        ("caps", "rate"),
        ("rate", "rate_caps"),
        ("rate_caps", "detect"),
        ("detect", "metadata"),
        ("metadata", "sink"),
    ),
    demux_media_prefix="video/",
    demux_downstream="parser",
    decoded=DecodedBranch(decoder="decoder", media_prefix="video/x-raw", downstream="convert"),
    # A seek's lead is gated ahead of the detector rather than the converter: `videorate` fills the
    # frames it is not shown with copies of the one it was, and each copy would still be inferred.
    seek_gate="detect",
)
# The capture graph wants one frame, so it drops the rate limiter — and it carries no inference at
# all. A thumbnail is the source frame at the event's own timestamp; drawing boxes on it would need
# `gvawatermark`, which is a debugging aid rather than an admitted tool output, and which stalls this
# graph's state change in the pinned runtime. Encoding only also keeps the model off this path, so an
# event's thumbnail costs a decode rather than a second model load.
_CAPTURE_GRAPH = GraphSpec(
    name="video-event-frame-capture",
    elements=(
        ("source", "filesrc"),
        ("demux", "qtdemux"),
        ("parser", "h264parse"),
        ("decoder", "decodebin3"),
        ("convert", "videoconvert"),
        ("scale", "videoscale"),
        ("caps", "capsfilter"),
        ("encoder", "jpegenc"),
        ("sink", "appsink"),
    ),
    static_links=(
        ("parser", "decoder"),
        ("convert", "scale"),
        ("scale", "caps"),
        ("caps", "encoder"),
        ("encoder", "sink"),
    ),
    demux_media_prefix="video/",
    demux_downstream="parser",
    decoded=DecodedBranch(decoder="decoder", media_prefix="video/x-raw", downstream="convert"),
)
DIAGNOSTICS = StateWaitDiagnostics(
    error_type=VideoEventAnalysisError,
    deadline_message="Video event analysis exceeded its deadline.",
    startup_message="The media pipeline failed to start.",
    # Both graphs read stream 0, so a demuxer that exposed a video pad can never have exposed
    # fewer than the requested index: this report is the shared wait's own backstop rather than a
    # route a caller reaches.
    missing_stream_code="NO_VIDEO_STREAM",
    missing_stream_message="The source has no video stream at the requested index.",
    reports_observed_bus_outcome=False,
)
# A missing element or an unlinkable chain here is the *profile's* failure, not the media's: both
# graphs are built from a profile's analysis geometry, and the analysis graph's own elements are the
# inference stage. Sending a caller to re-encode a source that was never the problem is what a
# single hardcoded media code would do.
_DIAGNOSTICS = GraphDiagnostics(
    state_wait=DIAGNOSTICS,
    cancellation_type=VideoEventAnalysisCancelled,
    unavailable_code="MODEL_PROFILE_UNAVAILABLE",
    unavailable_message="The analysis pipeline is unavailable.",
    link_code="MODEL_PROFILE_UNAVAILABLE",
    link_message="The analysis pipeline cannot be linked.",
    seek_code="MEDIA_CORRUPT",
    seek_message="The requested analysis range is unavailable.",
    incomplete_code="MEDIA_CORRUPT",
    incomplete_message="Analysis did not complete.",
)


def _parse_observations(messages: list[str], labels: tuple[str, ...]) -> tuple[Observation, ...]:
    """Map the shared strictly-validated metadata into the pixel centre-form a reducer reasons in.

    DL Streamer reports a box by its top-left corner and extent, so the conversion happens here rather
    than in a profile, where every profile would repeat it. **The reading itself is no longer this
    module's**: it used `dict.get` with silent defaults until 2026-08-26, so a payload shaped
    differently produced zeros instead of a failure.
    """
    try:
        frames = parse_frames(messages)
    except (ValidationError, TypeError, ValueError) as error:
        raise VideoEventAnalysisError(
            "MODEL_PROFILE_UNAVAILABLE", "The inference metadata could not be read."
        ) from error
    observations: list[Observation] = []
    for frame in frames:
        for item in frame.objects:
            if item.detection.label not in labels:
                continue
            x, y, width, height = item.pixel_region()
            observations.append(
                Observation(
                    label=item.detection.label,
                    confidence=item.detection.confidence,
                    x=x + width / 2,
                    y=y + height / 2,
                    w=width,
                    h=height,
                )
            )
    return tuple(observations)


class _EventFrameOperation:
    """What both of this tool's graphs share: the profile's geometry, and a pulled appsink.

    Subclassed rather than parameterised, because the two differ in exactly the places that are
    each graph's own decision — which properties exist to set, where the seek goes, what a frame
    contributes, and what ending the run means.
    """

    #: The pull is what waits, so the runner reads the bus without blocking.
    waits_for_output = True

    def __init__(self, source_path: Path, profile: AnalysisProfile, seek_to_ns: int) -> None:
        self._source_path = source_path
        self._profile = profile
        self._seek_to_ns = seek_to_ns
        self._gst: Any = None
        self._sink: Any = None

    def configure(self, gst: Any, elements: dict[str, Any]) -> None:
        elements["source"].set_property("location", str(self._source_path))
        elements["caps"].set_property(
            "caps",
            gst.Caps.from_string(
                f"video/x-raw,width={self._profile.analysis_width},height={self._profile.analysis_height}"
            ),
        )
        elements["sink"].set_property("sync", False)
        elements["sink"].set_property("max-buffers", 8)
        elements["sink"].set_property("drop", False)

    def attach(self, gst: Any, elements: dict[str, Any], lifecycle: GstPipelineLifecycle) -> None:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        self._gst = gst
        self._sink = elements["sink"]

    def seek(self, gst: Any) -> SeekRequest | None:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        """Snap to an access point before the requested time and decode forward.

        The runner aims the seek a lead earlier than asked and gates the lead
        (`gst_graph.SeekGate`), because aimed at the time itself it lands late on a B-frame source.

        Open-ended on purpose. Both graphs stop themselves — one at the end of the requested
        range, one on the frame it came for — and a seek carrying a stop would let the segment end
        the run first, replacing each graph's own terminal outcome with an end of stream.
        """
        if self._seek_to_ns <= 0:
            return None
        return SeekRequest(start_ns=self._seek_to_ns, stop_ns=None, accurate=False)

    def reset(self) -> None:
        """Nothing accumulates before the seek: the flushing seek drops the pre-rolled frames."""

    def finish(self) -> None:
        """Nothing to complete. Both graphs decide completeness as they consume."""

    def release(self) -> None:
        self._sink = None
        self._gst = None

    def _pull_pts_ns(self, slice_ns: int) -> tuple[Any, int | None] | None:
        """The next buffer and its source timestamp, or None when nothing is waiting.

        An unknown native timestamp compares equal to a large unsigned sentinel, so it is tested
        for rather than cast: a frame with no timestamp of its own cannot be placed in the source
        and takes no part in either graph's decision.
        """
        sample = self._sink.emit("try-pull-sample", slice_ns)
        if sample is None:
            return None
        buffer = sample.get_buffer()
        pts = buffer.pts
        return buffer, (None if pts == self._gst.CLOCK_TIME_NONE else int(pts))


class _EventFrameAnalysis(_EventFrameOperation):
    """Records every analysed frame in the requested range, with its own observations."""

    def __init__(
        self,
        source_path: Path,
        profile: AnalysisProfile,
        requested_range_ns: tuple[int, int],
        video_frame: Callable[[Any], Any],
        inference_threads: InferenceThreads = InferenceThreads(),
    ) -> None:
        start_ns, end_ns = requested_range_ns
        super().__init__(source_path, profile, start_ns)
        self._start_ns = start_ns
        self._end_ns = end_ns
        # Read from the profile rather than accepted as a parameter, so the vocabulary the filter
        # applies and the vocabulary the reducer was written against cannot come from two places.
        self._labels = tuple(profile.labels)
        self._video_frame = video_frame
        self._inference_threads = inference_threads
        # Pending exactly when `seek` asks for one, as the rate gate's is in `gst_tracks.py`.
        self._timestamps = DecodedTimestampGuard(start_ns, end_ns, awaiting_seek=start_ns > 0)
        self.frames: list[ObservedFrame] = []

    def configure(self, gst: Any, elements: dict[str, Any]) -> None:
        super().configure(gst, elements)
        elements["rate_caps"].set_property(
            "caps",
            gst.Caps.from_string(f"video/x-raw,framerate={self._profile.analysis_fps}/1"),
        )
        detector = elements["detect"]
        detector.set_property("model", str(self._profile.network_path))
        # Set only when the profile has one. **Passing nothing is the correct setup for a network
        # whose post-processing is embedded in its own metadata**, because an explicit model-proc
        # can suppress that metadata and yield an empty or confidently wrong result rather than an
        # error — and a dynamic input shape is refused at element construction once a model-proc
        # declares a resize, which is the shape every locally exported detector here has. So this
        # is a branch rather than a `str(...)` of an optional: `"None"` is a path the element would
        # try to open.
        if self._profile.model_proc_path is not None:
            detector.set_property("model-proc", str(self._profile.model_proc_path))
        detector.set_property("device", "CPU")
        detector.set_property("threshold", self._profile.threshold)
        # Per-request instance identity: sharing one across independent request-owned elements
        # needs an explicit long-lived owner, which this operation does not have. The shared
        # helper is what keeps that true across requests — an address would repeat.
        detector.set_property("model-instance-id", inference_instance_id())
        # Every analysis profile runs an object detector in this element, whatever it looks for.
        configure_inference_threads(detector, self._inference_threads, "object_detection")
        elements["metadata"].set_property("format", "json")
        elements["metadata"].set_property("add-empty-results", True)

    def attach(self, gst: Any, elements: dict[str, Any], lifecycle: GstPipelineLifecycle) -> None:
        super().attach(gst, elements, lifecycle)
        # Ahead of the rate converter, which would drop a repeated timestamp and fill the slot
        # left empty with a copy of its neighbour.
        track_timestamp_guard(gst, elements["convert"].get_static_pad("sink"), lifecycle, self._timestamps)

    def consume(self, slice_ns: int) -> Consumption:
        pulled = self._pull_pts_ns(slice_ns)
        # Read after the pull: a break the guard saw ahead of this frame is recorded by now.
        self._refuse_a_timestamp_defect()
        if pulled is None:
            return READ_THE_BUS
        buffer, pts_ns = pulled
        if pts_ns is None:
            return READ_THE_BUS
        if pts_ns >= self._end_ns:
            # The requested range is covered. The rest of the source is not this request's to
            # read, and the outcome says the range completed rather than that the source ended.
            return completed_with("range-complete")
        if pts_ns >= self._start_ns:
            self.frames.append(
                ObservedFrame(
                    source_pts_ns=pts_ns,
                    observations=_parse_observations(self._video_frame(buffer).messages(), self._labels),
                )
            )
        return READ_THE_BUS

    def end_of_stream(self) -> None:
        """A range that reaches past the source is served by the source ending, not refused.

        Unless the range broke on the way: a source ending after a break the sink never saw still
        ends a range that was not continuous.
        """
        self._refuse_a_timestamp_defect()

    def _refuse_a_timestamp_defect(self) -> None:
        if self._timestamps.defect is not None:
            raise VideoEventAnalysisError("UNSUPPORTED_MEDIA", self._timestamps.defect)


class _EventFrameCapture(_EventFrameOperation):
    """Encodes the first decoded frame at or after one event's own timestamp."""

    def __init__(self, source_path: Path, profile: AnalysisProfile, source_pts_ns: int) -> None:
        super().__init__(source_path, profile, source_pts_ns)
        self._source_pts_ns = source_pts_ns
        self.encoded = b""

    def consume(self, slice_ns: int) -> Consumption:
        pulled = self._pull_pts_ns(slice_ns)
        if pulled is None:
            return READ_THE_BUS
        buffer, pts_ns = pulled
        if pts_ns is None or pts_ns < self._source_pts_ns:
            return READ_THE_BUS
        self.encoded = self._encoded_bytes(self._gst, buffer)
        # The frame this graph exists for. `range-complete` is the only completion outcome this
        # tool's contract seals, and nothing publishes this graph's outcome on the success path
        # anyway — the capture returns bytes.
        return completed_with("range-complete")

    def end_of_stream(self) -> None:
        """The source ran out before the event's own timestamp, so there is no frame to encode."""
        raise VideoEventAnalysisError("FRAME_NOT_FOUND", "No frame was decoded at the event's timestamp.")

    @staticmethod
    def _encoded_bytes(gst: Any, buffer: Any) -> bytes:
        mapped = buffer.map(gst.MapFlags.READ)
        success, info = mapped
        if not success:
            raise VideoEventAnalysisError("MEDIA_CORRUPT", "The encoded frame could not be read.")
        try:
            return bytes(info.data)
        finally:
            buffer.unmap(info)


class GstVideoEventAnalyzer:
    """Runs one profile's analysis graph, and captures one frame per detected event."""

    def __init__(
        self,
        lifecycle_observer: Callable[[str], None] | None = None,
        clock: Callable[[], int] = monotonic_ns,
        *,
        inference_threads: InferenceThreads = InferenceThreads(),
    ) -> None:
        self._inference_threads = inference_threads
        # **No label default lives here.** One did until 2026-09-01 — `("ball", "rim")`, the demo
        # profile's vocabulary — which made this analyzer right for one profile and silently wrong
        # for every other: a profile whose detector emits anything else had every observation
        # discarded and read back as a source in which nothing happened. The vocabulary belongs to
        # whoever owns the reducer, so it is read from the profile per call and `AnalysisProfile`
        # makes it mandatory.
        self._analysis_runner = GraphRunner(_ANALYSIS_GRAPH, _DIAGNOSTICS, clock=clock, observer=lifecycle_observer)
        self._capture_runner = GraphRunner(_CAPTURE_GRAPH, _DIAGNOSTICS, clock=clock, observer=lifecycle_observer)

    @property
    def inference_threads(self) -> InferenceThreads:
        """The thread counts every inference element this adapter builds is configured with."""
        return self._inference_threads

    async def analyze(
        self,
        source_path: Path,
        profile: AnalysisProfile,
        start_ns: int,
        end_ns: int,
        timeout_seconds: float,
    ) -> EventAnalysis:
        interruptions: list[VideoEventAnalysisCancelled] = []
        return await run_native(
            self._analyze_sync,
            source_path,
            profile,
            start_ns,
            end_ns,
            timeout_seconds,
            interruptions=interruptions,
        )

    async def capture_frame(
        self,
        source_path: Path,
        profile: AnalysisProfile,
        source_pts_ns: int,
        timeout_seconds: float,
    ) -> bytes:
        interruptions: list[VideoEventAnalysisCancelled] = []
        return await run_native(
            self._capture_sync,
            source_path,
            profile,
            source_pts_ns,
            timeout_seconds,
            interruptions=interruptions,
        )

    def _analyze_sync(  # pylint: disable=too-many-arguments,too-many-positional-arguments  # the source, the window, the budget and the cancellations, each one value
        self,
        source_path: Path,
        profile: AnalysisProfile,
        start_ns: int,
        end_ns: int,
        timeout_seconds: float,
        interruptions: list[VideoEventAnalysisCancelled],
    ) -> EventAnalysis:
        initialize_gst()
        # pylint: disable=import-outside-toplevel  # the bindings load only on the native thread, after `initialize_gst`
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstApp", "1.0")
        import gstgva
        from gi.repository import Gst

        analysis = _EventFrameAnalysis(
            source_path,
            profile,
            (start_ns, end_ns),
            gstgva.VideoFrame,
            self._inference_threads,
        )
        outcome = self._analysis_runner.run(
            Gst,
            analysis,
            stream_index=0,
            timeout_seconds=timeout_seconds,
            interruptions=interruptions,
        )
        return EventAnalysis(
            frames=tuple(analysis.frames),
            bus_outcome=outcome.bus_outcome,
            pipeline_final_state=outcome.pipeline_final_state,
        )

    def _capture_sync(
        self,
        source_path: Path,
        profile: AnalysisProfile,
        source_pts_ns: int,
        timeout_seconds: float,
        interruptions: list[VideoEventAnalysisCancelled],
    ) -> bytes:
        initialize_gst()
        # pylint: disable=import-outside-toplevel  # the bindings load only on the native thread, after `initialize_gst`
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstApp", "1.0")
        from gi.repository import Gst

        capture = _EventFrameCapture(source_path, profile, source_pts_ns)
        self._capture_runner.run(
            Gst,
            capture,
            stream_index=0,
            timeout_seconds=timeout_seconds,
            interruptions=interruptions,
        )
        return capture.encoded
