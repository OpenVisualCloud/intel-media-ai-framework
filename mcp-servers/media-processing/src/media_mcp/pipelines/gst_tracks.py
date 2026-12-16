# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The DL Streamer adapter for `track_objects`: pose and re-ID over one range, measured per frame.

One graph, run through the shared skeleton in `gst_graph.py`:

    filesrc ! qtdemux ! h264parse ! decodebin3 ! videoconvert ! video/x-raw,format=I420
      ! gvadetect (pose) ! queue ! gvainference (re-ID, every person) ! queue
      ! gvametaconvert (json, tensors, empty results) ! appsink

**I420 all the way to the appsink**, which is the measured choice: a 1080p conversion to BGRx
costs 9.4 ms a frame on one core and bounded the whole branch, while `videoconvert` here is a
passthrough whenever the decoder already emits I420 and converts only a source that does not.

**Per-frame work runs as each frame is pulled, on this worker thread**: the inference
metadata is parsed from `gvametaconvert`'s JSON, measured at 0.7 to 1.0 ms a frame against
19 ms for the `regions()` API; the camera-motion estimate reads the luma plane; and only each colour
candidate's torso crop is converted. The buffer is mapped without a copy and nothing derived from it
outlives the frame, so no decoded picture is retained — a 6 s segment held whole would be 1.1 GB. The
inference metadata is safe to read here: `gvametaconvert` attached it upstream before the buffer
reached the sink, and nothing writes to a buffer an appsink has handed out.

**Thinning happens before inference**, in a probe on the detector's sink pad, so frames before the
range and frames denser than 30 a second never reach the model (`tracks.AnalysisRateGate`) — with one
exception: while a seek is pending, the first frame passes whatever its time, because the sink needs it
to pre-roll before the seek can be issued. That frame does reach the model and leaves it before the
seek; the analysis never records it, because the seek's flush discards it at the sink.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager
from time import monotonic_ns
from typing import Any

import cv2
from pydantic import ValidationError

from media_mcp.pipelines.appearance import (
    CameraMotionEstimator,
    I420Planes,
    colour_candidate,
    i420_planes,
    torso_colour,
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
from media_mcp.pipelines.track_metadata import PersonMetadata, people
from media_mcp.pipelines.tracks import (
    AnalysedFrame,
    AnalysisRateGate,
    FrameDetection,
    InferenceStage,
    TrackingAnalysis,
    TrackingAnalysisRequest,
    TrackingCancelled,
    TrackingError,
)

#: The element set, asserted as lineage by the integration suite.
TRACK_ELEMENTS = (
    "filesrc",
    "qtdemux",
    "h264parse",
    "decodebin3",
    "videoconvert",
    "capsfilter",
    "gvadetect",
    "queue",
    "gvainference",
    "queue",
    "gvametaconvert",
    "appsink",
)

#: The roles `gst_support.configure_inference_threads` reads a thread count for.
DETECTOR_ROLE = "pose_estimation"
REID_ROLE = "person_reidentification"

#: Frames the queues between inference stages may hold. Bounded, never leaky: a dropped frame would
#: be a frame the tracker silently never saw.
_QUEUE_FRAMES = 8

_GRAPH = GraphSpec(
    name="person-tracking",
    elements=(
        ("source", "filesrc"),
        ("demux", "qtdemux"),
        ("parser", "h264parse"),
        ("decoder", "decodebin3"),
        ("convert", "videoconvert"),
        ("caps", "capsfilter"),
        ("detect", "gvadetect"),
        ("detect_queue", "queue"),
        ("reid", "gvainference"),
        ("reid_queue", "queue"),
        ("metadata", "gvametaconvert"),
        ("sink", "appsink"),
    ),
    static_links=(
        ("parser", "decoder"),
        ("convert", "caps"),
        ("caps", "detect"),
        ("detect", "detect_queue"),
        ("detect_queue", "reid"),
        ("reid", "reid_queue"),
        ("reid_queue", "metadata"),
        ("metadata", "sink"),
    ),
    demux_media_prefix="video/",
    demux_downstream="parser",
    decoded=DecodedBranch(decoder="decoder", media_prefix="video/x-raw", downstream="convert"),
)
_DIAGNOSTICS = GraphDiagnostics(
    state_wait=StateWaitDiagnostics(
        error_type=TrackingError,
        deadline_message="Tracking exceeded its deadline.",
        startup_message="The media pipeline failed to start.",
        missing_stream_code="NO_VIDEO_STREAM",
        missing_stream_message="The source has no video stream.",
        reports_observed_bus_outcome=False,
    ),
    cancellation_type=TrackingCancelled,
    # The graph is built from two profiles, so a missing element or an unlinkable chain is theirs.
    unavailable_code="MODEL_PROFILE_UNAVAILABLE",
    unavailable_message="The tracking pipeline is unavailable.",
    link_code="MODEL_PROFILE_UNAVAILABLE",
    link_message="The tracking pipeline cannot be linked.",
    seek_code="MEDIA_CORRUPT",
    seek_message="The requested tracking range is unavailable.",
    incomplete_code="MEDIA_CORRUPT",
    incomplete_message="Tracking did not complete.",
)
_AUTOMATIC_PREPROCESSING = "auto"


def _configure_stage(element: Any, stage: InferenceStage, threads: InferenceThreads, role: str) -> None:
    element.set_property("model", str(stage.network_path))
    # Passing nothing is the correct setup for a network whose post-processing is in its own
    # metadata: an explicit model-proc would suppress it.
    if stage.model_proc_path is not None:
        element.set_property("model-proc", str(stage.model_proc_path))
    if stage.preprocessing_backend != _AUTOMATIC_PREPROCESSING:
        element.set_property("pre-process-backend", stage.preprocessing_backend)
    if stage.threshold is not None:
        element.set_property("threshold", stage.threshold)
    element.set_property("device", stage.device)
    # Never shared between requests: no long-lived owner exists for a shared instance.
    element.set_property("model-instance-id", inference_instance_id())
    configure_inference_threads(element, threads, role)


def thinning_probe(gst: Any, gate: AnalysisRateGate) -> Callable[[Any, Any], Any]:
    """The native side of the rate gate, on the detector's sink pad, on the streaming thread.

    **The gate forgets earlier frames when a seek's flush reaches this pad, not when the
    application asks.** Frames decoded before a flushing seek can still be crossing the pad after
    the operation's `reset` ran on the worker thread; measured on the B-frame fixture under load, one
    at 3.033 s re-armed the spacing, so the seek's own frames at 3.000 s and 3.033 s were dropped as
    too close to it and the range began at 3.067 s, in 4 of 15 runs. `FLUSH_STOP` is serialized with
    the buffers on this pad, so resetting there orders the reset after every pre-seek frame.
    """

    def probe(_pad: Any, info: Any) -> Any:
        if not info.type & gst.PadProbeType.BUFFER:
            event = info.get_event()
            if event is not None and event.type == gst.EventType.FLUSH_STOP:
                gate.reset()
            return gst.PadProbeReturn.OK
        buffer = info.get_buffer()
        pts = None if buffer is None or buffer.pts == gst.CLOCK_TIME_NONE else int(buffer.pts)
        return gst.PadProbeReturn.OK if gate.admit(pts) else gst.PadProbeReturn.DROP

    return probe


class _TrackingOperation:
    """Pulls each analysed frame and reduces it to detections, colour and camera motion at once."""

    #: The pull is what waits, so the runner reads the bus without blocking.
    waits_for_output = True

    def __init__(
        self,
        request: TrackingAnalysisRequest,
        threads: InferenceThreads,
        video_frame: Callable[[Any], Any],
        buffer_data: Callable[[Any, Any], AbstractContextManager[Any]],
        video_info: Callable[[Any], Any],
    ) -> None:
        self._request = request
        self._threads = threads
        self._video_frame = video_frame
        self._buffer_data = buffer_data
        self._video_info = video_info
        # Pending exactly when `seek` asks for one: the same condition, so the two cannot disagree.
        self._gate = AnalysisRateGate(request.start_ns, request.end_ns, awaiting_seek=request.start_ns > 0)
        self._timestamps = DecodedTimestampGuard(request.start_ns, request.end_ns, awaiting_seek=request.start_ns > 0)
        self._gst: Any = None
        self._sink: Any = None
        self._motion = self._new_motion()
        self.frames: list[AnalysedFrame] = []
        self.width = 0
        self.height = 0

    def _new_motion(self) -> CameraMotionEstimator:
        return CameraMotionEstimator(
            exclusions=self._request.camera_motion_exclusions,
            redetect_every=self._request.corners_every,
        )

    def configure(self, gst: Any, elements: dict[str, Any]) -> None:
        request = self._request
        elements["source"].set_property("location", str(request.source_path))
        elements["caps"].set_property("caps", gst.Caps.from_string("video/x-raw,format=I420"))
        _configure_stage(elements["detect"], request.detector, self._threads, DETECTOR_ROLE)
        _configure_stage(elements["reid"], request.reid, self._threads, REID_ROLE)
        # Every person the detector found, not only the regions of one label.
        elements["reid"].set_property("inference-region", "roi-list")
        for queue in (elements["detect_queue"], elements["reid_queue"]):
            queue.set_property("max-size-buffers", _QUEUE_FRAMES)
            queue.set_property("max-size-bytes", 0)
            queue.set_property("max-size-time", 0)
        metadata = elements["metadata"]
        metadata.set_property("format", "json")
        # Keypoints and the re-ID vector travel only as tensor data.
        metadata.set_property("add-tensor-data", True)
        # Without this a frame with nobody posts nothing, and "nobody" would read as a broken model.
        metadata.set_property("add-empty-results", True)
        sink = elements["sink"]
        sink.set_property("sync", False)
        sink.set_property("max-buffers", _QUEUE_FRAMES)
        sink.set_property("drop", False)

    def attach(self, gst: Any, elements: dict[str, Any], lifecycle: GstPipelineLifecycle) -> None:
        self._gst = gst
        self._sink = elements["sink"]
        pad = elements["detect"].get_static_pad("sink")
        probe = thinning_probe(gst, self._gate)
        lifecycle.track_probe(pad, pad.add_probe(gst.PadProbeType.BUFFER | gst.PadProbeType.EVENT_FLUSH, probe))
        # Ahead of the thinning, which would drop a frame that repeats a timestamp as too close.
        track_timestamp_guard(gst, elements["convert"].get_static_pad("sink"), lifecycle, self._timestamps)

    def seek(self, gst: Any) -> SeekRequest | None:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        """Snap to an access point before the range and decode forward, open-ended.

        The range start is what is asked for. The runner aims the seek a lead earlier, because one aimed
        at the start itself lands after it on a B-frame source — measured on the admitted basketball
        footage, a seek to 30 s opened at 30.0613 s and clipped the frame it cut through to 5.3 ms —
        and refuses a seek that still lands late (`gst_graph.KEY_UNIT_SEEK_LEAD_NS`).
        """
        if self._request.start_ns <= 0:
            return None
        return SeekRequest(start_ns=self._request.start_ns, stop_ns=None, accurate=False)

    def reset(self) -> None:
        """Forget what pre-roll measured before the seek.

        Not the rate gate: frames decoded before the seek may still be crossing its pad on the
        streaming thread, so it is reset there, when the seek's flush reaches it (`thinning_probe`).
        """
        self._motion = self._new_motion()
        self.frames.clear()

    def consume(self, slice_ns: int) -> Consumption:
        sample = self._sink.emit("try-pull-sample", slice_ns)
        try:
            # Read after the pull: a break the guard saw ahead of this frame is recorded by now.
            self._refuse_a_timestamp_defect()
            if sample is None:
                return READ_THE_BUS
            return self._consume_sample(sample)
        finally:
            # A sample that outlives the pipeline stalls teardown with the GIL held (measured).
            del sample

    def _refuse_a_timestamp_defect(self) -> None:
        if self._timestamps.defect is not None:
            raise TrackingError("UNSUPPORTED_MEDIA", self._timestamps.defect)

    def _consume_sample(self, sample: Any) -> Consumption:
        buffer = sample.get_buffer()
        pts_ns = None if buffer.pts == self._gst.CLOCK_TIME_NONE else int(buffer.pts)
        if pts_ns is None:
            return READ_THE_BUS
        if pts_ns >= self._request.end_ns:
            return completed_with("range-complete")
        if not self.frames:
            self._read_geometry(sample)
        duration = None if buffer.duration == self._gst.CLOCK_TIME_NONE else int(buffer.duration)
        self.frames.append(
            AnalysedFrame(
                source_pts_ns=pts_ns,
                duration_ns=duration,
                **self._measure(buffer, sample),
            )
        )
        return READ_THE_BUS

    def _read_geometry(self, sample: Any) -> None:
        structure = sample.get_caps().get_structure(0)
        self.width = int(structure.get_value("width"))
        self.height = int(structure.get_value("height"))
        if self.width % 4:
            # Measured for `detect_objects`: an I420 frame whose width is not a multiple of four
            # reaches `gvadetect` and comes back with no detections at all, rather than an error.
            raise TrackingError(
                "UNSUPPORTED_MEDIA",
                "Tracking needs a frame width that is a multiple of 4.",
            )

    def _measure(self, buffer: Any, sample: Any) -> dict[str, Any]:
        """Detections, colour and camera motion for one frame, with no view of it surviving."""
        try:
            found = people(parse_frames(self._video_frame(buffer).messages()))
        except (KeyError, RuntimeError, TypeError, ValueError, ValidationError) as error:
            raise TrackingError("MODEL_PROFILE_UNAVAILABLE", "The inference metadata could not be read.") from error
        tracked = [p for p in found if p.box[3] >= self._request.min_box_height_px]
        colour_frame = len(self.frames) % self._request.colour_every == 0
        try:
            with self._buffer_data(buffer, self._gst.MapFlags.READ) as data:
                planes = self._planes(data, sample)
                motion = self._motion.step(planes.y, [p.box for p in tracked])
                detections = tuple(self._detection(p, planes, colour_frame) for p in tracked)
                del planes
        except (cv2.error, ValueError, RuntimeError) as error:
            raise TrackingError("MEDIA_CORRUPT", "A decoded frame could not be measured.") from error
        return {"detections": detections, "camera_affine": motion}

    def _planes(self, data: Any, sample: Any) -> I420Planes:
        info = self._video_info(sample.get_caps())
        return i420_planes(
            data,
            self.width,
            self.height,
            offsets=tuple(info.offset[:3]),
            strides=tuple(info.stride[:3]),
        )

    def _detection(self, person: PersonMetadata, planes: I420Planes, colour_frame: bool) -> FrameDetection:
        colour = None
        if colour_frame and colour_candidate(person.box, person.keypoints, self.height):
            colour = torso_colour(planes, person.box, person.keypoints)
        return FrameDetection(
            box=person.box,
            confidence=person.confidence,
            keypoints=person.keypoints,
            embedding=person.embedding,
            colour=colour,
        )

    def end_of_stream(self) -> None:
        """A range reaching past the source is served by the source ending, not refused.

        Unless the range broke on the way: a source ending after a break the sink never saw still
        ends a range that was not continuous.
        """
        self._refuse_a_timestamp_defect()

    def finish(self) -> None:
        """Nothing to complete: every frame was reduced as it arrived."""

    def release(self) -> None:
        self._sink = None
        self._gst = None


class GstTrackingAnalyzer:
    """Runs the tracking graph for one request; one pipeline, request-owned, torn down every call."""

    def __init__(
        self,
        lifecycle_observer: Callable[[str], None] | None = None,
        clock: Callable[[], int] = monotonic_ns,
        inference_threads: InferenceThreads | None = None,
    ) -> None:
        self._runner = GraphRunner(_GRAPH, _DIAGNOSTICS, clock=clock, observer=lifecycle_observer)
        self._threads = inference_threads or InferenceThreads()

    @property
    def inference_threads(self) -> InferenceThreads:
        """The thread counts both inference elements this adapter builds are configured with."""
        return self._threads

    async def analyze(self, request: TrackingAnalysisRequest, timeout_seconds: float) -> TrackingAnalysis:
        interruptions: list[TrackingCancelled] = []
        return await run_native(self._analyze_sync, request, timeout_seconds, interruptions=interruptions)

    def _analyze_sync(
        self,
        request: TrackingAnalysisRequest,
        timeout_seconds: float,
        interruptions: list[TrackingCancelled],
    ) -> TrackingAnalysis:
        initialize_gst()
        # pylint: disable=import-outside-toplevel  # the bindings load only on the native thread, after `initialize_gst`
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstApp", "1.0")
        gi.require_version("GstVideo", "1.0")
        import gstgva
        from gi.repository import Gst, GstVideo
        from gstgva.util import gst_buffer_data

        operation = _TrackingOperation(
            request,
            self._threads,
            gstgva.VideoFrame,
            gst_buffer_data,
            GstVideo.VideoInfo.new_from_caps,
        )
        outcome = self._runner.run(
            Gst,
            operation,
            stream_index=0,
            timeout_seconds=timeout_seconds,
            interruptions=interruptions,
        )
        return TrackingAnalysis(
            frames=tuple(operation.frames),
            width=operation.width,
            height=operation.height,
            bus_outcome=outcome.bus_outcome,
            pipeline_final_state=outcome.pipeline_final_state,
        )
