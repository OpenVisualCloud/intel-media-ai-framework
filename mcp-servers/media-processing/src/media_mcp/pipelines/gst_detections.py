"""The DL Streamer adapter for `detect_objects`: one detector over one published still.

Two graphs, and neither opens a container. A JPEG this server published has exactly one stream, known
before the pipeline is built, so there is no demuxer, no dynamic pad, and no stream index to select —
which is why `GraphSpec` grew `source_downstream`. Everything else is the shared runner's: the bounded
terminal transition, the reverse-order release of handlers, and the final-state read-back.

Two consequences for what completion means here, and both are the opposite of the video graph's. **End
of stream is ordinary success**, because a still ends after one frame; the frame-searching graph treats
it as the failure it is there. And **there is no seek**, so the requested-time vocabulary has no meaning
for an input that is one instant by construction.
"""

from collections.abc import Callable
from pathlib import Path
from time import monotonic_ns
from typing import Any

from pydantic import ValidationError

from media_mcp.pipelines.detections import (
    CropRequest,
    DetectedObject,
    DetectorSpec,
    ImageAnalysis,
    ImageDetectionCancelled,
    ImageDetectionError,
)
from media_mcp.pipelines.gst_graph import (
    READ_THE_BUS,
    Consumption,
    GraphDiagnostics,
    GraphRunner,
    GraphSpec,
    SeekRequest,
    completed_with,
)
from media_mcp.pipelines.gst_metadata import parse_frames
from media_mcp.pipelines.gst_support import (
    InferenceThreads,
    StateWaitDiagnostics,
    configure_inference_threads,
    inference_instance_id,
    initialize_gst,
    run_native,
)
from media_mcp.pipelines.lifecycle import GstPipelineLifecycle

#: The element set, asserted as lineage in the recipe that reproduces it. `jpegdec` replaces the whole
#: demux-and-parse head a video graph needs.
DETECT_ELEMENTS = (
    "filesrc",
    "jpegdec",
    "videoconvert",
    "capsfilter",
    "gvadetect",
    "gvametaconvert",
    "appsink",
)
CROP_ELEMENTS = ("filesrc", "jpegdec", "videoconvert", "videocrop", "jpegenc", "filesink")

_METADATA_ERROR_MESSAGE = "The inference metadata is unavailable."

#: The profile value meaning "name no pre-processing backend and let the element choose". Held here
#: rather than inline because it is the one spelling that must *not* reach the element.
AUTOMATIC_PREPROCESSING = "auto"

_DETECT_GRAPH = GraphSpec(
    name="image-object-detection",
    elements=(
        ("source", "filesrc"),
        ("decoder", "jpegdec"),
        ("convert", "videoconvert"),
        ("caps", "capsfilter"),
        ("detect", "gvadetect"),
        ("metadata", "gvametaconvert"),
        ("sink", "appsink"),
    ),
    static_links=(
        ("decoder", "convert"),
        ("convert", "caps"),
        ("caps", "detect"),
        ("detect", "metadata"),
        ("metadata", "sink"),
    ),
    source_downstream="decoder",
)
_CROP_GRAPH = GraphSpec(
    name="image-object-crop",
    elements=(
        ("source", "filesrc"),
        ("decoder", "jpegdec"),
        ("convert", "videoconvert"),
        ("crop", "videocrop"),
        ("encoder", "jpegenc"),
        ("sink", "filesink"),
    ),
    static_links=(
        ("decoder", "convert"),
        ("convert", "crop"),
        ("crop", "encoder"),
        ("encoder", "sink"),
    ),
    source_downstream="decoder",
)


def crop_insets(request: CropRequest, width: int, height: int) -> tuple[int, int, int, int]:
    """`videocrop` insets — left, right, top, bottom — for one normalized box on one decoded size.

    A pure decision, extracted so the unit layer can prove it: it used to live inside a caps-notify
    callback on the streaming thread, where nothing could reach it.

    **The clamp is the point.** `videocrop` refuses a zero-sized region, so a detection narrower than
    one pixel after rounding would fail the pipeline rather than produce a small crop — and because the
    crop set is one transaction, one tiny detection would take every other detection down with it. A
    normalized box is also allowed to be zero-area by the contract. Each axis therefore keeps at least
    one pixel, biased to grow away from the near edge and pulled back when that would leave the image.
    """
    return (*_axis_insets(request.x_min, request.x_max, width), *_axis_insets(request.y_min, request.y_max, height))


def _axis_insets(low: float, high: float, extent: int) -> tuple[int, int]:
    """One axis: the inset from each end, keeping a region of at least one pixel inside `extent`."""
    near = min(max(round(low * extent), 0), extent - 1)
    far = min(max(round(high * extent), near + 1), extent)
    return near, extent - far


def _state_wait(message: str) -> StateWaitDiagnostics:
    return StateWaitDiagnostics(
        error_type=ImageDetectionError,
        deadline_message=message,
        startup_message="The image pipeline failed to start.",
        # Unreachable rather than merely unused: a still has one stream, linked statically before the
        # pipeline starts, so the runner's gate reports it as never absent.
        missing_stream_code="UNSUPPORTED_MEDIA",
        missing_stream_message="The image has no decodable video stream.",
        reports_observed_bus_outcome=True,
    )


def _diagnostics(deadline_message: str, *, model_stage: bool) -> GraphDiagnostics:
    """The per-graph codes. Only the detection graph can fail *because of the model*.

    A missing `videocrop` or `jpegenc` is corrupt-media-shaped at worst; a missing `gvadetect` is the
    profile being unavailable, and reporting the image as the cause would send a caller to re-encode a
    file that was never the problem.
    """
    unavailable = "MODEL_PROFILE_UNAVAILABLE" if model_stage else "MEDIA_CORRUPT"
    return GraphDiagnostics(
        state_wait=_state_wait(deadline_message),
        cancellation_type=ImageDetectionCancelled,
        unavailable_code=unavailable,
        unavailable_message="The image pipeline is unavailable.",
        link_code=unavailable,
        link_message="The image pipeline cannot be linked.",
        # No graph here seeks, so this is the skeleton's backstop rather than a reachable report.
        seek_code="MEDIA_CORRUPT",
        seek_message="The requested region is unavailable.",
        incomplete_code="MEDIA_CORRUPT",
        incomplete_message="The image pipeline did not complete.",
    )


class _DetectOneImage:
    """Pulls the single decoded frame and reads what the detector attached to it."""

    #: The pull is what waits, so the runner reads the bus without blocking.
    waits_for_output = True

    def __init__(
        self,
        image_path: Path,
        detector: DetectorSpec,
        video_frame: Callable[[Any], Any],
        inference_threads: InferenceThreads = InferenceThreads(),
    ) -> None:
        self._image_path = image_path
        self._detector = detector
        self._video_frame = video_frame
        self._inference_threads = inference_threads
        self._sink: Any = None
        self._buffer: Any = None
        self.width = 0
        self.height = 0
        self.detections: tuple[DetectedObject, ...] = ()

    def configure(self, gst: Any, elements: dict[str, Any]) -> None:
        elements["source"].set_property("location", str(self._image_path))
        # **Load-bearing, and measured.** Without an explicit output format the decoder's I420 reaches
        # `gvadetect` unchanged, and on a width that is not 4-aligned the detector returns an *empty*
        # result rather than an error: 1280x434 found seven vehicles and a 1278x434 crop of the same
        # picture found none, reproducibly. Pinning the format the profile declares fixes it at any
        # width. The value comes from the manifest rather than from a literal here, because it is the
        # network's own input colour order and a second spelling of it could disagree.
        elements["caps"].set_property("caps", gst.Caps.from_string(f"video/x-raw,format={self._detector.color_order}"))
        detector = elements["detect"]
        detector.set_property("model", str(self._detector.network_path))
        self._configure_post_processing(detector)
        self._configure_preprocessing(detector)
        # Never shared: `gvadetect` reuses inference state across elements declaring one
        # `model-instance-id`, and sharing would need a verified match of model, caps, device,
        # batching, and scheduling.
        detector.set_property("model-instance-id", inference_instance_id())
        detector.set_property("device", self._detector.device)
        detector.set_property("threshold", self._detector.threshold)
        # Only the profiles of this role reach this tool, so the role is the tool's to name.
        configure_inference_threads(detector, self._inference_threads, "object_detection")
        elements["metadata"].set_property("format", "json")
        # Without this an image with no detection posts nothing, and "found nothing" becomes
        # indistinguishable from a broken profile.
        elements["metadata"].set_property("add-empty-results", True)
        elements["sink"].set_property("sync", False)
        elements["sink"].set_property("max-buffers", 4)
        elements["sink"].set_property("drop", False)

    def _configure_post_processing(self, detector: Any) -> None:
        """Name a model-proc only where the profile has one.

        **More configuration is the defect here.** A network that declares its own post-processing in
        `rt_info` — every Ultralytics export does — has that metadata *suppressed* when a model-proc
        is supplied as well, and the result is no detections or confidently wrong ones rather than an
        error. So the correct setup for such a profile is to pass nothing, and the profile contract
        already refuses the illegal combination of a dynamic input shape with a model-proc.
        """
        if self._detector.model_proc_path is not None:
            detector.set_property("model-proc", str(self._detector.model_proc_path))

    def _configure_preprocessing(self, detector: Any) -> None:
        """Set `pre-process-backend` from the profile, treating `auto` as "name nothing".

        The element documents its unset default as choosing a backend from the memory type of the
        incoming frames, and measured in the pinned image `pre-process-backend=auto` is not a value it
        accepts: it fails initialization with `base_inference plugin initialization failed`. So the
        profile's `auto` is that unset state spelled explicitly, and every other value is passed
        through — which is what makes the profile's declared preprocessing the effective one.
        """
        if self._detector.preprocessing_backend != AUTOMATIC_PREPROCESSING:
            detector.set_property("pre-process-backend", self._detector.preprocessing_backend)

    def attach(self, gst: Any, elements: dict[str, Any], lifecycle: GstPipelineLifecycle) -> None:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        self._sink = elements["sink"]

    def seek(self, gst: Any) -> SeekRequest | None:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        """Never: the whole input is one instant."""
        return None

    def reset(self) -> None:
        """Unreachable: nothing accumulates, because there is no seek to invalidate it."""

    def consume(self, slice_ns: int) -> Consumption:
        sample = self._sink.emit("try-pull-sample", slice_ns)
        if sample is None:
            return READ_THE_BUS
        self._buffer = sample.get_buffer()
        self._read_geometry(sample)
        return completed_with("eos")

    def _read_geometry(self, sample: Any) -> None:
        """The analysed image's own pixel size, from the negotiated caps rather than from a request."""
        structure = sample.get_caps().get_structure(0)
        self.width = int(structure.get_value("width"))
        self.height = int(structure.get_value("height"))

    def end_of_stream(self) -> None:
        """A still that produced no frame at all is an image this runtime cannot decode."""
        if self._buffer is None:
            raise ImageDetectionError("UNSUPPORTED_MEDIA", "The image produced no decodable frame.")

    def finish(self) -> None:
        """Read the metadata, now that the pipeline has stopped and it is safe to."""
        try:
            messages = self._video_frame(self._buffer).messages()
            frames = parse_frames(messages)
        except (KeyError, RuntimeError, TypeError, ValueError, ValidationError) as error:
            raise ImageDetectionError("MODEL_PROFILE_UNAVAILABLE", _METADATA_ERROR_MESSAGE) from error
        self.detections = tuple(
            DetectedObject(
                label=item.detection.label,
                label_id=item.detection.label_id,
                confidence=item.detection.confidence,
                x_min=item.detection.bounding_box.x_min,
                y_min=item.detection.bounding_box.y_min,
                x_max=item.detection.bounding_box.x_max,
                y_max=item.detection.bounding_box.y_max,
            )
            for frame in frames
            for item in frame.objects
        )

    def release(self) -> None:
        self._buffer = None
        self._sink = None


class _CropOneRegion:
    """Cuts one normalized region out of an image and writes it as a JPEG."""

    waits_for_output = False

    def __init__(self, request: CropRequest) -> None:
        self._request = request

    def configure(self, gst: Any, elements: dict[str, Any]) -> None:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        elements["source"].set_property("location", str(self._request.image_path))
        elements["sink"].set_property("location", str(self._request.output_path))

    def attach(self, gst: Any, elements: dict[str, Any], lifecycle: GstPipelineLifecycle) -> None:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        """Set the crop from the negotiated size, which is the only place the pixels are known.

        `videocrop` takes an inset from each edge, and the request carries fractions, so the
        conversion needs the decoded width and height. Reading them off the crop element's sink pad
        after caps negotiation is what makes the inset describe this image rather than an assumed one.
        """
        crop = elements["crop"]
        pad = crop.get_static_pad("sink")

        def apply_insets(*_: Any) -> None:
            caps = pad.get_current_caps()
            if caps is None:
                return
            structure = caps.get_structure(0)
            left, right, top, bottom = crop_insets(
                self._request,
                int(structure.get_value("width")),
                int(structure.get_value("height")),
            )
            crop.set_property("left", left)
            crop.set_property("right", right)
            crop.set_property("top", top)
            crop.set_property("bottom", bottom)

        lifecycle.track_handler(pad, pad.connect("notify::caps", apply_insets))

    def seek(self, gst: Any) -> SeekRequest | None:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        return None

    def reset(self) -> None:
        """Unreachable: there is no seek."""

    def consume(self, slice_ns: int) -> Consumption:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        """Nothing to pull: this graph ends in a `filesink` and finishes at end of stream."""
        return READ_THE_BUS

    def end_of_stream(self) -> None:
        """The whole image was written, which is this graph's completion."""

    def finish(self) -> None:
        """Nothing to read back: the bytes are the output."""

    def release(self) -> None:
        """Nothing native is held past the run."""


class GstImageDetector:
    """Runs the detection graph, and the crop graph when a caller asked for crops.

    One pipeline is alive at a time, always: each reaches its terminal state and drops its references
    before the next is built, which is the sequencing the profile invariant actually requires.
    """

    def __init__(
        self,
        lifecycle_observer: Callable[[str], None] | None = None,
        clock: Callable[[], int] = monotonic_ns,
        *,
        inference_threads: InferenceThreads = InferenceThreads(),
    ) -> None:
        self._inference_threads = inference_threads
        self._detect = GraphRunner(
            _DETECT_GRAPH,
            _diagnostics("Image detection exceeded its deadline.", model_stage=True),
            clock=clock,
            observer=lifecycle_observer,
        )
        self._crop = GraphRunner(
            _CROP_GRAPH,
            _diagnostics("Image cropping exceeded its deadline.", model_stage=False),
            clock=clock,
            observer=lifecycle_observer,
        )

    @property
    def inference_threads(self) -> InferenceThreads:
        """The thread counts every inference element this adapter builds is configured with."""
        return self._inference_threads

    async def detect(self, image_path: Path, detector: DetectorSpec, timeout_seconds: float) -> ImageAnalysis:
        interruptions: list[ImageDetectionCancelled] = []
        return await run_native(
            self._detect_sync,
            image_path,
            detector,
            timeout_seconds,
            interruptions=interruptions,
        )

    async def crop(self, request: CropRequest, timeout_seconds: float) -> None:
        interruptions: list[ImageDetectionCancelled] = []
        await run_native(self._crop_sync, request, timeout_seconds, interruptions=interruptions)

    def _detect_sync(
        self,
        image_path: Path,
        detector: DetectorSpec,
        timeout_seconds: float,
        interruptions: list[ImageDetectionCancelled],
    ) -> ImageAnalysis:
        initialize_gst()
        # Imported here, on the native thread and after initialize_gst(); each gi.require_version must
        # precede the module it versions.
        # pylint: disable=import-outside-toplevel
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstApp", "1.0")
        import gstgva
        from gi.repository import Gst

        operation = _DetectOneImage(image_path, detector, gstgva.VideoFrame, self._inference_threads)
        outcome = self._detect.run(
            Gst,
            operation,
            stream_index=0,
            timeout_seconds=timeout_seconds,
            interruptions=interruptions,
        )
        return ImageAnalysis(
            detections=operation.detections,
            width=operation.width,
            height=operation.height,
            bus_outcome=outcome.bus_outcome,
            pipeline_final_state=outcome.pipeline_final_state,
        )

    def _crop_sync(
        self,
        request: CropRequest,
        timeout_seconds: float,
        interruptions: list[ImageDetectionCancelled],
    ) -> None:
        initialize_gst()
        # Imported here, on the native thread and after initialize_gst(); each gi.require_version must
        # precede the module it versions.
        # pylint: disable=import-outside-toplevel
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        self._crop.run(
            Gst,
            _CropOneRegion(request),
            stream_index=0,
            timeout_seconds=timeout_seconds,
            interruptions=interruptions,
        )
