# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The DL Streamer adapter for `run_frame_ocr`: a decode graph, then a recognition graph, in sequence.

**Two graphs, because the canvas has to exist before inference.** The recogniser must see each region
on a mid-grey canvas at its own aspect (`ocr_canvas.py`), and the inference element can only crop and
letterbox a region of the frame it is handed. So the first graph decodes the source and keeps each
region's pixels from the first frame at or after its instant; the second feeds those regions, placed
on canvases and packed into synthetic frames, to `gvainference`, which publishes the raw output tensor
of each canvas. Each graph reaches `NULL` and drops its references before the next is built, and both
share one deadline. The outcome reported is the recognition graph's, whose end of stream is real.

**The decode graph converts only the frames it keeps.** A probe ahead of `videoconvert` drops every
decoded frame no pending instant wants, once the seek's own pre-roll frame has passed: dropping that one
would leave the sink unable to pre-roll, and a source ending before any wanted frame would then read
as a startup failure rather than as the frame not found that it is.

**The seek asks for the first instant, and the shared runner leads it.** A key-unit seek aimed at an
instant can land after it on a B-frame source, so `GraphRunner` aims it `KEY_UNIT_SEEK_LEAD_NS` earlier,
gates what arrives before the instant on the same pad as this graph's probe, and refuses a segment that
still opens after it (`gst_graph.SeekGate`). Measured on the basketball dev clip before that existed: a seek to
100 s dropped the frame at 100.000 s and clipped the next one to 100.056 s with a 10.7 ms duration.

**The recogniser's metadata is read off samples already pulled from the sink**, as `gst_events.py`
reads its own: such a buffer has left the pipeline, and holding every one until the end would keep
about 640 KB of tensor per region alive at once.
"""

import ctypes
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import monotonic_ns
from typing import Any, cast

import numpy as np

from media_mcp.pipelines.ctc import CtcRead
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
from media_mcp.pipelines.gst_support import (
    DecodedTimestampGuard,
    InferenceThreads,
    StateWaitDiagnostics,
    configure_inference_threads,
    inference_instance_id,
    initialize_gst,
    run_native,
)
from media_mcp.pipelines.lifecycle import GstPipelineLifecycle
from media_mcp.pipelines.ocr import (
    FrameOcrCancelled,
    FrameOcrError,
    FrameRecognition,
    InstantCursor,
    InstantRecognition,
    OcrPlan,
    Placement,
    RecogniserSpec,
    canvas_size,
    mosaic_size,
    pack_canvases,
    read_region_tensor,
)
from media_mcp.pipelines.ocr_canvas import (
    CANVAS_FILL,
    CanvasOrigin,
    SyntheticPtsMiss,
    SyntheticPtsTable,
    paint_canvas,
)

#: The element sets, in graph order.
DECODE_ELEMENTS = ("filesrc", "qtdemux", "decodebin3", "videoconvert", "capsfilter", "appsink")
RECOGNISE_ELEMENTS = ("appsrc", "gvainference", "appsink")

#: The value meaning "name no pre-processing backend", as in `gst_detections.py`: never sent to the element.
AUTOMATIC_PREPROCESSING = "auto"
#: The synthetic frames' spacing. Any positive period works: the side table is the only reader.
SYNTHETIC_FRAME_PERIOD_NS = 1_000_000_000
#: Frames pushed and not yet read back. Two keeps the recogniser busy without holding every frame.
MAX_FRAMES_IN_FLIGHT = 2
#: The model role whose thread count the recognition element compiles with.
INFERENCE_ROLE = "text_recognition"

_DECODE_GRAPH = GraphSpec(
    name="frame-ocr-decode",
    elements=(
        ("source", "filesrc"),
        ("demux", "qtdemux"),
        ("decoder", "decodebin3"),
        ("convert", "videoconvert"),
        ("caps", "capsfilter"),
        ("sink", "appsink"),
    ),
    static_links=(("convert", "caps"), ("caps", "sink")),
    demux_media_prefix="video/",
    demux_downstream="decoder",
    decoded=DecodedBranch(decoder="decoder", media_prefix="video/x-raw", downstream="convert"),
)
_RECOGNISE_GRAPH = GraphSpec(
    name="frame-ocr-recognise",
    elements=(("source", "appsrc"), ("inference", "gvainference"), ("sink", "appsink")),
    static_links=(("inference", "sink"),),
    source_downstream="inference",
)


@dataclass(frozen=True)
class _ModelStageStateWait(StateWaitDiagnostics):
    """A recognition graph that never starts is the profile's failure, not the media's.

    Nothing in it reads the source: its input is canvases this adapter built, so an element that will
    not load or pre-roll is the model not running as its profile declares.
    """

    def startup(self) -> Exception:
        return self.error_type("MODEL_PROFILE_UNAVAILABLE", self.startup_message)


def _diagnostics(
    state_wait: StateWaitDiagnostics, unavailable_code: str, bus_error_code: str = "MEDIA_CORRUPT"
) -> GraphDiagnostics:
    """The codes one graph reports. Only the recognition graph's are the model stage's."""
    return GraphDiagnostics(
        state_wait=state_wait,
        cancellation_type=FrameOcrCancelled,
        unavailable_code=unavailable_code,
        unavailable_message="The frame OCR pipeline is unavailable.",
        link_code=unavailable_code,
        link_message="The frame OCR pipeline cannot be linked.",
        seek_code="MEDIA_CORRUPT",
        seek_message="The requested instant is unavailable.",
        incomplete_code="MEDIA_CORRUPT",
        incomplete_message="Frame OCR did not complete.",
        bus_error_code=bus_error_code,
        bus_error_message=(
            "The text recogniser failed while reading a canvas."
            if bus_error_code != "MEDIA_CORRUPT"
            else "The media pipeline failed."
        ),
    )


_DECODE_DIAGNOSTICS = _diagnostics(
    StateWaitDiagnostics(
        error_type=FrameOcrError,
        deadline_message="Frame OCR exceeded its deadline.",
        startup_message="The frame OCR decode pipeline failed to start.",
        missing_stream_code="NO_VIDEO_STREAM",
        missing_stream_message="The requested video stream is unavailable.",
        reports_observed_bus_outcome=False,
    ),
    "MEDIA_CORRUPT",
)
_RECOGNISE_DIAGNOSTICS = _diagnostics(
    _ModelStageStateWait(
        error_type=FrameOcrError,
        deadline_message="Frame OCR exceeded its deadline.",
        startup_message="The text recogniser failed to start.",
        # Unreachable: the canvases are linked statically before the pipeline starts.
        missing_stream_code="MODEL_PROFILE_UNAVAILABLE",
        missing_stream_message="The text recogniser received no canvases.",
        reports_observed_bus_outcome=False,
    ),
    "MODEL_PROFILE_UNAVAILABLE",
    # It reads only canvases this adapter built, so an error posted mid-run is the recogniser not
    # running as its profile declares, never corrupt media: the decode graph already read the source.
    bus_error_code="MODEL_PROFILE_UNAVAILABLE",
)


@dataclass
class _DecodedRegions:
    """What the decode graph kept: per instant, the answering frame's timestamp and its region crops."""

    source_pts_ns: list[int | None]
    crops: list[list[np.ndarray]]
    decoded_frame_count: int = 0


class _FrameSelector:
    """The decode probe's decision: pass a frame only when it answers a pending instant.

    Runs on the streaming thread, so it records a timing defect instead of raising; the pumping thread
    raises it. When a seek follows, inactive until `reset`, so the pre-roll before the seek reaches the
    sink untouched. The first frame after the seek, or of the run, always passes: it is the pre-roll.

    Timestamps are judged as `track_objects` and `detect_video_events` judge theirs, from the first
    frame at or after the first instant (`DecodedTimestampGuard`). This probe sits ahead of the seek's
    gate, so it sees the whole lead the seek decodes before that instant, and a break there is not one
    any instant is answered across.
    """

    def __init__(self, targets_ns: Sequence[int], *, seeking: bool) -> None:
        self._targets_ns = tuple(targets_ns)
        self._cursor = InstantCursor(self._targets_ns)
        self._timestamps = self._new_guard()
        # With no seek the run starts selecting at once, and its first frame is the pre-roll frame.
        self._active = not seeking
        self._first_after_seek = True
        self.decoded_frame_count = 0
        self.timing_defect: str | None = None

    def _new_guard(self) -> DecodedTimestampGuard:
        return DecodedTimestampGuard(self._targets_ns[0], self._targets_ns[-1])

    def reset(self) -> None:
        self._cursor = InstantCursor(self._targets_ns)
        self._timestamps = self._new_guard()
        self._active = True
        self._first_after_seek = True
        self.decoded_frame_count = 0

    def passes(self, pts_ns: int | None, discontinuity: bool) -> bool:
        if not self._active:
            return True
        if self._cursor.done:
            # Read-ahead past the last instant: how much arrives before teardown varies between
            # identical runs, so it is neither converted nor counted.
            return False
        self.decoded_frame_count += 1
        if pts_ns is None:
            self.timing_defect = "The video stream does not provide continuous source PTS."
        else:
            self._timestamps.observe(pts_ns, discontinuity=discontinuity)
            self.timing_defect = self._timestamps.defect
        if self.timing_defect is not None:
            return False
        wanted = (
            bool(self._cursor.take(cast(int, pts_ns))) or self._first_after_seek
        )  # `pts_ns` is set: None returned above
        self._first_after_seek = False
        return wanted


class _DecodeRegions:
    """Seeks to the first instant and keeps each instant's regions from the frame that answers it."""

    waits_for_output = True

    def __init__(self, source_path: Path, plan: OcrPlan, color_order: str) -> None:
        self._source_path = source_path
        self._plan = plan
        self._color_order = color_order
        self._targets_ns = [instant.requested_pts_ns for instant in plan.instants]
        self._selector = _FrameSelector(self._targets_ns, seeking=self._targets_ns[0] > 0)
        self._cursor = InstantCursor(self._targets_ns)
        self._gst: Any = None
        self._sink: Any = None
        self.decoded = _DecodedRegions(source_pts_ns=[None] * len(plan.instants), crops=[[] for _ in plan.instants])

    def configure(self, gst: Any, elements: dict[str, Any]) -> None:
        elements["source"].set_property("location", str(self._source_path))
        elements["caps"].set_property("caps", gst.Caps.from_string(f"video/x-raw,format={self._color_order}"))
        elements["sink"].set_property("sync", False)
        elements["sink"].set_property("max-buffers", 2)
        elements["sink"].set_property("drop", False)

    def attach(self, gst: Any, elements: dict[str, Any], lifecycle: GstPipelineLifecycle) -> None:
        self._gst = gst
        self._sink = elements["sink"]
        pad = elements["convert"].get_static_pad("sink")
        lifecycle.track_probe(pad, pad.add_probe(gst.PadProbeType.BUFFER, self._probe))

    def _probe(self, _pad: Any, info: Any) -> Any:
        gst = self._gst
        buffer = info.get_buffer()
        pts_ns = None if buffer.pts == gst.CLOCK_TIME_NONE else int(buffer.pts)
        keep = self._selector.passes(pts_ns, buffer.has_flags(gst.BufferFlags.DISCONT))
        return gst.PadProbeReturn.OK if keep else gst.PadProbeReturn.DROP

    def seek(self, gst: Any) -> SeekRequest | None:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        """Snap to an access point before the first instant and decode forward, open-ended.

        The instant itself is what is asked for: the runner aims the seek a lead earlier and refuses one
        that still lands after it. An instant at zero needs no seek.
        """
        if self._targets_ns[0] <= 0:
            return None
        return SeekRequest(start_ns=self._targets_ns[0], stop_ns=None, accurate=False)

    def reset(self) -> None:
        self._selector.reset()
        self._cursor = InstantCursor(self._targets_ns)

    def consume(self, slice_ns: int) -> Consumption:
        if self._selector.timing_defect is not None:
            raise FrameOcrError("UNSUPPORTED_MEDIA", self._selector.timing_defect)
        sample = self._sink.emit("try-pull-sample", slice_ns)
        if sample is None:
            return READ_THE_BUS
        pts_ns = int(sample.get_buffer().pts)
        answered = self._cursor.take(pts_ns)
        if answered:
            self._keep(sample, pts_ns, answered)
        if self._cursor.done:
            return completed_with("instants-reached")
        return READ_THE_BUS

    def _keep(self, sample: Any, pts_ns: int, answered: tuple[int, ...]) -> None:
        frame = _frame_pixels(self._gst, sample, self._plan)
        try:
            for index in answered:
                self.decoded.source_pts_ns[index] = pts_ns
                self.decoded.crops[index] = [
                    np.array(frame[box.top : box.bottom, box.left : box.right])
                    for box in (region.box for region in self._plan.instants[index].regions)
                ]
        finally:
            del frame

    def end_of_stream(self) -> None:
        """The source ended with an instant unanswered: no frame at or after it exists.

        Unless the probe recorded a timing defect, after which it dropped every frame: then the
        defect is the answer, and the source running out is only its consequence.
        """
        if self._selector.timing_defect is not None:
            raise FrameOcrError("UNSUPPORTED_MEDIA", self._selector.timing_defect)
        raise FrameOcrError("FRAME_NOT_FOUND", "No frame was reached for a requested instant before the source ended.")

    def finish(self) -> None:
        self.decoded.decoded_frame_count = self._selector.decoded_frame_count

    def release(self) -> None:
        self._sink = None
        self._gst = None


def _frame_pixels(gst: Any, sample: Any, plan: OcrPlan) -> np.ndarray:
    """One decoded frame's pixels as `(height, width, 3)`, copied out of the mapped buffer.

    The size is checked against the plan, because the regions were converted to pixels of the frame
    discovery reported, and a decoder producing another size would read the wrong pixels.
    """
    # pylint: disable=import-outside-toplevel  # the bindings load only on the native thread, after `initialize_gst`
    from gi.repository import GstVideo

    info = GstVideo.VideoInfo.new_from_caps(sample.get_caps())
    if (info.width, info.height) != (plan.frame_width, plan.frame_height):
        raise FrameOcrError("UNSUPPORTED_MEDIA", "The decoded frame size differs from the discovered size.")
    buffer = sample.get_buffer()
    mapped, map_info = buffer.map(gst.MapFlags.READ)
    if not mapped:
        raise FrameOcrError("MEDIA_CORRUPT", "A decoded frame could not be read.")
    try:
        rows = np.frombuffer(map_info.data, dtype=np.uint8)[: info.stride[0] * info.height]
        return rows.reshape(info.height, info.stride[0])[:, : info.width * 3].reshape(info.height, info.width, 3).copy()
    finally:
        buffer.unmap(map_info)


@dataclass(frozen=True)
class _OcrCall:
    """One call's inputs to the worker, as one value."""

    source_path: Path
    plan: OcrPlan
    spec: RecogniserSpec


@dataclass(frozen=True)
class _Canvases:
    """Every region's canvas origin and crop, in request order, and how they are packed into frames."""

    origins: tuple[CanvasOrigin, ...]
    crops: tuple[np.ndarray, ...]
    frames: tuple[tuple[Placement, ...], ...]
    frame_width: int
    frame_height: int


def _canvases(plan: OcrPlan, decoded: _DecodedRegions, spec: RecogniserSpec) -> _Canvases:
    origins = tuple(
        CanvasOrigin(instant_index=index, region_id=region.region_id)
        for index, instant in enumerate(plan.instants)
        for region in instant.regions
    )
    crops = tuple(crop for instant_crops in decoded.crops for crop in instant_crops)
    sizes = [canvas_size(crop.shape[1], crop.shape[0], spec.input_width, spec.input_height) for crop in crops]
    width, height = mosaic_size(sizes)
    return _Canvases(
        origins=origins,
        crops=crops,
        frames=pack_canvases(sizes, width, height),
        frame_width=width,
        frame_height=height,
    )


class _RecogniseCanvases:
    """Feeds the packed canvases to the recogniser and decodes each canvas's output tensor."""

    waits_for_output = True

    def __init__(
        self,
        canvases: _Canvases,
        spec: RecogniserSpec,
        threads: InferenceThreads,
    ) -> None:
        self._canvases = canvases
        self._spec = spec
        self._threads = threads
        self._table = SyntheticPtsTable(frame_period_ns=SYNTHETIC_FRAME_PERIOD_NS)
        #: The index, in request order, of each frame's first canvas.
        self._first_canvas = cast(list[int], np.cumsum([0, *(len(frame) for frame in canvases.frames)]).tolist())
        self._gst: Any = None
        self._source: Any = None
        self._sink: Any = None
        self._caps: Any = None
        self._pushed = 0
        self._returned = 0
        self._ended = False
        self.reads: dict[CanvasOrigin, CtcRead] = {}

    def configure(self, gst: Any, elements: dict[str, Any]) -> None:
        self._caps = gst.Caps.from_string(
            f"video/x-raw,format={self._spec.color_order},"
            f"width={self._canvases.frame_width},height={self._canvases.frame_height},framerate=0/1"
        )
        source = elements["source"]
        source.set_property("caps", self._caps)
        source.set_property("format", gst.Format.TIME)
        _configure_recogniser(elements["inference"], self._spec, self._threads)
        # **Not asynchronous, or the graph never starts.** An asynchronous sink waits for a pre-roll
        # buffer before it lets the graph reach the running state, and no canvas exists until this
        # operation pushes one. Measured in the pinned image: with the default the state wait reaches
        # its deadline with nothing on the bus. With it off the graph is already PLAYING when the
        # runner's drain first calls `consume` between state polls (`gst_graph._SinkDrain`), so the
        # first canvases may be pushed there; the pumping loop pushes the rest.
        elements["sink"].set_property("async", False)
        elements["sink"].set_property("sync", False)
        elements["sink"].set_property("max-buffers", MAX_FRAMES_IN_FLIGHT + 1)
        elements["sink"].set_property("drop", False)

    def attach(self, gst: Any, elements: dict[str, Any], lifecycle: GstPipelineLifecycle) -> None:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        self._gst = gst
        self._source = elements["source"]
        self._sink = elements["sink"]

    def seek(self, gst: Any) -> None:  # pylint: disable=unused-argument  # GraphOperation's hook signature
        return None

    def reset(self) -> None:
        """Unreachable: there is no seek."""

    def consume(self, slice_ns: int) -> Consumption:
        self._feed()
        sample = self._sink.emit("try-pull-sample", slice_ns)
        if sample is None:
            return READ_THE_BUS
        self._returned += 1
        self._read(sample)
        return READ_THE_BUS

    def _feed(self) -> None:
        frames = self._canvases.frames
        while self._pushed < len(frames) and self._pushed - self._returned < MAX_FRAMES_IN_FLIGHT:
            self._push(frames[self._pushed])
            self._pushed += 1
        if self._pushed == len(frames) and not self._ended:
            self._source.emit("end-of-stream")
            self._ended = True

    def _push(self, placements: tuple[Placement, ...]) -> None:
        gst = self._gst
        first = self._first_canvas[self._pushed]
        buffer = _frame_buffer(gst, _mosaic(self._canvases, self._spec, placements, first))
        buffer.pts = self._table.add_frame([self._canvases.origins[first + placement.slot] for placement in placements])
        buffer.duration = SYNTHETIC_FRAME_PERIOD_NS
        _add_regions(gst, buffer, placements, self._canvases.frame_width, self._canvases.frame_height)
        if self._source.emit("push-buffer", buffer) != gst.FlowReturn.OK:
            raise FrameOcrError("MODEL_PROFILE_UNAVAILABLE", "The text recogniser refused a canvas.")

    def _read(self, sample: Any) -> None:
        buffer = sample.get_buffer()
        try:
            for label, values, dims in _region_outputs(buffer):
                origin = self._table.claim(int(buffer.pts), int(label))
                self.reads[origin] = read_region_tensor(values, dims, self._spec)
        except (SyntheticPtsMiss, ValueError, TypeError) as error:
            raise FrameOcrError(
                "MODEL_PROFILE_UNAVAILABLE", "A recogniser output does not map to one canvas."
            ) from error

    def end_of_stream(self) -> None:
        """The canvases ran out, which is how this graph ends; `finish` checks every one came back."""

    def finish(self) -> None:
        try:
            self._table.require_complete()
        except SyntheticPtsMiss as error:
            raise FrameOcrError(
                "MODEL_PROFILE_UNAVAILABLE", "The recogniser returned no output for a region."
            ) from error

    def release(self) -> None:
        self._source = None
        self._sink = None
        self._caps = None
        self._gst = None


def _mosaic(canvases: _Canvases, spec: RecogniserSpec, placements: tuple[Placement, ...], first: int) -> np.ndarray:
    """One synthetic frame: mid-grey, with each of its canvases painted at its placement."""
    mosaic = np.full((canvases.frame_height, canvases.frame_width, 3), CANVAS_FILL, dtype=np.uint8)
    for placement in placements:
        rows = slice(placement.y, placement.y + placement.height)
        columns = slice(placement.x, placement.x + placement.width)
        paint_canvas(
            mosaic[rows, columns],
            canvases.crops[first + placement.slot],
            input_width=spec.input_width,
            input_height=spec.input_height,
        )
    return mosaic


def _frame_buffer(gst: Any, mosaic: np.ndarray) -> Any:
    """A buffer holding `mosaic`'s bytes, copied once, straight into memory the buffer owns.

    `Buffer.new_wrapped(mosaic.tobytes())` copies twice. At 6 to 10 MB a frame, those copies, the
    wrapping and the push measured 0.25 s of the 0.80 s a 2,280-region call spent pushing canvases.
    """
    buffer = gst.Buffer.new_allocate(None, mosaic.nbytes, None)
    mapped, map_info = buffer.map(gst.MapFlags.WRITE)
    if not mapped:
        raise FrameOcrError("MODEL_PROFILE_UNAVAILABLE", "A canvas frame could not be written.")
    try:
        np.copyto(np.frombuffer(map_info.data, dtype=np.uint8), mosaic.reshape(-1))
    finally:
        buffer.unmap(map_info)
    return buffer


def _configure_recogniser(element: Any, spec: RecogniserSpec, threads: InferenceThreads) -> None:
    """Every recogniser property comes from the verified profile; nothing here is a literal choice.

    The model-proc is named because it carries the profile's input pre-processing; the element then
    publishes the raw tensor of each region, since `gvainference` runs no converter.
    """
    element.set_property("model", str(spec.network_path))
    element.set_property("model-proc", str(spec.model_proc_path))
    element.set_property("device", spec.device)
    if spec.preprocessing_backend != AUTOMATIC_PREPROCESSING:
        element.set_property("pre-process-backend", spec.preprocessing_backend)
    element.set_property("inference-region", "roi-list")
    # Never shared between requests: see `inference_instance_id`.
    element.set_property("model-instance-id", inference_instance_id())
    configure_inference_threads(element, threads, INFERENCE_ROLE, precision=spec.inference_precision)


def _add_regions(gst: Any, buffer: Any, placements: tuple[Placement, ...], frame_width: int, frame_height: int) -> None:
    """Mark each placement on `buffer` as a region for `gvainference`, labelled with its slot.

    The records gstgva's `add_region` writes, in its order, without its per-region wrapper objects:
    an analytics object-detection record, the region-of-interest meta carrying that record's id, and
    on it a `detection` parameter holding the box as fractions of the frame. Measured in the pinned
    image: the element reads nothing from a region missing either meta; it crops by the `detection`
    parameter, reading every region as no text without one; and moving the metas' rectangle a pixel
    changes no read where moving the parameter's `x_min` a pixel does.
    """
    # pylint: disable=import-outside-toplevel  # the bindings load only on the native thread, after `initialize_gst`
    from gi.repository import GLib, GstAnalytics, GstVideo

    relation = GstAnalytics.buffer_add_analytics_relation_meta(buffer)
    for placement in placements:
        label = str(placement.slot)
        box = (placement.x, placement.y, placement.width, placement.height)
        added, record = relation.add_oriented_od_mtd(GLib.quark_from_string(label), *box, 0.0, 0.0)
        if not added:
            raise FrameOcrError("MODEL_PROFILE_UNAVAILABLE", "A canvas could not be marked for reading.")
        region = GstVideo.buffer_add_video_region_of_interest_meta(buffer, label, *box)
        region.id = record.id
        region.add_param(_detection(gst, placement, frame_width, frame_height))


def _detection(gst: Any, placement: Placement, frame_width: int, frame_height: int) -> Any:
    """gstgva's `detection` parameter for one region: its confidence, then its box as fractions."""
    detection = gst.Structure.new_empty("detection")
    for field, value in (
        ("confidence", 0.0),
        ("x_min", placement.x / frame_width),
        ("x_max", (placement.x + placement.width) / frame_width),
        ("y_min", placement.y / frame_height),
        ("y_max", (placement.y + placement.height) / frame_height),
    ):
        detection.set_value(field, value)
    return detection


def _region_outputs(buffer: Any) -> list[tuple[str, np.ndarray, list[int]]]:
    """Each region on a recognised buffer: its label, and its one raw output tensor's values and dims.

    Read straight off the region-of-interest metas, where `gvainference` attaches each region's output
    as a parameter, with gstgva's own tensor reader, so the values are a view of the same bytes. Its
    `regions()` reaches those parameters through the analytics relation meta instead, and for every
    region asks the relation to each other record of the frame: measured at 0.5 ms a region.
    """
    # pylint: disable=import-outside-toplevel  # the bindings load only on the native thread, after `initialize_gst`
    from gi.repository import GLib, GstVideo
    from gstgva.tensor import Tensor
    from gstgva.util import VideoRegionOfInterestMeta, libgst

    api = hash(GstVideo.video_region_of_interest_meta_api_get_type())
    state = ctypes.c_void_p()
    outputs = []
    while meta := libgst.gst_buffer_iterate_meta_filtered(hash(buffer), ctypes.byref(state), api):
        region = ctypes.cast(meta, ctypes.POINTER(VideoRegionOfInterestMeta)).contents
        values, dims = _output_tensor([Tensor(structure) for structure in _parameters(region)])
        outputs.append((GLib.quark_to_string(region.roi_type), values, dims))
    return outputs


def _parameters(region: Any) -> Iterator[int]:
    """The structures attached to one region-of-interest meta, in its parameter list's order."""
    item = region._params  # pylint: disable=protected-access  # gstgva's ctypes field; the module has no public reader
    while item:
        yield item.contents.data
        item = item.contents.next


def _output_tensor(tensors: Sequence[Any]) -> tuple[np.ndarray, list[int]]:
    """The one raw output tensor `gvainference` attached to a region, as values and dimensions.

    Skipped, as gstgva's path skipped them: the `detection` box, a tracker's `object_id`, and a
    classification result.
    """
    outputs = [
        tensor
        for tensor in tensors
        if tensor.name() not in ("detection", "object_id") and tensor.type() != "classification_result"
    ]
    if len(outputs) != 1:
        raise ValueError(f"a region carries {len(outputs)} output tensors, not one")
    (tensor,) = outputs
    return tensor.data(), list(tensor.dims())


class GstFrameRecogniser:
    """Runs the decode graph, then the recognition graph, under one deadline."""

    def __init__(
        self,
        lifecycle_observer: Callable[[str], None] | None = None,
        clock: Callable[[], int] = monotonic_ns,
        inference_threads: InferenceThreads = InferenceThreads(),
    ) -> None:
        self._clock = clock
        self._inference_threads = inference_threads
        self._decode = GraphRunner(_DECODE_GRAPH, _DECODE_DIAGNOSTICS, clock=clock, observer=lifecycle_observer)
        self._recognise = GraphRunner(
            _RECOGNISE_GRAPH, _RECOGNISE_DIAGNOSTICS, clock=clock, observer=lifecycle_observer
        )

    @property
    def inference_threads(self) -> InferenceThreads:
        """The thread counts this adapter's recognition element compiles with."""
        return self._inference_threads

    async def recognise(
        self, source_path: Path, plan: OcrPlan, recogniser: RecogniserSpec, timeout_seconds: float
    ) -> FrameRecognition:
        interruptions: list[FrameOcrCancelled] = []
        return await run_native(
            self._recognise_sync,
            _OcrCall(source_path=source_path, plan=plan, spec=recogniser),
            timeout_seconds,
            interruptions=interruptions,
        )

    def _recognise_sync(
        self, call: _OcrCall, timeout_seconds: float, interruptions: list[FrameOcrCancelled]
    ) -> FrameRecognition:
        initialize_gst()
        # pylint: disable=import-outside-toplevel  # the bindings load only on the native thread, after `initialize_gst`
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstApp", "1.0")
        gi.require_version("GstVideo", "1.0")
        gi.require_version("GstAnalytics", "1.0")
        from gi.repository import Gst

        deadline_ns = self._clock() + int(timeout_seconds * 1_000_000_000)
        plan, spec = call.plan, call.spec
        decode = _DecodeRegions(call.source_path, plan, spec.color_order)
        decoded = self._decode.run(
            Gst, decode, stream_index=0, timeout_seconds=timeout_seconds, interruptions=interruptions
        )
        recognise = _RecogniseCanvases(_canvases(plan, decode.decoded, spec), spec, self._inference_threads)
        outcome = self._recognise.run(
            Gst,
            recognise,
            stream_index=0,
            timeout_seconds=max(0.0, (deadline_ns - self._clock()) / 1_000_000_000),
            interruptions=interruptions,
        )
        return FrameRecognition(
            instants=_instants(plan, decode.decoded, recognise.reads),
            # The seek's gate dropped some decoded frames before this graph's probe could count them.
            decoded_frame_count=decode.decoded.decoded_frame_count + decoded.dropped_before_start_count,
            recognised_region_count=len(recognise.reads),
            bus_outcome=outcome.bus_outcome,
            pipeline_final_state=outcome.pipeline_final_state,
            gstreamer_version=outcome.gstreamer_version,
        )


def _instants(
    plan: OcrPlan, decoded: _DecodedRegions, reads: dict[CanvasOrigin, CtcRead]
) -> tuple[InstantRecognition, ...]:
    instants = []
    for index, instant in enumerate(plan.instants):
        source_pts_ns = decoded.source_pts_ns[index]
        assert source_pts_ns is not None, "the decode graph completes only with every instant answered"
        instants.append(
            InstantRecognition(
                source_pts_ns=source_pts_ns,
                reads=tuple(
                    reads[CanvasOrigin(instant_index=index, region_id=region.region_id)] for region in instant.regions
                ),
            )
        )
    return tuple(instants)
