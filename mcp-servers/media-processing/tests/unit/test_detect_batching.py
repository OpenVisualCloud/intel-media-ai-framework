# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`detect_objects` runs every image of one call through one detection graph.

The per-image graph loaded and compiled the network for every image: measured on 8 cores of the
pinned image, about 0.33 s of loading for about 6 ms of inference per image. These tests hold the
two halves of the batch path on a bare host: the service asks a batch-capable adapter **once** for
the whole set, and the adapter's operation joins each output to its image by the timestamp it
stamped on that image rather than by arrival order, refusing anything it cannot join.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from media_mcp.pipelines.detections import (
    DetectorSpec,
    ImageAnalysis,
    ImageDetectionError,
    ImageDetector,
    detect_images,
)
from media_mcp.pipelines.gst_detections import (
    IMAGE_PERIOD_NS,
    _DetectImages,
)
from media_mcp.pipelines.gst_graph import CONSUME_AGAIN, READ_THE_BUS
from media_mcp.pipelines.lifecycle import GstPipelineLifecycle

_SPEC = DetectorSpec(
    network_path=Path("/models/detector.xml"),
    model_proc_path=None,
    device="CPU",
    threshold=0.5,
    color_order="BGR",
    preprocessing_backend="auto",
)
_OK = "ok"
#: The operation under test never touches its lifecycle; the type demands one.
_NO_LIFECYCLE = cast(GstPipelineLifecycle, None)


def _analysis(width: int = 1280) -> ImageAnalysis:
    return ImageAnalysis(detections=(), width=width, height=533, bus_outcome="eos", pipeline_final_state="NULL")


class _OneAtATime:
    def __init__(self) -> None:
        self.calls: list[Path] = []

    async def detect(self, image_path, detector, timeout_seconds):
        self.calls.append(image_path)
        return _analysis()


class _Batching(_OneAtATime):
    def __init__(self, answers: int | None = None) -> None:
        super().__init__()
        self.batches: list[tuple[Path, ...]] = []
        self._answers = answers

    async def detect_many(self, image_paths, detector, timeout_seconds):
        self.batches.append(tuple(image_paths))
        count = len(image_paths) if self._answers is None else self._answers
        return tuple(_analysis(width=index + 1) for index in range(count))


_PATHS = [Path(f"/images/frame-{index}.jpg") for index in range(5)]


@pytest.mark.anyio
async def test_a_batch_capable_detector_is_asked_once_for_the_whole_set() -> None:
    detector = _Batching()

    analyses = await detect_images(cast(ImageDetector, detector), _PATHS, _SPEC, lambda: 60.0)

    assert detector.batches == [tuple(_PATHS)]
    assert not detector.calls
    assert [analysis.width for analysis in analyses] == [1, 2, 3, 4, 5]


@pytest.mark.anyio
async def test_a_detector_without_a_batch_is_still_served_one_image_at_a_time() -> None:
    detector = _OneAtATime()

    analyses = await detect_images(cast(ImageDetector, detector), _PATHS, _SPEC, lambda: 60.0)

    assert detector.calls == _PATHS
    assert len(analyses) == len(_PATHS)


@pytest.mark.anyio
async def test_a_batch_answering_for_fewer_images_is_refused() -> None:
    with pytest.raises(ImageDetectionError) as raised:
        await detect_images(cast(ImageDetector, _Batching(answers=4)), _PATHS, _SPEC, lambda: 60.0)

    assert raised.value.code == "MODEL_PROFILE_UNAVAILABLE"


class _Buffer:
    def __init__(self, pts: int, payload: bytes = b"") -> None:
        self.pts = pts
        self.duration = 0
        self.payload = payload


class _Source:
    def __init__(self, push_returns: str = _OK) -> None:
        self.pushed: list[_Buffer] = []
        self.ended = False
        self._push_returns = push_returns

    def emit(self, signal, *args):
        if signal == "push-buffer":
            assert not self.ended
            self.pushed.append(args[0])
            return self._push_returns
        assert signal == "end-of-stream"
        self.ended = True
        return _OK


class _Sample:
    def __init__(self, pts: int, width: int) -> None:
        self._buffer = _Buffer(pts)
        self._width = width

    def get_buffer(self):
        return self._buffer

    def get_caps(self):
        values = {"width": self._width, "height": 533}
        structure = SimpleNamespace(get_value=values.__getitem__)
        return SimpleNamespace(get_structure=lambda _index: structure)


class _Sink:
    def __init__(self) -> None:
        self.queue: list[_Sample] = []

    def emit(self, signal, _timeout):
        assert signal == "try-pull-sample"
        return self.queue.pop(0) if self.queue else None


_GST = SimpleNamespace(
    Buffer=SimpleNamespace(new_wrapped=lambda payload: _Buffer(-1, payload)),
    FlowReturn=SimpleNamespace(OK=_OK),
)


def _message(label: str) -> str:
    return (
        '{"objects":[{"detection":{"label":"%s","label_id":0,"confidence":0.9,'
        '"bounding_box":{"x_min":0.1,"y_min":0.2,"x_max":0.3,"y_max":0.4}}}]}' % label
    )


def _operation(paths, labels_by_pts=None):
    """The operation with doubles for the source, the sink, and the metadata reader."""
    labels_by_pts = labels_by_pts or {}

    def video_frame(buffer):
        return SimpleNamespace(messages=lambda: [_message(labels_by_pts.get(buffer.pts, "x"))])

    operation = _DetectImages(paths, _SPEC, video_frame, read_bytes=lambda path: str(path).encode())
    source, sink = _Source(), _Sink()
    operation.attach(_GST, {"source": source, "sink": sink}, lifecycle=_NO_LIFECYCLE)
    return operation, source, sink


def test_every_image_is_pushed_in_order_stamped_with_its_index_then_the_stream_ends() -> None:
    operation, source, _sink = _operation(_PATHS)

    assert operation.consume(0) is READ_THE_BUS

    assert [buffer.pts for buffer in source.pushed] == [index * IMAGE_PERIOD_NS for index in range(len(_PATHS))]
    assert [buffer.payload for buffer in source.pushed] == [str(path).encode() for path in _PATHS]
    assert source.ended


def test_images_the_decoder_drops_end_the_stream_rather_than_stall_it() -> None:
    """`jpegdec` drops a JPEG it cannot decode and posts nothing on the bus, so the only signal is the
    end of stream arriving short. A feed that waited for answers before pushing the rest would wait
    for the deadline instead once enough images in a row never came back."""
    paths = [Path(f"/images/frame-{index}.jpg") for index in range(6)]
    operation, source, sink = _operation(paths)
    # The first four never decode, so nothing comes back yet: every image must already be on its way.
    assert operation.consume(0) is READ_THE_BUS
    assert len(source.pushed) == len(paths)
    assert source.ended
    # Only the last two come back, then the stream ends short.
    sink.queue = [_Sample(4 * IMAGE_PERIOD_NS, 100), _Sample(5 * IMAGE_PERIOD_NS, 100)]
    assert operation.consume(0) is CONSUME_AGAIN
    assert operation.consume(0) is CONSUME_AGAIN

    with pytest.raises(ImageDetectionError) as raised:
        operation.end_of_stream()
    assert raised.value.code == "UNSUPPORTED_MEDIA"


def test_outputs_are_joined_to_their_images_by_timestamp_not_arrival() -> None:
    paths = _PATHS[:3]
    labels = {0: "car", IMAGE_PERIOD_NS: "person", 2 * IMAGE_PERIOD_NS: "dog"}
    operation, source, sink = _operation(paths, labels)
    operation.consume(0)
    assert source.ended
    # Arriving out of order, each with its own size.
    sink.queue = [
        _Sample(2 * IMAGE_PERIOD_NS, 300),
        _Sample(0, 100),
        _Sample(IMAGE_PERIOD_NS, 200),
    ]

    assert operation.consume(0) is CONSUME_AGAIN
    assert operation.consume(0) is CONSUME_AGAIN
    assert operation.consume(0).completed_as == "eos"
    operation.finish()

    widths = [width for width, _height, _detections in operation.analyses]
    found = [detections[0].label for _width, _height, detections in operation.analyses]
    assert widths == [100, 200, 300]
    assert found == ["car", "person", "dog"]


@pytest.mark.parametrize("pts", [IMAGE_PERIOD_NS * 7, IMAGE_PERIOD_NS // 2, 0])
def test_an_output_that_joins_no_unanswered_image_is_refused(pts: int) -> None:
    operation, _source, sink = _operation(_PATHS[:2])
    operation.consume(0)
    sink.queue = [_Sample(0, 100), _Sample(pts, 100)]
    operation.consume(0)

    with pytest.raises(ImageDetectionError) as raised:
        operation.consume(0)

    assert raised.value.code == "MODEL_PROFILE_UNAVAILABLE"


def test_a_stream_ending_before_every_image_answered_is_a_failure() -> None:
    operation, _source, sink = _operation(_PATHS[:2])
    operation.consume(0)
    sink.queue = [_Sample(0, 100)]
    operation.consume(0)

    with pytest.raises(ImageDetectionError) as raised:
        operation.end_of_stream()

    assert raised.value.code == "UNSUPPORTED_MEDIA"


def test_an_unreadable_image_is_reported_as_the_media() -> None:
    def unreadable(_path):
        raise FileNotFoundError("gone")

    operation = _DetectImages(_PATHS[:1], _SPEC, lambda _buffer: None, read_bytes=unreadable)
    operation.attach(_GST, {"source": _Source(), "sink": _Sink()}, lifecycle=_NO_LIFECYCLE)

    with pytest.raises(ImageDetectionError) as raised:
        operation.consume(0)

    assert raised.value.code == "UNSUPPORTED_MEDIA"


def test_a_refused_push_lets_the_bus_report_first() -> None:
    """`appsrc` refuses a push when the graph is already flushing, usually because an element has
    posted the real error. That error, and its code, is the answer; the refusal is raised only when
    the bus had nothing to say."""
    operation = _DetectImages(_PATHS, _SPEC, lambda _buffer: None, read_bytes=lambda path: str(path).encode())
    source = _Source(push_returns="flushing")
    operation.attach(_GST, {"source": source, "sink": _Sink()}, lifecycle=_NO_LIFECYCLE)

    assert operation.consume(0) is READ_THE_BUS
    assert len(source.pushed) == 1, "nothing more is pushed once one push is refused"
    assert not source.ended
    with pytest.raises(ImageDetectionError) as raised:
        operation.consume(0)
    assert raised.value.code == "MODEL_PROFILE_UNAVAILABLE"
