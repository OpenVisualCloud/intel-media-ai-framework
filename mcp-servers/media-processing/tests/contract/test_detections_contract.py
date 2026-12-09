# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Model-level rules of the detection contract, provable without a server or a pipeline.

The retiring `extract_visual_entities` had a contract test and `detect_objects` inherited its shapes
but not that layer, which a review caught. These are the rules that must fail at validation time
rather than at runtime: the result envelope's legal states, the per-image detection bound, and the
box ordering every consumer of a normalized box relies on.
"""

import pytest
from pydantic import ValidationError

from media_mcp.contracts.common import ExecutionRef, SourceIdentity
from media_mcp.contracts.detections import (
    MAX_DETECTIONS_PER_FRAME,
    MAX_IMAGES_PER_REQUEST,
    DetectedImage,
    DetectObjectsData,
    DetectObjectsMetrics,
    DetectObjectsResult,
    ImageDetection,
    ModelLineage,
    NormalizedBox,
)


def _detection(confidence: float = 0.9) -> ImageDetection:
    return ImageDetection(
        detection_id="det_0001",
        label="vehicle",
        label_id=2,
        confidence=confidence,
        box=NormalizedBox(x_min=0.1, y_min=0.1, x_max=0.2, y_max=0.2),
    )


def _image(detections: list[ImageDetection] | None = None) -> DetectedImage:
    return DetectedImage(
        artifact_uri="workspace://artifacts/frames/frame-1.jpg",
        source_pts_ns=42_033_333_333,
        width=1278,
        height=434,
        detections=detections if detections is not None else [_detection()],
    )


def _data(images: list[DetectedImage] | None = None) -> DetectObjectsData:
    return DetectObjectsData(
        detection_profile_id="visual-entities-poc-v1",
        detection_profile_version=1,
        min_confidence=None,
        image_count=1,
        images=images if images is not None else [_image()],
    )


def _execution() -> ExecutionRef:
    return ExecutionRef(
        tool_contract="detect_objects@0.1.0",
        pipeline="image-object-detector",
        configuration="jpeg-still-gvadetect-normalized-boxes-finite-video-poc-v1",
        reproducibility="model_bound",
        model_profile="visual-entities-poc-v1",
    )


def _error() -> dict:
    return {
        "code": "ANALYSIS_PROFILE_UNSUPPORTED",
        "category": "inference",
        "message": "The detection profile is not installed.",
        "retryable": False,
    }


def _result(**changes) -> DetectObjectsResult:
    payload = {
        "status": "ok",
        "operation_id": "operation-1",
        "source": SourceIdentity(
            uri="workspace://inputs/clip.mp4",
            source_id=f"sha256:{'c2' * 32}",
            sha256="c2" * 32,
            size_bytes=1024,
        ),
        "data": _data(),
        "execution": _execution(),
        "metrics": DetectObjectsMetrics(elapsed_ns=1),
        "error": None,
    }
    return DetectObjectsResult.model_validate(payload | changes)


@pytest.mark.parametrize(
    ("status", "has_data", "has_error", "legal"),
    [
        ("ok", True, False, True),
        ("partial", True, True, True),
        ("cancelled", False, True, True),
        ("error", False, True, True),
        ("ok", True, True, False),
        ("ok", False, False, False),
        ("error", True, True, False),
        ("error", False, False, False),
        ("cancelled", True, True, False),
        ("partial", False, True, False),
    ],
)
def test_the_result_admits_exactly_the_legal_envelope_states(
    status: str, has_data: bool, has_error: bool, legal: bool
) -> None:
    """A half-visible result — data beside an error on a success — must fail at validation time."""
    changes = {
        "status": status,
        "data": _data() if has_data else None,
        "error": _error() if has_error else None,
    }
    if legal:
        assert _result(**changes).status == status
    else:
        with pytest.raises(ValidationError):
            _result(**changes)


@pytest.mark.security
def test_an_image_at_the_detection_bound_validates_and_one_over_it_does_not() -> None:
    """The bound is the response ceiling's, and the service refuses rather than truncating.

    Pinned here as well as in the service because a model that quietly accepted more would let a
    result past this layer that no caller could tell from a complete one.
    """
    at_bound = [_detection() for _ in range(MAX_DETECTIONS_PER_FRAME)]
    assert len(_image(at_bound).detections) == MAX_DETECTIONS_PER_FRAME

    with pytest.raises(ValidationError):
        _image([_detection() for _ in range(MAX_DETECTIONS_PER_FRAME + 1)])


@pytest.mark.security
def test_a_result_may_not_describe_more_images_than_one_call_admits() -> None:
    with pytest.raises(ValidationError):
        _data([_image() for _ in range(MAX_IMAGES_PER_REQUEST + 1)])


def test_an_empty_detection_list_is_a_valid_image() -> None:
    """Found nothing is an answer, so the model must not require a detection."""
    assert _image([]).detections == []


@pytest.mark.parametrize(
    "box",
    [
        {"x_min": 0.9, "y_min": 0.1, "x_max": 0.2, "y_max": 0.3},
        {"x_min": 0.1, "y_min": 0.9, "x_max": 0.2, "y_max": 0.3},
        {"x_min": -0.1, "y_min": 0.1, "x_max": 0.2, "y_max": 0.3},
        {"x_min": 0.1, "y_min": 0.1, "x_max": 1.2, "y_max": 0.3},
    ],
    ids=["x-inverted", "y-inverted", "below-zero", "above-one"],
)
def test_a_box_outside_its_own_rules_is_refused(box: dict) -> None:
    with pytest.raises(ValidationError):
        NormalizedBox(**box)


def test_a_zero_area_box_is_legal_because_a_detector_may_report_one() -> None:
    """Legal at the contract, and the crop path clamps it rather than failing a pipeline."""
    degenerate = NormalizedBox(x_min=0.5, y_min=0.5, x_max=0.5, y_max=0.5)
    assert degenerate.x_min == degenerate.x_max


def test_the_public_field_set_is_pinned() -> None:
    """A field added without updating this test is a contract change nobody reviewed."""
    assert set(DetectObjectsResult.model_fields) == {
        "status",
        "operation_id",
        "source",
        "data",
        "artifacts",
        "model",
        "pipeline",
        "warnings",
        "execution",
        "metrics",
        "error",
    }
    assert set(DetectedImage.model_fields) == {
        "artifact_uri",
        "source_pts_ns",
        "width",
        "height",
        "truncated",
        "detections",
    }
    assert set(ImageDetection.model_fields) == {
        "detection_id",
        "label",
        "label_id",
        "confidence",
        "box",
        "crop_artifact_id",
    }
    # Added here because it was the one caller-visible model in this contract that nothing pinned:
    # `detect_objects` has no generated schema block, since `publication/tool_surface.py` configures
    # no model cache, so widening this model would otherwise land completely invisible.
    assert set(ModelLineage.model_fields) == {
        "profile_id",
        "profile_version",
        "model_family",
        "precision",
        "network_sha256",
        "weights_sha256",
        "post_processing",
        "model_proc_sha256",
        "device",
        "threshold",
        "preprocessing_backend",
        "input_width",
        "input_height",
        "input_layout",
        "input_color_order",
    }


def _lineage(**changes) -> ModelLineage:
    payload = {
        "profile_id": "coco-detection-v1",
        "profile_version": 1,
        "model_family": "yolo26s",
        "precision": "FP32",
        "network_sha256": "a1" * 32,
        "weights_sha256": "b2" * 32,
        "post_processing": "embedded_metadata",
        "model_proc_sha256": None,
        "device": "CPU",
        "threshold": 0.5,
        "preprocessing_backend": "auto",
        "input_width": None,
        "input_height": None,
        "input_layout": "NCHW",
        "input_color_order": "BGR",
    }
    return ModelLineage.model_validate(payload | changes)


def test_lineage_admits_a_model_that_carries_its_own_post_processing() -> None:
    """The three fields such a profile cannot fill are null, and one field says why.

    Null here is a legitimate value rather than a gap: the network's `rt_info` declares the
    post-processing, so there is no second file to checksum, and a dynamic input shape has no fixed
    geometry. Nothing is lost — that metadata lives inside the network file and travels under
    `network_sha256`.
    """
    lineage = _lineage()
    assert lineage.post_processing == "embedded_metadata"
    assert lineage.model_proc_sha256 is None
    assert (lineage.input_width, lineage.input_height) == (None, None)


def test_lineage_still_requires_the_values_a_null_never_explains() -> None:
    """The widening is narrow: only the three fields a model-proc-less profile cannot fill.

    `post_processing` in particular has no default. A profile that failed to declare where its
    post-processing came from would otherwise publish a null checksum with nothing to interpret it.
    """
    for absent in (
        "post_processing",
        "preprocessing_backend",
        "input_layout",
        "device",
        "profile_version",
    ):
        payload = _lineage().model_dump()
        del payload[absent]
        with pytest.raises(ValidationError):
            ModelLineage.model_validate(payload)


def test_lineage_refuses_a_post_processing_source_outside_the_two_that_exist() -> None:
    with pytest.raises(ValidationError):
        _lineage(post_processing="rt_info")


def test_lineage_admits_a_model_whose_post_processing_came_from_a_file() -> None:
    """The other legal combination, so the coherence rule below cannot be satisfied by a constant."""
    lineage = _lineage(
        post_processing="model_proc",
        model_proc_sha256="c3" * 32,
        input_width=960,
        input_height=960,
    )
    assert lineage.model_proc_sha256 == "c3" * 32
    assert (lineage.input_width, lineage.input_height) == (960, 960)


@pytest.mark.parametrize(
    "changes",
    [
        {"post_processing": "model_proc", "model_proc_sha256": None},
        {"post_processing": "embedded_metadata", "model_proc_sha256": "c3" * 32},
        {"input_width": 704},
        {"input_height": 704},
    ],
    ids=[
        "model-proc-without-a-checksum",
        "embedded-metadata-with-a-checksum",
        "width-without-a-height",
        "height-without-a-width",
    ],
)
def test_lineage_refuses_a_provenance_that_contradicts_itself(changes: dict) -> None:
    """Each of these validated once, and each lies to a consumer that branches on one field.

    A caller reading `post_processing == "model_proc"` and finding a null checksum cannot tell a
    profile whose model-proc went unrecorded from one that never had one, and half a geometry is not a
    geometry — a consumer multiplying a null height by a pixel size has no fallback the contract
    named. The two fields in each pair are one fact stated twice, so they agree or the model is
    refused.
    """
    with pytest.raises(ValidationError):
        _lineage(**changes)
