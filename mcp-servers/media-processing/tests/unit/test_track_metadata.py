# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Reading the pose and re-ID tensors off one region of `gvametaconvert` JSON.

The payloads here are synthetic numbers in the shape measured in the pinned image on 2026-10-12
(`person-pose-v1` then `person-reid-v1`, `add-tensor-data=true`); a recorded reply would carry a real
person's keypoints and vector, which stay outside Git.
"""

import json
from typing import Any

import numpy as np
import pytest

from media_mcp.pipelines.gst_metadata import parse_frames
from media_mcp.pipelines.track_metadata import people


def _region(**changes) -> dict[str, Any]:
    keypoints = {
        "confidence": [0.5 + 0.02 * index for index in range(17)],
        "data": [value for index in range(17) for value in (0.05 * index, 1.1 - 0.05 * index)],
        "dims": [17, 2],
        "format": "body-pose/coco-17",
        "layout": "ANY",
        "name": "keypoints",
        "point_names": ["nose"] * 17,
        "precision": "FP32",
        "type": "keypoints",
    }
    reid = {
        "data": [3.0] + [0.0] * 254 + [4.0],
        "dims": [1, 256],
        "dims_order": "row-major",
        "layout": "ANY",
        "name": "tensor",
        "precision": "FP32",
        "tensor_name": "reid_embedding",
        "type": "tensor",
    }
    detection_tensor = {"confidence": 0.93, "label_id": 0, "name": "detection", "layer_name": "output"}
    region = {
        "detection": {
            "bounding_box": {"x_min": 0.5, "y_min": 0.5, "x_max": 0.55, "y_max": 0.7},
            "confidence": 0.93,
            "label": "person",
            "label_id": 0,
        },
        "x": 960,
        "y": 540,
        "w": 100,
        "h": 200,
        "region_id": 1,
        "roi_type": "person",
        "tensors": [detection_tensor, keypoints, reid],
    }
    region.update(changes)
    return region


def _message(*regions: dict[str, object]) -> str:
    return json.dumps({"objects": list(regions), "resolution": {"width": 1920, "height": 1080}, "timestamp": 0})


def test_keypoints_are_moved_from_box_fractions_into_frame_pixels() -> None:
    (person,) = people(parse_frames([_message(_region())]))

    np.testing.assert_array_equal(person.box, [960, 540, 100, 200])
    assert person.confidence == pytest.approx(0.93)
    assert person.keypoints.shape == (17, 3)
    assert person.keypoints[0].tolist() == pytest.approx([960.0, 540 + 1.1 * 200, 0.5])
    assert person.keypoints[16].tolist() == pytest.approx([960 + 0.8 * 100, 540 + 0.3 * 200, 0.82])


def test_the_re_id_vector_is_recognised_by_its_shape_and_made_unit_length() -> None:
    (person,) = people(parse_frames([_message(_region())]))

    assert person.embedding.shape == (256,)
    assert person.embedding[0] == pytest.approx(0.6) and person.embedding[-1] == pytest.approx(0.8)


def test_a_frame_with_nobody_reads_as_nobody() -> None:
    assert people(parse_frames([json.dumps({"resolution": {"width": 4, "height": 4}})])) == []


@pytest.mark.parametrize(
    "broken",
    [
        "no keypoints",
        "no vector",
        "two vectors",
        "short keypoints",
        "zero vector",
        "no pixel region",
    ],
)
def test_a_region_without_both_tensors_in_their_measured_shape_is_refused(broken: str) -> None:
    region = _region()
    tensors = region["tensors"]
    if broken == "no keypoints":
        region["tensors"] = [tensors[0], tensors[2]]
    elif broken == "no vector":
        region["tensors"] = tensors[:2]
    elif broken == "two vectors":
        region["tensors"] = [*tensors, tensors[2]]
    elif broken == "short keypoints":
        tensors[1] = {**tensors[1], "data": tensors[1]["data"][:-2]}
    elif broken == "zero vector":
        tensors[2] = {**tensors[2], "data": [0.0] * 256}
    else:
        del region["x"]

    with pytest.raises(ValueError):
        people(parse_frames([_message(region)]))
