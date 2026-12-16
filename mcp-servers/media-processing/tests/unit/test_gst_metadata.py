# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The shared inference-metadata parser, against a payload the runtime actually produced.

**This file exists because the parser had no test against recorded output at all.** Folding three
adapters' readings of this JSON into one model is exactly the change that can quietly require a field the
runtime never sends, and the only defence is a payload nobody wrote by hand.

It also settles a question that was first answered wrongly. The pixel region arrives as JSON *integers*,
which looks like a reason to drop `strict=True` from the numeric fields — and is not: pydantic accepts an
integer for a `float` field even under strict validation. Seeding that supposed defect back is what
showed the relaxation was unnecessary, and the fields are strict again.

`RECORDED_PAYLOAD` below is one object copied verbatim from a run of the pinned
`person-vehicle-bike-detection-crossroad-0078` detector on 2026-08-26, values and types unaltered. Its
job is to fail the moment the parser stops accepting what the runtime sends, which is the one thing a
hand-written payload cannot do.
"""

import json

import pytest
from pydantic import ValidationError

from media_mcp.pipelines.gst_metadata import FrameMetadata, parse_frames

#: Verbatim from `gvametaconvert format=json`, one object of seven. Note the shapes that matter: the
#: pixel region is `int`, the normalized box is `float`, `label_id` is `int`, and the payload carries
#: keys this repository does not read (`region_id`, `roi_type`, `resolution`, `timestamp`).
RECORDED_PAYLOAD = json.dumps(
    {
        "objects": [
            {
                "detection": {
                    "bounding_box": {
                        "x_max": 0.07807590812444687,
                        "x_min": 0.00624094158411026,
                        "y_max": 0.2348315343260765,
                        "y_min": 0.09816586226224899,
                    },
                    "confidence": 0.9972736239433289,
                    "label": "vehicle",
                    "label_id": 2,
                },
                "h": 59,
                "region_id": 1,
                "roi_type": "vehicle",
                "w": 92,
                "x": 8,
                "y": 43,
            }
        ],
        "resolution": {"height": 434, "width": 1280},
        "timestamp": 0,
    }
)


def test_the_parser_accepts_the_payload_the_runtime_actually_sends() -> None:
    """The regression guard: the model must keep accepting what the pinned detector emits.

    It bites on the change most likely to break this — a field made *required* that the runtime does not
    send. Proved by seeding exactly that: adding one required key absent from this payload fails here.
    """
    (frame,) = parse_frames([RECORDED_PAYLOAD])

    (item,) = frame.objects
    assert item.detection.label == "vehicle"
    assert item.detection.label_id == 2
    assert item.detection.confidence == pytest.approx(0.9972736239433289)
    assert item.detection.bounding_box.x_min == pytest.approx(0.00624094158411026)

    # Integers in, floats out, and no exception on the way through.
    assert item.pixel_region() == (8.0, 43.0, 92.0, 59.0)
    assert all(isinstance(value, float) for value in item.pixel_region())


def test_unread_keys_do_not_couple_the_parser_to_one_element_set() -> None:
    """`region_id`, `roi_type`, `resolution` and `timestamp` are none of our business.

    The metadata stage adds keys per profile and per element. Refusing an unknown one would make every
    adapter break on a profile change it has no stake in, so extras are allowed by design — while every
    field that *is* named stays validated.
    """
    frame = FrameMetadata.model_validate_json(RECORDED_PAYLOAD, strict=True)
    assert frame.objects[0].detection.label == "vehicle"


def test_an_empty_object_list_is_a_result_and_an_empty_message_list_is_not() -> None:
    """ "Found nothing" and "the stage posted nothing" are different answers.

    `add-empty-results=true` exists so the first is reported. If the second were accepted as an empty
    tuple, a broken profile would read exactly like a clean frame with no detections.
    """
    (frame,) = parse_frames([json.dumps({"objects": []})])
    assert frame.objects == []

    with pytest.raises(ValidationError):
        parse_frames([])


@pytest.mark.parametrize(
    ("payload", "why"),
    [
        ('{"objects": [{"detection": {"label": "v", "label_id": 2, "confidence": 0.9}}]}', "no bounding box"),
        (
            '{"objects": [{"detection": {"label": "v", "confidence": 0.9, '
            '"bounding_box": {"x_min": 0.1, "y_min": 0.1, "x_max": 0.2, "y_max": 0.2}}}]}',
            "no class id",
        ),
        (
            '{"objects": [{"detection": {"label": "v", "label_id": "2", "confidence": 0.9, '
            '"bounding_box": {"x_min": 0.1, "y_min": 0.1, "x_max": 0.2, "y_max": 0.2}}}]}',
            "a class id as a string",
        ),
        (
            '{"objects": [{"detection": {"label": "v", "label_id": 2, "confidence": 1.5, '
            '"bounding_box": {"x_min": 0.1, "y_min": 0.1, "x_max": 0.2, "y_max": 0.2}}}]}',
            "a confidence above one",
        ),
        (
            '{"objects": [{"detection": {"label": "v", "label_id": 2, "confidence": 0.9, '
            '"bounding_box": {"x_min": 0.9, "y_min": 0.1, "x_max": 0.2, "y_max": 0.2}}}]}',
            "an unordered box",
        ),
        (
            '{"objects": [{"detection": {"label_id": 2, "confidence": 0.9, '
            '"bounding_box": {"x_min": 0.1, "y_min": 0.1, "x_max": 0.2, "y_max": 0.2}}}]}',
            "no label",
        ),
        ("not json at all", "not being JSON"),
    ],
    ids=["no-box", "no-class-id", "string-class-id", "confidence-above-one", "unordered-box", "no-label", "not-json"],
)
def test_a_payload_the_contract_cannot_describe_is_refused(payload: str, why: str) -> None:
    """Strict where it counts. Each of these would otherwise reach a caller as a plausible detection."""
    assert why  # the id explains the case; the assertion is the refusal below
    with pytest.raises((ValidationError, ValueError)):
        parse_frames([payload])


def test_a_missing_pixel_region_fails_loudly_rather_than_reporting_zeros() -> None:
    """The defect this replaced: `dict.get` defaults turned an absent region into a box at the origin.

    An adapter that reasons in pixels asks for them and gets a failure. Optional on the model, because
    only the normalized box is load-bearing for a result contract.
    """
    (frame,) = parse_frames(
        [
            json.dumps(
                {
                    "objects": [
                        {
                            "detection": {
                                "label": "vehicle",
                                "label_id": 2,
                                "confidence": 0.9,
                                "bounding_box": {
                                    "x_min": 0.1,
                                    "y_min": 0.1,
                                    "x_max": 0.2,
                                    "y_max": 0.2,
                                },
                            }
                        }
                    ]
                }
            )
        ]
    )
    with pytest.raises(ValueError, match="pixel region"):
        frame.objects[0].pixel_region()
