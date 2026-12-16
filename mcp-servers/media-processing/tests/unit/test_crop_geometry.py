# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Turning a normalized detection box into `videocrop` insets.

Extracted from the adapter so the unit layer can prove it: the conversion is a pure decision, and it
was previously computed inside a caps-notify callback on the streaming thread where nothing could
reach it. `videocrop` takes an inset from each edge, so the arithmetic has to end in a region at
least one pixel wide and tall — a zero-sized region is not a small crop, it is a pipeline that
refuses to start, and one tiny detection would then fail the whole call and lose every other
detection with it.
"""

from pathlib import Path

import pytest

from media_mcp.pipelines.detections import CropRequest
from media_mcp.pipelines.gst_detections import crop_insets


def _request(x_min: float, y_min: float, x_max: float, y_max: float) -> CropRequest:
    return CropRequest(
        image_path=Path("/unused.jpg"),
        output_path=Path("/unused-crop.jpg"),
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
    )


def _region(insets: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int]:
    """The pixels `videocrop` would actually emit for these insets."""
    left, right, top, bottom = insets
    return width - left - right, height - top - bottom


def test_an_ordinary_box_becomes_the_pixels_the_detection_named() -> None:
    """The real case, taken from a recorded detection on a 1278x434 frame."""
    insets = crop_insets(_request(0.006, 0.098, 0.078, 0.233), 1278, 434)

    assert insets == (8, 1178, 43, 333)
    assert _region(insets, 1278, 434) == (92, 58)


@pytest.mark.parametrize(
    ("width", "height", "box"),
    [
        (100, 100, (0.0, 0.0, 0.002, 0.002)),
        (1278, 434, (0.10, 0.10, 0.1005, 0.1005)),
        (1278, 434, (0.9999, 0.9999, 1.0, 1.0)),
        (16, 16, (0.5, 0.5, 0.5, 0.5)),
        (1278, 434, (0.0, 0.0, 0.0, 0.0)),
    ],
    ids=["sub-pixel", "half-pixel-midframe", "sub-pixel-at-the-far-edge", "zero-area", "origin"],
)
def test_a_box_too_small_to_round_still_yields_at_least_one_pixel(
    width: int, height: int, box: tuple[float, float, float, float]
) -> None:
    """The defect this file was written for. A zero-sized region fails the pipeline, not the crop.

    A detector may legitimately report a box narrower than one pixel, and a normalized box is allowed
    to be zero-area by the contract. Neither may take the whole call down.
    """
    insets = crop_insets(_request(*box), width, height)

    crop_width, crop_height = _region(insets, width, height)
    assert crop_width >= 1, f"{box} on {width}x{height} produced a {crop_width}px-wide region"
    assert crop_height >= 1, f"{box} on {width}x{height} produced a {crop_height}px-tall region"
    assert all(inset >= 0 for inset in insets), insets


def test_a_full_frame_box_crops_nothing_away() -> None:
    """The identity case: insets of zero, and the whole image out."""
    insets = crop_insets(_request(0.0, 0.0, 1.0, 1.0), 1278, 434)

    assert insets == (0, 0, 0, 0)
    assert _region(insets, 1278, 434) == (1278, 434)


def test_the_region_never_reaches_outside_the_image() -> None:
    """Insets are what `videocrop` trims, so a negative one would ask for pixels that do not exist."""
    for box in ((0.0, 0.0, 1.0, 1.0), (0.999, 0.999, 1.0, 1.0), (0.0, 0.0, 0.0001, 0.0001)):
        left, right, top, bottom = crop_insets(_request(*box), 320, 240)
        assert 0 <= left < 320 and 0 <= right < 320
        assert 0 <= top < 240 and 0 <= bottom < 240
        assert left + right < 320
        assert top + bottom < 240
