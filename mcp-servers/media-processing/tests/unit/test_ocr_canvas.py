# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The grey pre-pad canvas a region is read through, and the side table that maps a read back.

**Why grey.** PaddleOCR recognisers normalise a pixel as `(p / 255 - 0.5) / 0.5` and pad with the
normalised zero, pixel 127.5; the inference element pads with pixel 0 and reads confident wrong text.
Placing the region on a mid-grey canvas already at the recogniser's input aspect leaves the element
nothing to pad.

**Why a side table.** When the pipeline feeds canvases as frames of its own, each read comes back
stamped with a synthetic timestamp. The table is the only link from that timestamp to the source instant
and region it stands for, so a lookup that misses is an error, never a read quietly dropped.

Every crop here is drawn: seven-segment digits on a plain background, so no real footage is involved.
"""

import numpy as np
import pytest

from media_mcp.pipelines.ocr_canvas import (
    CANVAS_FILL,
    CanvasInputError,
    CanvasOrigin,
    SyntheticPtsMiss,
    SyntheticPtsTable,
    grey_canvas,
    paint_canvas,
)

INPUT_WIDTH, INPUT_HEIGHT = 320, 48

#: Which of the seven segments — top, upper right, lower right, bottom, lower left, upper left, middle —
#: each digit lights.
SEGMENTS = {
    "0": "abcdef",
    "1": "bc",
    "2": "abdeg",
    "3": "abcdg",
    "4": "bcfg",
    "5": "acdfg",
    "6": "acdefg",
    "7": "abc",
    "8": "abcdefg",
    "9": "abcdfg",
}


def _drawn_number(text: str, height: int = 30, background: int = 230) -> np.ndarray:
    """Dark seven-segment digits on a light background, as an 8-bit BGR crop."""
    glyph_width, stroke = height // 2, max(2, height // 10)
    crop = np.full((height, len(text) * (glyph_width + stroke), 3), background, dtype=np.uint8)
    for index, digit in enumerate(text):
        left, right = index * (glyph_width + stroke), index * (glyph_width + stroke) + glyph_width
        middle = height // 2
        boxes = {
            "a": (0, stroke, left, right),
            "d": (height - stroke, height, left, right),
            "g": (middle - stroke // 2, middle + stroke - stroke // 2, left, right),
            "f": (0, middle, left, left + stroke),
            "b": (0, middle, right - stroke, right),
            "e": (middle, height, left, left + stroke),
            "c": (middle, height, right - stroke, right),
        }
        for segment in SEGMENTS[digit]:
            top, bottom, x0, x1 = boxes[segment]
            crop[top:bottom, x0:x1] = 20
    return crop


def _aspect(canvas: np.ndarray) -> tuple[int, int]:
    height, width = canvas.shape[:2]
    return width * INPUT_HEIGHT, height * INPUT_WIDTH


def test_the_canvas_pads_with_mid_grey_to_the_input_aspect() -> None:
    """A narrow region sits at the left, and everything else is the model's own padding value."""
    crop = _drawn_number("7", height=30)
    canvas = grey_canvas(crop, input_width=INPUT_WIDTH, input_height=INPUT_HEIGHT)

    width_term, height_term = _aspect(canvas)
    assert width_term == height_term, f"canvas {canvas.shape[1]}x{canvas.shape[0]} is not 320:48"
    height, width = crop.shape[:2]
    assert np.array_equal(canvas[:height, :width], crop)
    outside = np.ones(canvas.shape[:2], dtype=bool)
    outside[:height, :width] = False
    assert (canvas[outside] == CANVAS_FILL).all()
    assert CANVAS_FILL == 128, "PaddleOCR pads with pixel 127.5, which 8 bits round to 128"
    assert canvas.shape[1] > width, "a single digit is far narrower than 320:48, so it is padded"


def test_a_canvas_is_the_smallest_that_holds_the_crop() -> None:
    """No scaling: the element still does the one resize, exactly as the canvas was measured."""
    crop = _drawn_number("7", height=30)
    canvas = grey_canvas(crop, input_width=INPUT_WIDTH, input_height=INPUT_HEIGHT)
    # 320:48 is 20:3, so the canvas is 3k by 20k for the least k holding a 30-row crop: k = 10.
    assert canvas.shape == (30, 200, 3)


def test_a_wide_region_is_padded_below_rather_than_squashed() -> None:
    """A region wider than 320:48 keeps its pixels; grey fills the rows beneath it."""
    crop = _drawn_number("123456789012", height=12)
    height, width = crop.shape[:2]
    assert width * INPUT_HEIGHT > height * INPUT_WIDTH, "the drawn crop must be wider than 320:48"

    canvas = grey_canvas(crop, input_width=INPUT_WIDTH, input_height=INPUT_HEIGHT)

    width_term, height_term = _aspect(canvas)
    assert width_term == height_term
    assert np.array_equal(canvas[:height, :width], crop)
    assert canvas.shape[0] > height
    assert (canvas[height:] == CANVAS_FILL).all()
    assert (canvas[:height, width:] == CANVAS_FILL).all()


def test_a_crop_already_at_the_aspect_comes_back_unchanged() -> None:
    crop = np.full((48, 320, 3), 90, dtype=np.uint8)
    canvas = grey_canvas(crop, input_width=INPUT_WIDTH, input_height=INPUT_HEIGHT)
    assert np.array_equal(canvas, crop)
    assert canvas is not crop, "the canvas is a new array, so mutating it cannot reach the frame"


def test_a_single_channel_crop_keeps_one_channel() -> None:
    crop = _drawn_number("4")[:, :, 0]
    canvas = grey_canvas(crop, input_width=INPUT_WIDTH, input_height=INPUT_HEIGHT)
    assert canvas.ndim == 2
    assert np.array_equal(canvas[: crop.shape[0], : crop.shape[1]], crop)


@pytest.mark.parametrize(
    ("crop", "width", "height", "message"),
    [
        (np.zeros((0, 4, 3), dtype=np.uint8), INPUT_WIDTH, INPUT_HEIGHT, "empty"),
        (np.zeros((4, 4, 3), dtype=np.float32), INPUT_WIDTH, INPUT_HEIGHT, "uint8"),
        (np.zeros((4, 4, 3, 1), dtype=np.uint8), INPUT_WIDTH, INPUT_HEIGHT, "shape"),
        (np.zeros((4, 4, 3), dtype=np.uint8), 0, INPUT_HEIGHT, "input geometry"),
    ],
    ids=["empty-crop", "float-pixels", "extra-axis", "zero-width-input"],
)
def test_a_crop_the_canvas_cannot_place_is_refused(crop: np.ndarray, width: int, height: int, message: str) -> None:
    with pytest.raises(CanvasInputError, match=message):
        grey_canvas(crop, input_width=width, input_height=height)


@pytest.mark.parametrize(
    "crop",
    [
        _drawn_number("23"),
        _drawn_number("1", height=60),
        np.full((48, 320, 3), 90, dtype=np.uint8),
        _drawn_number("4")[:, :, 0],
    ],
    ids=["narrow", "wide", "at-aspect", "one-channel"],
)
def test_a_canvas_painted_onto_grey_is_the_canvas_built_alone(crop: np.ndarray) -> None:
    """The recogniser's frames are painted in place, so painting must give `grey_canvas`'s pixels exactly."""
    expected = grey_canvas(crop, input_width=INPUT_WIDTH, input_height=INPUT_HEIGHT)
    area = np.full_like(expected, CANVAS_FILL)

    paint_canvas(area, crop, input_width=INPUT_WIDTH, input_height=INPUT_HEIGHT)

    assert np.array_equal(area, expected)


@pytest.mark.parametrize(
    ("rows", "columns", "channels"), [(1, 0, 3), (0, 20, 3), (0, 0, 1)], ids=["wider", "taller", "channels"]
)
def test_an_area_that_is_not_the_crops_canvas_is_refused(rows: int, columns: int, channels: int) -> None:
    crop = _drawn_number("23")
    height, width = grey_canvas(crop, input_width=INPUT_WIDTH, input_height=INPUT_HEIGHT).shape[:2]
    area = np.full((height + rows, width + columns, channels), CANVAS_FILL, dtype=np.uint8)

    with pytest.raises(CanvasInputError, match="canvas"):
        paint_canvas(area, crop, input_width=INPUT_WIDTH, input_height=INPUT_HEIGHT)


def _two_frame_table() -> tuple[SyntheticPtsTable, list[int], list[list[CanvasOrigin]]]:
    table = SyntheticPtsTable(frame_period_ns=1_000_000_000)
    frames = [
        [CanvasOrigin(0, "home"), CanvasOrigin(0, "away")],
        [CanvasOrigin(1, "home")],
    ]
    return table, [table.add_frame(origins) for origins in frames], frames


def test_every_synthetic_read_maps_back_to_its_instant_and_region() -> None:
    table, stamps, frames = _two_frame_table()
    assert stamps == [0, 1_000_000_000], "stamps are whole periods from zero, never a frame index"

    for pts, origins in zip(stamps, frames):
        for slot, origin in enumerate(origins):
            assert table.claim(pts, slot) == origin
    table.require_complete()


def test_a_synthetic_pts_the_table_never_issued_is_an_error() -> None:
    table, stamps, _ = _two_frame_table()
    with pytest.raises(SyntheticPtsMiss, match="no canvas"):
        table.claim(stamps[1] + 1, 0)
    with pytest.raises(SyntheticPtsMiss, match="no canvas"):
        table.claim(stamps[1], 1)


def test_a_read_claimed_twice_is_an_error() -> None:
    """The second claim is a duplicated record, and keeping either would hide which one is true."""
    table, stamps, _ = _two_frame_table()
    table.claim(stamps[0], 0)
    with pytest.raises(SyntheticPtsMiss, match="already"):
        table.claim(stamps[0], 0)


def test_a_canvas_that_never_came_back_is_an_error() -> None:
    """A region the pipeline dropped must not leave a hole in an otherwise complete answer."""
    table, stamps, _ = _two_frame_table()
    table.claim(stamps[0], 0)
    table.claim(stamps[1], 0)
    with pytest.raises(SyntheticPtsMiss, match="instant 0 region away"):
        table.require_complete()


def test_one_region_fed_twice_is_refused() -> None:
    table = SyntheticPtsTable(frame_period_ns=1_000_000)
    table.add_frame([CanvasOrigin(0, "home")])
    with pytest.raises(ValueError, match="already"):
        table.add_frame([CanvasOrigin(0, "home")])


@pytest.mark.parametrize("period", [0, -1])
def test_a_table_needs_a_positive_period(period: int) -> None:
    with pytest.raises(ValueError, match="period"):
        SyntheticPtsTable(frame_period_ns=period)


def test_a_frame_with_no_canvas_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one"):
        SyntheticPtsTable(frame_period_ns=1).add_frame([])
