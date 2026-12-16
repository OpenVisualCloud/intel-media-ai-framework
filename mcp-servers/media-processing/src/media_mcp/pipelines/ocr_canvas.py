# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The canvas a region is read through, and the table that maps a read back to its region.

**The canvas is the measured way past the padding defect.** The inference element letterboxes a
region to the recogniser's input with black, where PaddleOCR recognisers expect the normalised zero,
pixel 127.5, and the reads come back confidently wrong. So the region is placed at the top left of a
mid-grey canvas already at the input's aspect ratio, leaving the element nothing to pad. Nothing is
scaled here: the element still performs the one resize, as it did when the canvas was measured.

**The side table** exists for a pipeline that feeds canvases as frames of its own rather than reading
regions off the source frames. Each read then comes back stamped with a synthetic timestamp and a slot,
and the table is the only link from that pair to the source instant and region. A pair the table never
issued, a pair claimed twice, and an issued pair that never came back are all errors: any of them would
otherwise be a read silently lost or invented.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, gcd

import numpy as np

#: The padding value: PaddleOCR's normalised zero, pixel 127.5, in 8 bits.
CANVAS_FILL = 128


class CanvasInputError(ValueError):
    """A crop or an input geometry the canvas cannot be built from."""


def grey_canvas(crop: np.ndarray, *, input_width: int, input_height: int) -> np.ndarray:
    """The smallest canvas at exactly `input_width:input_height` holding `crop` at its top left.

    A crop narrower than the aspect is padded on the right, as PaddleOCR pads. One wider than the
    aspect is padded **below** instead: PaddleOCR would squash it horizontally, and the element would
    letterbox it with black above and below, so grey beneath it is the one fill that is neither a
    distortion nor the defect. The rest of the canvas is `CANVAS_FILL`. The crop's channels are kept.
    """
    canvas = np.full(_canvas_shape(crop, input_width, input_height), CANVAS_FILL, dtype=np.uint8)
    canvas[: crop.shape[0], : crop.shape[1]] = crop
    return canvas


def paint_canvas(area: np.ndarray, crop: np.ndarray, *, input_width: int, input_height: int) -> None:
    """Write `crop`'s canvas into `area`, which already holds `CANVAS_FILL` and is that canvas's shape.

    The pixels `grey_canvas` returns, without allocating them: only the crop is written, at the top
    left, so a frame filled once with `CANVAS_FILL` takes each of its canvases for the cost of the crop.
    """
    shape = _canvas_shape(crop, input_width, input_height)
    if area.shape != shape or area.dtype != np.uint8:
        raise CanvasInputError(f"an area shaped {area.shape} is not the crop's {shape} canvas")
    area[: crop.shape[0], : crop.shape[1]] = crop


def _canvas_shape(crop: np.ndarray, input_width: int, input_height: int) -> tuple[int, ...]:
    _check_crop(crop, input_width, input_height)
    divisor = gcd(input_width, input_height)
    unit_width, unit_height = input_width // divisor, input_height // divisor
    height, width = crop.shape[:2]
    scale = max(ceil(height / unit_height), ceil(width / unit_width))
    return (scale * unit_height, scale * unit_width, *crop.shape[2:])


def _check_crop(crop: np.ndarray, input_width: int, input_height: int) -> None:
    if input_width < 1 or input_height < 1:
        raise CanvasInputError("the input geometry must be at least one pixel each way")
    if crop.dtype != np.uint8:
        raise CanvasInputError(f"a crop must hold uint8 pixels, not {crop.dtype}")
    if crop.ndim not in (2, 3):
        raise CanvasInputError(f"a crop must be shaped (height, width[, channels]), not {crop.shape}")
    if crop.shape[0] < 1 or crop.shape[1] < 1:
        raise CanvasInputError("a crop must not be empty")


@dataclass(frozen=True)
class CanvasOrigin:
    """Which source instant, by its index in the request, and which region a canvas was cut from.

    The index rather than a timestamp, because two requested instants can land on one decoded frame,
    and their reads are still two answers.
    """

    instant_index: int
    region_id: str


class SyntheticPtsMiss(LookupError):
    """A synthetic read that does not map to exactly one canvas fed, or a canvas with no read."""


class SyntheticPtsTable:
    """Synthetic frame timestamps issued for canvases, and the claims made against them.

    Frame n is stamped `n * frame_period_ns` and holds its canvases in slot order: one per frame, or
    several when they are packed into one frame as regions. Every slot must be claimed exactly once.
    """

    def __init__(self, *, frame_period_ns: int) -> None:
        if frame_period_ns < 1:
            raise ValueError("the synthetic frame period must be a positive number of nanoseconds")
        self._period_ns = frame_period_ns
        self._frames: list[tuple[CanvasOrigin, ...]] = []
        self._fed: set[CanvasOrigin] = set()
        self._claimed: set[tuple[int, int]] = set()

    def add_frame(self, origins: Sequence[CanvasOrigin]) -> int:
        """Register one synthetic frame's canvases, in slot order, and return its timestamp."""
        if not origins:
            raise ValueError("a synthetic frame carries at least one canvas")
        repeated = self._fed.intersection(origins)
        if repeated or len(set(origins)) != len(origins):
            raise ValueError(f"a region was already fed: {sorted(map(_describe, repeated))}")
        self._fed.update(origins)
        self._frames.append(tuple(origins))
        return (len(self._frames) - 1) * self._period_ns

    def claim(self, synthetic_pts_ns: int, slot: int) -> CanvasOrigin:
        """The origin of the read stamped `synthetic_pts_ns` in `slot`. Raises rather than guesses."""
        frame, remainder = divmod(synthetic_pts_ns, self._period_ns)
        if remainder or not 0 <= frame < len(self._frames) or not 0 <= slot < len(self._frames[frame]):
            raise SyntheticPtsMiss(f"no canvas was fed at synthetic {synthetic_pts_ns} ns, slot {slot}")
        if (frame, slot) in self._claimed:
            raise SyntheticPtsMiss(f"the read at synthetic {synthetic_pts_ns} ns, slot {slot} was already claimed")
        self._claimed.add((frame, slot))
        return self._frames[frame][slot]

    def require_complete(self) -> None:
        """Raise unless every canvas fed has been claimed."""
        missing = [
            _describe(origin)
            for frame, origins in enumerate(self._frames)
            for slot, origin in enumerate(origins)
            if (frame, slot) not in self._claimed
        ]
        if missing:
            raise SyntheticPtsMiss(f"no read came back for {', '.join(missing)}")


def _describe(origin: CanvasOrigin) -> str:
    return f"instant {origin.instant_index} region {origin.region_id}"
