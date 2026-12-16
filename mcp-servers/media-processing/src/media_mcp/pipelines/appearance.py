# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What `track_objects` measures on decoded pixels: a person's torso colour, and how the camera moved.

Pure functions over numpy arrays and OpenCV, so the unit layer proves every number without a pipeline.
The adapter hands in views of the decoder's own I420 planes and keeps nothing past the frame.

**The features are the proof of concept's, measured identically on the same pixels** (through a
measured in-stream port): the torso polygon, its Lab mean and spread, and its
Sobel stripe energy. The histogram is the contract's own 6 x 3 x 3 HSV layout rather than the PoC's
named Bristol colours, which belonged to one footage and are not a tool's vocabulary.

Three choices come from the in-stream port, each from a measurement:

- **The torso crop alone is converted to BGR.** Converting the frame costs 9.4 ms on one core; a crop
  costs a fraction of that, and the rest of the frame is never touched.
- **The camera-motion grey is the luma plane as decoded**, with no conversion at all.
- **Corners are re-detected every `redetect_every` frames** and tracked in between. Every third frame
  moved a frame corner by at most 0.98 px from re-detecting every frame on a 19 px-a-frame Bristol
  pan, which is half of what decoding the same frames differently already moves it
  (`tests/unit/test_track_appearance.py`).
"""

from collections.abc import Buffer, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from media_mcp.contracts.tracks import COLOUR_HISTOGRAM_BINS

#: COCO-17 indices of the points the torso and the candidate filter read.
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_KNEE, RIGHT_KNEE = 13, 14
LEFT_ANKLE, RIGHT_ANKLE = 15, 16

#: A keypoint above this confidence counts as seen.
KEYPOINT_SEEN = 0.5
#: The shoulder-and-hip quad is shrunk this far towards its centre, to stay off the arms.
TORSO_SHRINK = 0.8
#: A quad smaller than this fraction of the box is a collapsed pose, and the box band is used instead.
MIN_TORSO_AREA_FRACTION = 0.02
#: The box band used without a usable pose: left, top, right, bottom as fractions of the box.
TORSO_BAND = (0.25, 0.2, 0.75, 0.5)
#: Fewer torso pixels than this measure nothing.
MIN_TORSO_PIXELS = 20
#: A box whose bottom edge is below this fraction of the frame height is cut off by the frame edge.
MAX_CANDIDATE_BOTTOM = 0.98
#: Knee drop below the hips, relative to the torso length, under which a person is seated.
SEATED_RATIO = 0.45

#: The histogram's hue, saturation and value bins, over OpenCV's 8-bit HSV ranges.
HISTOGRAM_SIZE = (6, 3, 3)
_HISTOGRAM_RANGES = (0, 180, 0, 256, 0, 256)

#: Camera motion runs on the picture scaled by this, as the PoC's did.
MOTION_SCALE = 0.25
MOTION_CORNERS = 300
_MIN_TRACKED_CORNERS = 10
_MIN_KEPT_CORNERS = 100

assert int(np.prod(HISTOGRAM_SIZE)) == COLOUR_HISTOGRAM_BINS


@dataclass(frozen=True)
class I420Planes:
    """Views of one decoded frame's three planes. Nothing here owns pixels."""

    y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    width: int
    height: int


def i420_planes(
    data: Buffer,
    width: int,
    height: int,
    *,
    offsets: Sequence[int],
    strides: Sequence[int],
) -> I420Planes:
    """Strided views of an I420 buffer's planes, laid out as the negotiated video info says.

    `data` is anything exposing the buffer protocol — a mapped native buffer, in the adapter — and is
    never copied. The offsets and strides come from the caps rather than from the width, because a
    decoder may pad rows, and a view computed from the width reads padding as pixels.
    """
    raw = np.frombuffer(data, np.uint8)
    chroma_width, chroma_height = (width + 1) // 2, (height + 1) // 2
    shapes = ((height, width), (chroma_height, chroma_width), (chroma_height, chroma_width))
    planes = []
    for offset, stride, (rows, columns) in zip(offsets, strides, shapes, strict=True):
        end = offset + stride * (rows - 1) + columns
        if end > raw.size:
            raise ValueError("the buffer is shorter than the planes its video info describes")
        planes.append(
            np.lib.stride_tricks.as_strided(raw[offset:], shape=(rows, columns), strides=(stride, 1), writeable=False)
        )
    return I420Planes(y=planes[0], u=planes[1], v=planes[2], width=width, height=height)


def torso_polygon(box: np.ndarray, keypoints: np.ndarray | None, width: int, height: int) -> np.ndarray:
    """The torso as a convex quad in pixels, clipped to the frame (the PoC's `torso_mask`).

    The shoulders and hips, shrunk towards their centre, when all four are confidently seen and span
    a real area; otherwise a fixed band of the box. `box` is (x, y, width, height) in pixels and
    `keypoints` 17 x 3 pixel coordinates and confidence.
    """
    x, y, w, h = (float(value) for value in box)
    points = None
    if keypoints is not None:
        quad = keypoints[[LEFT_SHOULDER, RIGHT_SHOULDER, RIGHT_HIP, LEFT_HIP]]
        if (quad[:, 2] > KEYPOINT_SEEN).all():
            centre = quad[:, :2].mean(0)
            points = (centre + TORSO_SHRINK * (quad[:, :2] - centre)).astype(np.int32)
            if cv2.contourArea(points) < MIN_TORSO_AREA_FRACTION * w * h:
                points = None
    if points is None:
        left, top, right, bottom = TORSO_BAND
        points = np.array(
            [
                [x + left * w, y + top * h],
                [x + right * w, y + top * h],
                [x + right * w, y + bottom * h],
                [x + left * w, y + bottom * h],
            ],
            np.int32,
        )
    points[:, 0] = points[:, 0].clip(0, width - 1)
    points[:, 1] = points[:, 1].clip(0, height - 1)
    return points


def colour_candidate(box: np.ndarray, keypoints: np.ndarray | None, frame_height: int) -> bool:
    """Whether a detection's torso is worth counting towards its kit colour.

    The PoC's team filter: an ankle is seen, the box is not cut off by the bottom of the frame, and the
    pose is not seated — the three cases where a torso band lands on the bench, the floor, or a crowd.
    """
    if keypoints is None:
        return False
    ankles_seen = keypoints[[LEFT_ANKLE, RIGHT_ANKLE], 2].max() > KEYPOINT_SEEN
    bottom = (float(box[1]) + float(box[3])) / frame_height
    return bool(ankles_seen and bottom < MAX_CANDIDATE_BOTTOM and not _seated(keypoints))


def _seated(keypoints: np.ndarray) -> bool:
    legs = [LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE]
    if keypoints[legs, 2].min() <= KEYPOINT_SEEN:
        return False
    shoulders = (keypoints[LEFT_SHOULDER, 1] + keypoints[RIGHT_SHOULDER, 1]) / 2
    hips = (keypoints[LEFT_HIP, 1] + keypoints[RIGHT_HIP, 1]) / 2
    knees = (keypoints[LEFT_KNEE, 1] + keypoints[RIGHT_KNEE, 1]) / 2
    return bool((knees - hips) / max(hips - shoulders, 1) < SEATED_RATIO)


@dataclass(frozen=True)
class TorsoColour:
    """One sample's torso statistics, every value in the contract's units."""

    #: Fractions of torso pixels per HSV bin, index hue x 9 + saturation x 3 + value.
    histogram: np.ndarray
    #: 8-bit Lab mean and standard deviation, divided by 255.
    lab_mean: np.ndarray
    lab_std: np.ndarray
    #: Mean absolute horizontal and vertical 3x3 Sobel response of the grey level, divided by 255.
    stripe_energy: np.ndarray


def torso_colour(planes: I420Planes, box: np.ndarray, keypoints: np.ndarray | None) -> TorsoColour | None:
    """The torso's colour statistics, or None when too few torso pixels exist to measure."""
    polygon = torso_polygon(box, keypoints, planes.width, planes.height)
    x0, y0 = polygon.min(0)
    x1, y1 = polygon.max(0) + 1
    crop = crop_bgr(planes, int(x0), int(y0), int(x1), int(y1))
    if crop is None:
        return None
    pixels, origin_x, origin_y = crop
    mask = np.zeros(pixels.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, polygon - [origin_x, origin_y], 1)
    count = cv2.countNonZero(mask)
    if count < MIN_TORSO_PIXELS:
        return None
    return _statistics(pixels, mask, count)


def crop_bgr(planes: I420Planes, x0: int, y0: int, x1: int, y1: int) -> tuple[np.ndarray, int, int] | None:
    """BGR pixels of [x0, x1) x [y0, y1), with the corner they start at (the port's `i420_crop_bgr`).

    The region grows to an even left edge and width and a height that is a multiple of four, which is
    what an I420 crop needs to be converted on its own, and shrinks back where it would leave the
    frame. None when nothing convertible is left.
    """
    x0 &= ~1
    y0 &= ~1
    width = min(((x1 - x0) + 1) & ~1, planes.width - x0) & ~1
    height = min(((y1 - y0) + 3) & ~3, planes.height - y0) & ~3
    if width < 2 or height < 4:
        return None
    luma = planes.y[y0 : y0 + height, x0 : x0 + width]
    rows = slice(y0 // 2, (y0 + height) // 2)
    columns = slice(x0 // 2, (x0 + width) // 2)
    packed = np.concatenate(
        [
            luma,
            planes.u[rows, columns].reshape(height // 4, width),
            planes.v[rows, columns].reshape(height // 4, width),
        ]
    )
    return cv2.cvtColor(packed, cv2.COLOR_YUV2BGR_I420), x0, y0


def _statistics(pixels: np.ndarray, mask: np.ndarray, count: int) -> TorsoColour:
    """Masked C-level reductions, measured identical to the PoC's gathers and 2.7x faster."""
    hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1, 2], mask, list(HISTOGRAM_SIZE), list(_HISTOGRAM_RANGES)).reshape(-1)
    lab_mean, lab_std = cv2.meanStdDev(cv2.cvtColor(pixels, cv2.COLOR_BGR2LAB), mask=mask)
    grey = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY).astype(np.float32)
    horizontal = cv2.mean(np.abs(cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3)), mask=mask)[0]
    vertical = cv2.mean(np.abs(cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)), mask=mask)[0]
    return TorsoColour(
        histogram=histogram.astype(np.float64) / count,
        lab_mean=lab_mean.reshape(-1) / 255.0,
        lab_std=lab_std.reshape(-1) / 255.0,
        stripe_energy=np.array([horizontal, vertical]) / 255.0,
    )


def summarise_colour(samples: Sequence[TorsoColour]) -> tuple[int, TorsoColour] | None:
    """The per-sample statistics averaged over the samples that contributed, with their count."""
    if not samples:
        return None
    return len(samples), TorsoColour(
        histogram=np.mean([sample.histogram for sample in samples], axis=0),
        lab_mean=np.mean([sample.lab_mean for sample in samples], axis=0),
        lab_std=np.mean([sample.lab_std for sample in samples], axis=0),
        stripe_energy=np.mean([sample.stripe_energy for sample in samples], axis=0),
    )


class CameraMotionEstimator:
    """How the picture moved between consecutive frames, as a 2x3 pixel affine (the PoC's GMC).

    Lucas-Kanade flow of background corners on the quarter-scale grey, and a RANSAC similarity through
    them. People are masked out of the corner search, and so are the caller's excluded regions —
    which is where the PoC's hard-coded Bristol overlay mask went. One estimator per call, fed every
    analysed frame in order: the motion it reports is always from the frame before.
    """

    def __init__(
        self,
        *,
        exclusions: Sequence[tuple[float, float, float, float]],
        redetect_every: int,
    ) -> None:
        if redetect_every < 1:
            raise ValueError("corners must be re-detected at least every frame")
        self._exclusions = tuple(exclusions)
        self._redetect_every = redetect_every
        self._previous: np.ndarray | None = None
        self._corners: np.ndarray | None = None
        self._frames = 0

    def step(self, grey: np.ndarray, boxes: Sequence[np.ndarray]) -> np.ndarray | None:
        """The motion from the previous frame into this one, or None where it cannot be estimated.

        None for the first frame, which has no previous one, and wherever too few background corners
        could be followed. None is not identity: the frame pair is unknown.
        """
        scaled = cv2.resize(grey, None, fx=MOTION_SCALE, fy=MOTION_SCALE, interpolation=cv2.INTER_AREA)
        affine, kept = self._estimate(scaled)
        self._frames += 1
        if kept is None or len(kept) < _MIN_KEPT_CORNERS or self._frames % self._redetect_every == 0:
            self._corners = cv2.goodFeaturesToTrack(
                scaled, MOTION_CORNERS, 0.01, 6, mask=self._corner_mask(scaled.shape, boxes)
            )
        else:
            self._corners = kept.reshape(-1, 1, 2)
        self._previous = scaled
        return affine

    def _estimate(self, scaled: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        corners = self._corners
        if self._previous is None or corners is None or len(corners) < _MIN_TRACKED_CORNERS:
            return None, None
        moved, status, _ = cv2.calcOpticalFlowPyrLK(self._previous, scaled, corners, None)  # pyright: ignore[reportCallIssue, reportArgumentType]  # the stub types nextPts as an array, OpenCV takes None to allocate it
        followed = status.ravel() == 1
        if followed.sum() < _MIN_TRACKED_CORNERS:
            return None, None
        affine, inliers = cv2.estimateAffinePartial2D(
            corners[followed], moved[followed], method=cv2.RANSAC, ransacReprojThreshold=1.0
        )
        if affine is None:
            return None, None
        affine[:, 2] /= MOTION_SCALE
        kept = None if inliers is None else moved[followed][inliers.ravel() == 1]
        return affine, kept

    def _corner_mask(self, shape: tuple[int, ...], boxes: Sequence[np.ndarray]) -> np.ndarray:
        mask = np.full(shape[:2], 255, np.uint8)
        for box in boxes:
            x, y, w, h = (np.asarray(box) * MOTION_SCALE).astype(int)
            mask[max(0, y) : y + h, max(0, x) : x + w] = 0
        rows, columns = shape[:2]
        for x_min, y_min, x_max, y_max in self._exclusions:
            mask[int(y_min * rows) : int(y_max * rows), int(x_min * columns) : int(x_max * columns)] = 0
        return mask


def quantize(vector: np.ndarray) -> tuple[float, list[int]]:
    """int8 quantisation: `scale * values` is the vector, with the largest component at 127."""
    largest = float(np.abs(vector).max())
    if not np.isfinite(largest) or largest == 0.0:
        raise ValueError("a zero or non-finite vector has no direction to quantise")
    scale = largest / 127.0
    values = np.clip(np.rint(np.asarray(vector, np.float64) / scale), -127, 127).astype(int)
    return scale, [int(value) for value in values]
