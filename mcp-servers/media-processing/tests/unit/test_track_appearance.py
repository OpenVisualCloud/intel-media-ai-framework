# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The per-frame appearance work `track_objects` does on decoded pixels: torso colour and camera motion.

Every case is synthetic and needs nothing but OpenCV.
"""

import cv2
import numpy as np
import pytest

from media_mcp.contracts.tracks import APPEARANCE_DIMENSIONS, COLOUR_HISTOGRAM_BINS
from media_mcp.pipelines.appearance import (
    CameraMotionEstimator,
    I420Planes,
    TorsoColour,
    colour_candidate,
    i420_planes,
    quantize,
    summarise_colour,
    torso_colour,
    torso_polygon,
)

WIDTH, HEIGHT = 320, 240


def _i420(bgr: np.ndarray) -> I420Planes:
    """A contiguous I420 buffer for a BGR picture, read back through the strided plane view."""
    height, width = bgr.shape[:2]
    packed = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).reshape(-1)
    chroma = (width // 2) * (height // 2)
    return i420_planes(
        packed,
        width,
        height,
        offsets=(0, width * height, width * height + chroma),
        strides=(width, width // 2, width // 2),
    )


def _uniform(bgr: tuple[int, int, int]) -> np.ndarray:
    return np.full((HEIGHT, WIDTH, 3), bgr, np.uint8)


def _keypoints(points: dict[int, tuple[float, float]], confidence: float = 0.9) -> np.ndarray:
    """17 x 3 pixel keypoints; every point not named sits at the origin with no confidence."""
    keypoints = np.zeros((17, 3), np.float32)
    for index, (x, y) in points.items():
        keypoints[index] = (x, y, confidence)
    return keypoints


def _standing(x: float, y: float, w: float, h: float) -> np.ndarray:
    """A confident upright pose filling the box: shoulders, hips, knees, ankles."""
    return _keypoints(
        {
            5: (x + 0.3 * w, y + 0.2 * h),
            6: (x + 0.7 * w, y + 0.2 * h),
            11: (x + 0.35 * w, y + 0.5 * h),
            12: (x + 0.65 * w, y + 0.5 * h),
            13: (x + 0.35 * w, y + 0.75 * h),
            14: (x + 0.65 * w, y + 0.75 * h),
            15: (x + 0.35 * w, y + 0.95 * h),
            16: (x + 0.65 * w, y + 0.95 * h),
        }
    )


# ------------------------------------------------------------------------------------------- planes


def test_planes_follow_the_negotiated_strides_and_offsets_not_the_width() -> None:
    """A decoder may pad each row. The view must skip the padding rather than read it as pixels."""
    width, height, padded, chroma_padded = 6, 4, 8, 4
    luma = np.arange(height * padded, dtype=np.uint8).reshape(height, padded)
    u = np.full((height // 2, chroma_padded), 100, np.uint8)
    v = np.full((height // 2, chroma_padded), 200, np.uint8)
    data = np.concatenate([luma.reshape(-1), u.reshape(-1), v.reshape(-1), np.zeros(5, np.uint8)])

    planes = i420_planes(
        data,
        width,
        height,
        offsets=(0, height * padded, height * padded + u.size),
        strides=(padded, chroma_padded, chroma_padded),
    )

    assert planes.y.shape == (height, width)
    assert planes.u.shape == planes.v.shape == (height // 2, width // 2)
    np.testing.assert_array_equal(planes.y, luma[:, :width])
    assert (planes.u == 100).all() and (planes.v == 200).all()
    # A view, not a copy: the frame must not be duplicated per call.
    assert np.shares_memory(planes.y, data)


def test_an_odd_frame_size_rounds_its_chroma_planes_up() -> None:
    width, height = 5, 3
    chroma_width, chroma_height = 3, 2
    data = np.zeros(width * height + 2 * chroma_width * chroma_height, np.uint8)

    planes = i420_planes(
        data,
        width,
        height,
        offsets=(0, width * height, width * height + chroma_width * chroma_height),
        strides=(width, chroma_width, chroma_width),
    )

    assert planes.u.shape == planes.v.shape == (chroma_height, chroma_width)


def test_a_buffer_shorter_than_its_planes_is_refused() -> None:
    with pytest.raises(ValueError, match="shorter"):
        i420_planes(np.zeros(10, np.uint8), 4, 4, offsets=(0, 16, 20), strides=(4, 2, 2))


# ---------------------------------------------------------------------------------------- the torso


def test_a_confident_pose_gives_its_shoulder_and_hip_quad_shrunk_towards_its_centre() -> None:
    box = np.array([100, 40, 60, 160], np.float32)
    keypoints = _standing(*box)

    polygon = torso_polygon(box, keypoints, WIDTH, HEIGHT)

    quad = keypoints[[5, 6, 12, 11], :2]
    centre = quad.mean(0)
    np.testing.assert_array_equal(polygon, (centre + 0.8 * (quad - centre)).astype(np.int32))


@pytest.mark.parametrize("reason", ["unconfident", "collapsed", "absent"])
def test_without_a_usable_pose_the_torso_is_a_fixed_band_of_the_box(reason: str) -> None:
    box = np.array([100, 40, 60, 160], np.float32)
    if reason == "absent":
        keypoints = None
    elif reason == "unconfident":
        keypoints = _standing(*box)
        keypoints[11, 2] = 0.4
    else:
        # A real quad of almost no area: the pose is confident and useless.
        keypoints = _keypoints({5: (120, 80), 6: (121, 80), 12: (121, 81), 11: (120, 81)})

    polygon = torso_polygon(box, keypoints, WIDTH, HEIGHT)

    expected = np.array([[115, 72], [145, 72], [145, 120], [115, 120]], np.int32)
    np.testing.assert_array_equal(polygon, expected)


def test_the_torso_never_leaves_the_frame() -> None:
    box = np.array([-30, -20, 80, 300], np.float32)

    polygon = torso_polygon(box, None, WIDTH, HEIGHT)

    assert polygon[:, 0].min() >= 0 and polygon[:, 0].max() <= WIDTH - 1
    assert polygon[:, 1].min() >= 0 and polygon[:, 1].max() <= HEIGHT - 1


# --------------------------------------------------------------------------------------- the colour


def test_a_uniform_kit_puts_its_whole_histogram_in_one_bin_with_no_spread() -> None:
    colour = (40, 40, 200)  # a saturated red, in BGR
    planes = _i420(_uniform(colour))
    box = np.array([100, 40, 60, 160], np.float32)

    sample = torso_colour(planes, box, _standing(*box))

    assert sample is not None
    assert sample.histogram.shape == (COLOUR_HISTOGRAM_BINS,)
    # The bin the colour falls in once it has made the same I420 round trip the frame did.
    seen = cv2.cvtColor(cv2.cvtColor(_uniform(colour), cv2.COLOR_BGR2YUV_I420), cv2.COLOR_YUV2BGR_I420)[120, 130]
    hue, saturation, value = (int(channel) for channel in cv2.cvtColor(seen.reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0])
    expected_bin = (hue // 30) * 9 + (saturation * 3 // 256) * 3 + value * 3 // 256
    assert sample.histogram[expected_bin] == pytest.approx(1.0)
    assert sample.histogram.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(sample.lab_std, 0.0, atol=1e-6)
    np.testing.assert_allclose(sample.stripe_energy, 0.0, atol=1e-6)
    lab = cv2.cvtColor(seen.reshape(1, 1, 3), cv2.COLOR_BGR2LAB)[0, 0] / 255.0
    np.testing.assert_allclose(sample.lab_mean, lab, atol=1e-6)


def test_vertical_stripes_raise_the_horizontal_response_and_not_the_vertical() -> None:
    picture = _uniform((230, 230, 230))
    picture[:, ::8] = (20, 20, 20)
    picture[:, 1::8] = (20, 20, 20)
    planes = _i420(picture)
    box = np.array([100, 40, 64, 160], np.float32)

    sample = torso_colour(planes, box, None)

    assert sample is not None
    horizontal, vertical = sample.stripe_energy
    assert horizontal > 0.2
    assert vertical < 0.01


def test_a_torso_too_small_to_measure_gives_no_colour() -> None:
    planes = _i420(_uniform((40, 40, 200)))
    box = np.array([100, 40, 4, 8], np.float32)

    assert torso_colour(planes, box, None) is None


def test_the_summary_is_the_mean_of_its_samples_and_counts_them() -> None:
    first = TorsoColour(
        histogram=np.eye(COLOUR_HISTOGRAM_BINS)[0],
        lab_mean=np.array([0.2, 0.4, 0.6]),
        lab_std=np.array([0.0, 0.1, 0.2]),
        stripe_energy=np.array([0.1, 0.3]),
    )
    second = TorsoColour(
        histogram=np.eye(COLOUR_HISTOGRAM_BINS)[1],
        lab_mean=np.array([0.4, 0.4, 0.4]),
        lab_std=np.array([0.2, 0.1, 0.0]),
        stripe_energy=np.array([0.3, 0.1]),
    )

    summary = summarise_colour([first, second])

    assert summary is not None
    count, mean = summary
    assert count == 2
    np.testing.assert_allclose(mean.histogram[:2], [0.5, 0.5])
    np.testing.assert_allclose(mean.lab_mean, [0.3, 0.4, 0.5])
    np.testing.assert_allclose(mean.lab_std, [0.1, 0.1, 0.1])
    np.testing.assert_allclose(mean.stripe_energy, [0.2, 0.2])
    assert summarise_colour([]) is None


# ----------------------------------------------------------------------------- who counts for colour


def test_a_standing_person_in_full_view_is_a_colour_candidate() -> None:
    box = np.array([100, 40, 60, 160], np.float32)

    assert colour_candidate(box, _standing(*box), HEIGHT)


def test_hidden_ankles_a_box_cut_off_at_the_bottom_or_a_seated_pose_are_not_candidates() -> None:
    box = np.array([100, 40, 60, 160], np.float32)
    no_ankles = _standing(*box)
    no_ankles[15:17, 2] = 0.3
    cut_off = np.array([100, 80, 60, 160], np.float32)  # ends at 240 of 240: the bottom row
    seated = _standing(*box)
    seated[13:15, 1] = seated[11, 1] + 0.1 * (seated[11, 1] - seated[5, 1])

    assert not colour_candidate(box, no_ankles, HEIGHT)
    assert not colour_candidate(cut_off, _standing(*cut_off), HEIGHT)
    assert not colour_candidate(box, seated, HEIGHT)
    assert not colour_candidate(box, None, HEIGHT)


# ------------------------------------------------------------------------------------ camera motion


def _texture(seed: int = 3) -> np.ndarray:
    generator = np.random.default_rng(seed)
    noise = generator.integers(0, 256, size=(HEIGHT * 2, WIDTH * 2), dtype=np.uint8)
    return cv2.GaussianBlur(noise, (0, 0), 3)


def test_the_first_frame_has_no_motion_and_a_pan_is_recovered_in_pixels() -> None:
    world = _texture()
    estimator = CameraMotionEstimator(exclusions=(), redetect_every=3)
    first = np.ascontiguousarray(world[100 : 100 + HEIGHT, 100 : 100 + WIDTH])
    panned = np.ascontiguousarray(world[100 : 100 + HEIGHT, 108 : 108 + WIDTH])

    assert estimator.step(first, []) is None
    affine = estimator.step(panned, [])

    assert affine is not None
    assert affine.shape == (2, 3)
    # The picture moved 8 pixels left, so a point in the first frame is 8 pixels left in the second.
    assert affine[0, 2] == pytest.approx(-8.0, abs=0.5)
    assert affine[1, 2] == pytest.approx(0.0, abs=0.5)
    np.testing.assert_allclose(affine[:, :2], np.eye(2), atol=0.02)


def test_an_excluded_region_does_not_move_the_estimate() -> None:
    """A score overlay that changes while the camera stays still must not read as a pan."""
    world = _texture()
    background = np.ascontiguousarray(world[:HEIGHT, :WIDTH])
    second = background.copy()
    # The bottom-left quarter is replaced by different content that has moved.
    second[HEIGHT // 2 :, : WIDTH // 2] = world[HEIGHT : HEIGHT + HEIGHT // 2, 40 : 40 + WIDTH // 2]
    exclusions = ((0.0, 0.5, 0.5, 1.0),)
    estimator = CameraMotionEstimator(exclusions=exclusions, redetect_every=3)

    estimator.step(background, [])
    affine = estimator.step(second, [])

    assert affine is not None
    np.testing.assert_allclose(affine[:, 2], [0.0, 0.0], atol=0.25)


def test_a_featureless_picture_gives_no_estimate_rather_than_identity() -> None:
    flat = np.full((HEIGHT, WIDTH), 90, np.uint8)
    estimator = CameraMotionEstimator(exclusions=(), redetect_every=3)

    estimator.step(flat, [])

    assert estimator.step(flat, []) is None


# ------------------------------------------------------------------------------------- quantisation


def test_a_quantised_vector_keeps_its_direction_and_uses_the_full_int8_range() -> None:
    generator = np.random.default_rng(11)
    vector = generator.normal(size=APPEARANCE_DIMENSIONS)
    vector /= np.linalg.norm(vector)

    scale, values = quantize(vector)

    assert len(values) == APPEARANCE_DIMENSIONS
    assert all(isinstance(value, int) for value in values)
    assert max(abs(value) for value in values) == 127
    restored = scale * np.asarray(values, float)
    assert float(restored @ vector / np.linalg.norm(restored)) > 0.9999


def test_a_zero_vector_cannot_be_quantised() -> None:
    with pytest.raises(ValueError, match="zero"):
        quantize(np.zeros(APPEARANCE_DIMENSIONS))
