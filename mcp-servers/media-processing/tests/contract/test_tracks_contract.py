"""The `track_objects` contract: what one call may return, and that every bound on it is enforced.

The bounds exist for the 1 MiB serialized-JSON response ceiling, which nothing between a reply and a
caller measures. So each one is tested the way `test_transcript_contract.py` tests its
budget: the maximal reply is built from the longest values the contract admits and measured, and one
more of anything is refused.
"""

import json

import pytest
from pydantic import ValidationError

from media_mcp.contracts.tracks import (
    APPEARANCE_DIMENSIONS,
    COLOUR_HISTOGRAM_BINS,
    KEYPOINT_COUNT,
    MAX_CAMERA_MOTION_MAGNITUDE,
    MAX_KEYPOINT_RANGES,
    MAX_KEYPOINT_SAMPLES,
    MAX_KEYPOINT_SPAN_NS,
    MAX_STRIPE_ENERGY,
    MAX_TRACK_FRAMES,
    MAX_TRACK_ID,
    MAX_TRACK_RANGE_NS,
    MAX_TRACK_SAMPLES,
    MAX_TRACKLETS,
    MAX_TORSO_FRAMES,
    MAX_TORSO_SAMPLES,
    MIN_TORSO_EVERY_FRAMES,
    TORSO_BYTE_BUDGET,
    TORSO_KEYPOINTS,
    TRACK_PEOPLE_PER_FRAME,
    TRACK_RANGE_BYTE_BUDGET,
    TrackObjectsRequest,
    TrackObjectsResult,
    WORST_CAMERA_FRAME_BYTES,
    WORST_KEYPOINT_SAMPLE_BYTES,
    WORST_SAMPLE_BYTES,
    WORST_TORSO_SAMPLE_BYTES,
    WORST_TORSO_TRACKLET_BYTES,
    WORST_TRACKLET_BYTES,
)
from media_mcp.transcripts import MAX_TIME_NS

RESPONSE_CEILING_BYTES = 1024 * 1024

#: A frame period that makes `MAX_TRACK_FRAMES` frames fill the bounded range exactly.
FRAME_PERIOD_NS = MAX_TRACK_RANGE_NS // MAX_TRACK_FRAMES

#: The latest start whose range still ends inside the signed-nanosecond ceiling, so every timestamp in
#: the maximal reply carries the most digits a timestamp can.
LATEST_START_NS = MAX_TIME_NS - MAX_TRACK_RANGE_NS

# The longest serialization of each admitted kind of number. A coordinate is on the 1e-6 grid inside
# [0, 1], so eight characters; an affine entry is on that grid inside the magnitude bound, with a sign;
# an int8 component is four characters at its most negative; the quantisation scale is any positive
# float, and the longest of those is a subnormal-adjacent value in exponent form.
LONG_COORDINATE = 0.987654
LONG_LOW_COORDINATE = 0.123457
LONG_AFFINE = -(MAX_CAMERA_MOTION_MAGNITUDE - 1 + 0.123457)
LONG_STRIPE = MAX_STRIPE_ENERGY - 1 + 0.123457
LONG_COMPONENT = -127
LONG_SCALE = 2.2250738585072014e-308


def _range(start_ns: int, end_ns: int) -> dict[str, object]:
    return {"start_ns": start_ns, "end_ns": end_ns}


def _request(**options: object) -> dict[str, object]:
    return {
        "workspace_id": "workspace-1",
        "idempotency_key": "attempt-1",
        "source": {"uri": "workspace://inputs/segment-0001.mp4", "expected_sha256": "c" * 64},
        "options": {
            "detection_profile_id": "person-pose-v1",
            "detection_profile_version": 1,
            "reid_profile_id": "person-reid-v1",
            "reid_profile_version": 1,
            "source_range": _range(0, MAX_TRACK_RANGE_NS),
            **options,
        },
    }


def _vector() -> dict[str, object]:
    return {"scale": LONG_SCALE, "values": [LONG_COMPONENT] * APPEARANCE_DIMENSIONS}


def _colour(sample_count: int) -> dict[str, object]:
    return {
        "sample_count": sample_count,
        "hsv_histogram": [LONG_LOW_COORDINATE] * COLOUR_HISTOGRAM_BINS,
        "lab_mean": [LONG_LOW_COORDINATE] * 3,
        "lab_std": [LONG_LOW_COORDINATE] * 3,
        "stripe_energy": [LONG_STRIPE] * 2,
    }


def _keypoints(pts_ns: int) -> dict[str, object]:
    return {
        "source_pts_ns": pts_ns,
        "x": [LONG_LOW_COORDINATE] * KEYPOINT_COUNT,
        "y": [LONG_LOW_COORDINATE] * KEYPOINT_COUNT,
        "confidence": [LONG_LOW_COORDINATE] * KEYPOINT_COUNT,
    }


def _frame_pts(frame: int) -> int:
    return LATEST_START_NS + frame * FRAME_PERIOD_NS


def _torso(frames: range, every: int) -> dict[str, object]:
    strided = [frame for frame in frames if frame % every == 0]
    four = [LONG_LOW_COORDINATE] * len(TORSO_KEYPOINTS)
    return {
        "source_pts_ns": [_frame_pts(frame) for frame in strided],
        "x": [four] * len(strided),
        "y": [four] * len(strided),
        "confidence": [four] * len(strided),
    }


def _track(
    track_id: int,
    frames: range,
    keypoint_frames: range = range(0),
    *,
    torso_every: int | None = None,
) -> dict[str, object]:
    count = len(frames)
    return {
        "track_id": track_id,
        "samples": {
            "source_pts_ns": [_frame_pts(frame) for frame in frames],
            "x_min": [LONG_LOW_COORDINATE] * count,
            "y_min": [LONG_LOW_COORDINATE] * count,
            "x_max": [LONG_COORDINATE] * count,
            "y_max": [LONG_COORDINATE] * count,
        },
        "appearance": {"mean": _vector(), "head": _vector(), "tail": _vector()},
        "colour": _colour(count),
        "keypoints": [_keypoints(_frame_pts(frame)) for frame in keypoint_frames],
        "torso": None if torso_every is None else _torso(frames, torso_every),
    }


def _keypoint_frames() -> range:
    """The frames inside one keypoint range of the full span, starting at the range's start."""
    return range(-(-MAX_KEYPOINT_SPAN_NS // FRAME_PERIOD_NS))


def _maximal_tracks(
    tracklets: int = MAX_TRACKLETS,
    samples: int = MAX_TRACK_SAMPLES,
    keypoint_samples: int = MAX_KEYPOINT_SAMPLES,
) -> list[dict[str, object]]:
    """`tracklets` tracks sharing `samples` samples as evenly as frames allow, and the keypoints.

    Each track is a contiguous run of frames from the range's start, so the early frames are dense —
    which is where the keypoint range sits, and so where the keypoint samples can land.
    """
    per_track, extra = divmod(samples, tracklets)
    assert per_track + (1 if extra else 0) <= MAX_TRACK_FRAMES, "the bounds admit no such reply"
    tracks = []
    remaining_keypoints = keypoint_samples
    for index in range(tracklets):
        frames = range(per_track + (1 if index < extra else 0))
        eligible = range(min(len(frames), len(_keypoint_frames()), remaining_keypoints))
        remaining_keypoints -= len(eligible)
        tracks.append(_track(MAX_TRACK_ID - index, frames, eligible))
    assert remaining_keypoints == 0, "the maximal reply could not place every keypoint sample"
    return tracks


def _result(
    tracks: list[dict[str, object]],
    *,
    keypoint_ranges: list[dict[str, object]] | None = None,
    camera_frames: int = MAX_TRACK_FRAMES,
    torso_every: int | None = None,
) -> dict[str, object]:
    whole = _range(LATEST_START_NS, LATEST_START_NS + MAX_TRACK_RANGE_NS)
    if torso_every is not None:
        keypoint_ranges = []
    elif keypoint_ranges is None:
        keypoint_ranges = [_range(LATEST_START_NS, LATEST_START_NS + MAX_KEYPOINT_SPAN_NS)]
    lineage_model = {
        "profile_id": "p" * 128,
        "profile_version": MAX_TIME_NS,
        "sha256": "f" * 64,
        "demo_asset_id": "a" * 128,
    }
    return {
        "status": "ok",
        "operation_id": "operation-1",
        "source": {
            "uri": "workspace://inputs/segment-0001.mp4",
            "source_id": f"sha256:{'c' * 64}",
            "sha256": "c" * 64,
            "size_bytes": 48_221_904,
        },
        "data": {
            "requested_source_range": whole,
            "actual_source_range": whole,
            "frame_width": 1920,
            "frame_height": 1080,
            "analysed_frame_count": camera_frames,
            "appearance_included": True,
            "keypoint_layout": "coco-17",
            "keypoint_ranges": keypoint_ranges,
            "torso_every_frames": torso_every,
            "camera_motion": {
                "source_pts_ns": [_frame_pts(frame) for frame in range(1, camera_frames)],
                "affines": [[LONG_AFFINE] * 6 for _ in range(1, camera_frames)],
            },
            "tracks": tracks,
        },
        "lineage": {"detector": lineage_model, "reid": lineage_model, "tracker": "t" * 64},
        "warnings": [],
        "execution": {
            "tool_contract": "track_objects@0.1.0",
            "pipeline": "track-objects-gst-v1",
            "configuration": "track-objects-config-v1",
            "reproducibility": "model_bound",
            "model_profile": "p" * 128,
        },
        "metrics": {"elapsed_ns": MAX_TIME_NS, "bus_outcome": "eos", "pipeline_final_state": "NULL"},
        "error": None,
    }


def _serialized_bytes(payload: dict[str, object]) -> int:
    return len(TrackObjectsResult.model_validate(payload).model_dump_json().encode("utf-8"))


def test_a_maximal_track_result_stays_inside_the_response_ceiling() -> None:
    """Every count at its bound, every number at its longest serialization, measured.

    Two claims, because the bound arithmetic in `contracts/tracks.py` makes two. The range-derived
    part of a reply — samples, appearance, colour, camera motion — fits `TRACK_RANGE_BYTE_BUDGET`, which
    is what `MAX_TRACK_RANGE_NS` was derived from; and with the keypoints on top, the whole reply fits
    the ceiling.
    """
    without_keypoints = _serialized_bytes(_result(_maximal_tracks(keypoint_samples=0)))
    assert without_keypoints <= TRACK_RANGE_BYTE_BUDGET, (
        f"the range-derived part serializes to {without_keypoints} bytes, past the "
        f"{TRACK_RANGE_BYTE_BUDGET}-byte budget the range bound was derived from"
    )

    whole = _serialized_bytes(_result(_maximal_tracks()))
    assert whole < RESPONSE_CEILING_BYTES, f"the maximal reply serializes to {whole} bytes"


def test_the_per_item_costs_the_bound_was_derived_from_are_true() -> None:
    """Each cost the range arithmetic charges is the measured cost of one more longest item.

    Measured as a difference between two replies, so the envelope cancels and what is left is what
    one item adds — keys, separators and all. A field added to any of these items moves its cost, and
    this is where that lands rather than in a silently stale comment.
    """
    full = range(MAX_TRACK_FRAMES)
    base = _serialized_bytes(_result([_track(MAX_TRACK_ID, full)]))

    shorter = _track(MAX_TRACK_ID, range(MAX_TRACK_FRAMES - 1))
    sample = base - _serialized_bytes(_result([shorter]))
    second = _track(MAX_TRACK_ID - 1, full)
    tracklet = (
        _serialized_bytes(_result([_track(MAX_TRACK_ID, full), second]))
        - base
        - MAX_TRACK_FRAMES * sample
    )
    # A frame of camera motion, priced where the analysed-frame count keeps its digit count.
    one = [_track(MAX_TRACK_ID, range(1))]
    frame = _serialized_bytes(_result(one, camera_frames=3)) - _serialized_bytes(
        _result(one, camera_frames=2)
    )
    with_keypoint = _track(MAX_TRACK_ID, full, range(1))
    keypoint = _serialized_bytes(_result([with_keypoint])) - base

    assert (sample, tracklet, frame, keypoint) == (
        WORST_SAMPLE_BYTES,
        WORST_TRACKLET_BYTES,
        WORST_CAMERA_FRAME_BYTES,
        WORST_KEYPOINT_SAMPLE_BYTES,
    )


def test_the_torso_costs_the_stride_was_derived_from_are_true() -> None:
    """A torso sample, and a tracklet's torso object over its null, each priced as a difference.

    The sample is the step from 79 strided frames to 80, less the box sample that step also adds. The
    object is what a second tracklet costs with torso points on, less what it costs with them off,
    so the echoed stride in the envelope cancels.
    """
    stride = MIN_TORSO_EVERY_FRAMES

    def reply(*tracks: dict[str, object], torso: bool = True) -> int:
        return _serialized_bytes(_result(list(tracks), torso_every=stride if torso else None))

    full = range(MAX_TRACK_FRAMES)
    after_first = range(1, MAX_TRACK_FRAMES)
    torso_sample = (
        reply(_track(MAX_TRACK_ID, full, torso_every=stride))
        - reply(_track(MAX_TRACK_ID, after_first, torso_every=stride))
        - WORST_SAMPLE_BYTES
    )

    def second_tracklet(torso: bool) -> int:
        every = stride if torso else None
        first = _track(MAX_TRACK_ID, full, torso_every=every)
        empty = _track(MAX_TRACK_ID - 1, range(1, stride), torso_every=every)
        return reply(first, empty, torso=torso) - reply(first, torso=torso)

    torso_object = second_tracklet(True) - second_tracklet(False)

    assert (torso_sample, torso_object) == (WORST_TORSO_SAMPLE_BYTES, WORST_TORSO_TRACKLET_BYTES)


def test_the_torso_stride_bound_is_the_smallest_the_remainder_carries() -> None:
    """The minimum stride fits what the range budget leaves, and one frame less would not."""

    def cost(stride: int) -> int:
        frames = -(-MAX_TRACK_FRAMES // stride)
        return (
            frames * TRACK_PEOPLE_PER_FRAME * WORST_TORSO_SAMPLE_BYTES
            + MAX_TRACKLETS * WORST_TORSO_TRACKLET_BYTES
        )

    assert (MIN_TORSO_EVERY_FRAMES, MAX_TORSO_FRAMES, MAX_TORSO_SAMPLES) == (3, 80, 1_360)
    assert cost(MIN_TORSO_EVERY_FRAMES) <= TORSO_BYTE_BUDGET < cost(MIN_TORSO_EVERY_FRAMES - 1)


def _maximal_torso_tracks(torso_samples: int = MAX_TORSO_SAMPLES) -> list[dict[str, object]]:
    """The maximal tracks, each with torso points on, placed so `torso_samples` land on strides.

    Every tracklet runs the same number of contiguous frames, from frame 0 or from frame 1; a run
    from 0 holds one strided frame more, so the split between the two sets the torso count.
    """
    stride = MIN_TORSO_EVERY_FRAMES
    per_track, extra = divmod(MAX_TRACK_SAMPLES, MAX_TRACKLETS)
    assert extra == 0, "the bounds no longer divide evenly; this builder assumes they do"
    high, low = range(per_track), range(1, per_track + 1)
    low_count = sum(frame % stride == 0 for frame in low)
    from_zero = torso_samples - MAX_TRACKLETS * low_count
    assert sum(frame % stride == 0 for frame in high) == low_count + 1
    assert 0 <= from_zero <= MAX_TRACKLETS, "the bounds admit no such reply"
    return [
        _track(MAX_TRACK_ID - index, high if index < from_zero else low, torso_every=stride)
        for index in range(MAX_TRACKLETS)
    ]


def _torso_count(tracks: list[dict[str, object]]) -> int:
    return sum(len(track["torso"]["source_pts_ns"]) for track in tracks)  # type: ignore[index]


def test_a_maximal_torso_reply_stays_inside_the_response_ceiling() -> None:
    """Every count at its bound with torso points on: the range-derived part and the torso cap."""
    tracks = _maximal_torso_tracks()
    assert _torso_count(tracks) == MAX_TORSO_SAMPLES
    assert sum(len(t["samples"]["source_pts_ns"]) for t in tracks) == MAX_TRACK_SAMPLES  # type: ignore[index]

    whole = _serialized_bytes(_result(tracks, torso_every=MIN_TORSO_EVERY_FRAMES))
    assert whole < RESPONSE_CEILING_BYTES, f"the maximal torso reply serializes to {whole} bytes"


def test_one_more_torso_sample_than_the_bound_is_refused() -> None:
    TrackObjectsResult.model_validate(
        _result(_maximal_torso_tracks(), torso_every=MIN_TORSO_EVERY_FRAMES)
    )
    past = _maximal_torso_tracks(MAX_TORSO_SAMPLES + 1)
    assert _torso_count(past) == MAX_TORSO_SAMPLES + 1
    with pytest.raises(ValidationError, match="torso samples, above MAX_TORSO_SAMPLES"):
        TrackObjectsResult.model_validate(_result(past, torso_every=MIN_TORSO_EVERY_FRAMES))


def test_a_torso_stride_below_the_bound_or_beside_keypoint_ranges_is_refused() -> None:
    TrackObjectsRequest.model_validate(_request(torso_every_frames=MIN_TORSO_EVERY_FRAMES))
    with pytest.raises(ValidationError, match="torso_every_frames"):
        TrackObjectsRequest.model_validate(_request(torso_every_frames=MIN_TORSO_EVERY_FRAMES - 1))

    ranges = [_range(0, MAX_KEYPOINT_SPAN_NS)]
    with pytest.raises(ValidationError, match="cannot both be set"):
        TrackObjectsRequest.model_validate(
            _request(torso_every_frames=MIN_TORSO_EVERY_FRAMES, keypoint_ranges=ranges)
        )

    payload = _result([_track(1, range(3), torso_every=MIN_TORSO_EVERY_FRAMES)], torso_every=3)
    TrackObjectsResult.model_validate(payload)
    payload["data"]["keypoint_ranges"] = [_range(LATEST_START_NS, LATEST_START_NS + 1)]
    with pytest.raises(ValidationError, match="cannot both be set"):
        TrackObjectsResult.model_validate(payload)


@pytest.mark.parametrize("case", ["missing", "unrequested", "off-stride", "incomplete"])
def test_torso_points_are_exactly_the_strided_samples_when_requested(case: str) -> None:
    stride = MIN_TORSO_EVERY_FRAMES
    track = _track(1, range(2 * stride + 1), torso_every=stride)
    every: int | None = stride
    torso = track["torso"]
    if case == "missing":
        track["torso"] = None
    elif case == "unrequested":
        every = None
    elif case == "off-stride":
        torso["source_pts_ns"][1] = _frame_pts(stride + 1)  # type: ignore[index]
    else:
        for column in ("source_pts_ns", "x", "y", "confidence"):
            torso[column] = torso[column][:-1]  # type: ignore[index]
    with pytest.raises(ValidationError, match="torso"):
        TrackObjectsResult.model_validate(_result([track], torso_every=every))


def test_one_more_tracklet_than_the_bound_is_refused() -> None:
    """At the bound is an answer; one past it is refused rather than truncated."""
    at_bound = _maximal_tracks(samples=MAX_TRACKLETS, keypoint_samples=0)
    TrackObjectsResult.model_validate(_result(at_bound))

    one_more = [*at_bound, _track(1, range(1))]
    with pytest.raises(ValidationError, match="tracks"):
        TrackObjectsResult.model_validate(_result(one_more))


def test_keypoints_past_their_sub_range_cap_are_refused() -> None:
    """Keypoints are bounded three ways, and each bound is enforced on both sides of the call."""
    # The request: the sub-ranges may total the span cap, and one nanosecond more is refused.
    halves = MAX_KEYPOINT_SPAN_NS // 2
    within = [_range(0, halves), _range(halves + 1, MAX_KEYPOINT_SPAN_NS + 1)]
    TrackObjectsRequest.model_validate(_request(keypoint_ranges=within))
    past = [_range(0, halves), _range(halves + 1, MAX_KEYPOINT_SPAN_NS + 2)]
    with pytest.raises(ValidationError, match="keypoint ranges total"):
        TrackObjectsRequest.model_validate(_request(keypoint_ranges=past))

    # The request: one sub-range more than the count cap is refused.
    many = [_range(index * 2, index * 2 + 1) for index in range(MAX_KEYPOINT_RANGES + 1)]
    with pytest.raises(ValidationError):
        TrackObjectsRequest.model_validate(_request(keypoint_ranges=many))

    # The result: one keypoint sample more than the sample cap is refused.
    tracks = _maximal_tracks(keypoint_samples=MAX_KEYPOINT_SAMPLES)
    TrackObjectsResult.model_validate(_result(tracks))
    spare = next(track for track in tracks if not track["keypoints"])
    spare["keypoints"] = [_keypoints(_frame_pts(0))]
    with pytest.raises(ValidationError, match="keypoint samples"):
        TrackObjectsResult.model_validate(_result(tracks))

    # The result: a keypoint sample outside every echoed sub-range is refused, even under the cap.
    outside = _track(1, range(MAX_TRACK_FRAMES), range(MAX_TRACK_FRAMES - 1, MAX_TRACK_FRAMES))
    with pytest.raises(ValidationError, match="outside every keypoint range"):
        TrackObjectsResult.model_validate(_result([outside]))


def test_one_more_sample_than_the_bound_is_refused() -> None:
    at_bound = _maximal_tracks(keypoint_samples=0)
    TrackObjectsResult.model_validate(_result(at_bound))

    spare = next(track for track in at_bound if len(track["samples"]["source_pts_ns"]) < MAX_TRACK_FRAMES)
    longer = len(spare["samples"]["source_pts_ns"]) + 1
    spare.update(_track(spare["track_id"], range(longer)))
    spare["keypoints"] = []
    with pytest.raises(ValidationError, match="track samples"):
        TrackObjectsResult.model_validate(_result(at_bound))


def test_a_range_past_the_bound_is_refused_on_both_sides() -> None:
    TrackObjectsRequest.model_validate(_request())
    with pytest.raises(ValidationError, match="MAX_TRACK_RANGE_NS"):
        TrackObjectsRequest.model_validate(
            _request(source_range=_range(0, MAX_TRACK_RANGE_NS + 1))
        )

    payload = _result([_track(1, range(1))])
    payload["data"]["requested_source_range"] = _range(0, MAX_TRACK_RANGE_NS + 1)
    with pytest.raises(ValidationError, match="MAX_TRACK_RANGE_NS"):
        TrackObjectsResult.model_validate(payload)


def test_one_more_camera_motion_frame_than_the_bound_is_refused() -> None:
    """Matched on the bound's own message, so a payload refused for another reason cannot pass it."""
    TrackObjectsResult.model_validate(_result([_track(1, range(1))]))
    payload = _result([_track(1, range(1))], camera_frames=MAX_TRACK_FRAMES + 1)
    with pytest.raises(ValidationError, match=f"at most {MAX_TRACK_FRAMES - 1} items"):
        TrackObjectsResult.model_validate(payload)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("samples", "x_min", 0), 0.1234567),
        (("samples", "x_max", 0), 1.000001),
        (("appearance", "mean", "values", 0), -128),
        (("appearance", "head", "scale"), 0.0),
        (("colour", "stripe_energy", 0), MAX_STRIPE_ENERGY + 0.000001),
        (("samples", "source_pts_ns", 0), MAX_TIME_NS + 1),
        (("track_id",), MAX_TRACK_ID + 1),
    ],
    ids=[
        "off-grid-coordinate",
        "coordinate-past-one",
        "component-outside-symmetric-int8",
        "zero-scale",
        "stripe-past-bound",
        "timestamp-past-ceiling",
        "track-id-past-bound",
    ],
)
def test_a_value_longer_than_the_arithmetic_assumed_is_refused(
    path: tuple[object, ...], value: object
) -> None:
    """The byte arithmetic assumed a longest serialization for each number; a longer one is refused.

    Without these, the counts would bound nothing: one coordinate printed to 17 digits costs twice what
    the arithmetic charged it.
    """
    track = _track(1, range(1))
    target = track
    for key in path[:-1]:
        target = target[key]  # type: ignore[index]
    target[path[-1]] = value  # type: ignore[index]
    with pytest.raises(ValidationError):
        TrackObjectsResult.model_validate(_result([track]))


def test_a_box_whose_edges_cross_is_refused() -> None:
    track = _track(1, range(1))
    track["samples"]["x_min"] = [LONG_COORDINATE]
    track["samples"]["x_max"] = [LONG_LOW_COORDINATE]
    with pytest.raises(ValidationError, match="x_min"):
        TrackObjectsResult.model_validate(_result([track]))


def test_appearance_is_present_exactly_when_it_was_requested() -> None:
    track = _track(1, range(1))
    payload = _result([track])
    payload["data"]["appearance_included"] = False
    with pytest.raises(ValidationError, match="appearance"):
        TrackObjectsResult.model_validate(payload)

    track["appearance"] = None
    TrackObjectsResult.model_validate(payload)


def test_an_error_result_carries_no_data() -> None:
    payload = _result([_track(1, range(1))])
    payload["status"] = "error"
    payload["error"] = {
        "code": "UNSUPPORTED_MEDIA",
        "category": "media",
        "message": "refused",
        "retryable": False,
    }
    with pytest.raises(ValidationError):
        TrackObjectsResult.model_validate(payload)

    payload["data"] = None
    TrackObjectsResult.model_validate(payload)


def _thirty_fps(frame: int) -> int:
    return frame * 1_000_000_000 // 30


def _timeline_result(
    instants: list[int],
    requested: dict[str, object],
    actual_end_ns: int,
    tracks: list[dict[str, object]],
    keypoint_ranges: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """A reply over real frame instants rather than the maximal builder's evenly spaced ones."""
    payload = _result(tracks, keypoint_ranges=keypoint_ranges or [])
    payload["data"].update(
        requested_source_range=requested,
        actual_source_range=_range(instants[0], actual_end_ns),
        analysed_frame_count=len(instants),
        appearance_included=False,
        camera_motion={"source_pts_ns": instants[1:], "affines": [None] * (len(instants) - 1)},
    )
    return payload


def _person(track_id: int, instants: list[int], keypoint_instants: list[int] | tuple[int, ...] = ()) -> dict[str, object]:
    count = len(instants)
    return {
        "track_id": track_id,
        "samples": {
            "source_pts_ns": instants,
            "x_min": [LONG_LOW_COORDINATE] * count,
            "y_min": [LONG_LOW_COORDINATE] * count,
            "x_max": [LONG_COORDINATE] * count,
            "y_max": [LONG_COORDINATE] * count,
        },
        "appearance": None,
        "colour": None,
        "keypoints": [_keypoints(pts) for pts in keypoint_instants],
    }


def test_a_29_97_fps_result_at_the_range_bound_is_accepted() -> None:
    """At 30000/1001 frames/s the bound holds 240 frames, and the last one's duration ends 8 ms
    past the request. The actual range clamps to the request, as every sampling result's does
    (`docs/using/contract-semantics.md`); unclamped it would be refused for exceeding the bound.
    """
    period = lambda frame: frame * 1001 * 1_000_000_000 // 30000  # noqa: E731
    instants = [period(frame) for frame in range(MAX_TRACK_FRAMES)]
    assert period(MAX_TRACK_FRAMES) > MAX_TRACK_RANGE_NS > instants[-1]
    requested = _range(0, MAX_TRACK_RANGE_NS)

    TrackObjectsResult.model_validate(
        _timeline_result(instants, requested, MAX_TRACK_RANGE_NS, [_person(1, instants)])
    )
    with pytest.raises(ValidationError, match="inside the requested range"):
        TrackObjectsResult.model_validate(
            _timeline_result(instants, requested, period(MAX_TRACK_FRAMES), [_person(1, instants)])
        )


def test_an_actual_range_outside_the_request_is_refused() -> None:
    instants = [_thirty_fps(frame) for frame in range(10, 20)]
    elsewhere = _range(_thirty_fps(100), _thirty_fps(110))
    with pytest.raises(ValidationError, match="inside the requested range"):
        TrackObjectsResult.model_validate(
            _timeline_result(instants, elsewhere, _thirty_fps(20), [_person(1, instants)])
        )


def test_four_keypoint_ranges_that_each_round_up_fit_the_keypoint_cap() -> None:
    """Each half-open sub-range can hold one frame more than its share of the span, so four ranges
    totalling the span cover 18 frames at 30 frames/s, not 15. Seventeen people in all of them is
    a valid reply, and the cap has to admit it.
    """
    starts = (0, 4, 8, 12)
    lengths = (100_000_001, 100_000_001, 100_000_001, MAX_KEYPOINT_SPAN_NS - 3 * 100_000_001)
    ranges = [_range(_thirty_fps(f), _thirty_fps(f) + n) for f, n in zip(starts, lengths)]
    TrackObjectsRequest.model_validate(_request(keypoint_ranges=ranges))

    instants = [_thirty_fps(frame) for frame in range(MAX_TRACK_FRAMES)]
    covered = [
        pts for pts in instants if any(r["start_ns"] <= pts < r["end_ns"] for r in ranges)
    ]
    assert len(covered) == 18
    people = [_person(index + 1, instants, covered) for index in range(17)]
    TrackObjectsResult.model_validate(
        _timeline_result(instants, _range(0, MAX_TRACK_RANGE_NS), MAX_TRACK_RANGE_NS, people, ranges)
    )


def test_a_successful_result_names_its_lineage() -> None:
    payload = _result([_track(1, range(1))])
    payload["lineage"] = None
    with pytest.raises(ValidationError, match="lineage"):
        TrackObjectsResult.model_validate(payload)


@pytest.mark.parametrize(
    ("reproducibility", "model_profile"),
    [("model_bound", None), ("deterministic", "p" * 128), ("model_bound", "another-detector")],
)
def test_lineage_requires_a_model_bound_execution_naming_its_detector(
    reproducibility: str, model_profile: str | None
) -> None:
    payload = _result([_track(1, range(1))])
    payload["execution"].update(reproducibility=reproducibility, model_profile=model_profile)
    with pytest.raises(ValidationError):
        TrackObjectsResult.model_validate(payload)


def test_camera_motion_has_one_entry_per_analysed_frame_after_the_first() -> None:
    payload = _result([_track(1, range(1))], camera_frames=5)
    payload["data"]["analysed_frame_count"] = 4
    with pytest.raises(ValidationError, match="analysed frame"):
        TrackObjectsResult.model_validate(payload)


@pytest.mark.parametrize("part", ["samples", "keypoints"])
def test_an_instant_that_was_not_analysed_is_refused(part: str) -> None:
    track = _track(1, range(2), range(1))
    if part == "samples":
        track["samples"]["source_pts_ns"][1] += 1
    else:
        track["keypoints"][0]["source_pts_ns"] += 1
    with pytest.raises(ValidationError, match="not an analysed frame"):
        TrackObjectsResult.model_validate(_result([track]))


def test_the_schema_names_its_refusal_and_stays_domain_neutral() -> None:
    text = json.dumps(
        [TrackObjectsRequest.model_json_schema(), TrackObjectsResult.model_json_schema()]
    ).lower()
    for word in ("game", "kit", "referee", "basket", "free throw", "court"):
        assert word not in text, word
    request = TrackObjectsRequest.model_json_schema()
    result = TrackObjectsResult.model_json_schema()
    range_text = json.dumps(request["$defs"]["TrackObjectsOptions"]["properties"]["source_range"])
    tracks_text = json.dumps(result["$defs"]["TrackObjectsData"]["properties"]["tracks"])
    assert "UNSUPPORTED_MEDIA" in range_text and "UNSUPPORTED_MEDIA" in tracks_text
    digest_text = json.dumps(result["$defs"]["TrackingModelLineage"]["properties"]["sha256"])
    assert "weights" in digest_text
