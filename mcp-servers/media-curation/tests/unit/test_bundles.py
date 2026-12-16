# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from curation import bundles
from tests.fakes import SECOND, FakeMedia, media_error, source_identity


def _sampled(media: FakeMedia, frames: int = 3) -> dict:
    return media._sample_frames(
        {
            "idempotency_key": "k",
            "source": {"uri": "workspace://inputs/clip.mp4", "expected_sha256": "a" * 64},
            "options": {
                "source_range": {"start_ns": 0, "end_ns": frames * SECOND},
                "mode": "interval",
                "interval_ns": SECOND,
                "max_frames": 128,
            },
        }
    )


def _refs(frames):
    return [{"artifact_uri": f["artifact"]["uri"], "expected_sha256": f["artifact"]["sha256"]} for f in frames]


def test_caption_is_cut_to_the_frames_own_observations():
    media = FakeMedia()
    frames = _sampled(media)["data"]["frames"]
    whole = {"x_min": 0, "y_min": 0, "x_max": 1, "y_max": 1}
    images = _refs(frames) + [{**_refs(frames)[1], "region": whole}]
    result = media._caption_image({"idempotency_key": "c", "images": images})
    cut = bundles.cut_caption(result, frames[1]["artifact"]["artifact_id"])
    assert [o["frame_artifact"]["artifact_id"] for o in cut["data"]["observations"]] == [
        frames[1]["artifact"]["artifact_id"]
    ] * 2
    assert cut["data"]["image_count"] == result["data"]["image_count"]
    assert cut["execution"] == result["execution"]
    assert len(result["data"]["observations"]) == 4


def test_detections_are_cut_to_the_frames_entry_and_named_crops():
    media = FakeMedia()
    frames = _sampled(media)["data"]["frames"]
    result = media._detect_objects(
        {
            "idempotency_key": "d",
            "images": _refs(frames),
            "options": {"detection_profile_id": "coco-detection-v1", "detection_profile_version": 1},
        }
    )
    own_crop = {"artifact_id": "crop_own"}
    result["data"]["images"][0]["detections"][0]["crop_artifact_id"] = "crop_own"
    result["artifacts"] = [own_crop, {"artifact_id": "crop_other"}]
    cut = bundles.cut_detections(result, frames[0]["artifact"]["uri"])
    assert [i["artifact_uri"] for i in cut["data"]["images"]] == [frames[0]["artifact"]["uri"]]
    assert cut["artifacts"] == [own_crop]


def test_failed_results_pass_through_whole():
    failure = media_error("caption_image", "VLM_UNAVAILABLE", False)
    assert bundles.cut_caption(failure, "frm") is failure
    failure = media_error("detect_objects", "ANALYSIS_PROFILE_UNSUPPORTED", False)
    assert bundles.cut_detections(failure, "uri") is failure


def test_segment_bundles_of_a_failed_transcription_are_empty():
    assert bundles.segment_bundles(source_identity(), media_error("transcribe_audio", "X", False)) == []


def test_bundle_source_carries_duration_only_when_known():
    assert "duration_ns" not in bundles.bundle_source(source_identity(), None)
    assert bundles.bundle_source(source_identity(), 5)["duration_ns"] == 5


def test_chunked_splits_without_losing_items():
    assert [len(b) for b in bundles.chunked(range(65), 30)] == [30, 30, 5]
    assert not list(bundles.chunked([], 30))


def test_fits_is_measured_as_compact_utf8_json():
    assert bundles.fits({"x": "a" * 1000})
    assert not bundles.fits({"x": "é" * (64 * 1024 + 1)})
