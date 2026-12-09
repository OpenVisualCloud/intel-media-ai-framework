# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Fusion of one validated bundle into one moment descriptor.

Every bundle here is built from the upstream media-processing models (media_payloads.py), so a case
passes only against a shape media-processing actually returns.
"""

# pylint: disable=too-many-lines  # one fusion step, case by case for every bundle shape media-processing returns

import pytest

# pytest puts tests/ on sys.path (rootdir conftest); pylint, linting this file alone, does not.
from media_payloads import (  # pylint: disable=import-error
    SOURCE_ID,
    artifact,
    audio_artifact,
    caption_error_result,
    caption_of,
    caption_result,
    captioned_frame_bundle,
    detect_objects_error_result,
    detect_objects_of,
    detect_objects_result,
    detected_image,
    detection,
    event_bundle,
    failed_observation,
    failed_own_caption,
    frame,
    frame_bundle,
    observation,
    segment_bundle,
    sized_bundle,
    source,
    transcript_segment,
    transcription_execution,
    video_event,
)

from search import config
from search.contracts import MAX_BUNDLE_BYTES
from search.fuse import BundleRejected, FusionSkipped, fuse_chunk, transcription_fingerprint

_FRAME = frame("frm_10s", 10_000_000_000)
_FRAME_IMAGE = _FRAME["artifact"]


def _frame_bundle(**overrides) -> dict:
    return {**frame_bundle(_FRAME, caption_of(_FRAME_IMAGE, "A test scene")), **overrides}


def _event_bundle(
    event_id: str = "evt_10s", start_ns: int = 10_000_000_000, end_ns: int = 20_000_000_000, **event_options
) -> dict:
    event = video_event(event_id, start_ns, end_ns, **event_options)
    caption = caption_of(event["thumbnail"], f"Event {event_id}.") if event["thumbnail"] else None
    return event_bundle(event, caption)


def _segment(segment_id: str = "segment-0", text: str = "hello there", audio_id: str = "aud_1", **options) -> dict:
    return transcript_segment(segment_id, text, audio_id, 9_000_000_000, 11_000_000_000, **options)


# --- identity -------------------------------------------------------------------------------------


def test_the_content_id_is_the_upstream_source_id_exactly_as_given():
    """The upstream source_id is opaque, so it is kept with its prefix and case; the source's sha256
    is kept beside it, in its own field."""
    source_id = "sha256:" + "AbC" * 21 + "d"
    bundle = frame_bundle(
        _FRAME,
        caption_of(_FRAME_IMAGE, "A test scene"),
        source_block=source(source_id),
    )

    result = fuse_chunk(bundle)

    assert result["content_id"] == source_id
    assert result["source_sha256"] == ("abc" * 21 + "d")


def test_a_frame_and_an_event_on_the_same_instant_are_distinct_moments():
    """A detected event routinely starts on a sampled frame's pts; a key derived from that instant
    alone made the later write replace the earlier moment."""
    frame_moment = fuse_chunk(captioned_frame_bundle("frm_10s", 10_000_000_000))
    event_moment = fuse_chunk(_event_bundle("evt_10s", 10_000_000_000, 12_000_000_000))

    assert frame_moment["start_ns"] == event_moment["start_ns"]
    assert frame_moment["chunk_id"] == "frame:frm_10s"
    assert event_moment["chunk_id"] == "event:evt_10s"


def test_two_event_profiles_reporting_the_same_instant_are_distinct_moments():
    first = fuse_chunk(_event_bundle("evt_profile_a", 10_000_000_000, 12_000_000_000))
    second = fuse_chunk(_event_bundle("evt_profile_b", 10_000_000_000, 14_000_000_000))

    assert first["chunk_id"] != second["chunk_id"]


def test_a_segment_is_keyed_by_its_audio_its_transcription_and_its_id():
    execution = transcription_execution()
    result = fuse_chunk(segment_bundle(_segment(), transcription=execution))

    assert result["chunk_id"] == (f"segment:aud_1:{transcription_fingerprint(execution)}:segment-0")


def test_one_segment_id_in_two_audio_tracks_is_two_moments():
    """segment_id is unique only within one transcribe_audio result."""
    first = fuse_chunk(segment_bundle(_segment(audio_id="aud_track_1")))
    second = fuse_chunk(segment_bundle(_segment(audio_id="aud_track_2")))

    assert first["chunk_id"] != second["chunk_id"]


@pytest.mark.parametrize(
    "changed",
    [
        {"model": "openai/whisper-large-v3"},
        {"model_revision": "whisper-small-2026-09"},
        {"model_revision": None},
        {"tool_contract": "transcribe_audio@0.2.0"},
    ],
    ids=["model", "revision", "no revision", "contract"],
)
def test_a_different_transcription_of_the_same_audio_gets_its_own_segment_keys(changed):
    """Segments are numbered by position within one transcription, so a second transcription keyed
    the same way would overwrite the first one's segments with unrelated speech."""
    original = transcription_execution()
    other = {**original, **changed}

    assert transcription_fingerprint(other) != transcription_fingerprint(original)


def test_the_same_transcription_gives_the_same_segment_key():
    first = fuse_chunk(segment_bundle(_segment(), transcription=transcription_execution()))
    replay = fuse_chunk(segment_bundle(_segment(), transcription=transcription_execution()))

    assert first["chunk_id"] == replay["chunk_id"]


@pytest.mark.parametrize("missing", [""])
def test_a_frame_without_its_upstream_identity_is_rejected(missing):
    bundle = captioned_frame_bundle("frm_10s", 10_000_000_000)
    bundle["frame"] = {**bundle["frame"], "frame_id": missing}

    with pytest.raises(ValueError, match="frame.frame_id is required"):
        fuse_chunk(bundle)


def test_an_event_without_its_upstream_identity_is_rejected():
    bundle = _event_bundle()
    del bundle["event"]["event_id"]

    with pytest.raises(ValueError, match="event.event_id: Field required"):
        fuse_chunk(bundle)


@pytest.mark.parametrize("field", ["segment_id", "artifact_id"])
def test_a_transcript_segment_without_its_upstream_identity_is_rejected(field):
    segment = _segment()
    if field == "segment_id":
        del segment["segment_id"]
    else:
        del segment["evidence"]["artifact_id"]

    with pytest.raises(ValueError, match=f"transcript_segment.*{field}: Field required"):
        fuse_chunk(segment_bundle(segment, audio=audio_artifact("aud_1")))


# --- bundle shape ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        {"transcript": {"segments": []}},
        {"audio_artifact": audio_artifact("aud_1")},
        {"chunk": {"chunk_id": "c1"}},
        {"clip": {"artifact_id": "clip_1"}},
        {"unexpected": 1},
    ],
    ids=["transcript", "audio_artifact", "chunk", "clip", "unknown"],
)
def test_a_frame_bundle_with_a_field_outside_its_variant_is_malformed(extra):
    """Speech is indexed only as transcript segments, and chunk_video and clip_video outputs are not
    indexed at all, so none of them may ride along on a frame."""
    with pytest.raises(ValueError, match=f"{next(iter(extra))}: Extra inputs are not permitted"):
        fuse_chunk(_frame_bundle(**extra))


def test_a_bundle_with_two_kinds_is_rejected():
    with pytest.raises(ValueError, match="exactly one of"):
        fuse_chunk({**_frame_bundle(), "transcript_segment": _segment()})


def test_a_bundle_with_no_kind_is_rejected():
    with pytest.raises(ValueError, match="exactly one of"):
        fuse_chunk({"source": source()})


@pytest.mark.security
def test_a_bundle_carrying_its_own_classification_is_rejected():
    with pytest.raises(ValueError, match="classification is set once per call"):
        fuse_chunk(_frame_bundle(classification="public"))


@pytest.mark.parametrize(
    "bundle_of",
    [
        lambda: {k: v for k, v in _frame_bundle().items() if k != "execution"},
        lambda: {k: v for k, v in _event_bundle().items() if k != "execution"},
        lambda: {k: v for k, v in segment_bundle(_segment()).items() if k != "execution"},
    ],
    ids=["frame", "event", "transcript_segment"],
)
def test_every_variant_requires_the_execution_of_its_own_result(bundle_of):
    with pytest.raises(ValueError, match="execution: Field required"):
        fuse_chunk(bundle_of())


def test_a_source_block_missing_an_upstream_field_is_malformed():
    block = source()
    del block["sha256"]

    with pytest.raises(ValueError, match="source.sha256: Field required"):
        fuse_chunk(_frame_bundle(source=block))


# --- upstream bounds ------------------------------------------------------------------------------


def _oversized_caption() -> dict:
    caption = caption_of(_FRAME_IMAGE, "A test scene")
    caption["data"]["observations"][0]["description"] = "x" * 10_001
    return caption


def _oversized_segment() -> dict:
    segment = _segment()
    segment["text"] = "x" * 1025
    return segment


def _too_many_detections() -> dict:
    result = detect_objects_of(_FRAME_IMAGE, "car")
    result["data"]["images"][0]["detections"] = [detection("car", i) for i in range(257)]
    return result


def _too_many_detection_images() -> dict:
    result = detect_objects_of(_FRAME_IMAGE, "car")
    result["data"]["images"] = result["data"]["images"] * 33
    return result


def _too_many_caption_images() -> dict:
    caption = caption_of(_FRAME_IMAGE, "A test scene")
    caption["data"]["observations"] = caption["data"]["observations"] * 65
    return caption


@pytest.mark.security
@pytest.mark.parametrize(
    ("bundle_of", "location"),
    [
        (lambda: _frame_bundle(frame_caption=_oversized_caption()), "frame_caption.data.observations.0.description"),
        (lambda: segment_bundle(_oversized_segment()), "transcript_segment.text"),
        (lambda: _frame_bundle(detect_objects=_too_many_detections()), "detect_objects.data.images.0.detections"),
        (lambda: _frame_bundle(detect_objects=_too_many_detection_images()), "detect_objects.data.images"),
        (lambda: _frame_bundle(frame_caption=_too_many_caption_images()), "frame_caption.data.observations"),
    ],
    ids=["description", "segment text", "detections", "detection images", "caption images"],
)
def test_a_value_past_an_upstream_bound_is_malformed(bundle_of, location):
    with pytest.raises(ValueError, match=f"{location}: "):
        fuse_chunk(bundle_of())


# --- bundle size ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bundle_of",
    [_frame_bundle, _event_bundle, lambda: segment_bundle(_segment())],
    ids=["frame", "event", "transcript segment"],
)
def test_a_bundle_at_the_size_limit_is_fused(bundle_of):
    assert fuse_chunk(sized_bundle(bundle_of(), MAX_BUNDLE_BYTES))["chunk_id"]


@pytest.mark.security
@pytest.mark.parametrize(
    "bundle_of",
    [_frame_bundle, _event_bundle, lambda: segment_bundle(_segment())],
    ids=["frame", "event", "transcript segment"],
)
def test_a_bundle_over_the_size_limit_is_rejected_as_too_large(bundle_of):
    with pytest.raises(BundleRejected, match=f"{MAX_BUNDLE_BYTES + 1} bytes") as raised:
        fuse_chunk(sized_bundle(bundle_of(), MAX_BUNDLE_BYTES + 1))

    assert raised.value.reason_code == "bundle_too_large"


@pytest.mark.security
def test_the_size_limit_counts_utf8_bytes_not_characters():
    bundle = _frame_bundle()
    padded = sized_bundle(bundle, MAX_BUNDLE_BYTES - 2)
    padded["source"]["uri"] = padded["source"]["uri"][:-1] + "\u00e9\u00e9"

    with pytest.raises(BundleRejected) as raised:
        fuse_chunk(padded)

    assert raised.value.reason_code == "bundle_too_large"


# --- tool contracts -------------------------------------------------------------------------------


def test_a_frame_moment_records_the_contract_of_every_result_behind_it():
    bundle = _frame_bundle(detect_objects=detect_objects_of(_FRAME_IMAGE, "car"))

    result = fuse_chunk(bundle)

    assert result["tool_contracts"] == {
        "sample_frames": "sample_frames@0.1.0",
        "caption_image": "caption_image@0.1.0",
        "detect_objects": "detect_objects@0.1.0",
    }


def test_an_event_and_a_segment_record_their_own_tools_contracts():
    assert fuse_chunk(_event_bundle())["tool_contracts"] == {
        "detect_video_events": "detect_video_events@0.1.0",
        "caption_image": "caption_image@0.1.0",
    }
    assert fuse_chunk(segment_bundle(_segment()))["tool_contracts"] == {
        "transcribe_audio": "transcribe_audio@0.1.0",
    }


@pytest.mark.security
@pytest.mark.parametrize(
    "bundle_of",
    [
        lambda: frame_bundle(_FRAME, caption_of(_FRAME_IMAGE, "x"), tool_contract="sample_frames@0.3.0"),
        lambda: _frame_bundle(
            detect_objects=detect_objects_result(
                detected_image(_FRAME_IMAGE, detection("car")),
                tool_contract="detect_objects@9.0.0",
            ),
        ),
        lambda: event_bundle(video_event("evt_1", 0, 1_000), tool_contract="detect_video_events@0.0.1"),
        lambda: segment_bundle(
            _segment(),
            transcription=transcription_execution(tool_contract="transcribe_audio@1.0.0"),
        ),
    ],
    ids=["sample_frames", "detect_objects", "detect_video_events", "transcribe_audio"],
)
def test_a_contract_version_outside_the_allow_list_is_refused(bundle_of):
    with pytest.raises(BundleRejected, match="does not accept") as raised:
        fuse_chunk(bundle_of())

    assert raised.value.reason_code == "unsupported_tool_contract"


def test_another_tools_contract_in_a_results_place_is_refused():
    bundle = frame_bundle(_FRAME, caption_of(_FRAME_IMAGE, "x"), tool_contract="caption_image@0.1.0")

    with pytest.raises(BundleRejected) as raised:
        fuse_chunk(bundle)

    assert raised.value.reason_code == "unsupported_tool_contract"


def test_a_newly_accepted_contract_is_indexed(monkeypatch):
    monkeypatch.setattr(
        config,
        "ACCEPTED_TOOL_CONTRACTS",
        config.ACCEPTED_TOOL_CONTRACTS | {"sample_frames@0.3.0"},
    )
    bundle = frame_bundle(_FRAME, caption_of(_FRAME_IMAGE, "x"), tool_contract="sample_frames@0.3.0")

    assert fuse_chunk(bundle)["tool_contracts"]["sample_frames"] == "sample_frames@0.3.0"


# --- language -------------------------------------------------------------------------------------


@pytest.mark.parametrize("language", ["fr", "de-DE", "zh-Hans-CN"])
def test_a_segment_in_a_language_not_accepted_is_skipped_naming_it(language):
    with pytest.raises(FusionSkipped, match=language) as raised:
        fuse_chunk(segment_bundle(_segment(language=language)))

    assert raised.value.reason_code == "language_not_accepted"


@pytest.mark.parametrize("language", ["en", "en-US", "EN-gb", None])
def test_an_accepted_or_unreported_language_is_indexed_and_kept(language):
    result = fuse_chunk(segment_bundle(_segment(language=language)))

    assert result["language"] == language


def test_the_accepted_languages_are_configurable(monkeypatch):
    monkeypatch.setattr(config, "ACCEPTED_LANGUAGES", frozenset({"en", "fr"}))

    assert fuse_chunk(segment_bundle(_segment(language="fr-CA")))["language"] == "fr-CA"


def test_a_visual_moment_records_no_language():
    assert fuse_chunk(_frame_bundle())["language"] is None


# --- discontinuity --------------------------------------------------------------------------------


@pytest.mark.parametrize("discontinuity", [True, False])
def test_each_kind_keeps_its_ranges_discontinuity_flag(discontinuity):
    sampled = frame("frm_1", 1_000_000_000, discontinuity=discontinuity)
    event = video_event("evt_1", 0, 2_000_000_000, discontinuity=discontinuity)
    bundles = [
        frame_bundle(sampled, caption_of(sampled["artifact"], "x")),
        event_bundle(event),
        segment_bundle(_segment(discontinuity=discontinuity)),
    ]

    assert [fuse_chunk(b)["discontinuity"] for b in bundles] == [discontinuity] * 3


# --- duration -------------------------------------------------------------------------------------


def _frame_ending_at(end_ns: int, duration_ns: int) -> dict:
    sampled = frame("frm_end", end_ns - 1_000_000_000)
    return frame_bundle(
        sampled,
        caption_of(sampled["artifact"], "x"),
        source_block=source(duration_ns=duration_ns),
    )


def test_a_moment_ending_beyond_the_tolerance_past_the_duration_is_refused():
    duration_ns = 9_000_000_000
    bundle = _frame_ending_at(duration_ns + config.DURATION_TOLERANCE_NS + 1, duration_ns)

    with pytest.raises(BundleRejected, match="past the asset's duration") as raised:
        fuse_chunk(bundle)

    assert raised.value.reason_code == "range_past_duration"


def test_a_moment_ending_at_the_tolerance_past_the_duration_is_indexed():
    duration_ns = 9_000_000_000
    bundle = _frame_ending_at(duration_ns + config.DURATION_TOLERANCE_NS, duration_ns)

    assert fuse_chunk(bundle)["source_duration_ns"] == duration_ns


def test_the_last_segment_of_a_track_that_starts_after_zero_is_indexed():
    """probe_video's duration is the presentation length, while a stream's timestamps can start
    later, here 0.46 s in (as an MP4 edit list produces), so its last segment ends past that length."""
    audio = audio_artifact("aud_offset", 463_673_469, 60_464_735_969)
    segment = transcript_segment(
        "segment-15",
        "(dramatic music)",
        "aud_offset",
        59_063_673_469,
        60_464_735_969,
    )
    bundle = segment_bundle(segment, audio, source_block=source(duration_ns=60_084_000_000))

    assert fuse_chunk(bundle)["end_ns"] == 60_464_735_969


def test_a_zero_tolerance_refuses_any_moment_past_the_duration(monkeypatch):
    monkeypatch.setattr(config, "DURATION_TOLERANCE_NS", 0)
    duration_ns = 9_000_000_000

    assert fuse_chunk(_frame_ending_at(duration_ns, duration_ns))["end_ns"] == duration_ns
    with pytest.raises(BundleRejected) as raised:
        fuse_chunk(_frame_ending_at(duration_ns + 1, duration_ns))

    assert raised.value.reason_code == "range_past_duration"


# --- frames ---------------------------------------------------------------------------------------


def test_frame_detections_match_the_frames_own_artifact_uri():
    detect = detect_objects_result(detected_image(_FRAME_IMAGE, detection("person", 1)))

    result = fuse_chunk(_frame_bundle(detect_objects=detect))

    assert [d["detection_id"] for d in result["descriptor"]["detections"]] == ["det_0002"]
    assert "person" in result["fused_caption"]


def test_detections_of_another_image_fail_the_frame_bundle():
    """A bundle carries only its own image's entries, so its size never depends on how many images the
    detect_objects call covered."""
    elsewhere = artifact("frm_5s", 5_000_000_000)
    detect = detect_objects_result(
        detected_image(elsewhere, detection("car", 0)),
        detected_image(_FRAME_IMAGE, detection("person", 1)),
    )

    with pytest.raises(ValueError, match=r"detect_objects carries detections of other images.*frm_5s"):
        fuse_chunk(_frame_bundle(detect_objects=detect))


def test_a_crop_of_this_images_detection_is_kept_as_its_artifact():
    crop = artifact("crop_1", 10_000_000_000)
    found = {**detection("person", 0), "crop_artifact_id": "crop_1"}
    detect = detect_objects_result(detected_image(_FRAME_IMAGE, found), crops=(crop,))

    result = fuse_chunk(_frame_bundle(detect_objects=detect))

    assert {**crop, "kind": "crop"} in result["artifact_refs"]


def test_a_crop_no_detection_of_this_image_references_fails_the_bundle():
    found = {**detection("person", 0), "crop_artifact_id": "crop_1"}
    detect = detect_objects_result(
        detected_image(_FRAME_IMAGE, found),
        crops=(artifact("crop_1", 10_000_000_000), artifact("crop_9", 5_000_000_000)),
    )

    with pytest.raises(ValueError, match=r"crop artifacts no detection of this image references.*crop_9"):
        fuse_chunk(_frame_bundle(detect_objects=detect))


def test_a_frame_chunks_caption_and_detections_are_labelled_sections_not_one_blob():
    """A caption and a detection list describe two different kinds of observation, so each becomes
    its own labelled section."""
    bundle = frame_bundle(
        _FRAME,
        caption_of(_FRAME_IMAGE, "A man in a red jacket stands beside a parked van."),
        detect_objects_of(_FRAME_IMAGE, "person", "van"),
    )

    assert fuse_chunk(bundle)["fused_caption"] == (
        "Visible: A man in a red jacket stands beside a parked van.\nObjects: 1 person, 1 van."
    )


def test_detection_labels_are_counted_and_gated_by_a_confidence_floor(monkeypatch):
    monkeypatch.setattr(config, "DETECTION_CONFIDENCE_FLOOR", 0.5)
    detect = detect_objects_result(
        detected_image(
            _FRAME_IMAGE,
            detection("person", 0, 0.9),
            detection("person", 1, 0.6),
            detection("cat", 2, 0.2),
        )
    )

    assert fuse_chunk(frame_bundle(_FRAME, detect_objects=detect))["fused_caption"] == ("Objects: 2 person.")


def test_a_frame_with_no_caption_or_detection_text_is_skipped():
    detect = detect_objects_result(detected_image(_FRAME_IMAGE))

    with pytest.raises(FusionSkipped) as raised:
        fuse_chunk(frame_bundle(_FRAME, detect_objects=detect))

    assert raised.value.reason_code == "no_text"


def test_detect_objects_with_no_matching_image_is_a_value_error():
    detect = detect_objects_of(artifact("frm_5s", 5_000_000_000), "car")

    with pytest.raises(ValueError, match="no detection images match"):
        fuse_chunk(_frame_bundle(detect_objects=detect))


def test_a_region_observation_becomes_a_region_caption_after_the_whole_image_one():
    box = {"x_min": 0.1, "y_min": 0.2, "x_max": 0.4, "y_max": 0.6}
    bundle = _frame_bundle(
        frame_caption=caption_result(
            observation(_FRAME_IMAGE, "A red jacket with a zipper.", 0, region=box),
            observation(_FRAME_IMAGE, "A man in a red jacket stands beside a parked van.", 1),
        )
    )

    result = fuse_chunk(bundle)

    whole, region = result["descriptor"]["captions"]
    assert (whole["kind"], whole["region"]) == ("frame", None)
    assert (region["kind"], region["region"]) == ("region", box)
    assert result["fused_caption"] == (
        "Visible: A man in a red jacket stands beside a parked van. A red jacket with a zipper."
    )


def test_a_region_caption_identical_to_the_whole_image_one_is_fused_once():
    box = {"x_min": 0.1, "y_min": 0.2, "x_max": 0.4, "y_max": 0.6}
    text = "A man in a red jacket stands beside a parked van."
    bundle = _frame_bundle(
        frame_caption=caption_result(
            observation(_FRAME_IMAGE, text, 0),
            observation(_FRAME_IMAGE, text, 1, region=box),
            observation(_FRAME_IMAGE, text, 2, region=box),
        )
    )

    result = fuse_chunk(bundle)

    assert result["fused_caption"] == f"Visible: {text}"
    assert len(result["descriptor"]["captions"]) == 3  # every observation is still recorded


def test_every_caption_carries_the_lineage_of_the_call_that_produced_it():
    (record,) = fuse_chunk(_frame_bundle())["descriptor"]["captions"]

    assert record["lineage"]["model"] == "vlm-model"
    assert record["lineage"]["prompt_profile"] == "frame-caption-v1"
    assert record["tool_contract"] == "caption_image@0.1.0"


def test_a_caption_result_carrying_another_images_observation_fails_the_bundle():
    """One caption_image call describes a whole batch of frames; a bundle carries only the observations
    of its own frame, so its size never depends on the batch."""
    first, second = frame("frm_1s", 1_000_000_000), frame("frm_2s", 2_000_000_000)
    batch = caption_result(
        observation(first["artifact"], "A dog on a beach.", 0),
        observation(second["artifact"], "A cat on a sofa.", 1),
    )

    with pytest.raises(ValueError, match=r"frame_caption carries observations of other images.*frm_1s"):
        fuse_chunk(frame_bundle(second, batch))


def test_a_partial_caption_result_cut_to_this_frame_keeps_the_batch_status():
    described = frame("frm_2s", 2_000_000_000)
    batch = caption_result(
        failed_observation(frame("frm_1s", 1_000_000_000)["artifact"]),
        observation(described["artifact"], "A cat on a sofa.", 1),
    )
    own = {**batch, "data": {**batch["data"], "observations": batch["data"]["observations"][1:]}}
    assert own["status"] == "partial"

    assert fuse_chunk(frame_bundle(described, own))["fused_caption"] == "Visible: A cat on a sofa."


def _upstream_failure(bundle: dict) -> BundleRejected:
    with pytest.raises(BundleRejected) as raised:
        fuse_chunk(bundle)
    assert raised.value.reason_code == "upstream_failed"
    return raised.value


def test_a_frame_whose_own_caption_failed_upstream_fails_rather_than_being_skipped():
    """A skip tells the caller there is nothing to retry; this caption may succeed on a retry."""
    failure = _upstream_failure(frame_bundle(_FRAME, failed_own_caption(_FRAME_IMAGE)))

    assert "frame_caption failed upstream for image 'frm_10s'" in str(failure)
    assert "status 'error', error 'VLM_TIMEOUT', retryable True" in str(failure)


def test_a_frame_whose_caption_failed_is_not_indexed_from_its_detections_alone():
    """Indexing the objects would publish the moment as complete while its caption is unknown. A
    caller who accepts the moment without a caption sends the bundle without one."""
    detected = detect_objects_of(_FRAME_IMAGE, "car")

    _upstream_failure(frame_bundle(_FRAME, failed_own_caption(_FRAME_IMAGE), detected))
    assert fuse_chunk(frame_bundle(_FRAME, None, detected))["fused_caption"] == "Objects: 1 car."


def test_an_event_whose_thumbnail_caption_failed_upstream_fails():
    event = video_event("evt_10s", 10_000_000_000, 20_000_000_000)

    failure = _upstream_failure(event_bundle(event, failed_own_caption(event["thumbnail"])))

    assert "event_caption failed upstream" in str(failure)


def test_a_failed_region_beside_a_described_whole_image_still_fails_the_moment():
    """Part of the moment is unknown. The caller may resend only the entries that succeeded."""
    described = observation(_FRAME_IMAGE, "A man beside a van.", 0)

    _upstream_failure(frame_bundle(_FRAME, failed_own_caption(_FRAME_IMAGE, described)))
    succeeded = caption_result(described)
    fused = fuse_chunk(frame_bundle(_FRAME, succeeded))["fused_caption"]
    assert fused == "Visible: A man beside a van."


def test_a_failed_caption_with_no_thumbnail_to_describe_is_malformed_not_retryable():
    """No retry upstream can give a thumbnail-less event a caption, so this is the bundle's defect."""
    event = video_event("evt_10s", 10_000_000_000, 20_000_000_000, with_thumbnail=False)

    with pytest.raises(ValueError, match="no image artifact for it to describe") as raised:
        fuse_chunk(event_bundle(event, caption_error_result()))
    assert not isinstance(raised.value, BundleRejected)


@pytest.mark.parametrize(
    "caption",
    [failed_own_caption(_FRAME_IMAGE), caption_error_result()],
    ids=["own entry failed", "call failed"],
)
def test_a_malformed_detection_is_reported_before_a_failed_caption(caption):
    """Reported as upstream_failed, the caller would pay for a recaption only to learn on the resend
    that the bundle itself is wrong."""
    foreign = detect_objects_result(
        detected_image(_FRAME_IMAGE, detection("car")),
        detected_image(artifact("frm_99s", 99_000_000_000), detection("dog", 1)),
    )

    with pytest.raises(ValueError, match="detections of other images") as raised:
        fuse_chunk(frame_bundle(_FRAME, caption, foreign))
    assert not isinstance(raised.value, BundleRejected)


def test_a_failed_caption_and_a_failed_detection_together_fail_upstream():
    _upstream_failure(
        frame_bundle(_FRAME, failed_own_caption(_FRAME_IMAGE), detect_objects_error_result()),
    )


def test_a_non_retryable_failure_is_reported_over_a_retryable_one():
    """Repeating the call cannot succeed while any failure of the image is permanent."""
    caption = failed_own_caption(
        _FRAME_IMAGE,
        failed_observation(_FRAME_IMAGE, "UNSUPPORTED_MEDIA", retryable=False),
    )
    for observations in (caption["data"]["observations"], caption["data"]["observations"][::-1]):
        ordered = {**caption, "data": {**caption["data"], "observations": observations}}

        failure = _upstream_failure(frame_bundle(_FRAME, ordered))

        assert "error 'UNSUPPORTED_MEDIA', retryable False" in str(failure)


def test_a_failed_entry_without_its_error_is_malformed():
    caption = failed_own_caption(_FRAME_IMAGE)
    del caption["data"]["observations"][0]["error"]

    with pytest.raises(ValueError, match="observations.0") as raised:
        fuse_chunk(frame_bundle(_FRAME, caption))
    assert not isinstance(raised.value, BundleRejected)


def test_an_upstream_error_without_retryable_is_malformed():
    caption = caption_error_result()
    del caption["error"]["retryable"]

    with pytest.raises(ValueError, match="frame_caption.error.retryable") as raised:
        fuse_chunk(_frame_bundle(frame_caption=caption))
    assert not isinstance(raised.value, BundleRejected)


def test_a_moment_past_the_duration_is_refused_before_its_failed_caption_is_reported():
    """Recaptioning cannot help a moment that will be refused for its range."""
    sampled = frame("frm_late", 20_000_000_000)
    bundle = frame_bundle(
        sampled,
        failed_own_caption(sampled["artifact"]),
        source_block=source(duration_ns=9_000_000_000),
    )

    with pytest.raises(BundleRejected) as raised:
        fuse_chunk(bundle)
    assert raised.value.reason_code == "range_past_duration"


def test_another_images_failed_entry_is_still_a_malformed_bundle():
    batch = caption_result(
        failed_observation(artifact("frm_other", 99_000_000_000)),
        observation(_FRAME_IMAGE, "A test scene", 1),
    )

    with pytest.raises(ValueError, match="carries observations of other images") as raised:
        fuse_chunk(frame_bundle(_FRAME, batch))
    assert not isinstance(raised.value, BundleRejected)


@pytest.mark.parametrize(
    ("status", "named"),
    [
        ("error", "error 'VLM_UNAVAILABLE', retryable True"),
        ("cancelled", "error None, retryable True"),
    ],
)
def test_a_caption_call_without_data_failed_upstream_naming_its_status(status, named):
    """A call that described nothing carries null data; indexing the frame as if it had never been
    captioned would hide that the caption is unknown, not empty."""
    bundle = _frame_bundle(frame_caption=caption_error_result("VLM_UNAVAILABLE", status))

    failure = _upstream_failure(bundle)

    assert f"frame_caption carries no data (status '{status}', {named})" in str(failure)


def test_a_list_valued_caption_data_is_a_value_error():
    caption = {**caption_of(_FRAME_IMAGE, "x"), "data": [{"description": "x"}]}

    with pytest.raises(ValueError, match="frame_caption.data"):
        fuse_chunk(_frame_bundle(frame_caption=caption))


def test_a_caption_result_with_no_observation_of_this_frame_is_rejected():
    caption = caption_of(artifact("frm_99s", 99_000_000_000), "Somewhere else.")

    with pytest.raises(ValueError, match="no observation of this moment's image 'frm_10s'"):
        fuse_chunk(_frame_bundle(frame_caption=caption))


@pytest.mark.parametrize("observations", [{"not": "a list"}, ["not an object"], [{"status": "ok"}]])
def test_a_malformed_observation_list_is_a_value_error(observations):
    bundle = _frame_bundle()
    bundle["frame_caption"]["data"]["observations"] = observations

    with pytest.raises(ValueError, match="frame_caption"):
        fuse_chunk(bundle)


def test_a_described_observation_with_no_description_is_a_value_error():
    bundle = _frame_bundle()
    bundle["frame_caption"]["data"]["observations"][0]["description"] = None

    with pytest.raises(ValueError, match="succeeded but carries no description"):
        fuse_chunk(bundle)


def test_an_observation_with_an_unknown_status_is_a_value_error():
    bundle = _frame_bundle()
    bundle["frame_caption"]["data"]["observations"][0]["status"] = "pending"

    with pytest.raises(ValueError, match="observations.0.status: Input should be 'ok' or 'error'"):
        fuse_chunk(bundle)


@pytest.mark.parametrize("status", ["error", "cancelled"])
@pytest.mark.parametrize("bundle_of", [_frame_bundle, _event_bundle], ids=["frame", "event"])
def test_a_detector_result_without_data_failed_upstream_naming_its_status(bundle_of, status):
    code = "'ANALYSIS_PROFILE_UNSUPPORTED'" if status == "error" else None
    failure = _upstream_failure({**bundle_of(), "detect_objects": detect_objects_error_result(status)})

    assert f"status '{status}', error {code}, retryable False" in str(failure)


def test_a_detector_result_whose_data_is_not_an_object_is_a_value_error():
    detect = {**detect_objects_of(_FRAME_IMAGE, "car"), "data": ["not", "an", "object"]}

    with pytest.raises(ValueError, match="detect_objects.data"):
        fuse_chunk(_frame_bundle(detect_objects=detect))


# --- events ---------------------------------------------------------------------------------------


def test_event_detections_match_the_thumbnail_by_uri_not_by_time():
    """Upstream detection images carry no artifact id, so the thumbnail's URI is what identifies the
    image an event's detections were run on. A frame inside the event's span is a different image."""
    event = video_event("evt_10s", 10_000_000_000, 20_000_000_000)
    inside_the_span = artifact("frm_12s", 12_000_000_000)
    own = detect_objects_result(detected_image(event["thumbnail"], detection("person", 1)))
    both = detect_objects_result(
        detected_image(inside_the_span, detection("car", 0)),
        detected_image(event["thumbnail"], detection("person", 1)),
    )

    result = fuse_chunk(event_bundle(event, detect_objects=own))

    assert [d["detection_id"] for d in result["descriptor"]["detections"]] == ["det_0002"]
    assert "person" in result["fused_caption"]
    with pytest.raises(ValueError, match=r"detect_objects carries detections of other images.*frm_12s"):
        fuse_chunk(event_bundle(event, detect_objects=both))


def test_an_event_caption_carrying_another_images_observation_fails_the_bundle():
    event = video_event("evt_10s", 10_000_000_000, 20_000_000_000)
    caption = caption_result(
        observation(artifact("frm_12s", 12_000_000_000), "A car.", 0),
        observation(event["thumbnail"], "A cut.", 1),
    )

    with pytest.raises(ValueError, match=r"event_caption carries observations of other images.*frm_12s"):
        fuse_chunk(event_bundle(event, caption))


def test_event_detections_of_another_image_only_are_rejected():
    event = video_event("evt_10s", 10_000_000_000, 20_000_000_000)
    detect = detect_objects_of(artifact("frm_12s", 12_000_000_000), "car")

    with pytest.raises(ValueError, match="no detection images match"):
        fuse_chunk(event_bundle(event, detect_objects=detect))


def test_detections_on_an_event_without_a_thumbnail_are_rejected():
    event = video_event("evt_10s", 10_000_000_000, 20_000_000_000, with_thumbnail=False)
    detect = detect_objects_of(artifact("frm_10s", 10_000_000_000), "car")

    with pytest.raises(ValueError, match="detect_objects given, but this event has no thumbnail"):
        fuse_chunk(event_bundle(event, detect_objects=detect))


def test_an_event_caption_is_matched_on_the_events_thumbnail():
    result = fuse_chunk(_event_bundle("evt_10s", 10_000_000_000, 12_000_000_000))

    (record,) = result["descriptor"]["captions"]
    assert (record["kind"], record["description"]) == ("event", "Event evt_10s.")
    assert result["fused_caption"].endswith("Event evt_10s.")


def test_an_event_caption_without_a_thumbnail_to_describe_is_rejected():
    event = video_event("evt_10s", 10_000_000_000, 12_000_000_000, with_thumbnail=False)
    caption = caption_of(artifact("frm_10s", 10_000_000_000), "A frame.")

    with pytest.raises(ValueError, match="event_caption given, but this moment has no image"):
        fuse_chunk(event_bundle(event, caption))


def test_an_event_chunk_reads_execution_and_profile_from_the_bundle_not_the_event():
    """execution and profile are result-level fields of detect_video_events, attached at the bundle's
    own top level."""
    bundle = _event_bundle()

    result = fuse_chunk(bundle)

    assert result["descriptor"]["event_execution"] == bundle["execution"]
    assert result["descriptor"]["profile"] == bundle["profile"]


def test_an_event_moment_never_invents_clip_fields():
    result = fuse_chunk(_event_bundle())

    for key in ("clip_requested_range", "clip_actual_range", "clip_start_drift_ns"):
        assert key not in result["descriptor"]
    assert not any(ref["kind"] == "clip" for ref in result["artifact_refs"])


@pytest.mark.parametrize("end_ns", [10_000_000_000, 5_000_000_000], ids=["empty", "negative"])
def test_an_event_with_an_empty_or_negative_span_is_malformed(end_ns):
    bundle = _event_bundle()
    bundle["event"]["source_range"]["end_ns"] = end_ns

    with pytest.raises(ValueError, match="end_ns must be greater than start_ns"):
        fuse_chunk(bundle)


# --- transcript segments --------------------------------------------------------------------------


def test_a_transcript_segment_bundle_becomes_its_own_chunk():
    result = fuse_chunk(segment_bundle(_segment(text="there's a fire on the third floor")))

    assert result["start_ns"] == 9_000_000_000
    assert result["end_ns"] == 11_000_000_000
    assert result["fused_caption"] == "there's a fire on the third floor"
    assert result["artifact_refs"] == [{**audio_artifact("aud_1"), "kind": "audio"}]


def test_a_segment_records_the_transcription_that_produced_it():
    execution = transcription_execution(model_revision=None)

    result = fuse_chunk(segment_bundle(_segment(), transcription=execution))

    assert result["descriptor"]["transcription"] == {
        "tool_contract": "transcribe_audio@0.1.0",
        "model": "openai/whisper-small",
        "model_revision": None,
    }
    assert result["reproducibility"] == "model_bound"


def test_a_segment_without_its_audio_artifact_is_malformed():
    bundle = segment_bundle(_segment())
    del bundle["audio_artifact"]

    with pytest.raises(ValueError, match="audio_artifact: Field required"):
        fuse_chunk(bundle)


def test_a_segment_citing_another_audio_artifact_than_the_one_attached_is_rejected():
    bundle = segment_bundle(_segment(audio_id="aud_cited"), audio=audio_artifact("aud_attached"))

    with pytest.raises(ValueError, match="'aud_cited'.*'aud_attached'"):
        fuse_chunk(bundle)


def test_a_segment_with_only_an_artifact_time_range_is_malformed():
    """The artifact-time transcript shape cannot be placed on the source timeline."""
    segment = _segment()
    segment["evidence"] = {
        "artifact_id": "aud_1",
        "artifact_range": {"time_domain": "artifact", "start_ns": 0, "end_ns": 2_000_000_000},
    }

    with pytest.raises(ValueError, match="evidence.source_range: Field required"):
        fuse_chunk(segment_bundle(segment, audio=audio_artifact("aud_1")))


def test_the_content_id_of_every_kind_comes_from_its_source_block():
    moments = [
        fuse_chunk(_frame_bundle()),
        fuse_chunk(_event_bundle()),
        fuse_chunk(segment_bundle(_segment())),
    ]

    assert {moment["content_id"] for moment in moments} == {SOURCE_ID}
