# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
from pydantic import ValidationError

from curation import limits
from curation import plan as plans
from curation.plan import CaptionPlan, FramesPlan, Plan, TranscriptPlan


@pytest.mark.parametrize("name", list(plans.PRESETS))
def test_every_preset_resolves_and_is_described(name):
    resolved = plans.resolve(name)
    assert isinstance(resolved, Plan)
    assert name in plans.PRESET_DESCRIPTIONS


def test_resolving_a_preset_returns_a_copy():
    first, original = plans.resolve("full"), plans.PRESETS["full"]
    assert first.frames is not None and original.frames is not None
    first.frames.interval_ns = 5
    assert original.frames.interval_ns == plans.DEFAULT_INTERVAL_NS


@pytest.mark.security
def test_unknown_preset_is_refused_naming_the_choices():
    with pytest.raises(ValueError, match="frames-captioned"):
        plans.resolve("everything")


def test_a_plan_object_is_validated():
    resolved = plans.resolve({"transcript": {"language": "en"}})
    assert resolved.transcript is not None
    assert resolved.transcript.language == "en"
    assert resolved.frames is None


@pytest.mark.security
@pytest.mark.parametrize(
    ("plan", "message"),
    [
        ({}, "at least one of frames or transcript"),
        ({"detect": {}, "transcript": {}}, "need frames"),
        ({"frames": {}, "caption": {"regions": True}}, "needs detect"),
        ({"frames": {}}, "carry no text"),
        ({"frames": {"mode": "interval", "interval_ns": None}, "caption": {}}, "interval_ns is required"),
        ({"frames": {"mode": "keyframe", "interval_ns": 2_000_000_000}, "caption": {}}, "refused"),
        ({"frames": {"keyframe_window_ns": 2_000_000_000}, "caption": {}}, "applies only"),
        ({"transcript": {"piece_duration_ns": 10_000_000_000, "overlap_ns": 6_000_000_000}}, "half"),
        ({"range": {"start_ns": 10, "end_ns": 10}, "transcript": {}}, "greater than"),
        ({"transcript": {}, "steps": []}, "Extra inputs"),
        (
            {
                "frames": {},
                "detect": {},
                "caption": {"regions": True, "max_regions_per_frame": 20, "images_per_call": 16},
            },
            "frame and its regions",
        ),
        ({"frames": {}, "detect": {"images_per_call": 33}}, "less than or equal to 32"),
        ({"frames": {}, "caption": {"images_per_call": 65}}, "less than or equal to 64"),
    ],
)
def test_invalid_plans_are_refused(plan, message):
    with pytest.raises(ValidationError, match=message):
        Plan.model_validate(plan)


def test_keyframe_mode_drops_the_default_interval_and_sets_a_window():
    frames = FramesPlan(mode="keyframe")
    assert frames.interval_ns is None
    assert frames.keyframe_window_ns == plans.DEFAULT_KEYFRAME_WINDOW_NS


def test_digest_is_stable_and_tracks_every_field():
    assert plans.resolve("full").digest() == plans.resolve("full").digest()
    changed = plans.resolve("full")
    changed.transcript = TranscriptPlan(language="en")
    assert changed.digest() != plans.resolve("full").digest()
    assert plans.resolve("full").digest().startswith("sha256:")


def test_round_trip_through_json_keeps_the_digest():
    original = Plan(frames=FramesPlan(mode="keyframe"), caption=CaptionPlan())
    restored = Plan.model_validate(original.model_dump(mode="json"))
    assert restored.digest() == original.digest()


def test_caption_images_per_call_defaults_to_the_upstream_maximum():
    assert plans.DEFAULT_CAPTION_IMAGES_PER_CALL == 64
    assert CaptionPlan().images_per_call == limits.MAX_CAPTION_IMAGES_PER_REQUEST


@pytest.mark.security
@pytest.mark.parametrize(
    "frames",
    [
        {"interval_ns": 1},
        {"interval_ns": limits.MIN_FRAME_INTERVAL_NS - 1},
        {"mode": "keyframe", "keyframe_window_ns": 1},
        {"mode": "keyframe", "keyframe_window_ns": limits.MIN_KEYFRAME_WINDOW_NS - 1},
    ],
)
def test_a_plan_that_would_create_unbounded_work_is_refused(frames):
    with pytest.raises(ValidationError, match="greater than or equal to"):
        Plan.model_validate({"frames": frames, "caption": {}})


@pytest.mark.security
def test_the_floors_hold_a_longest_source_to_a_bounded_job():
    longest = limits.MAX_SOURCE_DURATION_NS
    assert -(-longest // limits.MIN_FRAME_INTERVAL_NS) <= 27_000
    assert -(-longest // limits.MIN_KEYFRAME_WINDOW_NS) <= 900


@pytest.mark.security
def test_the_floors_themselves_are_accepted():
    Plan.model_validate({"frames": {"interval_ns": limits.MIN_FRAME_INTERVAL_NS}, "caption": {}})
    Plan.model_validate(
        {"frames": {"mode": "keyframe", "keyframe_window_ns": limits.MIN_KEYFRAME_WINDOW_NS}, "caption": {}}
    )


@pytest.mark.security
def test_a_range_cannot_end_past_the_longest_source():
    # A container that declares no duration leaves range.end_ns as the only bound on the windows.
    with pytest.raises(ValidationError, match="less than or equal to"):
        Plan.model_validate({"range": {"end_ns": limits.MAX_SOURCE_DURATION_NS + 1}, "transcript": {}})
    with pytest.raises(ValidationError, match="less than"):
        Plan.model_validate({"range": {"start_ns": limits.MAX_SOURCE_DURATION_NS}, "transcript": {}})
    Plan.model_validate({"range": {"end_ns": limits.MAX_SOURCE_DURATION_NS}, "transcript": {}})


@pytest.mark.security
def test_integer_plan_fields_are_upper_bounded():
    with pytest.raises(ValidationError):
        Plan.model_validate({"frames": {"interval_ns": limits.MAX_SOURCE_DURATION_NS + 1}, "caption": {}})
    with pytest.raises(ValidationError):
        Plan.model_validate(
            {"frames": {"mode": "keyframe", "keyframe_window_ns": limits.MAX_SOURCE_DURATION_NS + 1}, "caption": {}}
        )
    with pytest.raises(ValidationError):
        Plan.model_validate({"frames": {}, "detect": {"detection_profile_version": 2**31}})


def test_a_preset_runs_with_the_models_named_beside_it():
    plan = plans.with_models(
        plans.resolve("full"),
        vision_model="florence2-base",
        speech_model="whisper-small",
        embedding_model="BAAI/bge-m3",
    )
    assert plan.caption is not None and plan.caption.model_profile == "florence2-base"
    assert plan.transcript is not None and plan.transcript.model_profile == "whisper-small"
    assert plan.embedding_model == "BAAI/bge-m3"
    assert plans.PRESETS["full"].caption is not None and plans.PRESETS["full"].caption.model_profile is None


def test_naming_no_model_leaves_the_plan_as_it_was():
    plan = plans.resolve("full")
    assert plans.with_models(plan).digest() == plan.digest()


def test_the_chosen_models_are_part_of_the_job_s_identity():
    base = plans.resolve("full")
    digests = {
        base.digest(),
        plans.with_models(base, vision_model="florence2-base").digest(),
        plans.with_models(base, speech_model="whisper-small").digest(),
        plans.with_models(base, embedding_model="BAAI/bge-m3").digest(),
    }
    assert len(digests) == 4


def test_a_model_named_twice_must_be_the_same_one():
    plan = plans.resolve({"frames": {}, "caption": {"model_profile": "florence2-base"}})
    assert plans.with_models(plan, vision_model="florence2-base") == plan
    with pytest.raises(ValueError, match="vision_model and the plan's caption.model_profile"):
        plans.with_models(plan, vision_model="qwen3-vl-30b-a3b-instruct")
    with pytest.raises(ValueError, match="embedding_model"):
        plans.with_models(plans.resolve({"transcript": {}, "embedding_model": "a"}), embedding_model="b")


@pytest.mark.parametrize("preset", list(plans.PRESETS))
def test_one_choice_of_models_fits_every_preset(preset):
    base = plans.resolve(preset)
    plan = plans.with_models(base, vision_model="florence2-base", speech_model="whisper-small")

    assert (plan.caption is None) == (base.caption is None)
    assert (plan.transcript is None) == (base.transcript is None)
    assert plan.caption is None or plan.caption.model_profile == "florence2-base"
    assert plan.transcript is None or plan.transcript.model_profile == "whisper-small"


@pytest.mark.parametrize(
    ("preset", "models"),
    [
        ("transcript", {"vision_model": "florence2-base"}),
        ("frames-captioned", {"speech_model": "whisper-small"}),
        ("frames-full", {"speech_model": "whisper-small"}),
    ],
)
def test_a_model_for_a_step_the_plan_does_not_run_is_ignored(preset, models):
    base = plans.resolve(preset)
    plan = plans.with_models(base, **models)

    assert plan == base
    assert plan.digest() == base.digest()


def test_an_ignored_model_is_not_checked_against_the_plan():
    plan = plans.resolve({"transcript": {"model_profile": "whisper-small"}})
    assert plans.with_models(plan, vision_model="florence2-base", speech_model="whisper-small") == plan
    with pytest.raises(ValueError, match="speech_model and the plan's transcript.model_profile"):
        plans.with_models(plan, vision_model="florence2-base", speech_model="whisper-large-v3")


@pytest.mark.security
@pytest.mark.parametrize(
    "plan",
    [
        {"frames": {}, "caption": {"model_profile": "Florence2"}},
        {"frames": {}, "caption": {"model_profile": "http://host/model"}},
        {"frames": {}, "caption": {"model_profile": "a" * 65}},
        {"transcript": {"model_profile": ""}},
        {"transcript": {}, "embedding_model": ""},
        {"transcript": {}, "embedding_model": "a" * (limits.MAX_MODEL_ID_LENGTH + 1)},
        {"transcript": {}, "embedding_model": "BAAI/bge-m3\x00"},
    ],
)
def test_a_model_name_outside_the_upstream_rules_is_refused(plan):
    with pytest.raises(ValidationError):
        plans.resolve(plan)


@pytest.mark.security
def test_a_refused_merge_names_the_field_without_pydantic_s_text():
    plan = plans.resolve("frames-captioned")
    with pytest.raises(ValueError) as raised:
        plans.with_models(plan, vision_model="Not A Profile")
    assert "caption.model_profile" in str(raised.value)
    assert "validation error for" not in str(raised.value)
    assert "Not A Profile" not in str(raised.value)


NO_DETECTOR = frozenset({"probe_video", "sample_frames", "caption_image", "extract_audio", "transcribe_audio"})


@pytest.mark.parametrize("name", list(plans.PRESETS))
def test_a_plan_runs_as_given_when_detect_objects_is_offered_or_the_tools_are_unknown(name):
    preset = plans.PRESETS[name]
    assert plans.without_unavailable_steps(preset, NO_DETECTOR | {"detect_objects"}) == (preset, [])
    assert plans.without_unavailable_steps(preset, None) == (preset, [])


@pytest.mark.parametrize(
    ("name", "becomes"),
    [
        ("frames-full", plans.PRESETS["frames-captioned"]),
        ("full", Plan(frames=FramesPlan(), caption=CaptionPlan(), transcript=TranscriptPlan())),
        ("frames-captioned", plans.PRESETS["frames-captioned"]),
    ],
)
def test_without_detect_objects_frames_are_captioned_whole(name, becomes):
    plan, warnings = plans.without_unavailable_steps(plans.PRESETS[name], NO_DETECTOR)
    assert plan.digest() == becomes.digest()
    assert len(warnings) == (0 if name == "frames-captioned" else 1)
    assert all("object detection is unavailable" in warning for warning in warnings)


def test_without_detect_objects_a_plan_whose_frames_had_detection_only_is_refused():
    plan = Plan(frames=FramesPlan(), detect=plans.DetectPlan(), transcript=TranscriptPlan())
    with pytest.raises(ValueError, match="cannot run without it: frames alone carry no text"):
        plans.without_unavailable_steps(plan, NO_DETECTOR)
