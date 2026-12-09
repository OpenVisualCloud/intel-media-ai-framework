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


def test_unknown_preset_is_refused_naming_the_choices():
    with pytest.raises(ValueError, match="frames-captioned"):
        plans.resolve("everything")


def test_a_plan_object_is_validated():
    resolved = plans.resolve({"transcript": {"language": "en"}})
    assert resolved.transcript is not None
    assert resolved.transcript.language == "en"
    assert resolved.frames is None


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


def test_the_floors_hold_a_longest_source_to_a_bounded_job():
    longest = limits.MAX_SOURCE_DURATION_NS
    assert -(-longest // limits.MIN_FRAME_INTERVAL_NS) <= 27_000
    assert -(-longest // limits.MIN_KEYFRAME_WINDOW_NS) <= 900


def test_the_floors_themselves_are_accepted():
    Plan.model_validate({"frames": {"interval_ns": limits.MIN_FRAME_INTERVAL_NS}, "caption": {}})
    Plan.model_validate(
        {"frames": {"mode": "keyframe", "keyframe_window_ns": limits.MIN_KEYFRAME_WINDOW_NS}, "caption": {}}
    )


def test_a_range_cannot_end_past_the_longest_source():
    # A container that declares no duration leaves range.end_ns as the only bound on the windows.
    with pytest.raises(ValidationError, match="less than or equal to"):
        Plan.model_validate({"range": {"end_ns": limits.MAX_SOURCE_DURATION_NS + 1}, "transcript": {}})
    with pytest.raises(ValidationError, match="less than"):
        Plan.model_validate({"range": {"start_ns": limits.MAX_SOURCE_DURATION_NS}, "transcript": {}})
    Plan.model_validate({"range": {"end_ns": limits.MAX_SOURCE_DURATION_NS}, "transcript": {}})


def test_integer_plan_fields_are_upper_bounded():
    with pytest.raises(ValidationError):
        Plan.model_validate({"frames": {"interval_ns": limits.MAX_SOURCE_DURATION_NS + 1}, "caption": {}})
    with pytest.raises(ValidationError):
        Plan.model_validate(
            {"frames": {"mode": "keyframe", "keyframe_window_ns": limits.MAX_SOURCE_DURATION_NS + 1}, "caption": {}}
        )
    with pytest.raises(ValidationError):
        Plan.model_validate({"frames": {}, "detect": {"detection_profile_version": 2**31}})
