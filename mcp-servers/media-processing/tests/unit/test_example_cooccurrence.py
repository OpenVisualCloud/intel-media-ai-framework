# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What the example analysis profile decides, and what it refuses to be built from.

The example exists to be copied, so these are the claims a copy must keep true. All of it is pure —
no cache, no container, no video — which is the point of `from_resolved` being separate from
`from_cache`: the binding rules are provable here, and only the hashing needs a model.

Copy this file's shape alongside the package itself. The two claims worth keeping whatever your
reducer decides are the last two: that a profile's model facts come from its committed document
rather than from literals, and that a label the detector never emits is refused at startup.
"""

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

from pathlib import Path

import pytest

from examples.cooccurrence.__main__ import (
    DETECTION_PROFILE,
    LABELS,
    configured_detector,
    configured_rule,
)
from examples.cooccurrence.profile import (
    MODEL_PROFILE_ID,
    MODEL_PROFILE_VERSION,
    PROFILE_ID,
    CooccurrenceProfile,
    CooccurrenceProfileError,
)
from examples.cooccurrence.reducer import EVENT_TYPE, CooccurrenceRule, reduce_cooccurrences
from media_mcp.configuration import ConfigurationError
from media_mcp.pipelines.events import Observation, ObservedFrame
from media_mcp.pipelines.models import ModelProfile, ResolvedModelProfile, profiles_directory

FRAME_INTERVAL_NS = 200_000_000  # 5 fps, the profile's analysis rate


def _rule(**overrides) -> CooccurrenceRule:
    return CooccurrenceRule.over("person", "bicycle", **overrides)


def _frame(index: int, *observations: Observation) -> ObservedFrame:
    return ObservedFrame(source_pts_ns=index * FRAME_INTERVAL_NS, observations=observations)


def _seen(label: str, confidence: float) -> Observation:
    """One box. Geometry is irrelevant to this reducer, which decides on presence alone."""
    return Observation(label=label, confidence=confidence, x=100.0, y=100.0, w=20.0, h=20.0)


def _resolved(*, model_proc_path: Path | None = None, profile_id: str | None = None) -> ResolvedModelProfile:
    """The committed `coco-detection-v1` document, as an already-verified resolution.

    Read from package data rather than hand-built, so the label list and the threshold this test
    asserts against are the ones the runtime would actually load. A literal copy here would keep
    passing after the committed document changed, which is the failure it exists to catch.
    """
    manifest = ModelProfile.model_validate_json(
        (profiles_directory() / f"{MODEL_PROFILE_ID}.json").read_text(encoding="utf-8")
    )
    if profile_id is not None:
        manifest = manifest.model_copy(update={"profile_id": profile_id})
    files = {specification.role: specification for specification in manifest.files}
    return ResolvedModelProfile(
        manifest=manifest,
        network_path=Path("/models") / files["network"].path,
        model_proc_path=model_proc_path,
        network_sha256=files["network"].sha256,
        weights_sha256=files["weights"].sha256,
        model_proc_sha256=None,
    )


def test_both_labels_in_one_frame_report_one_event() -> None:
    frames = (
        _frame(0, _seen("person", 0.9)),
        _frame(1, _seen("person", 0.9), _seen("bicycle", 0.7)),
    )

    events = reduce_cooccurrences(frames, _rule())

    assert [event.event_type for event in events] == [EVENT_TYPE]
    assert events[0].source_pts_ns == FRAME_INTERVAL_NS
    # The weaker of the two, not a mean: the pair is only as well evidenced as its worse half.
    assert events[0].confidence == 0.7


def test_one_label_alone_reports_nothing() -> None:
    """An empty result is a real answer, and this is the case that produces it legitimately."""
    frames = tuple(_frame(index, _seen("person", 0.99)) for index in range(10))

    assert reduce_cooccurrences(frames, _rule()) == ()


def test_an_observation_below_the_rules_floor_does_not_support_an_event() -> None:
    """The rule's floor is its own, above whatever the detector already reported."""
    frames = (_frame(0, _seen("person", 0.9), _seen("bicycle", 0.4)),)

    assert reduce_cooccurrences(frames, _rule(min_confidence=0.5)) == ()
    assert len(reduce_cooccurrences(frames, _rule(min_confidence=0.3))) == 1


def test_the_debounce_collapses_a_pair_that_stays_in_frame() -> None:
    """Ten frames of one situation are one event, not ten.

    The boundary is asserted from both sides because a `<=` here would drop the event that fires
    exactly one debounce later, and nothing else in the suite would notice.
    """
    frames = tuple(_frame(index, _seen("person", 0.9), _seen("bicycle", 0.8)) for index in range(11))

    events = reduce_cooccurrences(frames, _rule(debounce_seconds=2.0))

    # Frame 0 fires; frames 1-9 fall inside the two seconds; frame 10 sits exactly on it and fires.
    assert [event.source_pts_ns for event in events] == [0, 10 * FRAME_INTERVAL_NS]


def test_the_profile_takes_its_model_facts_from_the_committed_document() -> None:
    profile = CooccurrenceProfile.from_resolved(_resolved(), _rule())

    assert profile.labels == ("person", "bicycle")
    assert profile.threshold == _resolved().manifest.inference.threshold
    assert profile.analysis_fps == 5
    # Null, because this model's post-processing is embedded in its own metadata. The adapter sets no
    # `model-proc` property at all in that case, which is the correct setup rather than a gap.
    assert profile.model_proc_path is None
    assert profile.thumbnails_required is True


def test_the_profile_refuses_a_label_its_detector_never_emits() -> None:
    """The startup refusal that replaces a silent empty result.

    Without it this profile would analyse every frame, discard every observation because no label
    matched, and report `status: "ok"` with no events — indistinguishable from a video in which
    nothing happened. The message names the runtime's own spelling, because that is the actual trap:
    a COCO detector emits `sports_ball`, not `sports ball`.
    """
    with pytest.raises(CooccurrenceProfileError) as refused:
        CooccurrenceProfile.from_resolved(_resolved(), _rule().__class__.over("person", "unicorn"))

    assert "unicorn" in str(refused.value)
    assert MODEL_PROFILE_ID in str(refused.value)


def test_the_configured_labels_must_name_exactly_two_classes() -> None:
    """One or three is an operator error, because the reducer decides over a pair.

    Accepting three and ignoring the third would report events that do not mean what the
    configuration says, which is worse than refusing to start.
    """
    assert configured_rule({LABELS: "car,truck"}) == CooccurrenceRule.over("car", "truck")
    assert configured_rule({LABELS: " person , bicycle "}) == CooccurrenceRule.over("person", "bicycle")

    for rejected in ("person", "person,bicycle,car", "person,"):
        with pytest.raises(ConfigurationError):
            configured_rule({LABELS: rejected})


def test_the_same_class_named_twice_is_refused() -> None:
    """It would report presence while claiming to report a pair.

    Well-formed events that do not mean what the configuration says are worse than a refusal, because
    nothing downstream can tell the difference.
    """
    with pytest.raises(ConfigurationError, match="twice"):
        configured_rule({LABELS: "car,car"})


def test_an_unset_or_empty_label_variable_takes_the_default_pair() -> None:
    """Set-but-empty reads as unset, the way every other variable in this repository treats it."""
    assert configured_rule({}) == CooccurrenceRule.over("person", "bicycle")
    assert configured_rule({LABELS: ""}) == CooccurrenceRule.over("person", "bicycle")


def test_the_default_detector_keeps_the_analysis_profile_identifier_callers_already_use() -> None:
    profile = CooccurrenceProfile.from_resolved(_resolved(), _rule())

    assert (profile.profile_id, profile.profile_version) == (PROFILE_ID, 1)


def test_another_detector_flows_into_the_analysis_profile_identifier() -> None:
    """Event lineage carries no model identity, so the analysis identifier has to name the detector.

    Without this, the same `example-cooccurrence@1` would mean two different models' events.
    """
    detector = "operator.tiny-0123456789abcdef"

    profile = CooccurrenceProfile.from_resolved(_resolved(profile_id=detector), _rule())

    assert profile.profile_id == f"{PROFILE_ID}+{detector}@1"


def test_the_configured_detector_defaults_to_the_committed_one() -> None:
    assert configured_detector({}) == (MODEL_PROFILE_ID, MODEL_PROFILE_VERSION)
    assert configured_detector({DETECTION_PROFILE: ""}) == (MODEL_PROFILE_ID, MODEL_PROFILE_VERSION)
    assert configured_detector({DETECTION_PROFILE: "operator.tiny-0123456789abcdef@1"}) == (
        "operator.tiny-0123456789abcdef",
        1,
    )


@pytest.mark.parametrize("value", ["coco-detection-v1", "coco-detection-v1@", "@1", "coco-detection-v1@0", "a@b"])
def test_a_configured_detector_without_an_identifier_and_a_version_is_refused(value: str) -> None:
    with pytest.raises(ConfigurationError, match=DETECTION_PROFILE):
        configured_detector({DETECTION_PROFILE: value})
