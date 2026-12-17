# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # the profile mirrors the AnalysisProfile protocol it implements, field for field
"""The `example-cooccurrence` analysis profile, as the generic tool consumes it.

`detect_video_events` knows nothing about co-occurrence; this is where a verified model and the frozen
reducer meet its port. Two properties are worth copying into whatever you write next, because both are
what makes a profile trustworthy rather than merely present:

- **Verification finishes before the profile exists.** `from_cache` resolves through the repository's
  own `ModelProfileResolver`, which applies path policy and hashes every recorded file. A tampered or
  missing model is refused at startup, with no pipeline to report and no tool advertised, rather than
  surfacing as a failed call later.
- **Nothing about the model is invented here.** The threshold and the label vocabulary are read from
  the committed model profile document, and the labels the rule names are *checked against* it. A
  profile that declared a label its detector never emits would analyse the whole range, discard every
  observation, and report an empty event list with `status: "ok"` — the exact silent failure that
  moved `labels` onto `AnalysisProfile`, so this profile refuses it at startup instead.

It uses `coco-detection-v1` by default because that profile already travels, is installed by
`make prepare-models MODELS=ultralytics`, and carries its post-processing in the network's own metadata — which is why
`model_proc_path` is `None` here and why that field is optional at all. Any other installed detection
profile, an operator's included, can take its place; the analysis identifier then names it, because
event lineage records no model identity of its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import anyio

from examples.cooccurrence.reducer import CooccurrenceRule, reduce_cooccurrences
from media_mcp.pipelines.events import DetectedEvent, ObservedFrame
from media_mcp.pipelines.models import (
    OPERATOR_PREFIX,
    InstalledProfiles,
    ModelProfileError,
    ResolvedModelProfile,
)

PROFILE_ID = "example-cooccurrence"
PROFILE_VERSION = 1
REDUCER_ID = "example-cooccurrence-reducer-v1"
EVENT_TAXONOMY = "example"
EVENT_TAXONOMY_VERSION = 1

#: The model this example runs on by default, by identity *and* version, because that pair is what a
#: model profile's identity is: a re-cut profile under the same identifier is a new version rather than
#: a silent substitution, and a profile pinning only the name would accept either.
MODEL_PROFILE_ID = "coco-detection-v1"
MODEL_PROFILE_VERSION = 1

#: The geometry every frame is scaled to before inference, and the rate it is sampled at. Both are the
#: profile's to choose and neither is the source's: 16:9 so a typical source is not distorted on the way
#: in, and 5 fps because presence in a frame needs nothing finer. A profile whose reducer measures
#: motion needs a much higher rate, and pays for it linearly.
ANALYSIS_FPS = 5
ANALYSIS_WIDTH = 1280
ANALYSIS_HEIGHT = 720


class CooccurrenceProfileError(ValueError):
    """A profile that cannot be built from what the operator configured."""


def analysis_profile_id(detector_id: str, detector_version: int) -> str:
    """The analysis identifier for this reducer over one detector.

    The default detector keeps the plain identifier callers already request. Any other one is named in
    it, because an event's lineage records the reducer and no model: two detectors under one analysis
    identifier would be two different sets of events that no caller could tell apart.
    """
    if (detector_id, detector_version) == (MODEL_PROFILE_ID, MODEL_PROFILE_VERSION):
        return PROFILE_ID
    return f"{PROFILE_ID}+{detector_id}@{detector_version}"


@dataclass(frozen=True)
class CooccurrenceProfile:
    """An installed, immutable profile. Construct it with `from_cache`, which verifies its bytes."""

    profile_id: str
    profile_version: int
    reducer_id: str
    event_taxonomy: str
    event_taxonomy_version: int
    analysis_fps: int
    analysis_width: int
    analysis_height: int
    threshold: float
    labels: tuple[str, ...]
    network_path: Path
    #: Null for this model, whose post-processing is embedded in its own metadata. Passing a model-proc
    #: here would suppress that metadata and, because the network's input shape is dynamic, would also
    #: be refused outright by the inference element.
    model_proc_path: Path | None
    thumbnails_required: bool
    rule: CooccurrenceRule

    @classmethod
    def from_cache(
        cls,
        cache_root: Path,
        rule: CooccurrenceRule,
        *,
        detector: tuple[str, int] = (MODEL_PROFILE_ID, MODEL_PROFILE_VERSION),
        operator_root: Path | None = None,
    ) -> "CooccurrenceProfile":
        """Verify the detector in `cache_root` and bind it to `rule`.

        Called from a composition root before any event loop exists, so the async resolver runs under
        `anyio.run` here. That is a startup cost paid once — a hash of every recorded file — and it is
        what makes an absent or altered model a refusal to start rather than a failing tool call.
        `operator_root` is the server's own operator profile root, so an operator detector is found
        the same way `detect_objects` finds it.
        """
        detector_id, detector_version = detector
        try:
            installed = InstalledProfiles.discover(cache_root, operator_root)
        except ModelProfileError as error:
            raise CooccurrenceProfileError(f"model profile discovery failed: {error}") from error
        resolver = installed.resolvers_for_role("object_detection").get(detector)
        if resolver is None:
            raise CooccurrenceProfileError(
                f"{detector_id} version {detector_version} is not installed: "
                f"{_installation_hint(detector_id, cache_root)}"
            )
        try:
            resolved = anyio.run(lambda: resolver.resolve(detector_id, profile_version=detector_version))
        except ModelProfileError as error:
            raise CooccurrenceProfileError(f"{detector_id} did not verify against its document: {error}") from error
        return cls.from_resolved(resolved, rule)

    @classmethod
    def from_resolved(cls, resolved: ResolvedModelProfile, rule: CooccurrenceRule) -> "CooccurrenceProfile":
        """Bind an already-verified model to `rule`, or refuse the pair.

        Separate from `from_cache` because it is the whole decision and none of the I/O, so every rule
        it enforces is provable without a model cache. That split is worth keeping in your own profile.
        """
        detector = resolved.manifest
        declared = tuple(detector.fingerprint.labels)
        labels = (rule.first_label, rule.second_label)
        unknown = [label for label in labels if label not in declared]
        if unknown:
            raise CooccurrenceProfileError(
                f"{detector.profile_id} never emits {unknown}, so this rule could only ever report no "
                f"events. Spell each label as the runtime does — it emits {len(declared)} of them, "
                f"beginning {declared[:4]} — rather than as the upstream label set does"
            )
        return cls(
            profile_id=analysis_profile_id(detector.profile_id, detector.profile_version),
            profile_version=PROFILE_VERSION,
            reducer_id=REDUCER_ID,
            event_taxonomy=EVENT_TAXONOMY,
            event_taxonomy_version=EVENT_TAXONOMY_VERSION,
            analysis_fps=ANALYSIS_FPS,
            analysis_width=ANALYSIS_WIDTH,
            analysis_height=ANALYSIS_HEIGHT,
            # The model's own floor, from its committed document, rather than a number chosen here.
            # The rule applies its own on top, so this stays the model's statement about itself.
            threshold=cast(float, resolved.manifest.inference.threshold),  # a detector's document always records one
            labels=labels,
            network_path=resolved.network_path,
            model_proc_path=resolved.model_proc_path,
            thumbnails_required=True,
            rule=rule,
        )

    def reduce(self, frames: tuple[ObservedFrame, ...]) -> tuple[DetectedEvent, ...]:
        """Co-occurrences of the two configured labels. Never a claim that either meant anything."""
        return reduce_cooccurrences(frames, self.rule)


def _installation_hint(detector_id: str, cache_root: Path) -> str:
    """Where the missing detector comes from: `prepare-models` for a committed one, never for an operator's."""
    if detector_id.startswith(OPERATOR_PREFIX):
        return (
            "no document for it was found in the operator profile root; write it with "
            "`make describe-model` and set MEDIA_MCP_OPERATOR_PROFILE_ROOT"
        )
    return f"run `make prepare-models` and mount {cache_root}"
