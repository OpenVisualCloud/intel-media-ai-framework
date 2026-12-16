# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The event-analysis port: what an installed profile is, and what an analyzer returns.

The tool is generic and the profile is not. `media_mcp` owns this boundary, the pipeline, and the
result contract; a profile package owns its model configuration and its reducer. That split is what
keeps the tool's contract stable while profiles come and go.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from media_mcp.pipelines.operation import MediaOperationCancelled


class VideoEventAnalysisCancelled(MediaOperationCancelled):
    message = "Video event analysis was cancelled."


class VideoEventAnalysisError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        bus_outcome: str | None = None,
        pipeline_final_state: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.bus_outcome = bus_outcome
        self.pipeline_final_state = pipeline_final_state


@dataclass(frozen=True)
class Observation:
    """One detected box in pixel centre-form, in the analysed frame's own coordinate space."""

    label: str
    confidence: float
    x: float
    y: float
    w: float
    h: float


@dataclass(frozen=True)
class ObservedFrame:
    source_pts_ns: int
    observations: tuple[Observation, ...]


@dataclass(frozen=True)
class DetectedEvent:
    """What a profile's reducer decides. The tool turns this into the public `VideoEvent`."""

    event_type: str
    source_pts_ns: int
    #: **Must be within `[0, 1]`.** The public `VideoEvent.confidence` is bounded by its contract and
    #: this is not, so a reducer returning a raw or summed score satisfies this dataclass and fails
    #: validation later — after the service has already published one thumbnail per event, because
    #: publication runs before the public event is built. Nothing here enforces the bound today; a
    #: reducer that cannot guarantee it must normalise before returning.
    confidence: float


@dataclass(frozen=True)
class EventAnalysis:
    frames: tuple[ObservedFrame, ...]
    bus_outcome: str
    pipeline_final_state: str


class AnalysisProfile(Protocol):
    """An installed, immutable profile: what to run, what to look for, and how to reduce it.

    Two of these fields exist because leaving them out of the port produced a silent wrong answer
    rather than a failure, so read what each one is for before defaulting it.
    """

    profile_id: str
    profile_version: int
    reducer_id: str
    event_taxonomy: str
    event_taxonomy_version: int
    analysis_fps: int
    analysis_width: int
    analysis_height: int
    threshold: float
    #: The detection labels this profile's reducer reasons about. The adapter discards every
    #: observation whose label is not here, so **a profile that declares the wrong vocabulary
    #: reports no events and no error** — the analysis runs, the model detects, and the filter
    #: throws all of it away. That is indistinguishable from a source in which nothing happened,
    #: which is why this travels with the profile that owns the reducer instead of being a default
    #: on the analyzer: an analyzer default is right for exactly one profile and silently wrong for
    #: every other, and it was `("ball", "rim")` here until 2026-09-01.
    #:
    #: Spell each label the way the runtime spells it, not the way the upstream label set does:
    #: DL Streamer splits a network's embedded label string on spaces, so a COCO detector emits
    #: `sports_ball` and `traffic_light`. The model profile's `fingerprint.labels` records the
    #: runtime's own spelling in the runtime's own order, and is the list to copy from.
    labels: tuple[str, ...]
    network_path: Path
    #: Null where the network's own embedded metadata carries the post-processing, which is the
    #: normal case for an exported detector. Passing a model-proc anyway can *suppress* that
    #: metadata, so this is optional because more configuration is sometimes the defect rather than
    #: because a profile may be careless — and a network with a dynamic input shape is refused
    #: outright by the inference element once a model-proc declares a resize.
    model_proc_path: Path | None
    thumbnails_required: bool

    def reduce(self, frames: tuple[ObservedFrame, ...]) -> tuple[DetectedEvent, ...]: ...


class VideoEventAnalyzer(Protocol):
    async def analyze(
        self,
        source_path: Path,
        profile: AnalysisProfile,
        start_ns: int,
        end_ns: int,
        timeout_seconds: float,
    ) -> EventAnalysis: ...

    async def capture_frame(
        self,
        source_path: Path,
        profile: AnalysisProfile,
        source_pts_ns: int,
        timeout_seconds: float,
    ) -> bytes:
        """Return a JPEG of the source frame at `source_pts_ns`, for a profile wanting thumbnails.

        The frame is not annotated. Drawing the detections on it would need `gvawatermark`, which is
        a debugging aid rather than an admitted tool output and which stalls the capture graph's
        state change in the pinned runtime — so a thumbnail costs a decode, not a second model load.
        """
        ...
