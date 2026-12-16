# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The tracking port: what `track_objects` hands its analyzer, and what the analyzer returns.

The analyzer decodes one bounded range and returns, per analysed frame, the people the detector found
with their keypoints, re-ID vector and — on colour frames — torso colour, plus the camera motion from
the frame before. **Association is not the analyzer's**: the service runs the tracker over these
frames, so the identity policy is proved in the unit and protocol layers without a pipeline.

Everything here is in pixels of the analysed frame, as the tracker needs (`tracker.py` explains why
normalized coordinates would track differently). The service normalizes when it builds the result.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from media_mcp.pipelines.operation import MediaOperationCancelled, MediaOperationError

if TYPE_CHECKING:
    # Annotations only: the configuration boundary imports this module for the interval bounds,
    # and must not load OpenCV and numpy to read two integers.
    import numpy as np

    from media_mcp.pipelines.appearance import TorsoColour

#: The densest frame instants an analysis admits: one frame period at exactly 30 frames a second,
#: rounded down to whole nanoseconds. Rounded down because a 30 frames/s source's timestamps are
#: themselves rounded, so consecutive frames can sit 33,333,333 ns apart; the contract's frame bound
#: still holds, because `MAX_TRACK_FRAMES` instants this far apart already span the bounded range.
MIN_FRAME_SPACING_NS = 1_000_000_000 // 30

#: The per-frame feature intervals a deployment may choose: torso colour is measured, and
#: camera-motion corners re-detected, on every n-th analysed frame (camera motion itself is estimated
#: on every one). A measurement spike covered 1 to 3, and the Bristol dev identity labels were scored at 1 and
#: 3; nothing past 3 was measured, so nothing past 3 is offered.
FEATURE_INTERVALS = (1, 2, 3)
DEFAULT_FEATURE_INTERVAL = 3


class TrackingCancelled(MediaOperationCancelled):
    message = "Tracking was cancelled."


class TrackingError(MediaOperationError):
    pass


@dataclass(frozen=True)
class InferenceStage:
    """One inference element's settings, taken from a verified profile or a verified override."""

    network_path: Path
    #: Null where the network's own metadata declares post-processing: the element's `model-proc`
    #: must then stay unset, because supplying one suppresses that metadata.
    model_proc_path: Path | None
    device: str
    #: `auto` is the profile's spelling of "name no backend", which the element does not accept.
    preprocessing_backend: str
    #: Only the detector has one: `gvainference` has no threshold property.
    threshold: float | None


@dataclass(frozen=True)
class TrackingAnalysisRequest:
    """One bounded analysis, already authorized, verified and admitted by the service."""

    source_path: Path
    start_ns: int
    end_ns: int
    detector: InferenceStage
    reid: InferenceStage
    #: Normalized (x_min, y_min, x_max, y_max) regions the camera-motion estimate ignores.
    camera_motion_exclusions: tuple[tuple[float, float, float, float], ...]
    #: Torso colour is measured on every n-th analysed frame; camera motion on every one.
    colour_every: int
    #: Corners for the camera-motion estimate are re-detected every n-th analysed frame.
    corners_every: int
    #: Detections shorter than this many pixels are not tracked, as the PoC's tracker inputs were not.
    min_box_height_px: float


@dataclass(frozen=True)
class FrameDetection:
    """One person in one analysed frame, in pixels."""

    #: (x, y, width, height).
    box: np.ndarray
    confidence: float
    #: 17 x 3: x, y and confidence per COCO point, in frame pixels. May lie outside the frame.
    keypoints: np.ndarray
    #: The unit-length re-ID vector.
    embedding: np.ndarray
    #: Present only on colour frames, and only for a colour candidate whose torso could be measured.
    colour: TorsoColour | None


@dataclass(frozen=True)
class AnalysedFrame:
    source_pts_ns: int
    #: The buffer's own duration, or None where the stream did not say.
    duration_ns: int | None
    detections: tuple[FrameDetection, ...]
    #: 2x3 pixel motion from the previous analysed frame into this one; None for the first frame and
    #: wherever it could not be estimated.
    camera_affine: np.ndarray | None


@dataclass(frozen=True)
class TrackingAnalysis:
    frames: tuple[AnalysedFrame, ...]
    width: int
    height: int
    bus_outcome: str
    pipeline_final_state: str


class TrackingAnalyzer(Protocol):
    async def analyze(self, request: TrackingAnalysisRequest, timeout_seconds: float) -> TrackingAnalysis: ...


class AnalysisRateGate:
    """Which decoded frames are analysed: those in the range, no denser than 30 frames a second.

    A pure decision on presentation timestamps, so the adapter applies it before inference and the
    unit layer proves it. A frame at or past the range end always passes: it is what tells the
    analysis the range is covered, and it is never recorded.

    **While a seek is pending, one frame passes and the rest are dropped.** The sink needs one frame
    to pre-roll on before the seek can be issued, and any other frame decoded before the seek would
    still be inside the models when the seek's flush arrives. Measured in the pinned image on the
    B-frame fixture: `gvadetect` pushed the outputs of such frames after the flush, so a range was
    answered from frames decoded before the seek. The one frame that passes has reached the sink, so
    its inference is finished before the seek is issued. `reset`, called when the seek's flush
    reaches the gate's pad, ends the pending state.
    """

    def __init__(self, start_ns: int, end_ns: int, *, awaiting_seek: bool = False) -> None:
        self._start_ns = start_ns
        self._end_ns = end_ns
        self._last_ns: int | None = None
        self._awaiting_seek = awaiting_seek
        self._prerolled = False

    def reset(self) -> None:
        """The seek's flush reached the pad: forget everything before it, and gate normally."""
        self._last_ns = None
        self._awaiting_seek = False

    def admit(self, pts_ns: int | None) -> bool:
        if self._awaiting_seek:
            first = not self._prerolled
            self._prerolled = True
            return first
        if pts_ns is None or pts_ns < self._start_ns:
            return False
        if pts_ns >= self._end_ns:
            return True
        if self._last_ns is not None and pts_ns - self._last_ns < MIN_FRAME_SPACING_NS:
            return False
        self._last_ns = pts_ns
        return True


@dataclass(frozen=True)
class VerifiedReidWeights:
    """A re-ID network that replaces a profile's stock weights, just verified by its owner."""

    asset_id: str
    network_path: Path
    weights_sha256: str
    #: The profile these weights stand in for. The override applies only when it is the one asked for.
    parent_profile_id: str
    parent_profile_version: int


class ReidWeightsOverride(Protocol):
    """A per-deployment replacement for one re-ID profile's weights, such as a per-event fine-tune.

    The deployment chooses it, not the request: a caller names the stock profile and the deployment
    decides which bytes answer. `verify` re-verifies size and digest every time it is called and
    raises `media_mcp.assets.admission.AssetAdmissionError` when the bytes are not the admitted ones.
    It blocks on file reads, so the service calls it on a worker thread.
    """

    def verify(self) -> VerifiedReidWeights: ...
