# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""From analysed frames to a `track_objects` reply: association, normalization, rounding, and bounds.

Pure, so every decision the reply depends on is proved in the unit and protocol layers: which detections
one tracklet holds, how a pixel box becomes a normalized one on the 1e-6 grid, which samples carry
keypoints or torso points, and when a range holds more than one reply can carry.

**The tracker runs without a group gate.** The question was whether a per-call colour grouping
should forbid a track from taking a box of another kit colour. Measured on the Bristol dev identity
labels (three 90 s windows, 43,862 labelled player detections, tracked in 6 s calls as a live caller
sent them): even the PoC's game-fitted kit model as the gate left 6 of 434 eligible tracklets mixed
against 7 of 418 without it, at 549 in-window identity switches against 533 without it, and a
per-call grouping fitted on 6 s could only be weaker than a whole-game model. A gate fed every third
frame — what a colour subsample gives — raised the switches to 704. So every box abstains, which also
means the colour subsample rate cannot change a track.

**Rounding happens here and nowhere else.** Every fractional number the contract holds to the grid is
rounded once, after any clamp, so a value can never be on the grid and out of range or the reverse. A
reply the contract still refuses — a coding error rather than a property of the media — becomes a
typed failure rather than an exception reaching the transport.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from pydantic import ValidationError

from media_mcp.contracts.artifact import SourceTimeRange
from media_mcp.contracts.tracks import (
    APPEARANCE_DIMENSIONS,
    APPEARANCE_END_SAMPLES,
    GRID_DECIMALS,
    MAX_CAMERA_MOTION_MAGNITUDE,
    MAX_KEYPOINT_SAMPLES,
    MAX_STRIPE_ENERGY,
    MAX_TORSO_SAMPLES,
    MAX_TRACK_FRAMES,
    MAX_TRACK_SAMPLES,
    MAX_TRACKLETS,
    TORSO_KEYPOINTS,
    CameraMotion,
    KeypointSample,
    QuantizedVector,
    TorsoPoints,
    Tracklet,
    TrackletAppearance,
    TrackletColour,
    TrackObjectsData,
    TrackSamples,
)
from media_mcp.pipelines.appearance import TorsoColour, quantize, summarise_colour
from media_mcp.pipelines.tracker import FrameDetections, Tracker
from media_mcp.pipelines.tracks import AnalysedFrame, FrameDetection, TrackingAnalysis

UNSUPPORTED = "UNSUPPORTED_MEDIA"


class TrackResultUnsupported(RuntimeError):
    """The analysed range cannot be described by one reply: refused rather than shortened."""

    code = UNSUPPORTED
    retryable = False


@dataclass(frozen=True)
class PoseSelection:
    """Which samples carry pose: those inside the keypoint ranges, or every `torso_every`-th frame."""

    keypoint_ranges: Sequence[SourceTimeRange] = ()
    torso_every: int | None = None

    def torso_at(self, frame: int) -> bool:
        return self.torso_every is not None and frame % self.torso_every == 0


@dataclass(frozen=True)
class _Sample:
    """One tracklet's sample: which analysed frame, and which detection in it."""

    frame: int
    detection: FrameDetection


def associate(frames: Sequence[AnalysedFrame]) -> dict[int, list[_Sample]]:
    """Run the tracker over every analysed frame in order, returning each tracklet's samples."""
    tracker = Tracker()
    tracks: dict[int, list[_Sample]] = {}
    for index, frame in enumerate(frames):
        detections = frame.detections
        observed = FrameDetections(
            boxes=np.array([d.box for d in detections], np.float64).reshape(-1, 4),
            confidences=np.array([d.confidence for d in detections], np.float64),
            embeddings=np.array([d.embedding for d in detections], np.float64).reshape(
                len(detections), APPEARANCE_DIMENSIONS
            ),
            groups=(None,) * len(detections),
        )
        for track_id, detection_index in tracker.step(index, observed, frame.camera_affine):
            tracks.setdefault(track_id, []).append(_Sample(index, detections[detection_index]))
    return tracks


def build_data(
    analysis: TrackingAnalysis,
    tracks: dict[int, list[_Sample]],
    *,
    requested: SourceTimeRange,
    pose: PoseSelection,
    appearance: bool,
) -> TrackObjectsData:
    """The reply's data, or `TrackResultUnsupported` when one reply cannot carry the range."""
    frames = analysis.frames
    _refuse_unreportable(frames, tracks, pose)
    scale = _Frame(analysis.width, analysis.height)
    instants = [frame.source_pts_ns for frame in frames]
    try:
        return TrackObjectsData(
            requested_source_range=requested,
            actual_source_range=_actual_range(frames, requested),
            frame_width=analysis.width,
            frame_height=analysis.height,
            analysed_frame_count=len(frames),
            appearance_included=appearance,
            keypoint_layout="coco-17",
            keypoint_ranges=list(pose.keypoint_ranges),
            torso_every_frames=pose.torso_every,
            camera_motion=CameraMotion(
                source_pts_ns=instants[1:],
                affines=[scale.affine(frame.camera_affine) for frame in frames[1:]],
            ),
            tracks=[
                _tracklet(track_id, samples, _Layout(instants, scale, pose, appearance))
                for track_id, samples in sorted(tracks.items())
            ],
        )
    except (ValidationError, ValueError) as error:
        raise TrackResultUnsupported(
            "The tracking result could not be represented in the track_objects contract."
        ) from error


def _refuse_unreportable(
    frames: Sequence[AnalysedFrame],
    tracks: dict[int, list[_Sample]],
    pose: PoseSelection,
) -> None:
    """Every count bound the contract derives from the response ceiling, checked before building."""
    every = [sample for samples in tracks.values() for sample in samples]
    keypoints = sum(_in_ranges(frames[sample.frame].source_pts_ns, pose.keypoint_ranges) for sample in every)
    torso = sum(pose.torso_at(sample.frame) for sample in every)
    exceeded = [
        name
        for name, count, bound in (
            ("analysed frames", len(frames), MAX_TRACK_FRAMES),
            ("tracklets", len(tracks), MAX_TRACKLETS),
            ("track samples", sum(len(samples) for samples in tracks.values()), MAX_TRACK_SAMPLES),
            ("keypoint samples", keypoints, MAX_KEYPOINT_SAMPLES),
            ("torso samples", torso, MAX_TORSO_SAMPLES),
        )
        if count > bound
    ]
    if exceeded:
        raise TrackResultUnsupported(
            f"The range holds more {' and '.join(exceeded)} than one reply can carry. "
            "Retry over a shorter source range."
        )


def _actual_range(frames: Sequence[AnalysedFrame], requested: SourceTimeRange) -> SourceTimeRange:
    """First analysed instant to min(requested end, last instant plus its own duration)."""
    last = frames[-1]
    duration = last.duration_ns if last.duration_ns else 1
    return SourceTimeRange(
        start_ns=frames[0].source_pts_ns,
        end_ns=min(requested.end_ns, last.source_pts_ns + duration),
    )


def _in_ranges(pts_ns: int, ranges: Sequence[SourceTimeRange]) -> bool:
    return any(item.start_ns <= pts_ns < item.end_ns for item in ranges)


def _grid(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp, then round onto the contract's grid: the order that keeps a value valid on both."""
    return round(min(max(float(value), low), high), GRID_DECIMALS) + 0.0


@dataclass(frozen=True)
class _Frame:
    """The analysed frame's size, which turns pixels into the contract's fractions."""

    width: int
    height: int

    def box_columns(self, samples: Sequence[_Sample]) -> dict[str, list[float]]:
        boxes = np.array([sample.detection.box for sample in samples], np.float64)
        x, y, w, h = boxes.T
        return {
            "x_min": [_grid(v) for v in x / self.width],
            "y_min": [_grid(v) for v in y / self.height],
            "x_max": [_grid(v) for v in (x + w) / self.width],
            "y_max": [_grid(v) for v in (y + h) / self.height],
        }

    def keypoints(self, pts_ns: int, keypoints: np.ndarray) -> KeypointSample:
        return KeypointSample(
            source_pts_ns=pts_ns,
            x=[_grid(v) for v in keypoints[:, 0] / self.width],
            y=[_grid(v) for v in keypoints[:, 1] / self.height],
            confidence=[_grid(v) for v in keypoints[:, 2]],
        )

    def torso(self, pts_ns: list[int], samples: Sequence[_Sample]) -> TorsoPoints:
        points = np.array(
            [sample.detection.keypoints[list(TORSO_KEYPOINTS)] for sample in samples], np.float64
        ).reshape((len(samples), len(TORSO_KEYPOINTS), 3))
        return TorsoPoints(
            source_pts_ns=pts_ns,
            x=[[_grid(v) for v in row] for row in points[:, :, 0] / self.width],
            y=[[_grid(v) for v in row] for row in points[:, :, 1] / self.height],
            confidence=[[_grid(v) for v in row] for row in points[:, :, 2]],
        )

    def affine(self, motion: np.ndarray | None) -> list[float] | None:
        """A pixel affine in normalized coordinates, or None where it failed or is implausible.

        In fractions of the frame, x' = a x + b (H/W) y + tx/W and y' = c (W/H) x + d y + ty/H. An
        entry past the magnitude bound is not camera motion between consecutive frames, so it is
        reported as unknown rather than clamped into a wrong number.
        """
        if motion is None:
            return None
        (a, b, tx), (c, d, ty) = np.asarray(motion, np.float64)
        aspect = self.height / self.width
        entries = [a, b * aspect, tx / self.width, c / aspect, d, ty / self.height]
        bound = MAX_CAMERA_MOTION_MAGNITUDE
        if not all(np.isfinite(entries)) or max(abs(e) for e in entries) > bound:
            return None
        return [_grid(entry, -bound, bound) for entry in entries]


@dataclass(frozen=True)
class _Layout:
    """What every tracklet of one reply is laid out against."""

    instants: list[int]
    scale: _Frame
    pose: PoseSelection
    appearance: bool


def _tracklet(track_id: int, samples: list[_Sample], layout: _Layout) -> Tracklet:
    pts = [layout.instants[sample.frame] for sample in samples]
    return Tracklet(
        track_id=track_id,
        samples=TrackSamples(source_pts_ns=pts, **layout.scale.box_columns(samples)),
        appearance=_appearance(samples) if layout.appearance else None,
        colour=_colour([s.detection.colour for s in samples if s.detection.colour is not None]),
        keypoints=[
            layout.scale.keypoints(instant, sample.detection.keypoints)
            for instant, sample in zip(pts, samples, strict=True)
            if _in_ranges(instant, layout.pose.keypoint_ranges)
        ],
        torso=_torso(pts, samples, layout),
    )


def _torso(pts: list[int], samples: list[_Sample], layout: _Layout) -> TorsoPoints | None:
    """The torso points at the samples on strided frames, or None when they were not asked for."""
    if layout.pose.torso_every is None:
        return None
    chosen = [index for index, sample in enumerate(samples) if layout.pose.torso_at(sample.frame)]
    return layout.scale.torso([pts[i] for i in chosen], [samples[i] for i in chosen])


def _appearance(samples: list[_Sample]) -> TrackletAppearance:
    embeddings = np.array([sample.detection.embedding for sample in samples], np.float64)
    return TrackletAppearance(
        mean=_vector(embeddings),
        head=_vector(embeddings[:APPEARANCE_END_SAMPLES]),
        tail=_vector(embeddings[-APPEARANCE_END_SAMPLES:]),
    )


def _vector(embeddings: np.ndarray) -> QuantizedVector:
    mean = embeddings.mean(axis=0)
    length = float(np.linalg.norm(mean))
    if not length > 0:  # pylint: disable=unnecessary-negation  # NaN must be refused too, and `length <= 0` would admit it
        raise ValueError("a tracklet's re-ID vectors average to no direction")
    scale, values = quantize(mean / length)
    return QuantizedVector(scale=scale, values=values)


def _colour(colours: list[TorsoColour]) -> TrackletColour | None:
    summary = summarise_colour(colours)
    if summary is None:
        return None
    count, mean = summary
    return TrackletColour(
        sample_count=count,
        hsv_histogram=[_grid(v) for v in mean.histogram],
        lab_mean=[_grid(v) for v in mean.lab_mean],
        lab_std=[_grid(v) for v in mean.lab_std],
        stripe_energy=[_grid(v, 0.0, MAX_STRIPE_ENERGY) for v in mean.stripe_energy],
    )
