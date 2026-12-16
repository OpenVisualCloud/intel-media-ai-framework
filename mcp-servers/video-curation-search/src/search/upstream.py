# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The media-processing result shapes index_chunk consumes, restated for validation and for the
advertised bundle schema.

The search image never installs media-processing, so its models cannot be imported here. Each class
below carries the upstream class's name and declares only the fields search reads, each with the
upstream type, bound and required-ness; tests/contract/test_upstream_mirror.py compares every
declared field against the current upstream model, so a change on that side fails the suite instead
of drifting silently. Fields search does not read are accepted and kept as given (extra="allow"),
because an upstream result carries them and a bundle keeps every field it does not cut as returned.
"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Upstream's own bounds, named as upstream names them.
MAX_DESCRIPTION_CHARACTERS = 10_000
MAX_CAPTION_IMAGES_PER_REQUEST = 64
MAX_DETECTIONS_PER_FRAME = 256
MAX_IMAGES_PER_REQUEST = 32
MAX_CROPS_PER_REQUEST = 64
MAX_SEGMENT_TEXT_CHARACTERS = 1024

WORKSPACE_ARTIFACT_URI_PATTERN = r"^workspace://artifacts(/[A-Za-z0-9][A-Za-z0-9._-]*)+$"
ARTIFACT_SHA256_PATTERN = r"^sha256:[0-9a-f]{64}$"


class UpstreamModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class SourceTimeRange(UpstreamModel):
    """A half-open span of the source's own timeline, in integer nanoseconds."""

    time_domain: Literal["source"] = "source"
    start_ns: int = Field(ge=0)
    end_ns: int = Field(gt=0)
    discontinuity: bool = False

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        if self.end_ns <= self.start_ns:
            raise ValueError("end_ns must be greater than start_ns")
        return self


class ArtifactRef(UpstreamModel):
    """A file media-processing published, named rather than enclosed."""

    artifact_id: str
    uri: str = Field(pattern=WORKSPACE_ARTIFACT_URI_PATTERN)
    media_type: str
    size_bytes: int = Field(gt=0)
    sha256: str = Field(pattern=ARTIFACT_SHA256_PATTERN)
    source_range: SourceTimeRange


class StructuredError(UpstreamModel):
    code: str | None
    retryable: bool


class ExecutionRef(UpstreamModel):
    """What produced a deterministic or locally model-bound result."""

    tool_contract: str
    reproducibility: Literal["deterministic", "model_bound"]
    model_profile: str | None = None


class SampledFrame(UpstreamModel):
    """One sample_frames frame."""

    frame_id: str
    is_access_point: bool | None
    source_pts_ns: int = Field(ge=0)
    source_duration_ns: int = Field(gt=0)
    artifact: ArtifactRef


class NormalizedBox(UpstreamModel):
    x_min: float = Field(ge=0, le=1)
    y_min: float = Field(ge=0, le=1)
    x_max: float = Field(ge=0, le=1)
    y_max: float = Field(ge=0, le=1)


class ImageDetection(UpstreamModel):
    detection_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    box: NormalizedBox
    crop_artifact_id: str | None = None


class DetectedImage(UpstreamModel):
    artifact_uri: str
    source_pts_ns: int = Field(ge=0)
    detections: list[ImageDetection] = Field(max_length=MAX_DETECTIONS_PER_FRAME)


class DetectObjectsData(UpstreamModel):
    detection_profile_id: str
    detection_profile_version: int
    images: list[DetectedImage] = Field(min_length=1, max_length=MAX_IMAGES_PER_REQUEST)


class DetectObjectsResult(UpstreamModel):
    """A detect_objects result, cut to one image's entry and the crops its detections name."""

    status: Literal["ok", "partial", "cancelled", "error"]
    data: DetectObjectsData | None
    artifacts: list[ArtifactRef] = Field(default_factory=list, max_length=MAX_CROPS_PER_REQUEST)
    execution: ExecutionRef
    error: StructuredError | None = None


class FrameEvidence(UpstreamModel):
    artifact_id: str
    source_pts_ns: int = Field(ge=0)


class FrameObservation(UpstreamModel):
    status: Literal["ok", "error"]
    observation_id: str | None = Field(default=None, min_length=1)
    description: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_DESCRIPTION_CHARACTERS,
    )
    confidence: float | None = Field(default=None, ge=0, le=1)
    region: NormalizedBox | None = None
    frame_artifact: ArtifactRef
    evidence: FrameEvidence | None = None
    error: StructuredError | None = None

    @model_validator(mode="after")
    def validate_entry_state(self) -> Self:
        if self.status == "error" and self.error is None:
            raise ValueError("a failed image requires an error")
        return self


class VisualExecutionLineage(UpstreamModel):
    tool_contract: str = Field(min_length=1)
    model: str = Field(min_length=1)
    model_revision: str = Field(min_length=1)
    model_profile: str = Field(min_length=1)
    prompt_profile: str = Field(min_length=1)
    prompt_profile_version: str = Field(min_length=1)
    prompt_profile_sha256: str = Field(pattern=ARTIFACT_SHA256_PATTERN)


class CaptionImageData(UpstreamModel):
    observations: list[FrameObservation] = Field(
        min_length=1,
        max_length=MAX_CAPTION_IMAGES_PER_REQUEST,
    )


class CaptionImageResult(UpstreamModel):
    """A caption_image result, cut to the observations of one image."""

    status: Literal["ok", "partial", "cancelled", "error"]
    data: CaptionImageData | None
    execution: VisualExecutionLineage | None
    error: StructuredError | None = None


class VideoEvent(UpstreamModel):
    """One detect_video_events event."""

    event_id: str = Field(min_length=1)
    event_taxonomy: str = Field(min_length=1)
    event_taxonomy_version: int = Field(ge=1)
    event_type: str = Field(min_length=1)
    source_pts_ns: int = Field(ge=0)
    source_range: SourceTimeRange
    confidence: float = Field(ge=0, le=1)
    thumbnail: ArtifactRef | None = None


class AnalysisProfileLineage(UpstreamModel):
    profile_id: str
    profile_version: int


class TranscriptEvidence(UpstreamModel):
    artifact_id: str = Field(min_length=1)
    source_range: SourceTimeRange


class TranscriptSegment(UpstreamModel):
    """One transcribe_audio segment, on the original video's timeline."""

    segment_id: str = Field(min_length=1)
    text: str = Field(min_length=1, max_length=MAX_SEGMENT_TEXT_CHARACTERS)
    language: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    evidence: TranscriptEvidence


class ExternalExecutionLineage(UpstreamModel):
    """How a hosted model produced a transcription."""

    tool_contract: str = Field(min_length=1)
    model: str = Field(min_length=1)
    model_revision: str | None = Field(min_length=1)
    reproducibility: Literal["model_bound"]
