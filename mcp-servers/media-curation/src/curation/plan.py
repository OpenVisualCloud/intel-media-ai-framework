# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What a curation job derives from a video, and the named presets a caller can ask for instead.

A plan is a closed model: an unknown field is refused, so a misspelled step is an error rather than a
step silently not run. Everything a job's work depends on is in the plan, which is why its hash
identifies a job for de-duplication.
"""

import hashlib
import json
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from . import limits

_CLOSED = ConfigDict(extra="forbid", json_schema_extra={"unevaluatedProperties": False})

_PLAIN_TEXT = r"^[^\x00-\x1f\x7f]+$"
_INT32_MAX = 2**31 - 1

DEFAULT_INTERVAL_NS = 1_000_000_000
DEFAULT_KEYFRAME_WINDOW_NS = 60_000_000_000
DEFAULT_PIECE_DURATION_NS = 30_000_000_000
DEFAULT_MAX_REGIONS_PER_FRAME = 8
DEFAULT_CAPTION_IMAGES_PER_CALL = 64


class RangePlan(BaseModel):
    model_config = _CLOSED

    start_ns: int = Field(
        default=0,
        ge=0,
        lt=limits.MAX_SOURCE_DURATION_NS,
        description="Start of the part to curate, inclusive.",
    )
    end_ns: int | None = Field(
        default=None,
        gt=0,
        # A container that declares no duration leaves this the only bound on the windows planned.
        le=limits.MAX_SOURCE_DURATION_NS,
        description=(
            "End of the part to curate, exclusive, at most the 15 minutes media-processing accepts. "
            "Omit for the end of the video."
        ),
    )

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.end_ns is not None and self.end_ns <= self.start_ns:
            raise ValueError("range.end_ns must be greater than range.start_ns")
        return self


class FramesPlan(BaseModel):
    model_config = _CLOSED

    mode: Literal["interval", "keyframe"] = Field(
        default="interval",
        description=('"interval" samples one frame every interval_ns; "keyframe" samples the codec access points.'),
    )
    interval_ns: int | None = Field(
        default=DEFAULT_INTERVAL_NS,
        ge=limits.MIN_FRAME_INTERVAL_NS,
        le=limits.MAX_SOURCE_DURATION_NS,
        description=(
            f"Nanoseconds between sampled frames, at least {limits.MIN_FRAME_INTERVAL_NS} (30 frames a "
            'second). Required for "interval", refused for "keyframe".'
        ),
    )
    keyframe_window_ns: int | None = Field(
        default=None,
        ge=limits.MIN_KEYFRAME_WINDOW_NS,
        le=limits.MAX_SOURCE_DURATION_NS,
        description=(
            f'For "keyframe" only: the span sampled per call, at least '
            f"{limits.MIN_KEYFRAME_WINDOW_NS // 1_000_000_000} s, at most {limits.MAX_SAMPLED_FRAMES} "
            f"keyframes each. Defaults to {DEFAULT_KEYFRAME_WINDOW_NS // 1_000_000_000} s."
        ),
    )

    @model_validator(mode="after")
    def _mode_fields(self) -> Self:
        if self.mode == "interval":
            if self.interval_ns is None:
                raise ValueError('frames.interval_ns is required when frames.mode is "interval"')
            if self.keyframe_window_ns is not None:
                raise ValueError('frames.keyframe_window_ns applies only to frames.mode "keyframe"')
        else:
            if self.interval_ns is not None and "interval_ns" in self.model_fields_set:
                raise ValueError('frames.interval_ns is refused when frames.mode is "keyframe"')
            self.interval_ns = None
            if self.keyframe_window_ns is None:
                self.keyframe_window_ns = DEFAULT_KEYFRAME_WINDOW_NS
        return self


class DetectPlan(BaseModel):
    model_config = _CLOSED

    detection_profile_id: str = Field(
        default="coco-detection-v1",
        min_length=1,
        max_length=128,
        pattern=_PLAIN_TEXT,
        description="Installed detection profile. coco-detection-v1 is installed only on request (AGPL-3.0).",
    )
    detection_profile_version: int = Field(default=1, ge=1, le=_INT32_MAX, description="Its version.")
    min_confidence: float | None = Field(default=None, ge=0, le=1, description="Drop detections below this confidence.")
    images_per_call: int = Field(
        default=limits.MAX_DETECT_IMAGES_PER_REQUEST,
        ge=1,
        le=limits.MAX_DETECT_IMAGES_PER_REQUEST,
        description="Frames per detect_objects call.",
    )


class CaptionPlan(BaseModel):
    model_config = _CLOSED

    prompt_profile: str = Field(
        default="frame-caption-v1",
        min_length=1,
        max_length=128,
        pattern=_PLAIN_TEXT,
        description="Approved caption prompt alias.",
    )
    model_profile: str | None = Field(
        default=None,
        pattern=limits.MODEL_PROFILE_NAME_PATTERN,
        description=(
            "Which captioning model, by the name media-processing gives it; its caption_image "
            "description lists the names. Omit for its default."
        ),
    )
    regions: bool = Field(
        default=False,
        description=(
            "Also caption each frame's most confident detected objects, in the same call as the "
            "frame. Requires the detect step."
        ),
    )
    max_regions_per_frame: int = Field(
        default=DEFAULT_MAX_REGIONS_PER_FRAME,
        ge=1,
        le=limits.MAX_CAPTION_IMAGES_PER_REQUEST - 1,
        description=(
            "How many detected objects per frame are captioned, most confident first. A frame and "
            "its regions always go in one caption call."
        ),
    )
    images_per_call: int = Field(
        default=DEFAULT_CAPTION_IMAGES_PER_CALL,
        ge=1,
        le=limits.MAX_CAPTION_IMAGES_PER_REQUEST,
        description=(
            "Images, frames and regions together, per caption_image call. media-processing sizes each "
            "call's deadline from the captioning model's measured speed, and a frame it does not reach "
            "in time fails, so a slow model wants smaller batches. The default of 64 assumes "
            "media-processing sends a call's images several at once (MEDIA_MCP_CAPTION_CONCURRENCY, "
            "32 in this repository's deployments); against one that sends them one at a time, use tens."
        ),
    )

    @model_validator(mode="after")
    def _frame_fits_one_call(self) -> Self:
        if self.regions and 1 + self.max_regions_per_frame > self.images_per_call:
            raise ValueError(
                "caption.images_per_call must hold a frame and its regions: at least 1 + caption.max_regions_per_frame"
            )
        return self


class TranscriptPlan(BaseModel):
    model_config = _CLOSED

    language: str | None = Field(
        default=None,
        min_length=2,
        max_length=32,
        pattern=_PLAIN_TEXT,
        description="BCP-47 language hint for the transcription model. Omit to detect it.",
    )
    model_profile: str | None = Field(
        default=None,
        pattern=limits.MODEL_PROFILE_NAME_PATTERN,
        description=(
            "Which speech model, by the name media-processing gives it; its transcribe_audio "
            "description lists the names. Omit for its default."
        ),
    )
    piece_duration_ns: int = Field(
        default=DEFAULT_PIECE_DURATION_NS,
        ge=limits.MIN_PIECE_DURATION_NS,
        le=limits.MAX_PIECE_DURATION_NS,
        description="Length of each transcribed audio piece.",
    )
    overlap_ns: int = Field(
        default=0,
        ge=0,
        description=(
            "Audio repeated across each cut, at most half a piece. 0 indexes every word once; an "
            "overlap keeps a word on a cut whole but indexes the overlapped speech twice."
        ),
    )

    @model_validator(mode="after")
    def _overlap(self) -> Self:
        if self.overlap_ns > self.piece_duration_ns // 2:
            raise ValueError("transcript.overlap_ns must be at most half of piece_duration_ns")
        return self


class Plan(BaseModel):
    """Which steps a job runs. Every step is optional, but a plan derives frames, speech or both."""

    model_config = _CLOSED

    range: RangePlan = Field(default_factory=RangePlan, description="Which part of the video.")
    frames: FramesPlan | None = Field(default=None, description="Sample frames.")
    detect: DetectPlan | None = Field(default=None, description="Detect objects in each frame.")
    caption: CaptionPlan | None = Field(default=None, description="Caption each frame.")
    transcript: TranscriptPlan | None = Field(default=None, description="Transcribe the speech.")
    embedding_model: str | None = Field(
        default=None,
        min_length=1,
        max_length=limits.MAX_MODEL_ID_LENGTH,
        pattern=_PLAIN_TEXT,
        description=(
            "The embedding model the tenant is expected to use, as chosen with search's "
            "select_embedding_model. When the tenant uses another, index_chunk refuses the job's "
            "calls and the job stops at the first, so nothing is embedded with another model. Omit "
            "to index with the tenant's model, whatever it is."
        ),
    )

    @model_validator(mode="after")
    def _steps(self) -> Self:
        if self.frames is None and self.transcript is None:
            raise ValueError("a plan needs at least one of frames or transcript")
        if self.frames is None and (self.detect is not None or self.caption is not None):
            raise ValueError("detect and caption work on sampled frames, so they need frames")
        if self.caption is not None and self.caption.regions and self.detect is None:
            raise ValueError("caption.regions captions detected objects, so it needs detect")
        if self.frames is not None and self.detect is None and self.caption is None:
            raise ValueError("frames alone carry no text, so search would skip every one; add caption or detect")
        return self

    def digest(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


PRESETS: dict[str, Plan] = {
    "frames-captioned": Plan(frames=FramesPlan(), caption=CaptionPlan()),
    "frames-full": Plan(frames=FramesPlan(), detect=DetectPlan(), caption=CaptionPlan(regions=True)),
    "transcript": Plan(transcript=TranscriptPlan()),
    "full": Plan(
        frames=FramesPlan(),
        detect=DetectPlan(),
        caption=CaptionPlan(regions=True),
        transcript=TranscriptPlan(),
    ),
}

PRESET_DESCRIPTIONS: dict[str, str] = {
    "frames-captioned": "One frame per second, each captioned.",
    "frames-full": ("One frame per second, objects detected, each frame and its most confident objects captioned."),
    "transcript": "Speech only, transcribed in 30 s pieces.",
    "full": "frames-full plus transcript.",
}


def _chosen(current: str | None, chosen: str | None, argument: str, field: str) -> str | None:
    if chosen is None or chosen == current:
        return current
    if current is not None:
        raise ValueError(f"{argument} and the plan's {field} name different models; give one")
    return chosen


def with_models(
    plan: Plan,
    *,
    vision_model: str | None = None,
    speech_model: str | None = None,
    embedding_model: str | None = None,
) -> Plan:
    """The plan with the models named beside it, so a preset can be run with another model.

    A captioning or speech model for a step the plan does not run is ignored, so one choice of models
    fits every preset; it does not reach the plan or its hash. A model named both here and in the plan
    must be the same one. The result is validated as a whole, like a plan sent in full."""
    fields = plan.model_dump(mode="json")
    if vision_model is not None and fields["caption"] is not None:
        current = fields["caption"]["model_profile"]
        fields["caption"]["model_profile"] = _chosen(current, vision_model, "vision_model", "caption.model_profile")
    if speech_model is not None and fields["transcript"] is not None:
        current = fields["transcript"]["model_profile"]
        fields["transcript"]["model_profile"] = _chosen(
            current, speech_model, "speech_model", "transcript.model_profile"
        )
    fields["embedding_model"] = _chosen(
        fields["embedding_model"], embedding_model, "embedding_model", "embedding_model"
    )
    try:
        return Plan.model_validate(fields)
    except ValidationError as exc:
        details = exc.errors(include_url=False, include_context=False, include_input=False)
        raise ValueError("; ".join(f"{'.'.join(str(p) for p in d['loc'])}: {d['msg']}" for d in details)) from None


def resolve(plan: str | dict | Plan) -> Plan:
    if isinstance(plan, Plan):
        return plan
    if isinstance(plan, str):
        if plan not in PRESETS:
            raise ValueError(f"unknown preset; choose one of {', '.join(PRESETS)}")
        return PRESETS[plan].model_copy(deep=True)
    return Plan.model_validate(plan)


DETECTION_UNAVAILABLE = (
    "object detection is unavailable: media-processing offers no detect_objects, because no object detection "
    "model is installed (its Ultralytics YOLO models are installed only on request, as they are AGPL-3.0)"
)


def without_unavailable_steps(plan: Plan, offered: frozenset[str] | None) -> tuple[Plan, list[str]]:
    """The plan a job can run with the tools media-processing offers (None: unknown, so the plan as given),
    and a warning for each step it leaves out.

    media-processing offers detect_objects only when an object detection model is installed. Without it every
    detect call fails, and search refuses each frame bundle that carries the failure, so the frames are
    captioned whole instead: the detect step and the region captions go. Raises ValueError when what is left
    cannot run, such as frames with detection only."""
    if offered is None or plan.detect is None or "detect_objects" in offered:
        return plan, []
    fields = plan.model_dump(mode="json")
    fields["detect"] = None
    if fields["caption"] is not None:
        fields["caption"]["regions"] = False
    try:
        fitted = Plan.model_validate(fields)
    except ValidationError as exc:
        reason = exc.errors()[0]["msg"].removeprefix("Value error, ")
        raise ValueError(f"{DETECTION_UNAVAILABLE}, and this plan cannot run without it: {reason}") from exc
    return fitted, [f"{DETECTION_UNAVAILABLE}; this job captions whole frames without it"]
