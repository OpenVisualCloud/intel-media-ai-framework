# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each published contract spells out its own metric fields, so its JSON schema stands alone
from typing import Literal, Self

from pydantic import Field, model_validator

from media_mcp.contracts.artifact import ArtifactRef, SourceTimeRange
from media_mcp.contracts.common import (
    ARTIFACTS_DESCRIPTION,
    IDEMPOTENCY_KEY_DESCRIPTION,
    WORKSPACE_ID_DESCRIPTION,
    ContractModel,
    ErrorField,
    ExecutionField,
    ExecutionMetrics,
    OperationIdField,
    ResultContractModel,
    ResultSourceField,
    StatusField,
    WarningsField,
    validate_result_state,
)
from media_mcp.contracts.source import SourceRef

StartAlignment = Literal["keyframe", "exact"]
"""How the clip's start may move, which is the caller's one choice about cost and fidelity.

`keyframe` copies compressed video straight through, so it is near-instant and lossless, and the
start moves back to a codec access point at or before the request. `exact` decodes and re-encodes
from the requested start, so the start is frame-exact and the bytes are new: it claims **exactness,
never visual equivalence**.

The end is frame-exact under `exact`, and under `keyframe` wherever the source's buffers arrive in
presentation order. A source that reorders — any B-frame encode — cannot end mid-group without
dropping a reference the frames after it need, so a `keyframe` clip of one closes at the next access
point at or after the requested end and `actual_source_range` reports the longer extent.
"""


class ClipVideoOptions(ContractModel):
    """One source range cut out of a video, and the caller's one cost-versus-fidelity choice.

    `start_alignment="keyframe"` (the default) copies compressed video with no encoder: near-instant
    and lossless, but the start moves **back** to the codec access point at or before the request, so
    the clip contains footage before what was asked for. That is reported as a negative
    `start_drift_ns` and in `actual_source_range`, and it is never capped. `exact` decodes and
    re-encodes from the requested nanosecond at the source's own reported bitrate: the start is
    frame-exact, it is slower, and the bytes are new — it claims exactness, never visual
    equivalence. `exact` is refused on a source that reports no video bitrate; `keyframe` still works
    on one.

    Either way the artifact is **video-only**. Call `extract_audio` with the same source range for
    the audio.
    """

    source_range: SourceTimeRange
    start_alignment: StartAlignment = Field(
        default="keyframe",
        description=(
            "keyframe: lossless copy, and the start moves earlier to a keyframe, so more footage "
            "is returned than requested. exact: re-encoded, and the start is the requested "
            "nanosecond."
        ),
    )

    @model_validator(mode="after")
    def reject_discontinuous_range(self) -> Self:
        if self.source_range.discontinuity:
            raise ValueError("discontinuous source ranges are not supported")
        return self


class ClipVideoExecution(ContractModel):
    """The deadline and the quality setting for one cut."""

    timeout_seconds: int = Field(
        default=300,
        ge=1,
        le=300,
        description="Give up after this many seconds and return DEADLINE_EXCEEDED.",
    )
    quality_profile: Literal["balanced"] = Field(
        default="balanced",
        description=(
            'Always "balanced". The field exists so a second profile can be added without '
            "changing this request shape; there is no other value to pass today."
        ),
    )


class ClipVideoRequest(ContractModel):
    workspace_id: str = Field(min_length=1, description=WORKSPACE_ID_DESCRIPTION)
    idempotency_key: str = Field(min_length=1, max_length=256, description=IDEMPOTENCY_KEY_DESCRIPTION)
    source: SourceRef
    options: ClipVideoOptions
    execution: ClipVideoExecution = Field(default_factory=ClipVideoExecution)


class ClipVideoData(ContractModel):
    """What the clip is, and where it really came from.

    `start_drift_ns` is signed and is the whole honesty of this contract: negative where keyframe
    alignment moved the start back to an access point before the request, zero where the start
    landed on the requested nanosecond, positive where the first frame at or after the request lies
    after it. It is derived from the two ranges and validated against them, so a service that
    echoed the request instead of measuring the pipeline cannot report a drift of zero.

    **`actual_source_range` describes the bytes that were written, not a subset of the request.** It
    is the presentation extent of the copied access units, so its end may fall after the requested
    end — by the final frame's own duration in either alignment, and by up to one group of pictures
    in `keyframe` alignment on a reordered source. A holder of this model must therefore compare the
    two ranges rather than assuming containment; `docs/using/contract-semantics.md#time-semantics` owns
    that rule, and its `discontinuity` flag is measured rather than assumed.

    The clip carries no audio track by construction: `clip_video` cuts one video stream.
    """

    container: Literal["video/mp4"] = Field(default="video/mp4", description="Always video/mp4.")
    video_codec: Literal["video/x-h264"] = Field(
        default="video/x-h264", description="Always H.264, whether the clip was copied or re-encoded."
    )
    audio_included: Literal[False] = Field(
        default=False,
        description=(
            "Always false. One artifact carries one stream; call extract_audio with this same range for the audio."
        ),
    )
    start_alignment: StartAlignment = Field(description="Which alignment was used, echoed back.")
    re_encoded: bool = Field(
        description=(
            "Whether the bytes were re-encoded. False for a keyframe-aligned copy, where the bytes "
            "are the source's own; true for a frame-exact cut."
        )
    )
    frame_count: int = Field(gt=0, description="How many video frames the clip holds.")
    requested_source_range: SourceTimeRange = Field(description="The range you asked for, echoed back.")
    actual_source_range: SourceTimeRange = Field(
        description=(
            "The range the written bytes really cover, measured from the pipeline. **It is not "
            "guaranteed to sit inside the requested range** — the end can fall past the requested "
            "end by the final frame's duration, or by up to one group of pictures under keyframe "
            "alignment. Compare the two rather than assuming containment."
        )
    )
    start_drift_ns: int = Field(
        description=(
            "Signed nanoseconds from the requested start to the achieved one: negative where "
            "keyframe alignment moved the start earlier, zero where it landed exactly, positive "
            "where the first usable frame lies later. Derived from the two ranges and validated "
            "against them, so a service that echoed the request cannot report zero."
        )
    )

    @model_validator(mode="after")
    def validate_drift_matches_the_ranges(self) -> Self:
        expected = self.actual_source_range.start_ns - self.requested_source_range.start_ns
        if self.start_drift_ns != expected:
            raise ValueError("start_drift_ns must be the measured actual start minus the requested start")
        if self.start_alignment == "keyframe" and self.start_drift_ns > 0:
            raise ValueError("a keyframe-aligned clip cannot start after the requested time")
        if self.start_alignment == "exact" and self.start_drift_ns < 0:
            raise ValueError("a frame-exact clip cannot start before the requested time")
        return self


class ClipVideoEncoder(ContractModel):
    """The encoder that produced re-encoded bytes, and the setting chosen per source.

    Absent for a remuxed clip, because nothing encoded anything. Present values are hashed into
    artifact identity, so a keyframe-aligned clip and a frame-exact clip of the same range are
    different artifacts rather than one artifact with two histories.
    """

    element: Literal["openh264enc"] = Field(description="Which encoder ran. Always openh264enc today.")
    bitrate_bps: int = Field(
        gt=0,
        description=(
            "The bitrate it targeted, taken from the source's own reported bitrate rather than "
            "chosen. A source reporting none is refused for exact alignment."
        ),
    )


class ClipPipelineLineage(ContractModel):
    """Which media runtime produced the clip, for reproducing a result later."""

    image: str = Field(description="The container image the pipeline ran in.")
    gstreamer: str = Field(description="The GStreamer version inside that image.")
    elements: list[str] = Field(description="The pipeline elements, in order. Diagnostic — no caller may supply these.")
    encoder: ClipVideoEncoder | None = None


class ClipVideoMetrics(ExecutionMetrics):
    """What the run cost and how the pipeline ended. For your logs rather than your logic."""

    bus_outcome: Literal["eos", "error", "cancelled"] | None = Field(
        default=None,
        description=(
            "How the pipeline finished: eos for a clean end of stream, error, or cancelled. "
            "Null when no pipeline was built, which is what a source or authorization failure "
            "looks like."
        ),
    )
    pipeline_final_state: Literal["NULL"] | None = Field(
        default=None,
        description=(
            'Always "NULL" when a pipeline ran, which is the evidence it was torn down rather '
            "than left alive. Null when none was built."
        ),
    )


class ClipVideoResult(ResultContractModel):
    status: StatusField
    operation_id: OperationIdField
    source: ResultSourceField
    data: ClipVideoData | None
    artifacts: list[ArtifactRef] = Field(default_factory=list, max_length=1, description=ARTIFACTS_DESCRIPTION)
    warnings: WarningsField
    execution: ExecutionField
    pipeline: ClipPipelineLineage | None
    metrics: ClipVideoMetrics
    error: ErrorField

    @model_validator(mode="after")
    def validate_status_state(self) -> Self:
        validate_result_state(status=self.status, data=self.data, error=self.error)
        return self
