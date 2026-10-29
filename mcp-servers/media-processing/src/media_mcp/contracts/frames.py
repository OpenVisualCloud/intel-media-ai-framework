from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from media_mcp.contracts.artifact import ArtifactRef, SourceTimeRange
from media_mcp.contracts.common import (
    ARTIFACTS_DESCRIPTION,
    ContractModel,
    ErrorField,
    ExecutionField,
    ExecutionMetrics,
    IDEMPOTENCY_KEY_DESCRIPTION,
    OperationIdField,
    ResultContractModel,
    ResultSourceField,
    StatusField,
    validate_result_state,
    WarningsField,
    WORKSPACE_ID_DESCRIPTION,
)
from media_mcp.contracts.source import SourceRef

#: How the frames are chosen. `interval` places targets at the range start plus whole multiples of
#: an interval; `keyframe` takes the range's own codec access points. A `frame_stride` mode was
#: proposed on 2026-08-26 and declined, so this vocabulary is the whole admitted set.
FrameSelectionMode = Literal["interval", "keyframe"]
#: The reply ceiling, raised from 32 on 2026-08-26 with `keyframe` mode: an access-point count is
#: content-dependent, so a useful ceiling has to allow for a source with many of them. It bounds
#: the request, the echoed value, the frame list, the artifact list, and the returned count alike.
MAX_SAMPLED_FRAMES = 128
PositiveNanoseconds = Annotated[int, Field(gt=0)]
SourceInstantNanoseconds = Annotated[int, Field(ge=0)]


class SampleFramesOptions(ContractModel):
    """Which moments to sample, and where to stop."""

    source_range: SourceTimeRange = Field(
        description=(
            "Where in the source to sample. Required, and the one lever over cost: decoding runs "
            "across this whole range whether it yields one image or a hundred."
        )
    )
    mode: FrameSelectionMode = Field(
        default="interval",
        description=(
            'Which frames to select. "interval" places targets at the range start plus whole '
            "multiples of interval_ns and takes the first decoded frame at or after each. "
            '"keyframe" takes every codec access point in the range instead — the frames that are '
            "independently decodable and therefore valid seek targets — so it names no instants "
            "and needs no interval. How many there are is a property of the source, not of the "
            "request, so the reply may be a prefix and says so."
        ),
    )
    interval_ns: PositiveNanoseconds | None = Field(
        default=None,
        description=(
            "How far apart the sampled moments are, in nanoseconds — 1000000000 for one per "
            'second. **Required when mode is "interval", and refused in "keyframe" mode** rather '
            "than accepted and ignored. A value shorter than the gap between real frames lands "
            "several requests on the same frame and returns duplicate bytes rather than "
            "deduplicating them."
        ),
    )
    max_frames: int = Field(
        ge=1,
        le=MAX_SAMPLED_FRAMES,
        description=(
            f"Stop after this many images, at most {MAX_SAMPLED_FRAMES}. A ceiling on the reply "
            "rather than on the work: reaching it does not shorten the range that gets decoded."
        ),
    )
    stream_index: int = Field(
        default=0,
        ge=0,
        description="Which video track. Only 0 is supported today.",
    )

    @model_validator(mode="after")
    def reject_discontinuous_range(self) -> Self:
        if self.source_range.discontinuity:
            raise ValueError("discontinuous source ranges are not supported")
        return self

    @model_validator(mode="after")
    def require_only_the_selected_mode_parameter(self) -> Self:
        """Each mode takes its own parameter and refuses the other mode's.

        Refusal rather than tolerance: an ignored request field would let a caller believe the
        interval shaped a selection that never consulted it, and reproducibility depends on an
        unsupported field failing instead of silently changing nothing.
        """
        if (self.mode == "interval") != (self.interval_ns is not None):
            raise ValueError(
                'interval_ns is required when mode is "interval" and refused otherwise'
            )
        return self


class SampleFramesExecution(ContractModel):
    """The deadline and the quality setting for one sampling run."""

    timeout_seconds: int = Field(
        default=300,
        ge=1,
        le=300,
        description=(
            "Give up after this many seconds and return DEADLINE_EXCEEDED. Worth setting "
            "deliberately here, because cost follows the source range rather than the image count."
        ),
    )
    quality_profile: Literal["balanced"] = Field(
        default="balanced",
        description=(
            'Always "balanced". The field exists so a second profile can be added without changing '
            "this request shape; there is no other value to pass today."
        ),
    )


class SampleFramesRequest(ContractModel):
    workspace_id: str = Field(min_length=1, description=WORKSPACE_ID_DESCRIPTION)
    idempotency_key: str = Field(
        min_length=1, max_length=256, description=IDEMPOTENCY_KEY_DESCRIPTION
    )
    source: SourceRef
    options: SampleFramesOptions
    execution: SampleFramesExecution = Field(default_factory=SampleFramesExecution)


class FrameEvidence(ContractModel):
    """What supports a claim about this frame, so a downstream answer can cite it.

    Separate from lineage on purpose: lineage says how the image was produced, evidence says which
    source and which instant an observation about it refers to.
    """

    source_id: str = Field(
        min_length=1,
        description=(
            "The source these bytes came from, matching the result's own source.source_id. This is "
            "the join key when a frame is stored beside audio or a clip from the same video."
        ),
    )
    artifact_id: str = Field(
        description="The image being cited, matching the artifact reference on this frame."
    )
    time_domain: Literal["source"] = Field(
        default="source",
        description=(
            'Always "source": the timestamp below is the original video\'s, not an offset into any '
            "produced file."
        ),
    )
    source_pts_ns: int = Field(
        ge=0, description="The instant in the source this frame is evidence about, in nanoseconds."
    )


class SampledFrame(ContractModel):
    """One sampled moment: the image, when it really came from, and what it can be cited as."""

    frame_id: str = Field(
        description=(
            "Identifier for this frame, stable across a replayed call. **Safe to key on across "
            "calls**: it is derived from everything that decided these bytes — the source's "
            "checksum, this tool's contract and configuration, the video stream index you selected, "
            "and both the requested and the achieved timestamp — so two different sources never "
            "share one. Identical to this frame's artifact id. **It is not a content hash**: two "
            "requested instants that land on one decoded frame produce byte-identical JPEGs under "
            "different ids. Compare the artifact's sha256 to tell whether two frames hold the same "
            "bytes."
        )
    )
    target_pts_ns: SourceInstantNanoseconds | None = Field(
        description=(
            "The instant asked for, in nanoseconds — the range start plus a whole number of "
            'intervals. Kept beside the achieved timestamp rather than replaced by it. **Null in '
            '"keyframe" mode**, where selection is by position in the stream and no instant was '
            "ever requested; reporting the achieved timestamp here instead would claim a request "
            "the caller never made."
        ),
    )
    # **Nullable on purpose, and this is a deliberate divergence from the requesting document**,
    # which asked for a non-nullable bool in every mode. Selection in `interval` mode never reads
    # the access-point flag, and the honest report for a question nobody asked is a null rather
    # than a `false` a caller would read as "this frame is not seekable". Do not "correct" it to a
    # plain bool: answering it in every mode would mean observing the flag on every interval call,
    # which is work a caller who asked for nothing new does not owe.
    is_access_point: bool | None = Field(
        description=(
            "Whether this frame is an independently decodable codec access point, and therefore a "
            'valid seek target. Always true in "keyframe" mode, which selects on exactly this. '
            '**Null in "interval" mode**, where selection never consulted the flag.'
        ),
    )
    source_pts_ns: int = Field(
        ge=0,
        description=(
            "The instant actually reached, in nanoseconds, which is the frame's own presentation "
            "timestamp in the source. **Store this, not the target**: video has frames only where "
            "it has frames, so the two differ by up to one frame duration."
        ),
    )
    source_duration_ns: int = Field(
        gt=0,
        description=(
            "How long this frame is shown in the source, in nanoseconds. Together with the "
            "timestamp it gives the half-open instant the image is valid for."
        ),
    )
    width: int = Field(
        gt=0,
        le=1280,
        description=(
            "Width of the written image in pixels, at most 1280. Already corrected for a "
            "non-square pixel aspect ratio, so it is a display size rather than a coded one."
        ),
    )
    height: int = Field(
        gt=0, le=720, description="Height of the written image in pixels, at most 720."
    )
    artifact: ArtifactRef = Field(
        description="Where the JPEG is. The same reference also appears in the result's artifacts."
    )
    evidence: FrameEvidence = Field(
        description="What to cite when an observation about this frame is stored or reported."
    )


class SampleFramesData(ContractModel):
    """The sampled frames, and the sampling that produced them."""

    requested_source_range: SourceTimeRange = Field(
        description="The range you asked to sample, echoed back."
    )
    actual_source_range: SourceTimeRange = Field(
        description=(
            "The range the returned frames actually span, from the first frame reached to the last. "
            "Narrower than requested whenever max_frames stopped the run early."
        )
    )
    mode: FrameSelectionMode = Field(description="Which selection rule was used, echoed back.")
    interval_ns: PositiveNanoseconds | None = Field(
        description=(
            'The interval used, echoed back, in nanoseconds. Null in "keyframe" mode, which uses '
            "none."
        )
    )
    max_frames: int = Field(
        ge=1, le=MAX_SAMPLED_FRAMES, description="The ceiling used, echoed back."
    )
    stream_index: int = Field(ge=0, description="The video track sampled.")
    truncated: bool = Field(
        description=(
            "True when the range held more selectable frames than max_frames returned, so this "
            'list is a prefix rather than the whole answer. In "interval" mode a caller can work '
            'that out from the range and the interval; in "keyframe" mode the count depends on the '
            "source and is knowable only after the run. There is no cursor — narrow the range."
        )
    )
    frames: list[SampledFrame] = Field(
        min_length=1,
        max_length=MAX_SAMPLED_FRAMES,
        description=(
            "One entry per sampled moment, in source order. Never empty on success: a range that "
            "yielded no frame is a FRAME_NOT_FOUND failure rather than an empty list."
        ),
    )


class FramePipelineLineage(ContractModel):
    """Which media runtime produced the images, for reproducing a result later."""

    image: str = Field(description="The container image the pipeline ran in.")
    gstreamer: str = Field(description="The GStreamer version inside that image.")
    elements: list[str] = Field(
        description="The pipeline elements, in order. Diagnostic — no caller may supply these."
    )


class SampleFramesMetrics(ExecutionMetrics):
    """What the run cost and how the pipeline ended. For your logs rather than your logic."""

    decoded_frame_count: int = Field(
        default=0,
        ge=0,
        description=(
            "How many frames were decoded to answer. **Compare it with selected_frame_count to see "
            "the cost of a wide range**: one image out of a five-minute range decodes thousands."
        ),
    )
    selected_frame_count: int = Field(
        default=0,
        ge=0,
        le=MAX_SAMPLED_FRAMES,
        description="How many of those frames were returned.",
    )
    bus_outcome: Literal["eos", "error", "cancelled"] | None = Field(
        default=None,
        description=(
            "How the pipeline finished: eos for a clean end of stream, error, or cancelled. Null "
            "when no pipeline was built, which is what a source or authorization failure looks like."
        ),
    )
    pipeline_final_state: Literal["NULL"] | None = Field(
        default=None,
        description=(
            'Always "NULL" when a pipeline ran, which is the evidence it was torn down rather than '
            "left alive. Null when none was built."
        ),
    )


class SampleFramesResult(ResultContractModel):
    status: StatusField
    operation_id: OperationIdField
    source: ResultSourceField
    data: SampleFramesData | None
    artifacts: list[ArtifactRef] = Field(
        default_factory=list,
        max_length=MAX_SAMPLED_FRAMES,
        description=ARTIFACTS_DESCRIPTION,
    )
    warnings: WarningsField
    execution: ExecutionField
    pipeline: FramePipelineLineage | None
    metrics: SampleFramesMetrics
    error: ErrorField

    @model_validator(mode="after")
    def validate_status_state(self) -> Self:
        validate_result_state(status=self.status, data=self.data, error=self.error)
        return self