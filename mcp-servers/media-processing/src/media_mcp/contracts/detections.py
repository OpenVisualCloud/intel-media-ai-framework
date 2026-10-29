"""Detection shapes, shared by every tool that reports what a model saw in an image.

These models were `extract_visual_entities`' alone until `detect_objects` was admitted. They live here
rather than in either tool so the two cannot drift into two vocabularies for one thing, and so retiring
the older tool removes a tool rather than a shape.
"""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from media_mcp.contracts.artifact import ArtifactRef
from media_mcp.contracts.common import (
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
from media_mcp.contracts.constraints import WORKSPACE_ARTIFACT_URI_PATTERN

#: What one image's answer may carry. Derived from what the pinned detector can emit rather than from
#: the 1 MiB response ceiling: `person-vehicle-bike-detection-crossroad-0078` ends in a
#: `DetectionOutput` layer with `keep_top_k="200"`, so 200 is the most any frame yields through it. 256
#: clears that with headroom and matches the event bound, which exists for the same reason.
#:
#: An image past the bound is **refused rather than truncated**, because publishing 256 of 300
#: detections would report "this is what was in the image" about a silently shortened list.
MAX_DETECTIONS_PER_FRAME = 256

#: How many images one call may analyse. One inference per image with no demux and no seek, so the
#: bound is about the reply and the deadline rather than about decode cost.
MAX_IMAGES_PER_REQUEST = 32

#: How many crops one call may publish. A request whose retained detections would exceed it is refused
#: rather than truncated: a shortened crop set would make the detection list and the artifact list
#: disagree, and a caller reading either alone could not tell.
MAX_CROPS_PER_REQUEST = 64


class NormalizedBox(ContractModel):
    """Where something is in an image, in fractions of its width and height.

    Normalized so the box survives a resize: multiply by the reported pixel width and height to get
    pixels. Both axes are ordered, so `x_min` never exceeds `x_max`.
    """

    x_min: float = Field(
        ge=0, le=1, description="Left edge, 0 to 1, and never greater than x_max."
    )
    y_min: float = Field(
        ge=0, le=1, description="Top edge, 0 to 1, and never greater than y_max."
    )
    x_max: float = Field(
        ge=0, le=1, description="Right edge, 0 to 1, and never less than x_min."
    )
    y_max: float = Field(
        ge=0, le=1, description="Bottom edge, 0 to 1, and never less than y_min."
    )

    @model_validator(mode="after")
    def validate_axis_order(self) -> Self:
        if self.x_min > self.x_max:
            raise ValueError("x_min must be less than or equal to x_max")
        if self.y_min > self.y_max:
            raise ValueError("y_min must be less than or equal to y_max")
        return self


class ModelLineage(ContractModel):
    """Which model answered, and with exactly which bytes.

    Store this beside every detection. A detection is an observation by a named model version rather
    than a fact about the image, so a profile change invalidates it.
    """

    profile_id: str = Field(description="The installed profile identifier that was resolved.")
    profile_version: int = Field(
        ge=1,
        description=(
            "The version of that profile, from 1, as the resolved profile document declares it. "
            "A profile is selected by identifier **and** version, and two versions may differ in "
            "threshold, labels, or input geometry, so the identifier alone does not say what "
            "answered."
        ),
    )
    model_family: str = Field(description="The model's family name, from its manifest.")
    precision: str = Field(description="The weight precision, such as FP32.")
    network_sha256: str = Field(description="Checksum of the network topology file.")
    weights_sha256: str = Field(description="Checksum of the weights.")
    post_processing: Literal["model_proc", "embedded_metadata"] = Field(
        description=(
            "Where the post-processing that turned raw tensors into these detections came from. "
            "model_proc means a separate description file, whose checksum is model_proc_sha256. "
            "embedded_metadata means the network file's own rt_info declared it, so there is no "
            "second file to checksum and nothing is unrecorded: that metadata is inside the network, "
            "and so is covered by network_sha256 and by the profile's behaviour fingerprint."
        )
    )
    model_proc_sha256: str | None = Field(
        description=(
            "Checksum of the model-proc description that drives post-processing, or null when "
            "post_processing is embedded_metadata. Null is legitimate rather than missing: a model "
            "carrying its own post-processing has no model-proc, and supplying one anyway would "
            "suppress the metadata that selects post-processing."
        )
    )
    device: str = Field(description="Which device ran the inference, such as CPU.")
    threshold: float = Field(
        description=(
            "The threshold the **model** applied, from the profile. Not the same as a request's "
            "min_confidence, which filters the reply after inference and never changes what the "
            "model did."
        )
    )
    preprocessing_backend: str = Field(
        description=(
            "The colour-conversion and resize backend the profile selected, such as opencv or ie. "
            'The value "auto" means no backend was named and the inference element chose one from '
            "the memory type of the frames it received."
        )
    )
    input_width: int | None = Field(
        description=(
            "Network input width in pixels, or null when the network's spatial dimensions are "
            "dynamic. Null is legitimate rather than missing: such a network accepts the analysed "
            "image at its own size, so there is no fixed width to report — the analysed pixel size "
            "is on each image entry instead."
        )
    )
    input_height: int | None = Field(
        description=(
            "Network input height in pixels, or null when the network's spatial dimensions are "
            "dynamic, for the same reason as input_width."
        )
    )
    input_layout: str = Field(description="Network input layout, such as NCHW.")
    input_color_order: str = Field(description="Network input colour order, such as BGR.")

    @model_validator(mode="after")
    def validate_provenance_coherence(self) -> Self:
        """Each null here is explained by another field, so the two must agree.

        Without this a lineage could say a model-proc drove the result and carry no checksum for it,
        which is indistinguishable to a consumer from a model-proc whose checksum went unrecorded —
        and the whole point of storing this beside a detection is that the bytes are named. Half a
        geometry is the same defect: a consumer scaling by the network input has no fallback the
        contract named for a width with no height.
        """
        if (self.post_processing == "model_proc") != (self.model_proc_sha256 is not None):
            raise ValueError(
                "model_proc_sha256 must be present exactly when post_processing is model_proc"
            )
        if (self.input_width is None) != (self.input_height is None):
            raise ValueError("input_width and input_height are dynamic or static together")
        return self


class PipelineLineage(ContractModel):
    """Which media runtime ran the detector, for reproducing a result later."""

    image: str = Field(description="The container image the pipeline ran in.")
    gstreamer: str = Field(description="The GStreamer version inside that image.")
    dl_streamer: str = Field(description="The DL Streamer version inside that image.")


class DetectionImageRef(ContractModel):
    """One image to analyse, as a reference to an artifact this server published earlier.

    This is **not** a source argument. A `workspace://inputs/...` URI is refused: an artifact input has
    its own explicitly named channel, and routing one through a tool's source would contradict an
    artifact being output only.
    """

    artifact_uri: str = Field(
        pattern=WORKSPACE_ARTIFACT_URI_PATTERN,
        description=(
            "The image, as workspace://artifacts/<name>. Copy it unchanged from the artifact "
            "reference a producing call returned, such as a frame from sample_frames."
        ),
    )
    expected_sha256: str = Field(
        pattern=r"^sha256:[0-9a-f]{64}$",
        description=(
            "The artifact's checksum, as sha256: followed by 64 lowercase hexadecimal characters. "
            "**Note the prefix**: this is copied verbatim from an artifact's own sha256, unlike a "
            "source's expected_sha256, which carries none."
        ),
    )


#: The handler's own annotation for the image list. The bound has to live here as well as on the
#: request model, because the SDK derives the **advertised** schema from the handler signature and that
#: schema is the only text a calling model reads: a bound only the request enforces is a refusal a
#: caller cannot see coming.
DetectionImagesArgument = Annotated[
    list[DetectionImageRef],
    Field(
        min_length=1,
        max_length=MAX_IMAGES_PER_REQUEST,
        description=(
            "The frame artifacts to analyse, 1 to 32, in your order. Every image must come from one "
            "source: one call answers about one video."
        ),
    ),
]


class DetectObjectsOptions(ContractModel):
    """Which detector to run, and what to return."""

    detection_profile_id: str = Field(
        min_length=1,
        description=(
            "An installed detection profile. The model, the device, the input geometry, and the "
            "model's own threshold all come from it, and a caller supplies none of them. One outside "
            "the installed set is refused with ANALYSIS_PROFILE_UNSUPPORTED before any model work."
        ),
    )
    detection_profile_version: int = Field(
        ge=1,
        description=(
            "The profile version, from 1. An integer rather than a string, matching "
            "detect_video_events."
        ),
    )
    min_confidence: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Drop detections below this confidence from the reply, between 0 and 1. A post-inference "
            "filter on the list, **not** the model's threshold, which lives in the profile and is "
            "reported in model.threshold. Omit to return everything the model reported."
        ),
    )
    publish_crops: bool = Field(
        default=False,
        description=(
            "When true, each retained detection also gets a JPEG crop published as its own artifact, "
            "so a later call can describe one object rather than a whole image. Bounded at 64 crops "
            "per call, and a run that would exceed it is refused rather than truncated."
        ),
    )


class DetectObjectsExecution(ContractModel):
    """The deadline for one detection run."""

    timeout_seconds: int = Field(
        default=120,
        ge=1,
        le=120,
        description=(
            "Give up after this many seconds and return DEADLINE_EXCEEDED. Capped at 120: there is "
            "no demux and no seek here, but there is one inference per image."
        ),
    )


class DetectObjectsRequest(ContractModel):
    workspace_id: str = Field(min_length=1, description=WORKSPACE_ID_DESCRIPTION)
    idempotency_key: str = Field(
        min_length=1, max_length=256, description=IDEMPOTENCY_KEY_DESCRIPTION
    )
    images: list[DetectionImageRef] = Field(
        min_length=1,
        max_length=MAX_IMAGES_PER_REQUEST,
        description=(
            "The frame artifacts to analyse, 1 to 32, in your order. **Every image must come from "
            "one source**: one call answers about one video, so a set spanning two is refused with "
            "SOURCE_SET_INCONSISTENT before any model work."
        ),
    )
    options: DetectObjectsOptions
    execution: DetectObjectsExecution = Field(default_factory=DetectObjectsExecution)


class ImageDetection(ContractModel):
    """One thing the model reported in one image."""

    detection_id: str = Field(
        min_length=1,
        description=(
            "Identifier for this detection **within this result only**, stable across a replayed "
            "call. What a crop artifact and any later description cite. Not globally unique: the "
            "same spelling recurs in every result, so a stored row needs the source, the tool "
            "contract, and the idempotency key alongside it."
        ),
    )
    label: str = Field(
        min_length=1, description="The detected class, from the profile's own closed label set."
    )
    label_id: int = Field(description="The numeric class identifier in that set.")
    confidence: float = Field(
        ge=0, le=1, description="The model's own confidence, between 0 and 1."
    )
    box: NormalizedBox
    crop_artifact_id: str | None = Field(
        default=None,
        description=(
            "The crop's artifact identifier when crops were requested, else null. Look the full "
            "reference up in artifacts."
        ),
    )


class DetectedImage(ContractModel):
    """One submitted image's answer."""

    artifact_uri: str = Field(description="Which image this entry describes, echoed back.")
    source_pts_ns: int = Field(
        ge=0,
        description=(
            "The instant in the **original video** this image came from, in nanoseconds, read from "
            "the artifact's own recorded provenance rather than from the request. This is what makes "
            "a detection locatable on the video timeline, and it is the field to index."
        ),
    )
    width: int = Field(gt=0, description="Pixel width of the analysed image.")
    height: int = Field(gt=0, description="Pixel height of the analysed image.")
    truncated: Literal[False] = Field(
        default=False,
        description=(
            'Always false. An image holding more detections than the per-image bound admits is '
            "refused with UNSUPPORTED_MEDIA rather than shortened, so a returned list is never a "
            "prefix. The field exists so a caller reading a stored result never has to wonder."
        ),
    )
    detections: list[ImageDetection] = Field(
        max_length=MAX_DETECTIONS_PER_FRAME,
        description=(
            "The retained detections, ordered by descending confidence. **Empty is an answer**, not "
            "a failure: the model looked and reported nothing."
        ),
    )


class DetectObjectsData(ContractModel):
    """The detections, per image, in the order they were submitted."""

    detection_profile_id: str = Field(description="The profile used, echoed back.")
    detection_profile_version: int = Field(description="The profile version used, echoed back.")
    min_confidence: float | None = Field(
        description=(
            "The filter applied, echoed back, so a sparse result is explicable. Null when none was "
            "applied."
        )
    )
    image_count: int = Field(ge=1, description="How many images were analysed.")
    images: list[DetectedImage] = Field(
        min_length=1,
        max_length=MAX_IMAGES_PER_REQUEST,
        description=(
            "One entry per submitted image, in submitted order, so a caller can index into their own "
            "list."
        ),
    )


class DetectObjectsMetrics(ExecutionMetrics):
    """What the run cost and how the last pipeline ended. For your logs rather than your logic."""

    analysed_image_count: int = Field(
        default=0, ge=0, description="How many images reached the detector."
    )
    bus_outcome: Literal["eos", "error", "cancelled"] | None = Field(
        default=None,
        description=(
            "How the last pipeline finished: eos for a clean end of stream, which is ordinary "
            "success for a still image, or error, or cancelled. Null when no pipeline was built."
        ),
    )
    pipeline_final_state: Literal["NULL"] | None = Field(
        default=None,
        description=(
            'Always "NULL" when a pipeline ran, which is the evidence it was torn down. Null when '
            "none was built."
        ),
    )


class DetectObjectsResult(ResultContractModel):
    status: StatusField
    operation_id: OperationIdField
    source: ResultSourceField
    data: DetectObjectsData | None
    artifacts: list[ArtifactRef] = Field(
        default_factory=list,
        max_length=MAX_CROPS_PER_REQUEST,
        description=(
            "The crop artifacts, when they were requested. Each carries the source range of the "
            "image instant it came from, so a crop is locatable on the video timeline. Empty "
            "otherwise."
        ),
    )
    model: ModelLineage | None = Field(
        default=None,
        description=(
            "Which model answered. Null when the call failed before a profile was resolved."
        ),
    )
    pipeline: PipelineLineage | None = Field(
        default=None,
        description=(
            "Which media runtime ran the detector. Null when no pipeline was built."
        ),
    )
    warnings: WarningsField
    execution: ExecutionField
    metrics: DetectObjectsMetrics
    error: ErrorField

    @model_validator(mode="after")
    def validate_status_state(self) -> Self:
        validate_result_state(status=self.status, data=self.data, error=self.error)
        return self
