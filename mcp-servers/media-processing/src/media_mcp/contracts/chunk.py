from typing import Literal, Self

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

#: The frozen P0 curation-chunk request, from `docs/using/contract-semantics.md#media-operating-envelope`.
DEFAULT_CHUNK_DURATION_NS = 300_000_000_000
#: A second is the shortest request that still describes a segment rather than a frame.
MIN_CHUNK_DURATION_NS = 1_000_000_000
#: The frozen source ceiling, which is also the longest a single chunk can usefully be.
MAX_CHUNK_DURATION_NS = 900_000_000_000
#: What one response can carry. The structured-response ceiling is 1 MiB and each chunk record
#: carries an artifact reference, so the *count* is bounded rather than the request: a duration this
#: contract accepts may still be refused for a source long enough to exceed it, which the service
#: decides from the discovered duration and reports as unsupported.
MAX_CHUNKS_PER_REQUEST = 128


class ChunkVideoOptions(ContractModel):
    """What the caller asks for, which is a duration and never a set of boundaries.

    **`target_chunk_duration_ns` is a maximum, and the achieved boundary is a measurement.** Chunking
    is a remux, so every cut falls on one of the source's own codec access points: a chunk holds as
    many whole groups of pictures as fit within the requested duration and never fewer than one, so
    it is routinely *shorter* than the request and only longer where a single group exceeds it. The
    result reports the achieved boundary of every chunk rather than echoing the arithmetic back
    (`docs/using/contract-semantics.md#time-semantics`).

    The whole source is chunked. There is no sub-range option: a caller wanting one range wants
    `clip_video`, and a range would have to be gated into a graph that ends in a muxer, which is the
    one thing a chunking pipeline must never do.
    """

    target_chunk_duration_ns: int = Field(
        default=DEFAULT_CHUNK_DURATION_NS,
        ge=MIN_CHUNK_DURATION_NS,
        le=MAX_CHUNK_DURATION_NS,
        description=(
            "Integer nanoseconds, and a maximum rather than a boundary: chunks land on the "
            f"source's own keyframes and are usually shorter. The whole source is chunked and at "
            f"most {MAX_CHUNKS_PER_REQUEST} chunks are returned, so this must be at least the "
            "source duration divided by that limit or the request is refused."
        ),
    )


class ChunkVideoExecution(ContractModel):
    """The deadline and the quality setting for one chunking run."""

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


class ChunkVideoRequest(ContractModel):
    workspace_id: str = Field(min_length=1, description=WORKSPACE_ID_DESCRIPTION)
    idempotency_key: str = Field(
        min_length=1, max_length=256, description=IDEMPOTENCY_KEY_DESCRIPTION
    )
    source: SourceRef
    options: ChunkVideoOptions = Field(default_factory=ChunkVideoOptions)
    execution: ChunkVideoExecution = Field(default_factory=ChunkVideoExecution)


class VideoChunkRecord(ContractModel):
    """One published chunk, with the source range its bytes actually cover.

    `source_range` is measured from the pipeline: its start is the presentation timestamp of the
    access unit the muxer opened the fragment with, and its end is the presentation extent of the
    last access unit in it. The chunk's own timeline restarts at zero inside the file, so this range
    is the only thing that maps it back to the source.

    `discontinuity` on that range is measured from the buffer flag and from decode timestamps that
    do not advance, never assumed.
    """

    chunk_id: str = Field(
        min_length=1,
        description=(
            "Identifier for this chunk, stable across a replayed call. **Safe to key on across "
            "calls**: it is derived from everything that decided these bytes — the source's "
            "checksum, this tool's contract and configuration, the chunk duration you asked for, "
            "and this chunk's index and measured boundaries — so two different sources never share "
            "one. Identical to this chunk's artifact id. **It is not a content hash**: the "
            "requested duration is a maximum quantized to the source's own access points, so two "
            "requests that differ only in that number can produce byte-identical chunks under "
            "different ids. Compare the artifact's sha256 to tell whether two chunks hold the same "
            "bytes."
        ),
    )
    index: int = Field(
        ge=0, description="Position in the chunk set, from 0, in source order with no gaps."
    )
    source_range: SourceTimeRange = Field(
        description=(
            "Which part of the source these bytes cover, measured from the pipeline. **The chunk's "
            "own timeline restarts at zero inside the file**, so this range is the only thing that "
            "maps it back to the source — and the only place to read a chunk's real duration."
        )
    )
    frame_count: int = Field(gt=0, description="How many video frames this chunk holds.")
    artifact: ArtifactRef = Field(
        description="Where this chunk's MP4 is. The same reference also appears in artifacts."
    )


class ChunkVideoData(ContractModel):
    """The chunk set, and the two facts that make it usable: coverage and honesty.

    **Coverage is validated, not promised.** The chunks are ordered, gapless, and non-overlapping —
    each one's end is the next one's start — and `actual_source_range` is exactly their span. A
    service that published a gap, an overlap, or a span it did not measure cannot serialize this
    model.

    `requested_source_range` is the whole source as the container reports it, and
    `actual_source_range` is the extent the copied access units really cover. The two differ
    routinely: a container whose audio track outlasts its video track reports a longer duration than
    a video-only chunk set can cover.

    **A short final chunk is a chunk.** It is published, never padded and never dropped, because
    dropping it would leave the tail of the source uncovered while the envelope requires the chunks
    to cover it once (`docs/using/contract-semantics.md#media-operating-envelope`). `final_chunk_is_short`
    answers that question of the envelope's and is derived from the measured boundaries rather than
    declared — but it is not a claim about the others: the requested duration is a maximum, so **any**
    chunk may be shorter than it wherever the source's groups of pictures do not divide it evenly.
    Read each chunk's own range for its length.

    Nothing is re-encoded: `re_encoded` is fixed false because the pipeline carries no encoder at
    all, which is what makes chunking near-instant and lossless. The chunks carry no audio track,
    for the same reason `clip_video` does not: one video stream is copied.
    """

    container: Literal["video/mp4"] = Field(
        default="video/mp4", description="Always video/mp4, for every chunk."
    )
    video_codec: Literal["video/x-h264"] = Field(
        default="video/x-h264", description="Always H.264, copied from the source."
    )
    audio_included: Literal[False] = Field(
        default=False,
        description=(
            "Always false. Call extract_audio with a chunk's reported source range for its audio."
        ),
    )
    re_encoded: Literal[False] = Field(
        default=False,
        description=(
            "Always false. The pipeline carries no encoder at all, which is what makes chunking "
            "near-instant and lossless."
        ),
    )
    requested_chunk_duration_ns: int = Field(
        gt=0, description="The target duration you asked for, echoed back, in nanoseconds."
    )
    requested_source_range: SourceTimeRange = Field(
        description=(
            "The whole source, as the container reports its duration. Not something you asked for — "
            "this tool always chunks everything."
        )
    )
    actual_source_range: SourceTimeRange = Field(
        description=(
            "The extent the chunks really cover, exactly their span. Routinely shorter than the "
            "requested range: a container whose audio outlasts its video reports a longer duration "
            "than a video-only chunk set can cover."
        )
    )
    chunk_count: int = Field(gt=0, description="How many chunks were published.")
    final_chunk_is_short: bool = Field(
        description=(
            "Whether the last chunk came out shorter than the requested duration. **Not a claim "
            "about the others**: the duration is a maximum, so any chunk may be shorter wherever "
            "the source's groups of pictures do not divide it evenly. Read each chunk's own range."
        )
    )
    chunks: list[VideoChunkRecord] = Field(
        min_length=1,
        max_length=MAX_CHUNKS_PER_REQUEST,
        description=(
            "Every chunk, in source order, each with the range its bytes really cover. "
            "Validated to be gapless and non-overlapping: one chunk's end is the next "
            "one's start."
        ),
    )

    @model_validator(mode="after")
    def validate_chunks_cover_the_actual_range_once(self) -> Self:
        if self.chunk_count != len(self.chunks):
            raise ValueError("chunk_count must be the number of published chunks")
        if [chunk.index for chunk in self.chunks] != list(range(len(self.chunks))):
            raise ValueError("chunks must be indexed in order from zero")
        for earlier, later in zip(self.chunks, self.chunks[1:]):
            if earlier.source_range.end_ns != later.source_range.start_ns:
                raise ValueError(
                    "adjacent chunks must meet exactly: no source-time gap and no overlap"
                )
        first, last = self.chunks[0].source_range, self.chunks[-1].source_range
        if (
            self.actual_source_range.start_ns != first.start_ns
            or self.actual_source_range.end_ns != last.end_ns
        ):
            raise ValueError("actual_source_range must span exactly the published chunks")
        final_is_short = (
            last.end_ns - last.start_ns
        ) < self.requested_chunk_duration_ns
        if self.final_chunk_is_short != final_is_short:
            raise ValueError(
                "final_chunk_is_short must be derived from the final chunk's measured duration"
            )
        return self


class ChunkPipelineLineage(ContractModel):
    """Which media runtime produced the chunks, for reproducing a result later."""

    image: str = Field(description="The container image the pipeline ran in.")
    gstreamer: str = Field(description="The GStreamer version inside that image.")
    elements: list[str] = Field(
        description="The pipeline elements, in order. Diagnostic — no caller may supply these."
    )


class ChunkVideoMetrics(ExecutionMetrics):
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
    chunk_count: int | None = Field(
        default=None,
        description=(
            "How many chunks the pipeline published, as measured during the run. Null when "
            "no pipeline was built. Read data.chunk_count for the answer; this one is a "
            "diagnostic."
        ),
    )


class ChunkVideoResult(ResultContractModel):
    status: StatusField
    operation_id: OperationIdField
    source: ResultSourceField
    data: ChunkVideoData | None
    artifacts: list[ArtifactRef] = Field(
        default_factory=list,
        max_length=MAX_CHUNKS_PER_REQUEST,
        description=ARTIFACTS_DESCRIPTION,
    )
    warnings: WarningsField
    execution: ExecutionField
    pipeline: ChunkPipelineLineage | None
    metrics: ChunkVideoMetrics
    error: ErrorField

    @model_validator(mode="after")
    def validate_status_state(self) -> Self:
        validate_result_state(status=self.status, data=self.data, error=self.error)
        return self
