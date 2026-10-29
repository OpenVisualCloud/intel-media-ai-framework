from typing import Self

from pydantic import Field, model_validator

from media_mcp.contracts.common import (
    ContractModel,
    ErrorField,
    ExecutionField,
    ExecutionMetrics,
    OperationIdField,
    ResultContractModel,
    ResultSourceField,
    StatusField,
    validate_result_state,
    WarningsField,
    WORKSPACE_ID_DESCRIPTION,
)
from media_mcp.contracts.source import SourceRef


class ProbeExecution(ContractModel):
    """How long a metadata read may take. Lower than the media tools, because nothing decodes."""

    timeout_seconds: int = Field(
        default=30,
        ge=1,
        le=30,
        description=(
            "Give up after this many seconds and return DEADLINE_EXCEEDED. Capped at 30 for a "
            "metadata read, which decodes nothing."
        ),
    )


class ProbeRequest(ContractModel):
    """What both metadata reads ask for: a workspace, a verified source, and a deadline.

    One shape rather than two identical ones, so the shared service in `pipelines/probe.py` has a
    request type to stand on. Each tool keeps its own subclass, because a tool's request type is
    what its handler validates and what its contract identity versions.
    """

    workspace_id: str = Field(description=WORKSPACE_ID_DESCRIPTION)
    source: SourceRef
    execution: ProbeExecution = Field(default_factory=ProbeExecution)


class ProbeVideoRequest(ProbeRequest):
    pass


class ProbeAudioRequest(ProbeRequest):
    pass


class VideoStream(ContractModel):
    """One video track, as the container declares it. Nothing here required decoding a frame."""

    index: int = Field(
        description=(
            "Position among the video tracks, from 0. Numbering is per kind, so a file with one "
            "video and one audio track reports two streams both numbered 0."
        )
    )
    codec: str = Field(description="The video codec, such as H.264.")
    width: int | None = Field(
        description="Coded width in pixels, or null when the container does not declare it."
    )
    height: int | None = Field(
        description="Coded height in pixels, or null when the container does not declare it."
    )
    frame_rate_numerator: int | None = Field(
        description=(
            "Numerator of the frame rate as an exact fraction — 30000/1001 rather than 29.97, "
            "because a float cannot hold a broadcast rate. Null on a variable-frame-rate source."
        )
    )
    frame_rate_denominator: int | None = Field(
        description="Denominator of that fraction. Null on a variable-frame-rate source."
    )
    pixel_aspect_ratio_numerator: int | None = Field(
        description=(
            "Numerator of the pixel aspect ratio. Anything other than 1/1 means the coded pixels "
            "are not square, and the tools that write images correct for it so what you receive is."
        )
    )
    pixel_aspect_ratio_denominator: int | None = Field(
        description="Denominator of the pixel aspect ratio."
    )
    variable_frame_rate: bool = Field(
        description=(
            "True when the source has no single frame rate, in which case the two frame-rate "
            "fields are null rather than an averaged guess."
        )
    )


class AudioStream(ContractModel):
    """One audio track, as the container declares it."""

    index: int = Field(
        description="Position among the audio tracks, from 0. Numbering is per kind, as above."
    )
    codec: str = Field(description="The audio codec, such as AAC.")
    channels: int | None = Field(
        description="How many channels, or null when the container does not declare it."
    )
    sample_rate_hz: int | None = Field(
        description="Samples per second, or null when the container does not declare it."
    )


class ProbeAudioStream(AudioStream):
    """An audio stream as `probe_audio` reports it: the shared facts plus the bitrate.

    A subclass rather than a second audio-stream shape, so index, codec, channels, and sample
    rate have exactly one definition. `probe_video` keeps returning the base shape: the bitrate
    is what a caller probing *audio* asked for, and adding a field to `probe_video`'s result
    would change that shape under an unchanged `probe_video@0.1.0` identifier.
    """

    bitrate_bps: int | None = Field(
        description="Stored bits per second, or null when the container does not declare it."
    )


class ProbeVideoData(ContractModel):
    """What a video source contains, read from the container without decoding a frame."""

    container: str | None = Field(
        description="The container's media type, such as video/quicktime. Null when unrecognized."
    )
    duration_ns: int | None = Field(
        description=(
            "How long the source runs, in nanoseconds. Null when the container does not declare a "
            "duration — never zero, and never estimated."
        )
    )
    seekable: bool = Field(
        description=(
            "Whether the source supports seeking. False means the tools that address a timestamp "
            "cannot serve this source."
        )
    )
    has_audio: bool = Field(
        description="Whether the source carries at least one audio track."
    )
    video_streams: list[VideoStream] = Field(description="Every video track, in container order.")
    audio_streams: list[AudioStream] = Field(description="Every audio track, in container order.")


class ProbeAudioData(ContractModel):
    """What a standalone audio source reports.

    There is no `has_audio` counterpart to `ProbeVideoData`'s: a source with no audio stream is
    refused with `NO_AUDIO_STREAM`, so data always carries at least one stream. `has_video` is the
    honest way to say the source is not standalone audio without refusing it.
    """

    container: str | None = Field(
        description="The container's media type, such as audio/mpeg. Null when unrecognized."
    )
    duration_ns: int | None = Field(
        description=(
            "How long the source runs, in nanoseconds, or null when the container does not declare "
            "a duration."
        )
    )
    seekable: bool = Field(description="Whether the source supports seeking.")
    has_video: bool = Field(
        description=(
            "True when the source is not standalone audio after all. Reported rather than refused, "
            "so a caller who pointed this tool at a video learns why the answer looks thin."
        )
    )
    audio_streams: list[ProbeAudioStream] = Field(
        description="Every audio track, in container order. Never empty — a source with none is "
        "refused with NO_AUDIO_STREAM."
    )


class ProbeVideoResult(ResultContractModel):
    status: StatusField
    operation_id: OperationIdField
    source: ResultSourceField
    data: ProbeVideoData | None
    warnings: WarningsField
    execution: ExecutionField
    metrics: ExecutionMetrics
    error: ErrorField

    @model_validator(mode="after")
    def validate_status_state(self) -> Self:
        validate_result_state(status=self.status, data=self.data, error=self.error)
        return self


class ProbeAudioResult(ResultContractModel):
    status: StatusField
    operation_id: OperationIdField
    source: ResultSourceField
    data: ProbeAudioData | None
    warnings: WarningsField
    execution: ExecutionField
    metrics: ExecutionMetrics
    error: ErrorField

    @model_validator(mode="after")
    def validate_status_state(self) -> Self:
        validate_result_state(status=self.status, data=self.data, error=self.error)
        return self