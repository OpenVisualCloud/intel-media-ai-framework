# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Argument types and result models of the curation tools."""

from typing import Annotated, Any, Literal
from urllib.parse import unquote, urlsplit

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from . import limits
from .plan import PRESETS, Plan

Classification = Literal["public", "internal", "confidential", "restricted"]
JobStatus = Literal["queued", "running", "succeeded", "partial", "failed", "cancelled"]

_CLOSED = ConfigDict(extra="forbid")


def _is_forbidden_uri_char(character: str) -> bool:
    code = ord(character)
    return character == "\\" or code < 0x20 or code == 0x7F or 0xD800 <= code <= 0xDFFF


def _plain_workspace_name(uri: str) -> str:
    """Refuse a source media-processing would refuse, so it is never stored or sent on.

    The same rule as media-processing's parse_workspace_uri, which the pattern below cannot state
    (the regex engine has no lookahead): after percent-decoding each segment, every path segment is a
    plain name, not empty, not `.` or `..`, with no slash, backslash or control character.
    `inputs//etc/hostname` names an absolute path there, and a newline or NUL has no business in a
    stored job.

    The characters are also checked on the URI as written, because urlsplit silently drops tabs and
    newlines before the path is looked at.
    """
    if (
        not uri.startswith("workspace://inputs/")
        or "?" in uri
        or "#" in uri
        or any(_is_forbidden_uri_char(character) for character in uri)
    ):
        raise ValueError("source_uri must be workspace://inputs/<name> with plain path segments")
    try:
        parsed = urlsplit(uri)
    except ValueError as error:
        raise ValueError("source_uri is not a valid URI") from error
    if (parsed.scheme, parsed.netloc) != ("workspace", "inputs") or not parsed.path.startswith("/"):
        raise ValueError("source_uri must be workspace://inputs/<name> with plain path segments")
    try:
        segments = [unquote(raw_segment, errors="strict") for raw_segment in parsed.path.split("/")[1:]]
    except UnicodeDecodeError as error:
        raise ValueError("source_uri must contain valid UTF-8 percent-encoding") from error
    if not segments or any(
        segment in {"", ".", ".."} or "/" in segment or any(_is_forbidden_uri_char(c) for c in segment)
        for segment in segments
    ):
        raise ValueError("source_uri must be workspace://inputs/<name> with plain path segments")
    return uri


SourceUriArg = Annotated[
    str,
    AfterValidator(_plain_workspace_name),
    Field(
        max_length=2048,
        pattern=r"^workspace://inputs/.+$",
        description="The video, as workspace://inputs/<name> from media-processing's list_workspace_inputs.",
    ),
]
SourceSha256Arg = Annotated[
    str,
    Field(
        pattern=r"^[0-9a-f]{64}$",
        description="The video's SHA-256 as 64 lowercase hexadecimal characters, no sha256: prefix.",
    ),
]
ClassificationArg = Annotated[
    Classification,
    Field(description="The classification you were given for the video. It applies to every moment indexed."),
]
PresetNameArg = Annotated[
    str,
    Field(min_length=1, max_length=64, pattern=r"^[^\x00-\x1f\x7f]+$"),
]
PlanArg = Annotated[
    PresetNameArg | Plan,
    Field(
        description=(
            "What to derive: a preset name (" + ", ".join(PRESETS) + "; see list_curation_plans) "
            "or a plan object choosing frames, detect, caption and transcript steps."
        )
    ),
]
VisionModelArg = Annotated[
    str | None,
    Field(
        default=None,
        pattern=limits.MODEL_PROFILE_NAME_PATTERN,
        description=(
            "Which captioning model, by the name media-processing gives it; its caption_image "
            "description lists the names. Applied on top of the plan, and ignored when it has no caption "
            "step. Omit for the plan's choice, or media-processing's default."
        ),
    ),
]
SpeechModelArg = Annotated[
    str | None,
    Field(
        default=None,
        pattern=limits.MODEL_PROFILE_NAME_PATTERN,
        description=(
            "Which speech model, by the name media-processing gives it; its transcribe_audio "
            "description lists the names. Applied on top of the plan, and ignored when it has no "
            "transcript step. Omit for the plan's choice, or media-processing's default."
        ),
    ),
]
EmbeddingModelArg = Annotated[
    str | None,
    Field(
        default=None,
        min_length=1,
        max_length=limits.MAX_MODEL_ID_LENGTH,
        pattern=r"^[^\x00-\x1f\x7f]+$",
        description=(
            "The embedding model you expect the tenant to use, as chosen with search's "
            'select_embedding_model, such as "BAAI/bge-m3". If the tenant uses another, index_chunk '
            "refuses the job's calls and the job stops at the first. Omit to index with the tenant's model."
        ),
    ),
]
TenantArg = Annotated[
    str | None,
    Field(
        default=None,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$",
        description="Whose index the moments go into. Omit for this deployment's default tenant.",
    ),
]
JobIdArg = Annotated[
    str,
    Field(
        min_length=1,
        max_length=64,
        # Postgres text cannot hold NUL, so one would fail inside the store as a driver error.
        pattern=r"^[^\x00-\x1f\x7f]+$",
        description="The job_id start_curation returned.",
    ),
]


class StartCurationResult(BaseModel):
    model_config = _CLOSED

    job_id: str = Field(description="Pass this to get_curation_job to follow the job.")
    status: JobStatus = Field(description="The job's status now.")
    deduplicated: bool = Field(
        description="True when an identical job was already queued or running and is returned instead."
    )
    plan_hash: str = Field(description="Identifies the resolved plan.")
    warnings: list[str] = Field(
        default_factory=list,
        description=(
            "Steps of the plan media-processing cannot run now, which the job skips, such as object "
            "detection when no detection model is installed. Tell the user."
        ),
    )


class StageProgress(BaseModel):
    model_config = _CLOSED

    done: int
    total: int


class Counts(BaseModel):
    model_config = _CLOSED

    indexed: int = Field(description="Moments now searchable.")
    skipped: int = Field(description="Moments with no text to index, such as a silent uncaptioned frame.")
    failed: int = Field(description="Moments that could not be indexed; see errors.")


class JobError(BaseModel):
    model_config = _CLOSED

    unit: str = Field(description='The part of the job, such as "frames:0003" or "speech:0012".')
    stage: str = Field(description="The tool that failed.")
    code: str = Field(description="The upstream error code or index_chunk reason_code.")
    message: str
    chunk_id: str | None = None


class FatalError(BaseModel):
    model_config = _CLOSED

    code: str
    message: str


class CurationJob(BaseModel):
    model_config = _CLOSED

    job_id: str
    status: JobStatus = Field(
        description=(
            "queued and running are in progress. succeeded: at least one moment indexed and the "
            "rest skipped. partial: some moments or steps failed, the rest are searchable. failed: "
            "nothing was indexed, even with no error, or the job could not run. cancelled: stopped "
            "on request, and moments already indexed stay."
        )
    )
    cancel_requested: bool
    tenant: str
    classification: Classification
    source_uri: str
    content_id: str | None = Field(
        description="The asset's id in search, for search and retrieve_evidence, once probed."
    )
    duration_ns: int | None
    plan: dict[str, Any]
    progress: dict[str, StageProgress] = Field(
        description='Units done per stage: "frames" windows and "speech" audio pieces.'
    )
    counts: Counts
    error_count: int = Field(description="Every failure, including those beyond the ones listed.")
    error_kinds: dict[str, int] = Field(
        description='Every failure counted by "<stage>:<code>", complete even when errors is cut.'
    )
    errors: list[JobError] = Field(description="The first failures, in order.")
    warnings: list[str]
    fatal_error: FatalError | None = Field(description="Why the job stopped, when it could not run.")
    created_at: str
    started_at: str | None
    finished_at: str | None


class CurationPreset(BaseModel):
    model_config = _CLOSED

    name: str
    description: str
    plan: dict[str, Any]


class CurationPlans(BaseModel):
    model_config = _CLOSED

    presets: list[CurationPreset]
