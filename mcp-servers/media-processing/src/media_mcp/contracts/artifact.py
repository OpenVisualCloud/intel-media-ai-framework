# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from pathlib import PurePosixPath
from typing import Literal, Self
from urllib.parse import unquote, urlsplit

from pydantic import Field, field_validator, model_validator

from media_mcp.contracts.common import ContractModel
from media_mcp.contracts.constraints import WORKSPACE_ARTIFACT_URI_PATTERN


# A model docstring and every field description below reach the advertised schema, so both are written
# for a caller rather than for us. Without them a reader sees two integers named `start_ns` and `end_ns`
# and cannot tell the unit from the bound, and the two units usually assumed, seconds and milliseconds,
# are each wrong here by orders of magnitude.
class SourceTimeRange(ContractModel):
    """A half-open span of the source's own timeline, measured in integer nanoseconds."""

    time_domain: Literal["source"] = Field(
        default="source",
        description="Always \"source\": these times are the source's own, not an output file's.",
    )
    start_ns: int = Field(
        ge=0,
        description=(
            "Where the span starts, in nanoseconds from the start of the source. One second is "
            "1000000000. Included in the span."
        ),
    )
    end_ns: int = Field(
        gt=0,
        description=(
            "Where the span ends, in nanoseconds, and must be greater than start_ns. Excluded from "
            "the span, so [0, 1000000000) is the first second."
        ),
    )
    discontinuity: bool = Field(
        default=False,
        description=(
            "On a returned range, whether a timeline break was measured inside it. Several tools "
            "refuse a requested range that sets it."
        ),
    )

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        if self.end_ns <= self.start_ns:
            raise ValueError("end_ns must be greater than start_ns")
        return self


class ArtifactRef(ContractModel):
    """A file this server produced, named rather than enclosed.

    Media never travels inside a result. Read the bytes from the workspace yourself, at the URI
    below. An artifact is output only: passing one back as another call's `source` is refused.
    """

    artifact_id: str = Field(
        description=(
            "Stable identifier for this artifact, derived from the source, the tool contract "
            "version, and the operation's inputs — so the same call over the same bytes names the "
            "same artifact, and a tool contract bump deliberately names a different one."
        )
    )
    uri: str = Field(
        pattern=WORKSPACE_ARTIFACT_URI_PATTERN,
        description=(
            "Where the bytes are, as workspace://artifacts/<name>, relative to the workspace "
            "directory you mounted. No host filesystem path is ever disclosed."
        ),
    )
    media_type: str = Field(description="The IANA media type of the bytes, such as audio/wav, image/jpeg or video/mp4.")
    size_bytes: int = Field(gt=0, description="How many bytes the file holds, for a caller budgeting a read.")
    sha256: str = Field(
        pattern=r"^sha256:[0-9a-f]{64}$",
        description=(
            "Checksum of the produced bytes, as sha256: followed by 64 lowercase hexadecimal "
            "characters. Note the prefix: a source's expected_sha256 carries none, because that "
            "one is a value you send and this one is a value you verify."
        ),
    )
    source_range: SourceTimeRange = Field(
        description=(
            "Which part of the original source these bytes cover, in the source's own timeline. "
            "This is what correlates one artifact with another taken from the same source, and it "
            "is how audio and frames are lined up when neither carries the other's stream."
        )
    )
    access_class: Literal["workspace"] = Field(
        default="workspace",
        description=(
            'Always "workspace": the bytes are reachable only through the workspace directory, and '
            "there is no download endpoint and no signed URL."
        ),
    )
    immutable: Literal[True] = Field(
        default=True,
        description=(
            "Always true. A published artifact is never rewritten, so its checksum stays valid and "
            "a repeated call under the same idempotency key returns this same reference."
        ),
    )

    @field_validator("uri")
    @classmethod
    def validate_uri(cls, value: str) -> str:
        """Normalization-aware containment, on top of the pattern in the field constraint.

        The pattern is what reaches the published schema; this remains the authority on anything a
        pattern cannot see, and the two are held to the same verdicts by a contract test.
        """
        parsed = urlsplit(value)
        decoded_path = unquote(parsed.path)
        relative_path = PurePosixPath(decoded_path.removeprefix("/"))
        if (  # pylint: disable=too-many-boolean-expressions  # one clause per rule a workspace URI must meet
            parsed.scheme != "workspace"
            or parsed.netloc != "artifacts"
            or parsed.query
            or parsed.fragment
            or not decoded_path.startswith("/")
            or not relative_path.parts
            or any(part in {".", ".."} for part in relative_path.parts)
            or "\\" in decoded_path
        ):
            raise ValueError("uri must identify a workspace artifact")
        return value
