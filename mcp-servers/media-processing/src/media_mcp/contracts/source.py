# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from pydantic import BaseModel, ConfigDict, Field


# This docstring and both field descriptions reach the advertised schema, which is all a caller reading
# the tool list has: nothing else tells them that a filesystem path is refused, or that the digest is
# verified rather than merely recorded.
class SourceRef(BaseModel):
    """Which file a tool should work on, and the exact bytes it must contain."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    uri: str = Field(
        description=(
            "The source file, addressed as workspace://inputs/<name>. A file already placed under the "
            "workspace input root; a filesystem path, an http URL, and a workspace://artifacts/... "
            "reference are all refused with SOURCE_UNAVAILABLE."
        )
    )
    expected_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description=(
            "The file's SHA-256 as 64 lowercase hexadecimal characters, with no sha256: prefix. It is "
            "verified before any media is read, and a mismatch is reported as "
            "SOURCE_CHECKSUM_MISMATCH, so the call commits to those exact bytes."
        ),
    )
