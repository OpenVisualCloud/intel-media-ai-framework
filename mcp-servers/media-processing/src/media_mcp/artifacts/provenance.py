# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What a published artifact remembers about where it came from.

The store writes one of these beside every artifact, inside the same transaction as the bytes. It
exists because a tool whose *input* is an artifact has to report which source the bytes came from and
which instant of it they show, and **neither may be taken from the request**: a caller-supplied
timestamp echoed into an evidence field produces a result that looks cited and is not, which would
leave every evidence test passing while proving nothing.

Two models rather than one, and the split is the point. `ArtifactOrigin` is what the producing tool
*declares* before its bytes have been hashed. `ArtifactProvenance` is what gets persisted, and it adds
the checksum and size the **store itself measured**, so the two halves of a record can never be
confused for each other.

This is persisted internal state and not a published contract, so it is validated strictly on read
like a model manifest: a record this module cannot parse is a corrupt record, never a default.
"""

from pathlib import PurePosixPath

from pydantic import Field

from media_mcp.contracts.artifact import ArtifactRef, SourceTimeRange
from media_mcp.contracts.common import ContractModel, SourceIdentity


class ArtifactOrigin(ContractModel):
    """What a producing tool declares about an artifact it is about to publish."""

    artifact_id: str = Field(min_length=1)
    media_type: str = Field(min_length=1)
    source_range: SourceTimeRange
    source: SourceIdentity
    tool_contract: str = Field(min_length=1)


class ArtifactProvenance(ArtifactOrigin):
    """A published artifact's recorded origin, plus what the store measured when it wrote it."""

    sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    size_bytes: int = Field(gt=0)

    @classmethod
    def measured(cls, origin: ArtifactOrigin, *, sha256: str, size_bytes: int) -> "ArtifactProvenance":
        """Combine a tool's declaration with the store's own measurement of the bytes."""
        return cls(
            **origin.model_dump(),
            sha256=f"sha256:{sha256}",
            size_bytes=size_bytes,
        )

    def reference(self, relative_path: PurePosixPath) -> ArtifactRef:
        """Rebuild the reference the producing call returned.

        The URI is derived from where the artifact actually is rather than stored, so a record moved
        to another path cannot claim the path it was written at.
        """
        return ArtifactRef(
            artifact_id=self.artifact_id,
            uri=f"workspace://artifacts/{relative_path.as_posix()}",
            media_type=self.media_type,
            size_bytes=self.size_bytes,
            sha256=self.sha256,
            source_range=self.source_range,
        )
