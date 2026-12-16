# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The workspace handle, and the inventory of sources a caller may address inside it.

The inventory is half of this repository's own source contract. A media tool takes a controlled URI
plus the source's expected SHA-256 and verifies the digest before reading a byte, so a caller that
cannot obtain that digest cannot make a single call — and nothing else in the system can supply it,
because the digest is a statement about bytes this server is the one verifying. Publishing what is
addressable, digest included, is therefore this server's own boundary rather than another team's
work.
"""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from media_mcp.contracts.common import (
    ContractModel,
    ErrorField,
    ExecutionMetrics,
    OperationIdField,
    ResultContractModel,
    StatusField,
    WarningsField,
    validate_result_state,
)


class WorkspaceHandle(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    workspace_id: str = Field(min_length=22, pattern=r"^[A-Za-z0-9_-]+$")


class WorkspaceSource(ContractModel):
    """One addressable source, shaped as **exactly the `source` argument a media tool takes**.

    The two fields are a `SourceRef`, so a caller copies them through rather than constructing
    either. That is deliberate: a digest a caller computed itself is a second opinion about the same
    bytes, and an invented one is refused by the source policy, so copy-through is the only path that
    both works and means anything. `size_bytes` is beside them because it is what a caller checks a
    request against before spending a call on a source over the operating envelope.
    """

    uri: str = Field(
        description=(
            "Pass this as source.uri, unchanged. It is a workspace://inputs/<name> address and never a filesystem path."
        )
    )
    expected_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description=(
            "Pass this as source.expected_sha256, unchanged: 64 lowercase hexadecimal characters "
            "with no sha256: prefix. Never compute your own — an invented digest is refused."
        ),
    )
    size_bytes: int = Field(
        ge=0,
        description=(
            "How large the source is, so a caller can check it against a tool's limits before "
            "spending a call on a source over the operating envelope."
        ),
    )


class WorkspaceSourcesData(ContractModel):
    """What is addressable in the served workspace, in a stable order.

    `truncated` is honest rather than decorative: the listing is bounded, so a directory holding more
    than the bound returns a prefix and says so instead of hashing an unbounded set. No host path
    appears here — the URIs are the addressing scheme, and a filesystem path in a reply would be a
    second, unverifiable way to name the same file.
    """

    workspace_id: str = Field(
        description=(
            "The workspace this server serves. You do not need it to call anything — every media "
            "tool addresses this workspace when the argument is absent — so pass it back only to "
            "have a later call refused if the server has been restarted onto a different one."
        )
    )
    sources: list[WorkspaceSource] = Field(
        description=(
            "Every source you may address, in name order. Empty when the input folder holds no "
            "usable file, which is an answer rather than a failure."
        )
    )
    truncated: bool = Field(
        description=(
            "True when the folder held more sources than this listing returns. The bound is 32, and "
            "there is no pagination cursor: reduce what is in the folder rather than asking again."
        )
    )


class ListWorkspaceInputsResult(ResultContractModel):
    """The listing's result envelope.

    It carries no `execution` lineage, and that absence is a decision. Lineage names the pipeline,
    configuration, and model that produced an observation so a caller can reproduce it; this reads a
    directory and hashes what it finds, so there is no pipeline to name and nothing to reproduce
    beyond the digests, which are themselves the answer. Naming a pipeline that never existed would
    put a fiction where every other tool puts a fact.
    """

    status: StatusField
    operation_id: OperationIdField
    data: WorkspaceSourcesData | None
    warnings: WarningsField
    metrics: ExecutionMetrics
    error: ErrorField

    @model_validator(mode="after")
    def validate_status_state(self) -> Self:
        validate_result_state(status=self.status, data=self.data, error=self.error)
        return self
