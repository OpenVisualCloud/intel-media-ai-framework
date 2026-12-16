# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Typed contracts for the curation-time evidence-bound summary.

They cover evidence selection, summary-capability orchestration, structural citation validation,
and package inclusion. They do not cover the model, the semantic quality thresholds, or the shared
summary schema.

The structural floor enforced here is deliberately narrow and checkable: every claim cites at
least one piece of evidence that was actually submitted, and no claim spans two sources. Anything
softer than that is a quality judgement for model-quality evaluation, not for these contracts.
"""

from typing import Literal, Self

from pydantic import Field, model_validator

from media_mcp.contracts.artifact import SourceTimeRange
from media_mcp.contracts.caption import validate_no_inline_media_data_uri
from media_mcp.contracts.common import (
    ContractModel,
    ErrorField,
    ResultContractModel,
    SourceClassification,
    StatusField,
    WarningsField,
    validate_result_state,
)

EvidenceModality = Literal["speech", "visual"]


class SummaryModelProfilePolicy(ContractModel):
    profile_alias: str = Field(min_length=1)
    allowed_classifications: frozenset[SourceClassification] = Field(min_length=1)


class SelectedEvidence(ContractModel):
    """One authorized timeline observation offered to the summary capability."""

    evidence_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    modality: EvidenceModality
    text: str = Field(min_length=1, max_length=10_000)
    source_range: SourceTimeRange


class SummaryClaim(ContractModel):
    claim_id: str = Field(min_length=1)
    text: str = Field(min_length=1, max_length=10_000)
    evidence_ids: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def reject_inline_media(self) -> Self:
        validate_no_inline_media_data_uri(self.text)
        return self


class GroundedSummary(ContractModel):
    source_id: str = Field(min_length=1)
    claims: list[SummaryClaim] = Field(min_length=1)
    cites_modalities: frozenset[EvidenceModality] = Field(min_length=1)


class SummaryExecutionLineage(ContractModel):
    contract_version: str = Field(min_length=1)
    tool_contract: str = Field(min_length=1)
    model: str = Field(min_length=1)
    model_revision: str = Field(min_length=1)
    model_profile: str = Field(min_length=1)
    prompt_profile: str = Field(min_length=1)
    prompt_profile_version: str = Field(min_length=1)
    prompt_profile_sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    reproducibility: Literal["model_bound"] = "model_bound"


class SummaryResult(ResultContractModel):
    status: StatusField
    data: GroundedSummary | None
    execution: SummaryExecutionLineage | None = None
    warnings: WarningsField
    error: ErrorField

    @model_validator(mode="after")
    def validate_status_state(self) -> Self:
        validate_result_state(status=self.status, data=self.data, error=self.error)
        if self.status in {"ok", "partial"}:
            if self.execution is None:
                raise ValueError("a summary requires external model and prompt lineage")
        elif self.execution is not None:
            raise ValueError(f"{self.status} results carry no lineage")
        return self
