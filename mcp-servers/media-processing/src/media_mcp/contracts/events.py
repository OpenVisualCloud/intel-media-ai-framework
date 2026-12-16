# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from typing import Literal, Self

from pydantic import Field, model_validator

from media_mcp.contracts.artifact import ArtifactRef, SourceTimeRange
from media_mcp.contracts.common import (
    IDEMPOTENCY_KEY_DESCRIPTION,
    WORKSPACE_ID_DESCRIPTION,
    ContractModel,
    ErrorField,
    ExecutionField,
    ExecutionMetrics,
    OperationIdField,
    ResultContractModel,
    ResultSourceField,
    StatusField,
    WarningsField,
    validate_result_state,
)
from media_mcp.contracts.source import SourceRef

#: What one analysed range may report, and — because every event may carry a thumbnail — how many
#: artifacts one call may publish. Bounded for the reason `MAX_DETECTIONS_PER_FRAME` is: the
#: structured response ceiling is 1 MiB serialized JSON
#: (`docs/using/contract-semantics.md#media-operating-envelope`), nothing downstream measures a
#: response's size, and the event list is the only field of this result that grows with what the
#: profile found.
#:
#: One bound serves both lists because a thumbnail-bearing profile publishes exactly one artifact per
#: event, so the two can never diverge. The name says what it bounds; `DetectVideoEventsService`
#: refuses a reducer's answer past it rather than truncating, because a shortened event list reads
#: exactly like a complete one.
MAX_EVENTS_PER_RESULT = 256


class DetectVideoEventsOptions(ContractModel):
    """A caller selects an installed profile and a range. It supplies no model, graph, or threshold."""

    analysis_profile_id: str = Field(min_length=1)
    analysis_profile_version: int = Field(ge=1)
    # Required: the service holds no discoverer, so there is no duration to default a range from,
    # and a caller that needs one has it from `probe_video`.
    source_range: SourceTimeRange


class DetectVideoEventsExecution(ContractModel):
    timeout_seconds: int = Field(default=300, ge=1, le=300)


class DetectVideoEventsRequest(ContractModel):
    workspace_id: str = Field(min_length=1, description=WORKSPACE_ID_DESCRIPTION)
    idempotency_key: str = Field(min_length=1, max_length=256, description=IDEMPOTENCY_KEY_DESCRIPTION)
    source: SourceRef
    options: DetectVideoEventsOptions
    execution: DetectVideoEventsExecution = Field(default_factory=DetectVideoEventsExecution)


class EventEvidence(ContractModel):
    source_id: str = Field(min_length=1)
    time_domain: Literal["source"] = "source"
    source_pts_ns: int = Field(ge=0)
    thumbnail_artifact_id: str | None = None


class VideoEvent(ContractModel):
    """One profile-defined event. `event_type` is namespaced by the profile's taxonomy.

    An event is evidence of the type it names and nothing more — for the first profile, a shot-like
    rim event rather than a made basket — and `confidence` is a detection confidence, never an
    outcome probability.
    """

    event_id: str = Field(
        min_length=1,
        description=(
            "Identifier for this event, derived from the source's checksum, the analysis profile and "
            "its version, and the event's own timestamp. **Safe to key on across calls**: the same "
            "source analysed with the same profile reports the same value every time, and two "
            "different sources never share one. A published thumbnail carries this same value as its "
            "artifact id."
        ),
    )
    event_taxonomy: str = Field(min_length=1)
    event_taxonomy_version: int = Field(ge=1)
    event_type: str = Field(min_length=1)
    source_pts_ns: int = Field(ge=0)
    source_range: SourceTimeRange
    confidence: float = Field(ge=0, le=1)
    evidence: EventEvidence
    thumbnail: ArtifactRef | None = None


class AnalysisProfileLineage(ContractModel):
    profile_id: str
    profile_version: int
    reducer_id: str
    analysis_fps: int = Field(gt=0)
    analysis_width: int = Field(gt=0)
    analysis_height: int = Field(gt=0)
    threshold: float = Field(ge=0, le=1)


class DetectVideoEventsData(ContractModel):
    requested_source_range: SourceTimeRange
    actual_source_range: SourceTimeRange
    analysed_frame_count: int = Field(ge=0)
    events: list[VideoEvent] = Field(default_factory=list, max_length=MAX_EVENTS_PER_RESULT)


class DetectVideoEventsMetrics(ExecutionMetrics):
    bus_outcome: Literal["eos", "range-complete", "error"] | None = None
    pipeline_final_state: Literal["NULL"] | None = None


class DetectVideoEventsResult(ResultContractModel):
    status: StatusField
    operation_id: OperationIdField
    source: ResultSourceField
    data: DetectVideoEventsData | None
    artifacts: list[ArtifactRef] = Field(default_factory=list, max_length=MAX_EVENTS_PER_RESULT)
    profile: AnalysisProfileLineage | None
    warnings: WarningsField
    execution: ExecutionField
    metrics: DetectVideoEventsMetrics
    error: ErrorField

    @model_validator(mode="after")
    def validate_status_state(self) -> Self:
        validate_result_state(status=self.status, data=self.data, error=self.error)
        return self
