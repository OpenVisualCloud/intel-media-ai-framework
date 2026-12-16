# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The `detect_video_events` service: one profile-defined analysis over one authorized source.

The tool is generic; the profile decides what an event is. Two orderings are contractual rather than
incidental. The profile is resolved from the installed set **before** any media work, so an unknown
identifier or version is refused with no pipeline to report. And every thumbnail is staged and written
before any is published, so a run that fails part-way leaves nothing a caller could mistake for a
complete result.
"""

import json
from collections.abc import Callable, Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass
from hashlib import sha256
from pathlib import PurePosixPath
from secrets import token_urlsafe
from time import monotonic_ns
from typing import Literal, cast

from anyio import CancelScope, current_time, fail_after

from media_mcp.artifacts.provenance import ArtifactOrigin
from media_mcp.artifacts.workspace import (
    ArtifactPublication,
    ArtifactStore,
    ArtifactStoreError,
)
from media_mcp.contracts.artifact import ArtifactRef, SourceTimeRange
from media_mcp.contracts.common import ExecutionRef, PipelineFinalState, SourceIdentity
from media_mcp.contracts.events import (
    MAX_EVENTS_PER_RESULT,
    AnalysisProfileLineage,
    DetectVideoEventsData,
    DetectVideoEventsMetrics,
    DetectVideoEventsRequest,
    DetectVideoEventsResult,
    EventEvidence,
    VideoEvent,
)
from media_mcp.execution import LocalExecutionContext
from media_mcp.idempotency.memory import IdempotencyRepository, IdempotencyScope
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.events import (
    AnalysisProfile,
    DetectedEvent,
    EventAnalysis,
    VideoEventAnalysisCancelled,
    VideoEventAnalysisError,
    VideoEventAnalyzer,
)
from media_mcp.pipelines.operation import OperationFailure, run_idempotent_operation
from media_mcp.sources.workspace import (
    ResolvedSource,
    SourcePolicyError,
    WorkspaceSourceResolver,
)

TOOL_CONTRACT = "detect_video_events@0.1.0"
#: What the metrics contract admits. The graph runner reports the value as a plain `str`; the contract
#: model validates it when the metrics are built, so the casts below only tell the type checker what
#: that validation already enforces.
_BusOutcome = Literal["eos", "range-complete", "error"]


class AnalysisProfileUnsupported(RuntimeError):
    """An identifier or version outside the installed set, refused before any media work."""

    code = "ANALYSIS_PROFILE_UNSUPPORTED"
    retryable = False


@dataclass(frozen=True)
class _Run:
    """Everything one call carries, so the stages pass a value instead of seven parameters."""

    request: DetectVideoEventsRequest
    profile: AnalysisProfile
    resolved: ResolvedSource
    operation_id: str
    remaining_seconds: Callable[[], float]


class DetectVideoEventsService:
    def __init__(  # pylint: disable=too-many-arguments  # keyword-only collaborators, one per dependency
        self,
        *,
        execution_context: LocalExecutionContext,
        source_resolver: WorkspaceSourceResolver,
        analysis_profiles: Mapping[tuple[str, int], AnalysisProfile],
        analyzer: VideoEventAnalyzer,
        artifact_store: ArtifactStore,
        idempotency_repository: IdempotencyRepository,
        capacity: MediaOperationCapacity | None = None,
    ) -> None:
        self._execution_context = execution_context
        self._source_resolver = source_resolver
        self._analysis_profiles = dict(analysis_profiles)
        self._analyzer = analyzer
        self._artifact_store = artifact_store
        self._idempotency_repository = idempotency_repository
        self._capacity = capacity or MediaOperationCapacity(1)

    async def detect(self, request: DetectVideoEventsRequest) -> DetectVideoEventsResult:
        started_ns = monotonic_ns()
        execution = self._execution_ref(request)

        def error_result(operation_id: str, failure: OperationFailure) -> DetectVideoEventsResult:
            return self._error_result(operation_id, execution, started_ns, failure)

        if request.workspace_id != self._execution_context.workspace_handle.workspace_id:
            return error_result(token_urlsafe(18), OperationFailure.source_unavailable())
        profile = self._analysis_profiles.get(
            (request.options.analysis_profile_id, request.options.analysis_profile_version)
        )
        if profile is None:
            return error_result(
                token_urlsafe(18),
                OperationFailure.inference_stage(AnalysisProfileUnsupported("The analysis profile is not installed.")),
            )

        return await run_idempotent_operation(
            repository=self._idempotency_repository,
            scope=IdempotencyScope(
                principal_id=self._execution_context.identity.principal_id,
                tenant_id=self._execution_context.identity.tenant_id,
                workspace_id=request.workspace_id,
                tool_contract=TOOL_CONTRACT,
                key=request.idempotency_key,
            ),
            request_hash=self._request_hash(request),
            capacity=self._capacity,
            execute=lambda operation_id: self._execute(request, profile, operation_id, execution, started_ns),
            error_result=error_result,
            cancelled_error_type=VideoEventAnalysisCancelled,
        )

    async def _execute(
        self,
        request: DetectVideoEventsRequest,
        profile: AnalysisProfile,
        operation_id: str,
        execution: ExecutionRef,
        started_ns: int,
    ) -> DetectVideoEventsResult:
        # Held across the except arms so a failure raised past the lease still names the bytes it was
        # reading. A null `source` means nothing was verified, so reporting one here would say that
        # verification never happened.
        verified: ResolvedSource | None = None
        deadline: CancelScope | None = None
        try:
            with fail_after(request.execution.timeout_seconds) as deadline:
                async with self._source_resolver.lease(self._execution_context, request.source) as resolved:
                    verified = resolved
                    run = _Run(
                        request=request,
                        profile=profile,
                        resolved=resolved,
                        operation_id=operation_id,
                        remaining_seconds=lambda: deadline.deadline - current_time(),
                    )
                    return await self._analyse(run, execution, started_ns)
        except VideoEventAnalysisCancelled as error:
            # Our own deadline or the caller's cancel, and only the scope can say. The adapter's
            # cancellation is not the scope's own exception, so `fail_after` passes it through, and
            # without this it left the service as a bare cancellation of a scope already exited.
            if deadline is None or not deadline.cancel_called:
                raise
            failure = OperationFailure.deadline_exceeded(error)
        except SourcePolicyError as error:
            failure = OperationFailure.source_policy(error.code, str(error))
        except VideoEventAnalysisError as error:
            failure = OperationFailure.inference_stage(error)
        # **`TimeoutError` is a subclass of `OSError`, so it is caught first or not at all.**
        # Ordered the other way round a deadline is reported as a non-retryable artifact-write
        # failure: the caller is told its bytes could not be persisted and that retrying is
        # pointless, when its own budget ran out and a retry is exactly the remedy.
        except TimeoutError:
            failure = OperationFailure.deadline_exceeded()
        except (ArtifactStoreError, OSError) as error:
            failure = OperationFailure.artifact_write_error(error)
        return self._error_result(
            operation_id,
            execution,
            started_ns,
            failure,  # pylint: disable=used-before-assignment  # every except arm above assigns it or raises; the try body returns
            source=None if verified is None else self._source_identity(request, verified),
        )

    async def _analyse(self, run: _Run, execution: ExecutionRef, started_ns: int) -> DetectVideoEventsResult:
        requested = run.request.options.source_range
        analysis = await self._analyzer.analyze(
            run.resolved.path,
            run.profile,
            requested.start_ns,
            requested.end_ns,
            run.remaining_seconds(),
        )
        detected = run.profile.reduce(analysis.frames)
        unreportable = self._unreportable_event_set(analysis, detected)
        if unreportable is not None:
            return self._error_result(
                run.operation_id,
                execution,
                started_ns,
                unreportable,
                source=self._source_identity(run.request, run.resolved),
            )
        events, artifacts = await self._publish(run, detected)
        return DetectVideoEventsResult(  # pyright: ignore[reportCallIssue]  # the default of `warnings` sits in its Annotated Field, which pyright does not read
            status="ok",
            operation_id=run.operation_id,
            source=self._source_identity(run.request, run.resolved),
            data=DetectVideoEventsData(
                requested_source_range=requested,
                actual_source_range=self._actual_range(analysis, requested),
                analysed_frame_count=len(analysis.frames),
                events=list(events),
            ),
            artifacts=list(artifacts),
            profile=self._profile_lineage(run.profile),
            execution=execution,
            metrics=DetectVideoEventsMetrics(
                elapsed_ns=monotonic_ns() - started_ns,
                bus_outcome=cast(_BusOutcome, analysis.bus_outcome),
                pipeline_final_state=cast(PipelineFinalState, analysis.pipeline_final_state),
            ),
        )

    @staticmethod
    def _unreportable_event_set(
        analysis: EventAnalysis, detected: tuple[DetectedEvent, ...]
    ) -> OperationFailure | None:
        """Refuse a range whose events do not fit the result, rather than shortening the list.

        The contract bounds the event count because the frozen 1 MiB response ceiling does, and a
        caller reading a truncated list has no way to know it was truncated — it would read as
        everything the profile found. This is the same refusal `detect_objects` makes for an
        overfull frame, and it is decided here, before `_publish`, because publishing first would
        finalize a thumbnail per event and only then discover the result cannot be built.

        Unlike this tool's other refusals it is not the analysis stage failing: the stage ran and
        answered. The category is what the caller's next step depends on, and here it is the analysed
        media that one response cannot describe, so the message names the option that changes that.
        """
        if len(detected) <= MAX_EVENTS_PER_RESULT:
            return None
        return OperationFailure(
            code="UNSUPPORTED_MEDIA",
            category="media",
            message=(
                f"The analysed range holds more than {MAX_EVENTS_PER_RESULT} events, which is "
                "more than one response can carry. Retry over a shorter source range."
            ),
            bus_outcome=analysis.bus_outcome,
            pipeline_final_state=analysis.pipeline_final_state,
        )

    async def _publish(
        self, run: _Run, detected: tuple[DetectedEvent, ...]
    ) -> tuple[tuple[VideoEvent, ...], tuple[ArtifactRef, ...]]:
        identities = [self._event_id(run, event.source_pts_ns) for event in detected]
        thumbnails: tuple[ArtifactRef | None, ...] = (None,) * len(detected)
        published: tuple[ArtifactRef, ...] = ()
        if detected and run.profile.thumbnails_required:
            published = await self._finalize_thumbnails(run, detected, identities)
            thumbnails = published
        return (
            tuple(
                self._event(run.profile, event, identity, thumbnail, run.resolved.source_id)
                for event, identity, thumbnail in zip(detected, identities, thumbnails, strict=True)
            ),
            published,
        )

    async def _finalize_thumbnails(
        self, run: _Run, detected: tuple[DetectedEvent, ...], identities: list[str]
    ) -> tuple[ArtifactRef, ...]:
        async with AsyncExitStack() as stack:
            staged = []
            for event in detected:
                item = await stack.enter_async_context(self._artifact_store.stage(self._execution_context))
                item.path.write_bytes(
                    await self._analyzer.capture_frame(
                        run.resolved.path,
                        run.profile,
                        event.source_pts_ns,
                        run.remaining_seconds(),
                    )
                )
                staged.append(item)
            source = self._source_identity(run.request, run.resolved)
            stored = await self._artifact_store.finalize_many(
                self._execution_context,
                tuple(
                    ArtifactPublication(
                        staged=item,
                        relative_path=PurePosixPath("events", f"{identity}.jpg"),
                        origin=ArtifactOrigin(
                            artifact_id=identity,
                            media_type="image/jpeg",
                            source_range=self._instant(event.source_pts_ns),
                            source=source,
                            tool_contract=TOOL_CONTRACT,
                        ),
                    )
                    for item, identity, event in zip(staged, identities, detected, strict=True)
                ),
            )
        return tuple(
            ArtifactRef(
                artifact_id=identity,
                uri=item.uri,
                media_type="image/jpeg",
                size_bytes=item.size_bytes,
                sha256=f"sha256:{item.sha256}",
                source_range=self._instant(event.source_pts_ns),
            )
            for item, identity, event in zip(stored, identities, detected, strict=True)
        )

    @staticmethod
    def _source_identity(request: DetectVideoEventsRequest, resolved: ResolvedSource) -> SourceIdentity:
        """One definition, so a success and a failure describe the source the same way."""
        return SourceIdentity(
            uri=request.source.uri,
            source_id=resolved.source_id,
            sha256=resolved.sha256,
            size_bytes=resolved.size_bytes,
        )

    @staticmethod
    def _instant(source_pts_ns: int) -> SourceTimeRange:
        """A point in source time, as the half-open range the artifact contract requires."""
        return SourceTimeRange(start_ns=source_pts_ns, end_ns=source_pts_ns + 1)

    @classmethod
    def _event(
        cls,
        profile: AnalysisProfile,
        event: DetectedEvent,
        event_id: str,
        thumbnail: ArtifactRef | None,
        source_id: str,
    ) -> VideoEvent:
        return VideoEvent(
            event_id=event_id,
            event_taxonomy=profile.event_taxonomy,
            event_taxonomy_version=profile.event_taxonomy_version,
            event_type=event.event_type,
            source_pts_ns=event.source_pts_ns,
            source_range=cls._instant(event.source_pts_ns),
            confidence=event.confidence,
            evidence=EventEvidence(
                # The source's content digest, as every other tool's evidence carries. An event citing
                # its own identity here would support nothing.
                source_id=source_id,
                source_pts_ns=event.source_pts_ns,
                thumbnail_artifact_id=None if thumbnail is None else thumbnail.artifact_id,
            ),
            thumbnail=thumbnail,
        )

    @staticmethod
    def _profile_lineage(profile: AnalysisProfile) -> AnalysisProfileLineage:
        return AnalysisProfileLineage(
            profile_id=profile.profile_id,
            profile_version=profile.profile_version,
            reducer_id=profile.reducer_id,
            analysis_fps=profile.analysis_fps,
            analysis_width=profile.analysis_width,
            analysis_height=profile.analysis_height,
            threshold=profile.threshold,
        )

    @classmethod
    def _actual_range(cls, analysis: EventAnalysis, requested: SourceTimeRange) -> SourceTimeRange:
        """What was analysed, which a keyframe-snapped start and an early end both move."""
        if not analysis.frames:
            return cls._instant(requested.start_ns)
        return SourceTimeRange(
            start_ns=analysis.frames[0].source_pts_ns,
            end_ns=analysis.frames[-1].source_pts_ns + 1,
        )

    @staticmethod
    def _event_id(run: _Run, source_pts_ns: int) -> str:
        # Deterministic under the effective source, profile, and time, so an equivalent call
        # republishes the same identity rather than minting a new one.
        payload = "|".join(
            (
                run.resolved.sha256,
                run.request.options.analysis_profile_id,
                str(run.request.options.analysis_profile_version),
                str(source_pts_ns),
            )
        )
        return sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _request_hash(request: DetectVideoEventsRequest) -> str:
        payload = request.model_dump(mode="json")
        payload.pop("idempotency_key")
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return sha256(canonical).hexdigest()

    @staticmethod
    def _execution_ref(request: DetectVideoEventsRequest) -> ExecutionRef:
        """Built before the first possible failure, so even the earliest error carries lineage.

        The analysis runs a local model, so the answer is `model_bound` — a caller reads this field to
        decide whether a stored result is a fact about the source or a model's opinion to re-derive
        when the model changes. The profile identity comes from the request rather than from a
        resolved profile, because an error result exists for calls that never resolved one, and a
        `model_bound` result naming no profile would be lineage a caller cannot act on.
        """
        return ExecutionRef(
            tool_contract=TOOL_CONTRACT,
            pipeline="dlstreamer-profile-event-analysis",
            configuration=(f"{request.options.analysis_profile_id}@{request.options.analysis_profile_version}"),
            reproducibility="model_bound",
            model_profile=request.options.analysis_profile_id,
        )

    def _error_result(
        self,
        operation_id: str,
        execution: ExecutionRef,
        started_ns: int,
        failure: OperationFailure,
        *,
        source: SourceIdentity | None = None,
    ) -> DetectVideoEventsResult:
        return DetectVideoEventsResult(  # pyright: ignore[reportCallIssue]  # the defaults of `warnings` and `error` sit in their Annotated Fields, which pyright does not read
            status=failure.status,
            operation_id=operation_id,
            source=source,
            data=None,
            profile=None,
            execution=execution,
            metrics=DetectVideoEventsMetrics(
                elapsed_ns=monotonic_ns() - started_ns,
                bus_outcome=cast(_BusOutcome | None, failure.bus_outcome),
                pipeline_final_state=cast(PipelineFinalState | None, failure.pipeline_final_state),
            ),
            error=failure.structured_error,
        )
