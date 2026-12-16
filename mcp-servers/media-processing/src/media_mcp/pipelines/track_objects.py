# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The `track_objects` service: people followed through one bounded range of one authorized video.

The order of side effects is the one every artifact-producing tool follows, and each step here
refuses before the next one starts:

1. the workspace, then both profile identities against the installed set — refused with no source
   opened and no idempotency record;
2. under the idempotency protocol and the capacity gate, the source is authorized and its checksum
   verified;
3. both profiles' bytes are verified, and then a deployment's re-ID override is re-verified — so a
   fine-tune whose bytes changed is refused with `MODEL_PROFILE_UNAVAILABLE` before any pipeline;
4. only then does media work begin: one request-owned pipeline, then association and assembly.

The analysis runs on a worker thread the cancellation waits for (the adapter's), and so do
association and assembly, which are pure Python over a few hundred frames: they must not hold the
event loop, and they own no native state, so they are bounded by the same deadline rather than a
second one.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from secrets import token_urlsafe
from time import monotonic_ns
from typing import Literal, cast

from anyio import CancelScope, current_time, fail_after, to_thread

from media_mcp.assets.admission import AssetAdmissionError
from media_mcp.contracts.common import ExecutionRef, PipelineFinalState, SourceIdentity
from media_mcp.contracts.tracks import (
    RESPONSE_CEILING_BYTES,
    TrackingLineage,
    TrackingModelLineage,
    TrackObjectsMetrics,
    TrackObjectsRequest,
    TrackObjectsResult,
)
from media_mcp.execution import LocalExecutionContext
from media_mcp.idempotency.memory import IdempotencyRepository, IdempotencyScope
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.models import (
    ModelProfileError,
    ModelProfileResolver,
    ResolvedModelProfile,
)
from media_mcp.pipelines.operation import OperationFailure, run_idempotent_operation
from media_mcp.pipelines.track_assembly import (
    PoseSelection,
    TrackResultUnsupported,
    associate,
    build_data,
)
from media_mcp.pipelines.tracker import TRACKER_ID
from media_mcp.pipelines.tracks import (
    DEFAULT_FEATURE_INTERVAL,
    FEATURE_INTERVALS,
    InferenceStage,
    ReidWeightsOverride,
    TrackingAnalysis,
    TrackingAnalysisRequest,
    TrackingAnalyzer,
    TrackingCancelled,
    TrackingError,
    VerifiedReidWeights,
)
from media_mcp.sources.workspace import (
    ResolvedSource,
    SourcePolicyError,
    WorkspaceSourceResolver,
)

TOOL_CONTRACT = "track_objects@0.1.0"
#: What the metrics contract admits. The graph runner reports the value as a plain `str`; the contract
#: model validates it when the metrics are built, so the casts below only tell the type checker what
#: that validation already enforces.
_BusOutcome = Literal["eos", "range-complete", "error", "cancelled"]
PIPELINE = "dlstreamer-pose-reid-tracking"

#: Detections shorter than this are not tracked, as the PoC tracker's inputs were not: a person under
#: 40 pixels tall is a far-court spectator far more often than a player.
MIN_BOX_HEIGHT_PX = 40.0

#: Where the per-frame feature interval comes from, and why it is bounded: `tracks.FEATURE_INTERVALS`.
#: It changes tracks, slightly, and only through camera motion. Colour feeds the colour summary alone,
#: because the tracker runs without a group gate (`track_assembly.py`); but the interval also sets how
#: often camera-motion corners are re-detected, and re-detecting every third frame rather than every
#: frame changed 11 of 71,796 tracker links on the Bristol dev windows. So it is part of the
#: configuration every result names (`_execution_ref`).


class TrackingProfileUnsupported(RuntimeError):
    """A profile identifier or version outside the installed set, refused before any media work."""

    code = "ANALYSIS_PROFILE_UNSUPPORTED"
    retryable = False


@dataclass(frozen=True)
class _Profiles:
    detector: ResolvedModelProfile
    reid: ResolvedModelProfile
    override: VerifiedReidWeights | None


@dataclass(frozen=True)
class _Resolvers:
    detector: ModelProfileResolver
    reid: ModelProfileResolver


@dataclass(frozen=True)
class TrackingModels:
    """What a deployment tracks with: both installed profile sets, the analyzer, and its overrides.

    One value because these arrive together and gate the tool together — a server is offered
    `track_objects` only when there is a pose profile and a re-ID profile to track with.
    """

    detection_profiles: Mapping[tuple[str, int], ModelProfileResolver]
    reid_profiles: Mapping[tuple[str, int], ModelProfileResolver]
    analyzer: TrackingAnalyzer
    reid_override: ReidWeightsOverride | None = None
    feature_interval: int = DEFAULT_FEATURE_INTERVAL

    def __post_init__(self) -> None:
        if self.feature_interval not in FEATURE_INTERVALS:
            raise ValueError(f"feature_interval must be one of {FEATURE_INTERVALS}")


class TrackObjectsService:
    def __init__(
        self,
        *,
        execution_context: LocalExecutionContext,
        source_resolver: WorkspaceSourceResolver,
        idempotency_repository: IdempotencyRepository,
        models: TrackingModels,
        capacity: MediaOperationCapacity | None = None,
    ) -> None:
        self._execution_context = execution_context
        self._source_resolver = source_resolver
        self._detection_profiles = dict(models.detection_profiles)
        self._reid_profiles = dict(models.reid_profiles)
        self._analyzer = models.analyzer
        self._idempotency_repository = idempotency_repository
        self._capacity = capacity or MediaOperationCapacity(1)
        self._reid_override = models.reid_override
        self._feature_interval = models.feature_interval

    async def track(self, request: TrackObjectsRequest) -> TrackObjectsResult:
        call = _Call(execution=self._execution_ref(request), started_ns=monotonic_ns())

        def error_result(operation_id: str, failure: OperationFailure) -> TrackObjectsResult:
            # Read when the result is built, so a cancellation recorded by the idempotency protocol
            # still names the source and lineage the call had verified by then.
            return call.outcome(operation_id).failed(failure)

        if request.workspace_id != self._execution_context.workspace_handle.workspace_id:
            return error_result(token_urlsafe(18), OperationFailure.source_unavailable())
        resolvers = self._resolvers(request)
        if resolvers is None:
            return error_result(
                token_urlsafe(18),
                OperationFailure.inference_stage(TrackingProfileUnsupported("A tracking profile is not installed.")),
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
            request_hash=_request_hash(request),
            capacity=self._capacity,
            execute=lambda operation_id: self._execute(request, resolvers, operation_id, call),
            error_result=error_result,
            cancelled_error_type=TrackingCancelled,
        )

    def _resolvers(self, request: TrackObjectsRequest) -> _Resolvers | None:
        options = request.options
        detector = self._detection_profiles.get((options.detection_profile_id, options.detection_profile_version))
        reid = self._reid_profiles.get((options.reid_profile_id, options.reid_profile_version))
        if detector is None or reid is None:
            return None
        return _Resolvers(detector=detector, reid=reid)

    async def _execute(
        self,
        request: TrackObjectsRequest,
        resolvers: _Resolvers,
        operation_id: str,
        call: "_Call",
    ) -> TrackObjectsResult:
        deadline: CancelScope | None = None
        try:
            with fail_after(request.execution.timeout_seconds) as deadline:
                async with self._source_resolver.lease(self._execution_context, request.source) as resolved:
                    call.source = _source_identity(request, resolved)
                    profiles = await self._verified_profiles(request, resolvers)
                    call.lineage = _lineage(profiles)
                    analysis = await self._analyzer.analyze(
                        self._analysis_request(request, resolved, profiles),
                        deadline.deadline - current_time(),
                    )
                return await to_thread.run_sync(
                    self._assemble,
                    request,
                    analysis,
                    call.outcome(operation_id),
                    abandon_on_cancel=False,
                )
        except TrackingCancelled as error:
            # Our own deadline or the caller's cancel, and only the scope can say: the adapter's
            # cancellation is not the scope's exception, so `fail_after` passes it through.
            if deadline is None or not deadline.cancel_called:
                raise
            failure = OperationFailure.deadline_exceeded(error)
        except SourcePolicyError as error:
            failure = OperationFailure.source_policy(error.code, str(error))
        except (ModelProfileError, TrackingError) as error:
            failure = OperationFailure.inference_stage(error)
        except TimeoutError:
            failure = OperationFailure.deadline_exceeded()
        return call.outcome(operation_id).failed(
            failure  # pylint: disable=used-before-assignment  # every except arm assigns it or raises; the try body returns
        )

    async def _verified_profiles(self, request: TrackObjectsRequest, resolvers: _Resolvers) -> _Profiles:
        options = request.options
        detector = await resolvers.detector.resolve(
            options.detection_profile_id, profile_version=options.detection_profile_version
        )
        reid = await resolvers.reid.resolve(options.reid_profile_id, profile_version=options.reid_profile_version)
        override = await self._verified_override(reid)
        return _Profiles(detector=detector, reid=reid, override=override)

    async def _verified_override(self, reid: ResolvedModelProfile) -> VerifiedReidWeights | None:
        """Re-verify the deployment's re-ID override, when it replaces the profile asked for."""
        if self._reid_override is None:
            return None
        try:
            weights = await to_thread.run_sync(self._reid_override.verify, abandon_on_cancel=False)
        except AssetAdmissionError as error:
            raise ModelProfileError("The deployment's re-identification weights are unavailable.") from error
        manifest = reid.manifest
        if (weights.parent_profile_id, weights.parent_profile_version) != (
            manifest.profile_id,
            manifest.profile_version,
        ):
            return None
        return weights

    def _analysis_request(
        self, request: TrackObjectsRequest, resolved: ResolvedSource, profiles: _Profiles
    ) -> TrackingAnalysisRequest:
        options = request.options
        reid = _stage(profiles.reid)
        if profiles.override is not None:
            reid = InferenceStage(
                network_path=profiles.override.network_path,
                model_proc_path=None,
                device=reid.device,
                preprocessing_backend=reid.preprocessing_backend,
                threshold=None,
            )
        return TrackingAnalysisRequest(
            source_path=resolved.path,
            start_ns=options.source_range.start_ns,
            end_ns=options.source_range.end_ns,
            detector=_stage(profiles.detector),
            reid=reid,
            camera_motion_exclusions=tuple(
                (box.x_min, box.y_min, box.x_max, box.y_max) for box in options.camera_motion_exclusions
            ),
            colour_every=self._feature_interval,
            corners_every=self._feature_interval,
            min_box_height_px=MIN_BOX_HEIGHT_PX,
        )

    @staticmethod
    def _assemble(request: TrackObjectsRequest, analysis: TrackingAnalysis, outcome: "_Outcome") -> TrackObjectsResult:
        """Association and the reply, or the typed refusal; runs on a worker thread."""
        if not analysis.frames:
            return outcome.failed(
                _model_stage_refusal(
                    "FRAME_NOT_FOUND",
                    "No frame of the source lies inside the requested range.",
                    analysis,
                )
            )
        try:
            # The contract's count bounds are derived to keep a reply under the response ceiling;
            # measuring the serialized reply is the check that they did.
            data = build_data(
                analysis,
                associate(analysis.frames),
                requested=request.options.source_range,
                pose=PoseSelection(
                    keypoint_ranges=request.options.keypoint_ranges,
                    torso_every=request.options.torso_every_frames,
                ),
                appearance=request.options.appearance,
            )
            result = outcome.succeeded(data, analysis)
            if len(result.model_dump_json().encode("utf-8")) > RESPONSE_CEILING_BYTES:
                raise TrackResultUnsupported(
                    "The tracking result is larger than one response may be. Retry over a shorter source range."
                )
        except TrackResultUnsupported as error:
            return outcome.failed(_model_stage_refusal(error.code, str(error), analysis))
        return result

    def _execution_ref(self, request: TrackObjectsRequest) -> ExecutionRef:
        """Built before the first possible failure, naming the detector as the one profile slot.

        The configuration names both profiles, the tracker, and this deployment's feature interval,
        because each of them can change a track.
        """
        options = request.options
        return ExecutionRef(
            tool_contract=TOOL_CONTRACT,
            pipeline=PIPELINE,
            configuration=(
                f"{options.detection_profile_id}@{options.detection_profile_version}+"
                f"{options.reid_profile_id}@{options.reid_profile_version}+{TRACKER_ID}+"
                f"features-every-{self._feature_interval}"
            ),
            reproducibility="model_bound",
            model_profile=options.detection_profile_id,
        )


@dataclass
class _Call:
    """One call's identity, and what its stages have established so far.

    Mutable on purpose and per call: every terminal result — including the cancelled one the
    idempotency protocol records outside `_execute` — reports the verified source once the lease
    verified it, and the lineage once both profiles and any override verified.
    """

    execution: ExecutionRef
    started_ns: int
    source: SourceIdentity | None = None
    lineage: TrackingLineage | None = None

    def outcome(self, operation_id: str) -> "_Outcome":
        return _Outcome(operation_id, self.execution, self.started_ns, self.source, self.lineage)


@dataclass(frozen=True)
class _Outcome:
    """What every terminal result of one call shares, so the assembly builds either kind."""

    operation_id: str
    execution: ExecutionRef
    started_ns: int
    source: SourceIdentity | None
    lineage: TrackingLineage | None

    def succeeded(self, data, analysis: TrackingAnalysis) -> TrackObjectsResult:
        return TrackObjectsResult(  # pyright: ignore[reportCallIssue]  # the default of `warnings` sits in its Annotated Field, which pyright does not read
            status="ok",
            operation_id=self.operation_id,
            source=self.source,
            data=data,
            lineage=self.lineage,
            execution=self.execution,
            metrics=TrackObjectsMetrics(
                elapsed_ns=monotonic_ns() - self.started_ns,
                bus_outcome=cast(_BusOutcome, analysis.bus_outcome),
                pipeline_final_state=cast(PipelineFinalState, analysis.pipeline_final_state),
            ),
        )

    def failed(self, failure: OperationFailure) -> TrackObjectsResult:
        return TrackObjectsResult(  # pyright: ignore[reportCallIssue]  # the defaults of `warnings` and `error` sit in their Annotated Fields, which pyright does not read
            status=failure.status,
            operation_id=self.operation_id,
            source=self.source,
            data=None,
            lineage=self.lineage,
            execution=self.execution,
            metrics=TrackObjectsMetrics(
                elapsed_ns=monotonic_ns() - self.started_ns,
                bus_outcome=cast(_BusOutcome | None, failure.bus_outcome),
                pipeline_final_state=cast(PipelineFinalState | None, failure.pipeline_final_state),
            ),
            error=failure.structured_error,
        )


def _model_stage_refusal(code: str, message: str, analysis: TrackingAnalysis) -> OperationFailure:
    """A refusal decided after the models ran: `inference`, whatever the code says about media.

    One category for every failure past the source checks, as `docs/using/error-codes.md` states for
    `detect_objects`: the adapter's own refusals arrive through `OperationFailure.inference_stage`,
    and these — an empty range, a reply past a bound — are decided by the same stage.
    """
    return OperationFailure(
        code=code,
        category="inference",
        message=message,
        bus_outcome=analysis.bus_outcome,
        pipeline_final_state=analysis.pipeline_final_state,
    )


def _stage(profile: ResolvedModelProfile) -> InferenceStage:
    manifest = profile.manifest
    return InferenceStage(
        network_path=profile.network_path,
        model_proc_path=profile.model_proc_path,
        device=manifest.inference.device,
        preprocessing_backend=manifest.inference.preprocessing_backend,
        threshold=manifest.inference.threshold,
    )


def _lineage(profiles: _Profiles) -> TrackingLineage:
    detector, reid, override = profiles.detector, profiles.reid, profiles.override
    return TrackingLineage(
        detector=_model_lineage(detector),
        reid=(
            _model_lineage(reid)
            if override is None
            else TrackingModelLineage(
                profile_id=override.parent_profile_id,
                profile_version=override.parent_profile_version,
                sha256=override.weights_sha256,
                demo_asset_id=override.asset_id,
            )
        ),
        tracker=TRACKER_ID,
    )


def _model_lineage(profile: ResolvedModelProfile) -> TrackingModelLineage:
    """From the verified document rather than the request: what answered, not what was asked for."""
    return TrackingModelLineage(
        profile_id=profile.manifest.profile_id,
        profile_version=profile.manifest.profile_version,
        sha256=profile.weights_sha256,
    )


def _source_identity(request: TrackObjectsRequest, resolved: ResolvedSource) -> SourceIdentity:
    return SourceIdentity(
        uri=request.source.uri,
        source_id=resolved.source_id,
        sha256=resolved.sha256,
        size_bytes=resolved.size_bytes,
    )


def _request_hash(request: TrackObjectsRequest) -> str:
    payload = request.model_dump(mode="json", exclude={"idempotency_key"})
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return sha256(canonical).hexdigest()
