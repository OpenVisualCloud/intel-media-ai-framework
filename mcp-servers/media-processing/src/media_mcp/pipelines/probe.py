# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The two immediate metadata reads: `probe_video` and `probe_audio`.

Both are the same operation on the same instrument — one `GstPbutils` discovery of one verified
source snapshot — and differ only in which stream type they require and which fields they report.
So the shell is written once here: authorize the workspace, admit through the shared capacity gate,
lease a verified snapshot, discover under the remaining deadline, and translate the outcome into a
typed result. A subclass supplies its contract identity, its result type, and the pure mapping from
discovered metadata onto its own data shape.

That mapping is also where each tool's required stream is enforced: a subclass raises
`MediaDiscoveryError` for the stream it cannot do without, and the shell already translates that
into the registered failure code. The check therefore stays a decision about discovered metadata,
with no pipeline of its own to report on.

Neither operation owns an idempotency key or an artifact, so nothing about them replays:
`operation.py`'s replay protocol is for the artifact producers, and these hold the capacity gate and
the deadline themselves.
"""

from collections.abc import Callable
from dataclasses import dataclass
from secrets import token_urlsafe
from time import monotonic_ns
from typing import Any, Generic, TypeVar, cast

from anyio import current_time, fail_after

from media_mcp.contracts.common import (
    ContractModel,
    ExecutionMetrics,
    ExecutionRef,
    ResultContractModel,
    SourceIdentity,
)
from media_mcp.contracts.probe import (
    AudioStream,
    ProbeAudioData,
    ProbeAudioRequest,
    ProbeAudioResult,
    ProbeAudioStream,
    ProbeRequest,
    ProbeVideoData,
    ProbeVideoRequest,
    ProbeVideoResult,
    VideoStream,
)
from media_mcp.execution import LocalExecutionContext
from media_mcp.pipelines.capacity import CapacityExceeded, MediaOperationCapacity
from media_mcp.pipelines.discover import (
    DiscoveredMedia,
    MediaDiscoverer,
    MediaDiscoveryError,
)
from media_mcp.pipelines.operation import OperationFailure
from media_mcp.sources.workspace import (
    ResolvedSource,
    SourcePolicyError,
    WorkspaceSourceResolver,
)

DISCOVERY_PIPELINE = "media-discoverer"
DISCOVERY_CONFIGURATION = "finite-video-poc-v1"
VIDEO_TOOL_CONTRACT = "probe_video@0.1.0"
AUDIO_TOOL_CONTRACT = "probe_audio@0.1.0"

RequestT = TypeVar("RequestT", bound=ProbeRequest)
ResultT = TypeVar("ResultT", bound=ResultContractModel)


@dataclass(frozen=True)
class _Attempt:
    """One probe call's identity, lineage, and start time.

    Built before the first possible failure, so even a request refused at the authorization
    boundary carries the same execution lineage a successful one does.
    """

    operation_id: str
    execution: ExecutionRef
    started_ns: int

    def metrics(self) -> ExecutionMetrics:
        return ExecutionMetrics(elapsed_ns=monotonic_ns() - self.started_ns)


class _MetadataProbeService(Generic[RequestT, ResultT]):
    """The immediate read both probes share. Subclasses supply the three values that differ."""

    tool_contract: str
    result_type: type[ResultT]

    def __init__(
        self,
        *,
        execution_context: LocalExecutionContext,
        source_resolver: WorkspaceSourceResolver,
        discoverer: MediaDiscoverer,
        capacity: MediaOperationCapacity | None = None,
    ) -> None:
        self._execution_context = execution_context
        self._source_resolver = source_resolver
        self._discoverer = discoverer
        # Discovery opens a pipeline of its own, so it is admitted through the same boundary
        # as the artifact-producing operations. An unsupplied limiter is this service's own
        # single slot rather than no limit at all: `create_server` passes the process-wide one
        # so every tool shares it, and a service built directly still cannot exceed it.
        self._capacity = capacity or MediaOperationCapacity(1)

    def _data(self, discovered: DiscoveredMedia) -> ContractModel:
        """This tool's data shape, or `MediaDiscoveryError` when its required stream is absent."""

        raise NotImplementedError

    async def probe(self, request: RequestT) -> ResultT:
        attempt = _Attempt(
            operation_id=token_urlsafe(18),
            execution=ExecutionRef(
                tool_contract=self.tool_contract,
                pipeline=DISCOVERY_PIPELINE,
                configuration=DISCOVERY_CONFIGURATION,
                reproducibility="deterministic",
            ),
            started_ns=monotonic_ns(),
        )
        if request.workspace_id != self._execution_context.workspace_handle.workspace_id:
            return self._error_result(attempt, None, OperationFailure.source_unavailable())

        resolved_for_error: ResolvedSource | None = None
        try:
            with fail_after(request.execution.timeout_seconds) as deadline_scope:
                async with self._capacity.admit():
                    async with self._source_resolver.lease(self._execution_context, request.source) as resolved:
                        resolved_for_error = resolved
                        return await self._probe_resolved(request, attempt, resolved, deadline_scope.deadline)
        except CapacityExceeded:
            return self._error_result(attempt, None, OperationFailure.capacity_exceeded())
        except SourcePolicyError as error:
            return self._error_result(attempt, None, OperationFailure.source_policy(error.code, str(error)))
        except TimeoutError:
            return self._error_result(
                attempt,
                self._optional_source_identity(request, resolved_for_error),
                OperationFailure.deadline_exceeded(),
            )

    async def _probe_resolved(
        self,
        request: RequestT,
        attempt: _Attempt,
        resolved: ResolvedSource,
        deadline: float,
    ) -> ResultT:
        source = self._source_identity(request, resolved)
        try:
            remaining_seconds = deadline - current_time()
            if remaining_seconds <= 0:
                raise TimeoutError
            discovered = await self._discoverer.discover(resolved.path, remaining_seconds)
            data = self._data(discovered)
        except MediaDiscoveryError as error:
            return self._error_result(attempt, source, OperationFailure.media_stage(error))
        return self._new_result(
            status="ok",
            operation_id=attempt.operation_id,
            source=source,
            data=data,
            execution=attempt.execution,
            metrics=attempt.metrics(),
        )

    def _new_result(self, **fields: Any) -> ResultT:
        # `ResultT` is bounded by the base model, which declares no envelope fields; each concrete
        # result type does, so the call is typed as the keyword constructor it is at runtime.
        return cast(Callable[..., ResultT], self.result_type)(**fields)

    @staticmethod
    def _source_identity(request: RequestT, resolved: ResolvedSource) -> SourceIdentity:
        return SourceIdentity(
            uri=request.source.uri,
            source_id=resolved.source_id,
            sha256=resolved.sha256,
            size_bytes=resolved.size_bytes,
        )

    @classmethod
    def _optional_source_identity(cls, request: RequestT, resolved: ResolvedSource | None) -> SourceIdentity | None:
        if resolved is None:
            return None
        return cls._source_identity(request, resolved)

    def _error_result(
        self,
        attempt: _Attempt,
        source: SourceIdentity | None,
        failure: OperationFailure,
    ) -> ResultT:
        return self._new_result(
            status="error",
            operation_id=attempt.operation_id,
            source=source,
            data=None,
            execution=attempt.execution,
            metrics=attempt.metrics(),
            error=failure.structured_error,
        )


class ProbeVideoService(_MetadataProbeService[ProbeVideoRequest, ProbeVideoResult]):
    tool_contract = VIDEO_TOOL_CONTRACT
    result_type = ProbeVideoResult

    def _data(self, discovered: DiscoveredMedia) -> ProbeVideoData:
        if not discovered.video_streams:
            raise MediaDiscoveryError(
                "NO_VIDEO_STREAM",
                "The media source does not contain a video stream.",
            )
        return ProbeVideoData(
            container=discovered.container,
            duration_ns=discovered.duration_ns,
            seekable=discovered.seekable,
            has_audio=bool(discovered.audio_streams),
            video_streams=[
                VideoStream(
                    index=stream.index,
                    codec=stream.codec,
                    width=stream.width,
                    height=stream.height,
                    frame_rate_numerator=stream.frame_rate_numerator,
                    frame_rate_denominator=stream.frame_rate_denominator,
                    pixel_aspect_ratio_numerator=stream.pixel_aspect_ratio_numerator,
                    pixel_aspect_ratio_denominator=(stream.pixel_aspect_ratio_denominator),
                    variable_frame_rate=stream.variable_frame_rate,
                )
                for stream in discovered.video_streams
            ],
            audio_streams=[
                AudioStream(
                    index=stream.index,
                    codec=stream.codec,
                    channels=stream.channels,
                    sample_rate_hz=stream.sample_rate_hz,
                )
                for stream in discovered.audio_streams
            ],
        )


class ProbeAudioService(_MetadataProbeService[ProbeAudioRequest, ProbeAudioResult]):
    tool_contract = AUDIO_TOOL_CONTRACT
    result_type = ProbeAudioResult

    def _data(self, discovered: DiscoveredMedia) -> ProbeAudioData:
        if not discovered.audio_streams:
            raise MediaDiscoveryError(
                "NO_AUDIO_STREAM",
                "The media source does not contain an audio stream.",
            )
        return ProbeAudioData(
            container=discovered.container,
            duration_ns=discovered.duration_ns,
            seekable=discovered.seekable,
            has_video=bool(discovered.video_streams),
            audio_streams=[
                ProbeAudioStream(
                    index=stream.index,
                    codec=stream.codec,
                    channels=stream.channels,
                    sample_rate_hz=stream.sample_rate_hz,
                    bitrate_bps=stream.bitrate_bps,
                )
                for stream in discovered.audio_streams
            ],
        )
