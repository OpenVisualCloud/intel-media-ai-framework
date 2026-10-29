import json
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from hashlib import sha256
from pathlib import PurePosixPath
from secrets import token_urlsafe
from time import monotonic_ns

from anyio import CancelScope, current_time, fail_after

from media_mcp.artifacts.provenance import ArtifactOrigin
from media_mcp.artifacts.workspace import (
    ArtifactPublication,
    ArtifactStore,
    ArtifactStoreError,
)
from media_mcp.contracts.artifact import ArtifactRef, SourceTimeRange
from media_mcp.contracts.common import ExecutionRef, SourceIdentity
from media_mcp.contracts.frames import (
    FrameEvidence,
    FramePipelineLineage,
    FrameSelectionMode,
    SampledFrame,
    SampleFramesData,
    SampleFramesMetrics,
    SampleFramesRequest,
    SampleFramesResult,
)
from media_mcp.execution import LocalExecutionContext
from media_mcp.idempotency.memory import IdempotencyRepository, IdempotencyScope
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.discover import (
    DiscoveredMedia,
    MediaDiscoverer,
    MediaDiscoveryError,
)
from media_mcp.pipelines.envelope import (
    MAX_SOURCE_DURATION_NS,
    validate_video_envelope,
)
from media_mcp.pipelines.frames import (
    FrameSampler,
    FrameSampling,
    FrameSamplingCancelled,
    FrameSamplingError,
    FrameSelection,
    frame_selection,
)
from media_mcp.pipelines.operation import OperationFailure, run_idempotent_operation
from media_mcp.sources.workspace import (
    ResolvedSource,
    SourcePolicyError,
    WorkspaceSourceResolver,
)

TOOL_CONTRACT = "sample_frames@0.1.0"
CONFIGURATION = "jpeg-q85-bounded-source-pts-finite-video-poc-v1"
_DECODE_TO_JPEG_ELEMENTS = [
    "decodebin3",
    "videoconvert",
    "videoscale",
    "capsfilter",
    "jpegenc",
    "appsink",
]
# One element list per selection mode, for the same reason `clip_video` keeps one per alignment: the
# result must name the graph that actually ran. `keyframe` mode pins `h264parse` because the
# access-point flag is only readable on an encoded buffer and the element that supplies it decides
# what the flag guarantees, and it pins a `capsfilter` behind the parser because the *alignment* that
# parser negotiates decides whether one buffer is one frame — an inherited `alignment=nal` would make
# every NAL its own buffer at its access unit's timestamp. Interval mode gets neither, and that is
# not only about lineage: with the parser in front of the decoder, a truncated source stalls instead
# of posting an error, turning a stable MEDIA_CORRUPT into a retryable DEADLINE_EXCEEDED for a caller
# who asked for nothing new.
PIPELINE_ELEMENTS_BY_MODE: dict[FrameSelectionMode, list[str]] = {
    "interval": ["filesrc", "qtdemux", *_DECODE_TO_JPEG_ELEMENTS],
    "keyframe": [
        "filesrc",
        "qtdemux",
        "h264parse",
        "capsfilter",
        *_DECODE_TO_JPEG_ELEMENTS,
    ],
}
RUNTIME_IMAGE = (
    "intel/dlstreamer@sha256:"
    "2380ef0ae8564e63e07bb8764d198bddee0f872ac675f52f158989a1087b34cb"
)
ProgressReporter = Callable[[float, float | None, str | None], Awaitable[None]]


@dataclass(frozen=True)
class _SamplingContext:
    """What every result of one call carries, built before the first possible failure.

    The mode travels with it because it decides the element set reported as lineage, and an error
    result has to name the pipeline that failed rather than the other mode's.
    """

    mode: FrameSelectionMode
    execution: ExecutionRef
    started_ns: int


class SampleFramesService:
    def __init__(
        self,
        *,
        execution_context: LocalExecutionContext,
        source_resolver: WorkspaceSourceResolver,
        discoverer: MediaDiscoverer,
        artifact_store: ArtifactStore,
        idempotency_repository: IdempotencyRepository,
        frame_sampler: FrameSampler,
        capacity: MediaOperationCapacity,
    ) -> None:
        self._execution_context = execution_context
        self._source_resolver = source_resolver
        self._discoverer = discoverer
        self._artifact_store = artifact_store
        self._idempotency_repository = idempotency_repository
        self._frame_sampler = frame_sampler
        self._capacity = capacity

    async def sample(
        self,
        request: SampleFramesRequest,
        progress: ProgressReporter | None = None,
    ) -> SampleFramesResult:
        context = _SamplingContext(
            mode=request.options.mode,
            execution=ExecutionRef(
                tool_contract=TOOL_CONTRACT,
                pipeline="gstreamer-frame-sampling",
                configuration=CONFIGURATION,
                reproducibility="deterministic",
            ),
            started_ns=monotonic_ns(),
        )

        def error_result(
            operation_id: str, failure: OperationFailure
        ) -> SampleFramesResult:
            return self._error_result(operation_id, context, None, failure)

        if request.workspace_id != self._execution_context.workspace_handle.workspace_id:
            return error_result(
                token_urlsafe(18), OperationFailure.source_unavailable()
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
            execute=lambda operation_id: self._execute(
                request, operation_id, context, progress
            ),
            error_result=error_result,
            cancelled_error_type=FrameSamplingCancelled,
        )

    async def _execute(
        self,
        request: SampleFramesRequest,
        operation_id: str,
        context: _SamplingContext,
        progress: ProgressReporter | None,
    ) -> SampleFramesResult:
        resolved_for_error: ResolvedSource | None = None
        sampling_for_error: FrameSampling | None = None
        deadline_scope: CancelScope | None = None

        def failed(failure: OperationFailure) -> SampleFramesResult:
            return self._error_result(
                operation_id,
                context,
                self._optional_source_identity(request, resolved_for_error),
                failure,
            )

        try:
            with fail_after(request.execution.timeout_seconds) as deadline_scope:
                async with self._source_resolver.lease(
                    self._execution_context, request.source
                ) as resolved:
                    resolved_for_error = resolved
                    source = self._source_identity(request, resolved)
                    await self._report_progress(progress, 25, "Source verified.")
                    remaining_seconds = deadline_scope.deadline - current_time()
                    if remaining_seconds <= 0:
                        raise TimeoutError
                    discovered = await self._discoverer.discover(
                        resolved.path, remaining_seconds
                    )
                    width, height = self._validate_discovered_media(
                        discovered, request
                    )
                    await self._report_progress(progress, 40, "Media admitted.")
                    selection = self._selection(request)
                    async with AsyncExitStack() as stack:
                        staged = tuple(
                            [
                                await stack.enter_async_context(
                                    self._artifact_store.stage(
                                        self._execution_context
                                    )
                                )
                                for _ in range(selection.output_count)
                            ]
                        )
                        remaining_seconds = deadline_scope.deadline - current_time()
                        if remaining_seconds <= 0:
                            raise TimeoutError
                        sampling = await self._frame_sampler.sample(
                            resolved.path,
                            tuple(item.path for item in staged),
                            selection,
                            request.options.stream_index,
                            width,
                            height,
                            remaining_seconds,
                        )
                        sampling_for_error = sampling
                        await self._report_progress(progress, 90, "Frames emitted.")
                        # The range each frame covers is computed before publication rather than
                        # after it, because the store records it with the bytes: an artifact that
                        # cannot say which instant it shows is one no later tool may cite.
                        prepared = tuple(
                            (
                                frame,
                                self._artifact_id(
                                    resolved,
                                    request,
                                    frame.target_pts_ns,
                                    frame.source_pts_ns,
                                ),
                                SourceTimeRange(
                                    start_ns=frame.source_pts_ns,
                                    end_ns=min(
                                        request.options.source_range.end_ns,
                                        frame.source_pts_ns
                                        + frame.source_duration_ns,
                                    ),
                                ),
                            )
                            for frame in sampling.frames
                        )
                        stored_artifacts = await self._artifact_store.finalize_many(
                            self._execution_context,
                            tuple(
                                ArtifactPublication(
                                    staged=staged[frame.output_index],
                                    relative_path=PurePosixPath(
                                        "frames", f"{artifact_id}.jpg"
                                    ),
                                    origin=ArtifactOrigin(
                                        artifact_id=artifact_id,
                                        media_type="image/jpeg",
                                        source_range=source_range,
                                        source=source,
                                        tool_contract=TOOL_CONTRACT,
                                    ),
                                )
                                for frame, artifact_id, source_range in prepared
                            ),
                        )
                        artifacts = []
                        records = []
                        for (frame, artifact_id, source_range), stored in zip(
                            prepared, stored_artifacts
                        ):
                            artifact = ArtifactRef(
                                artifact_id=artifact_id,
                                uri=stored.uri,
                                media_type="image/jpeg",
                                size_bytes=stored.size_bytes,
                                sha256=f"sha256:{stored.sha256}",
                                source_range=source_range,
                            )
                            artifacts.append(artifact)
                            records.append(
                                SampledFrame(
                                    frame_id=artifact_id,
                                    target_pts_ns=frame.target_pts_ns,
                                    is_access_point=frame.is_access_point,
                                    source_pts_ns=frame.source_pts_ns,
                                    source_duration_ns=frame.source_duration_ns,
                                    width=frame.width,
                                    height=frame.height,
                                    artifact=artifact,
                                    evidence=FrameEvidence(
                                        source_id=resolved.source_id,
                                        artifact_id=artifact_id,
                                        source_pts_ns=frame.source_pts_ns,
                                    ),
                                )
                            )
                    actual_start_ns = records[0].source_pts_ns
                    actual_end_ns = max(
                        record.artifact.source_range.end_ns for record in records
                    )
                    return SampleFramesResult(
                        status="ok",
                        operation_id=operation_id,
                        source=source,
                        data=SampleFramesData(
                            requested_source_range=request.options.source_range,
                            actual_source_range=SourceTimeRange(
                                start_ns=actual_start_ns, end_ns=actual_end_ns
                            ),
                            mode=request.options.mode,
                            interval_ns=request.options.interval_ns,
                            max_frames=request.options.max_frames,
                            stream_index=request.options.stream_index,
                            # Two modes, two knowers: interval mode's ceiling is arithmetic and the
                            # selection settled it before the pipeline existed, while a keyframe
                            # count belongs to the encode and only the run can report it. Exactly
                            # one of the two is ever true, so this needs no branch.
                            truncated=selection.truncated or sampling.truncated,
                            frames=records,
                        ),
                        artifacts=artifacts,
                        execution=context.execution,
                        pipeline=self._pipeline_lineage(
                            context.mode, sampling.gstreamer_version
                        ),
                        metrics=SampleFramesMetrics(
                            elapsed_ns=monotonic_ns() - context.started_ns,
                            decoded_frame_count=sampling.decoded_frame_count,
                            selected_frame_count=len(records),
                            bus_outcome=sampling.bus_outcome,
                            pipeline_final_state=sampling.pipeline_final_state,
                        ),
                    )
        except SourcePolicyError as error:
            return failed(OperationFailure.source_policy(error.code, str(error)))
        except FrameSamplingCancelled as error:
            if deadline_scope is None or not deadline_scope.cancel_called:
                raise
            return failed(OperationFailure.deadline_exceeded(error))
        except (FrameSamplingError, MediaDiscoveryError) as error:
            return failed(OperationFailure.media_stage(error))
        except ArtifactStoreError as error:
            return failed(
                OperationFailure.artifact_write_error(
                    error,
                    "The frame artifacts could not be written.",
                    sampling_for_error,
                )
            )
        except TimeoutError:
            return failed(OperationFailure.deadline_exceeded())

    @staticmethod
    def _selection(request: SampleFramesRequest) -> FrameSelection:
        return frame_selection(
            mode=request.options.mode,
            start_ns=request.options.source_range.start_ns,
            end_ns=request.options.source_range.end_ns,
            interval_ns=request.options.interval_ns,
            max_frames=request.options.max_frames,
        )

    @staticmethod
    def _validate_discovered_media(
        discovered: DiscoveredMedia, request: SampleFramesRequest
    ) -> tuple[int, int]:
        if (
            not discovered.seekable
            or discovered.duration_ns is None
            or discovered.container is None
            or "video/quicktime" not in discovered.container
        ):
            raise FrameSamplingError(
                "UNSUPPORTED_MEDIA",
                "The media source is not supported for frame sampling.",
            )
        if discovered.duration_ns > MAX_SOURCE_DURATION_NS:
            raise FrameSamplingError(
                "SOURCE_LIMIT_EXCEEDED",
                "The requested source exceeds configured limits.",
            )
        if request.options.stream_index >= len(discovered.video_streams):
            raise FrameSamplingError(
                "NO_VIDEO_STREAM",
                "The media source does not contain the requested video stream.",
            )
        if request.options.stream_index != 0:
            raise FrameSamplingError(
                "UNSUPPORTED_MEDIA",
                "Nonzero video stream selection is not supported.",
            )
        stream = discovered.video_streams[request.options.stream_index]
        if "video/x-h264" not in stream.codec:
            raise FrameSamplingError(
                "UNSUPPORTED_MEDIA", "The selected video stream is not supported."
            )
        # The dimension and frame-rate bounds are the source envelope's, shared with every other
        # media tool, and the admitted dimensions come back rather than being re-asserted here.
        width, height = validate_video_envelope(stream, FrameSamplingError)
        if request.options.source_range.end_ns > discovered.duration_ns:
            raise FrameSamplingError(
                "UNSUPPORTED_MEDIA",
                "The requested frame range is outside the source duration.",
            )
        return SampleFramesService._bounded_dimensions(
            width,
            height,
            stream.pixel_aspect_ratio_numerator,
            stream.pixel_aspect_ratio_denominator,
        )

    @staticmethod
    def _bounded_dimensions(
        width: int,
        height: int,
        par_numerator: int | None,
        par_denominator: int | None,
    ) -> tuple[int, int]:
        if (
            par_numerator is None
            or par_denominator is None
            or par_numerator <= 0
            or par_denominator <= 0
        ):
            raise FrameSamplingError(
                "UNSUPPORTED_MEDIA",
                "The selected video stream has unknown pixel aspect ratio.",
            )
        display_numerator = width * par_numerator
        display_denominator = height * par_denominator
        maximum_width = min(width, 1280)
        maximum_height = min(height, 720)
        if maximum_width * display_denominator <= (
            maximum_height * display_numerator
        ):
            return maximum_width, max(
                1,
                maximum_width * display_denominator // display_numerator,
            )
        return (
            max(1, maximum_height * display_numerator // display_denominator),
            maximum_height,
        )

    @staticmethod
    def _request_hash(request: SampleFramesRequest) -> str:
        payload = request.model_dump(mode="json")
        payload.pop("idempotency_key")
        canonical = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return sha256(canonical).hexdigest()

    @staticmethod
    def _artifact_id(
        resolved: ResolvedSource,
        request: SampleFramesRequest,
        target_pts_ns: int | None,
        source_pts_ns: int,
    ) -> str:
        identity = {
            "source_id": resolved.source_id,
            "tool_contract": TOOL_CONTRACT,
            "configuration": CONFIGURATION,
            "role": "visual-sample",
            "stream_index": request.options.stream_index,
            "target_pts_ns": target_pts_ns,
            "source_pts_ns": source_pts_ns,
        }
        canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        return sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    async def _report_progress(
        reporter: ProgressReporter | None, progress: float, message: str
    ) -> None:
        if reporter is not None:
            await reporter(progress, 100, message)

    @staticmethod
    def _source_identity(
        request: SampleFramesRequest, resolved: ResolvedSource
    ) -> SourceIdentity:
        return SourceIdentity(
            uri=request.source.uri,
            source_id=resolved.source_id,
            sha256=resolved.sha256,
            size_bytes=resolved.size_bytes,
        )

    @staticmethod
    def _optional_source_identity(
        request: SampleFramesRequest, resolved: ResolvedSource | None
    ) -> SourceIdentity | None:
        if resolved is None:
            return None
        return SampleFramesService._source_identity(request, resolved)

    @staticmethod
    def _pipeline_lineage(
        mode: FrameSelectionMode, gstreamer_version: str
    ) -> FramePipelineLineage:
        return FramePipelineLineage(
            image=RUNTIME_IMAGE,
            gstreamer=gstreamer_version,
            elements=PIPELINE_ELEMENTS_BY_MODE[mode],
        )

    @staticmethod
    def _error_result(
        operation_id: str,
        context: _SamplingContext,
        source: SourceIdentity | None,
        failure: OperationFailure,
    ) -> SampleFramesResult:
        return SampleFramesResult(
            status=failure.status,
            operation_id=operation_id,
            source=source,
            data=None,
            artifacts=[],
            execution=context.execution,
            pipeline=(
                SampleFramesService._pipeline_lineage(
                    context.mode, failure.gstreamer_version
                )
                if failure.gstreamer_version is not None
                else None
            ),
            metrics=SampleFramesMetrics(
                elapsed_ns=monotonic_ns() - context.started_ns,
                bus_outcome=failure.bus_outcome,
                pipeline_final_state=failure.pipeline_final_state,
            ),
            error=failure.structured_error,
        )