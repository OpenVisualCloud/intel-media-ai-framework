# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import PurePosixPath
from secrets import token_urlsafe
from time import monotonic_ns
from typing import Literal, cast

from anyio import CancelScope, current_time, fail_after

from media_mcp.artifacts.provenance import ArtifactOrigin
from media_mcp.artifacts.workspace import (
    ArtifactStore,
    ArtifactStoreError,
    StoredArtifact,
)
from media_mcp.contracts.artifact import ArtifactRef, SourceTimeRange
from media_mcp.contracts.clip import (
    ClipPipelineLineage,
    ClipVideoData,
    ClipVideoEncoder,
    ClipVideoMetrics,
    ClipVideoRequest,
    ClipVideoResult,
    StartAlignment,
)
from media_mcp.contracts.common import BusOutcome, ExecutionRef, PipelineFinalState, SourceIdentity
from media_mcp.execution import LocalExecutionContext
from media_mcp.idempotency.memory import IdempotencyRepository, IdempotencyScope
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.clip import (
    ClipEncoder,
    ClipPlan,
    ClipWindow,
    VideoClip,
    VideoClipCancelled,
    VideoClipError,
    VideoClipper,
)
from media_mcp.pipelines.discover import (
    DiscoveredMedia,
    DiscoveredVideoStream,
    MediaDiscoverer,
    MediaDiscoveryError,
)
from media_mcp.pipelines.envelope import (
    MAX_SOURCE_DURATION_NS,
    validate_video_envelope,
)
from media_mcp.pipelines.gst_clip import (
    LOCATE_ELEMENTS,
    REENCODE_ELEMENTS,
    REMUX_ELEMENTS,
    VIDEO_ENCODER_ELEMENT,
)
from media_mcp.pipelines.operation import OperationFailure, run_idempotent_operation
from media_mcp.sources.workspace import (
    ResolvedSource,
    SourcePolicyError,
    WorkspaceSourceResolver,
)

TOOL_CONTRACT = "clip_video@0.1.0"
# The published artifact's media type, which is a property of what this service publishes rather
# than of the pipeline that wrote it.
CLIP_MEDIA_TYPE = "video/mp4"
RUNTIME_IMAGE = "intel/dlstreamer@sha256:2380ef0ae8564e63e07bb8764d198bddee0f872ac675f52f158989a1087b34cb"
# One configuration identity per alignment, because the two produce different bytes from the same
# request: one copies the source's own access units, the other encodes new ones. Both are hashed
# into artifact identity, so a caller can never receive re-encoded bytes under a remuxed clip's id.
CONFIGURATION_BY_ALIGNMENT: dict[StartAlignment, str] = {
    "keyframe": "h264-remux-video-only-mp4-keyframe-start-finite-video-poc-v1",
    "exact": "openh264enc-source-bitrate-video-only-mp4-exact-start-finite-video-poc-v1",
}
# Every element that ran, which for a keyframe-aligned clip spans both of its passes: the seeked
# access-point pass ending in `fakesink`, then the copying chain. Reporting only the copying chain
# would name a graph that is not the one the runtime executed.
PIPELINE_ELEMENTS_BY_ALIGNMENT: dict[StartAlignment, list[str]] = {
    "keyframe": [
        *LOCATE_ELEMENTS,
        *(name for name in REMUX_ELEMENTS if name not in LOCATE_ELEMENTS),
    ],
    "exact": list(REENCODE_ELEMENTS),
}
ProgressReporter = Callable[[float, float | None, str | None], Awaitable[None]]


@dataclass(frozen=True)
class _ClipContext:
    """What every result of one call carries, built before the first possible failure.

    The alignment travels with it because it decides the configuration identity *and* the element
    set reported as lineage, and an error result has to report the pipeline that failed rather than
    a different mode's.
    """

    alignment: StartAlignment
    execution: ExecutionRef
    started_ns: int


@dataclass(frozen=True)
class _WrittenClip:
    """One published clip and everything the result says about it."""

    clipped: VideoClip
    stored: StoredArtifact
    artifact_id: str
    encoder: ClipEncoder | None
    source: SourceIdentity


class ClipVideoService:
    def __init__(  # pylint: disable=too-many-arguments  # keyword-only collaborators, one per dependency
        self,
        *,
        execution_context: LocalExecutionContext,
        source_resolver: WorkspaceSourceResolver,
        discoverer: MediaDiscoverer,
        artifact_store: ArtifactStore,
        idempotency_repository: IdempotencyRepository,
        video_clipper: VideoClipper,
        capacity: MediaOperationCapacity,
    ) -> None:
        self._execution_context = execution_context
        self._source_resolver = source_resolver
        self._discoverer = discoverer
        self._artifact_store = artifact_store
        self._idempotency_repository = idempotency_repository
        self._video_clipper = video_clipper
        self._capacity = capacity

    async def clip(
        self,
        request: ClipVideoRequest,
        progress: ProgressReporter | None = None,
    ) -> ClipVideoResult:
        alignment = request.options.start_alignment
        context = _ClipContext(
            alignment=alignment,
            execution=self._execution_ref(alignment),
            started_ns=monotonic_ns(),
        )

        def error_result(operation_id: str, failure: OperationFailure) -> ClipVideoResult:
            return self._error_result(context, operation_id, None, failure)

        if request.workspace_id != self._execution_context.workspace_handle.workspace_id:
            return error_result(token_urlsafe(18), OperationFailure.source_unavailable())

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
            execute=lambda operation_id: self._execute(request, operation_id, context, progress),
            error_result=error_result,
            cancelled_error_type=VideoClipCancelled,
        )

    async def _execute(
        self,
        request: ClipVideoRequest,
        operation_id: str,
        context: _ClipContext,
        progress: ProgressReporter | None,
    ) -> ClipVideoResult:
        resolved_for_error: ResolvedSource | None = None
        # The clip's own diagnostics have to outlive the publication step: a finalization failure
        # arrives after a pipeline that reached end of stream and `NULL`, and a caller reading that
        # error is owed the bus outcome and terminal state it reached. Reported the way the native
        # worker boundary reports an interruption — by appending to a list the caller still holds.
        observed_clips: list[VideoClip] = []
        deadline_scope: CancelScope | None = None

        def failed(failure: OperationFailure) -> ClipVideoResult:
            return self._error_result(
                context,
                operation_id,
                self._optional_source_identity(request, resolved_for_error),
                failure,
            )

        try:
            with fail_after(request.execution.timeout_seconds) as deadline_scope:
                async with self._source_resolver.lease(self._execution_context, request.source) as resolved:
                    resolved_for_error = resolved
                    await self._report_progress(progress, 25, "Source verified.")
                    discovered = await self._discoverer.discover(resolved.path, self._remaining_seconds(deadline_scope))
                    self._validate_discovered_media(discovered, request)
                    encoder = self._encoder_for(context.alignment, discovered.video_streams[0])
                    await self._report_progress(progress, 40, "Media admitted.")
                    written = await self._write_clip(request, resolved, encoder, deadline_scope, observed_clips)
                    await self._report_progress(progress, 90, "Clip written.")
                    return self._success_result(request, operation_id, context, written)
        except SourcePolicyError as error:
            return failed(OperationFailure.source_policy(error.code, str(error)))
        except VideoClipCancelled as error:
            if deadline_scope is None or not deadline_scope.cancel_called:
                raise
            return failed(OperationFailure.deadline_exceeded(error))
        except (VideoClipError, MediaDiscoveryError) as error:
            return failed(OperationFailure.media_stage(error))
        except ArtifactStoreError as error:
            return failed(
                OperationFailure.artifact_write_error(
                    error,
                    "The clip artifact could not be written.",
                    observed_clips[0] if observed_clips else None,
                )
            )
        except TimeoutError:
            return failed(OperationFailure.deadline_exceeded())

    async def _write_clip(
        self,
        request: ClipVideoRequest,
        resolved: ResolvedSource,
        encoder: ClipEncoder | None,
        deadline_scope: CancelScope,
        observed_clips: list[VideoClip],
    ) -> _WrittenClip:
        """Cut the range into a staged file, then publish it atomically — or publish nothing.

        Staging is what keeps a failed or cancelled clip invisible: the muxer writes under a
        private staging name, and the store's finalization is the only step that ever gives those
        bytes a workspace URI, checksum, and size. The clip is appended to `observed_clips` as soon
        as it exists, so a publication failure still carries the pipeline's own diagnostics.
        """

        async with self._artifact_store.stage(self._execution_context) as staged:
            clipped = await self._video_clipper.clip(
                ClipPlan(
                    source_path=resolved.path,
                    output_path=staged.path,
                    window=self._window_for(request),
                    encoder=encoder,
                    timeout_seconds=self._remaining_seconds(deadline_scope),
                )
            )
            observed_clips.append(clipped)
            artifact_id = self._artifact_id(resolved, request, clipped, encoder)
            source = self._source_identity(request, resolved)
            stored = await self._artifact_store.finalize(
                self._execution_context,
                staged,
                PurePosixPath("clips", f"{artifact_id}.mp4"),
                ArtifactOrigin(
                    artifact_id=artifact_id,
                    media_type=CLIP_MEDIA_TYPE,
                    # The achieved range, not the requested one: keyframe alignment moves the start,
                    # and the record has to describe the bytes rather than the ask.
                    source_range=SourceTimeRange(
                        start_ns=clipped.actual_start_ns,
                        end_ns=clipped.actual_end_ns,
                        discontinuity=clipped.discontinuous,
                    ),
                    source=source,
                    tool_contract=TOOL_CONTRACT,
                ),
            )
        return _WrittenClip(
            clipped=clipped,
            stored=stored,
            artifact_id=artifact_id,
            encoder=encoder,
            source=source,
        )

    def _success_result(
        self,
        request: ClipVideoRequest,
        operation_id: str,
        context: _ClipContext,
        written: _WrittenClip,
    ) -> ClipVideoResult:
        actual_range = SourceTimeRange(
            start_ns=written.clipped.actual_start_ns,
            end_ns=written.clipped.actual_end_ns,
            discontinuity=written.clipped.discontinuous,
        )
        requested_range = request.options.source_range
        return ClipVideoResult(  # pyright: ignore[reportCallIssue]  # the default of `warnings` sits in its Annotated Field, which pyright does not read
            status="ok",
            operation_id=operation_id,
            source=written.source,
            data=ClipVideoData(
                start_alignment=context.alignment,
                re_encoded=written.encoder is not None,
                frame_count=written.clipped.frame_count,
                requested_source_range=requested_range,
                actual_source_range=actual_range,
                start_drift_ns=actual_range.start_ns - requested_range.start_ns,
            ),
            artifacts=[
                ArtifactRef(
                    artifact_id=written.artifact_id,
                    uri=written.stored.uri,
                    media_type=CLIP_MEDIA_TYPE,
                    size_bytes=written.stored.size_bytes,
                    sha256=f"sha256:{written.stored.sha256}",
                    source_range=actual_range,
                )
            ],
            execution=context.execution,
            pipeline=self._pipeline_lineage(
                context.alignment,
                written.clipped.gstreamer_version,
                written.encoder,
            ),
            metrics=ClipVideoMetrics(
                elapsed_ns=monotonic_ns() - context.started_ns,
                bus_outcome=cast(BusOutcome, written.clipped.bus_outcome),
                pipeline_final_state=cast(PipelineFinalState, written.clipped.pipeline_final_state),
            ),
        )

    @staticmethod
    def _window_for(request: ClipVideoRequest) -> ClipWindow:
        return ClipWindow(
            start_ns=request.options.source_range.start_ns,
            stop_ns=request.options.source_range.end_ns,
            align_start_to_access_point=request.options.start_alignment == "keyframe",
        )

    @staticmethod
    def _encoder_for(alignment: StartAlignment, stream: DiscoveredVideoStream) -> ClipEncoder | None:
        """The encoder a frame-exact clip runs, matched to the source's own bitrate.

        A remuxed clip has none, which is what makes it lossless. A frame-exact clip must
        re-encode, and its target is the source's reported bitrate rather than a figure invented
        here — inventing one would be a quality decision made on every caller's behalf. Where the
        container reports no bitrate, that is not a bitrate: the request is refused rather than
        encoded at a default the caller never chose.
        """

        if alignment == "keyframe":
            return None
        if stream.bitrate_bps is None:
            raise VideoClipError(
                "UNSUPPORTED_MEDIA",
                "An exact clip must re-encode at the source's own reported bitrate, and this "
                'source reports none. Retry with start_alignment="keyframe", which copies '
                "without re-encoding.",
            )
        return ClipEncoder(element=VIDEO_ENCODER_ELEMENT, bitrate_bps=stream.bitrate_bps)

    @staticmethod
    def _remaining_seconds(deadline_scope: CancelScope) -> float:
        remaining_seconds = deadline_scope.deadline - current_time()
        if remaining_seconds <= 0:
            raise TimeoutError
        return remaining_seconds

    @staticmethod
    def _execution_ref(alignment: StartAlignment) -> ExecutionRef:
        return ExecutionRef(
            tool_contract=TOOL_CONTRACT,
            pipeline="gstreamer-video-clip",
            configuration=CONFIGURATION_BY_ALIGNMENT[alignment],
            reproducibility="deterministic",
        )

    @staticmethod
    def _request_hash(request: ClipVideoRequest) -> str:
        payload = request.model_dump(mode="json")
        payload.pop("idempotency_key")
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return sha256(canonical).hexdigest()

    @staticmethod
    async def _report_progress(
        reporter: ProgressReporter | None,
        progress: float,
        message: str,
    ) -> None:
        if reporter is not None:
            await reporter(progress, 100, message)

    @staticmethod
    def _validate_discovered_media(discovered: DiscoveredMedia, request: ClipVideoRequest) -> None:
        """Admit the source against the frozen envelope, before any pipeline exists.

        The envelope is a property of the source rather than of the clip, so a source outside it is
        refused whatever range was asked for — and a refusal here carries no bus outcome and no
        final state, because nothing was started.
        """

        if not discovered.video_streams:
            raise VideoClipError(
                "NO_VIDEO_STREAM",
                "The media source does not contain a video stream to clip.",
            )
        if (
            not discovered.seekable
            or discovered.duration_ns is None
            or discovered.container is None
            or "video/quicktime" not in discovered.container
            or "video/x-h264" not in discovered.video_streams[0].codec
        ):
            raise VideoClipError("UNSUPPORTED_MEDIA", "The media source is not supported for clipping.")
        if discovered.duration_ns > MAX_SOURCE_DURATION_NS:
            raise VideoClipError(
                "SOURCE_LIMIT_EXCEEDED",
                "The requested source exceeds configured limits.",
            )
        validate_video_envelope(discovered.video_streams[0], VideoClipError)
        if request.options.source_range.end_ns > discovered.duration_ns:
            raise VideoClipError(
                "UNSUPPORTED_MEDIA",
                "The requested clip range is outside the source duration.",
            )

    @staticmethod
    def _artifact_id(
        resolved: ResolvedSource,
        request: ClipVideoRequest,
        clipped: VideoClip,
        encoder: ClipEncoder | None,
    ) -> str:
        """Identity over everything that decides the bytes, including how they were produced.

        The alignment, the configuration identity, and the encoder with its settings all take part,
        so a keyframe-aligned clip and a frame-exact clip of the same requested range are different
        artifacts rather than one artifact with two histories. The measured actual range takes part
        too, because that is the range the bytes actually cover.
        """

        identity = {
            "source_id": resolved.source_id,
            "tool_contract": TOOL_CONTRACT,
            "configuration": CONFIGURATION_BY_ALIGNMENT[request.options.start_alignment],
            "role": "playable-clip",
            "start_alignment": request.options.start_alignment,
            "encoder": (None if encoder is None else {"element": encoder.element, "bitrate_bps": encoder.bitrate_bps}),
            "requested_start_ns": request.options.source_range.start_ns,
            "requested_end_ns": request.options.source_range.end_ns,
            "actual_start_ns": clipped.actual_start_ns,
            "actual_end_ns": clipped.actual_end_ns,
        }
        canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        return sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _source_identity(request: ClipVideoRequest, resolved: ResolvedSource) -> SourceIdentity:
        return SourceIdentity(
            uri=request.source.uri,
            source_id=resolved.source_id,
            sha256=resolved.sha256,
            size_bytes=resolved.size_bytes,
        )

    @staticmethod
    def _optional_source_identity(request: ClipVideoRequest, resolved: ResolvedSource | None) -> SourceIdentity | None:
        if resolved is None:
            return None
        return ClipVideoService._source_identity(request, resolved)

    @staticmethod
    def _pipeline_lineage(
        alignment: StartAlignment,
        gstreamer_version: str,
        encoder: ClipEncoder | None,
    ) -> ClipPipelineLineage:
        return ClipPipelineLineage(
            image=RUNTIME_IMAGE,
            gstreamer=gstreamer_version,
            elements=PIPELINE_ELEMENTS_BY_ALIGNMENT[alignment],
            encoder=(
                None
                if encoder is None
                else ClipVideoEncoder(
                    element=cast(Literal["openh264enc"], encoder.element), bitrate_bps=encoder.bitrate_bps
                )
            ),
        )

    @staticmethod
    def _error_result(
        context: _ClipContext,
        operation_id: str,
        source: SourceIdentity | None,
        failure: OperationFailure,
    ) -> ClipVideoResult:
        return ClipVideoResult(  # pyright: ignore[reportCallIssue]  # the defaults of `warnings` and `error` sit in their Annotated Fields, which pyright does not read
            status=failure.status,
            operation_id=operation_id,
            source=source,
            data=None,
            artifacts=[],
            execution=context.execution,
            pipeline=(
                ClipVideoService._pipeline_lineage(context.alignment, failure.gstreamer_version, None)
                if failure.gstreamer_version is not None
                else None
            ),
            metrics=ClipVideoMetrics(
                elapsed_ns=monotonic_ns() - context.started_ns,
                bus_outcome=cast(BusOutcome | None, failure.bus_outcome),
                pipeline_final_state=cast(PipelineFinalState | None, failure.pipeline_final_state),
            ),
            error=failure.structured_error,
        )
