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
    StoredArtifact,
)
from media_mcp.contracts.artifact import ArtifactRef, SourceTimeRange
from media_mcp.contracts.chunk import (
    MAX_CHUNKS_PER_REQUEST,
    ChunkPipelineLineage,
    ChunkVideoData,
    ChunkVideoMetrics,
    ChunkVideoRequest,
    ChunkVideoResult,
    VideoChunkRecord,
)
from media_mcp.contracts.common import ExecutionRef, SourceIdentity
from media_mcp.execution import LocalExecutionContext
from media_mcp.idempotency.memory import IdempotencyRepository, IdempotencyScope
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.chunk import (
    ChunkPlan,
    ObservedChunk,
    VideoChunker,
    VideoChunking,
    VideoChunkingCancelled,
    VideoChunkingError,
)
from media_mcp.pipelines.discover import (
    DiscoveredMedia,
    MediaDiscoverer,
    MediaDiscoveryError,
)
from media_mcp.pipelines.envelope import (
    MAX_SOURCE_DURATION_NS,
    validate_video_envelope,
)
from media_mcp.pipelines.gst_chunk import CHUNK_ELEMENTS
from media_mcp.pipelines.operation import OperationFailure, run_idempotent_operation
from media_mcp.sources.workspace import (
    ResolvedSource,
    SourcePolicyError,
    WorkspaceSourceResolver,
)

TOOL_CONTRACT = "chunk_video@0.1.0"
CHUNK_MEDIA_TYPE = "video/mp4"
RUNTIME_IMAGE = (
    "intel/dlstreamer@sha256:"
    "2380ef0ae8564e63e07bb8764d198bddee0f872ac675f52f158989a1087b34cb"
)
# One configuration identity for the one thing this tool does: copy compressed video into fragments
# cut at the source's own access points. It is hashed into every chunk's artifact id, so a change to
# how the bytes are produced changes every id a caller may have recorded.
CONFIGURATION = "h264-remux-video-only-mp4-access-point-chunks-finite-video-poc-v1"
ProgressReporter = Callable[[float, float | None, str | None], Awaitable[None]]


@dataclass(frozen=True)
class _PublishedChunks:
    """One chunk set, published, with everything the result says about it."""

    chunking: VideoChunking
    records: tuple[VideoChunkRecord, ...]
    source: SourceIdentity
    #: The container's own duration, which is the extent a chunking request asks for.
    source_duration_ns: int


class ChunkVideoService:
    """Splits one authorized source into independently playable chunks, or publishes nothing.

    Publication is one transaction over the whole set: the fragments are written into private
    staging files and given workspace URIs together, so a caller never receives a chunk set with a
    hole in it. A failure or cancellation therefore publishes **no** chunk at all rather than a
    prefix of them, and the idempotency key replays the whole operation.
    """

    def __init__(
        self,
        *,
        execution_context: LocalExecutionContext,
        source_resolver: WorkspaceSourceResolver,
        discoverer: MediaDiscoverer,
        artifact_store: ArtifactStore,
        idempotency_repository: IdempotencyRepository,
        video_chunker: VideoChunker,
        capacity: MediaOperationCapacity,
    ) -> None:
        self._execution_context = execution_context
        self._source_resolver = source_resolver
        self._discoverer = discoverer
        self._artifact_store = artifact_store
        self._idempotency_repository = idempotency_repository
        self._video_chunker = video_chunker
        self._capacity = capacity

    async def chunk(
        self,
        request: ChunkVideoRequest,
        progress: ProgressReporter | None = None,
    ) -> ChunkVideoResult:
        execution = self._execution_ref()
        started_ns = monotonic_ns()

        def error_result(
            operation_id: str, failure: OperationFailure
        ) -> ChunkVideoResult:
            return self._error_result(
                execution, operation_id, None, started_ns, failure
            )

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
                request, operation_id, execution, started_ns, progress
            ),
            error_result=error_result,
            cancelled_error_type=VideoChunkingCancelled,
        )

    async def _execute(
        self,
        request: ChunkVideoRequest,
        operation_id: str,
        execution: ExecutionRef,
        started_ns: int,
        progress: ProgressReporter | None,
    ) -> ChunkVideoResult:
        resolved_for_error: ResolvedSource | None = None
        # The pipeline's diagnostics have to outlive publication: a finalization failure arrives
        # after a run that reached end of stream and `NULL`, and a caller reading that error is owed
        # the bus outcome and terminal state it reached.
        observed: list[VideoChunking] = []
        deadline_scope: CancelScope | None = None

        def failed(failure: OperationFailure) -> ChunkVideoResult:
            return self._error_result(
                execution,
                operation_id,
                self._optional_source_identity(request, resolved_for_error),
                started_ns,
                failure,
            )

        try:
            with fail_after(request.execution.timeout_seconds) as deadline_scope:
                async with self._source_resolver.lease(
                    self._execution_context, request.source
                ) as resolved:
                    resolved_for_error = resolved
                    await self._report_progress(progress, 25, "Source verified.")
                    discovered = await self._discoverer.discover(
                        resolved.path, self._remaining_seconds(deadline_scope)
                    )
                    duration_ns = self._validate_discovered_media(discovered)
                    self._validate_chunk_count(
                        duration_ns, request.options.target_chunk_duration_ns
                    )
                    await self._report_progress(progress, 40, "Media admitted.")
                    published = await self._write_chunks(
                        request, resolved, duration_ns, deadline_scope, observed
                    )
                    await self._report_progress(progress, 90, "Chunks written.")
                    return self._success_result(
                        request, operation_id, execution, started_ns, published
                    )
        except SourcePolicyError as error:
            return failed(OperationFailure.source_policy(error.code, str(error)))
        except VideoChunkingCancelled as error:
            if deadline_scope is None or not deadline_scope.cancel_called:
                raise
            return failed(OperationFailure.deadline_exceeded(error))
        except (VideoChunkingError, MediaDiscoveryError) as error:
            return failed(OperationFailure.media_stage(error))
        except ArtifactStoreError as error:
            return failed(
                OperationFailure.artifact_write_error(
                    error,
                    "The chunk artifacts could not be written.",
                    observed[0] if observed else None,
                )
            )
        except TimeoutError:
            return failed(OperationFailure.deadline_exceeded())

    async def _write_chunks(
        self,
        request: ChunkVideoRequest,
        resolved: ResolvedSource,
        duration_ns: int,
        deadline_scope: CancelScope,
        observed: list[VideoChunking],
    ) -> _PublishedChunks:
        """Cut the source into staged files, then publish the whole set atomically — or nothing.

        Staging is what keeps a failed or cancelled run invisible: the muxer only ever writes under
        private staging names, and the store's one finalization transaction is the only step that
        gives those bytes workspace URIs, checksums, and sizes.

        **One staged path per chunk the contract could carry, and the count cannot be narrowed.**
        `max-size-time` is a *maximum*: measured in the pinned image, a fragment packs whole groups
        of pictures while they fit inside it and never fewer than one, so a request of 1.9 s on a
        source with one-second groups yields one-second fragments rather than 1.9-second ones. The
        fragment count therefore follows the source's own group structure, which no discovered
        metadata reports — `ceil(duration / requested)` is a lower bound on it, not an upper one.
        Allocating the contract's maximum is what keeps every fragment inside a private staging file
        without a model of the element's packing, and a fragment past it is refused rather than
        written somewhere else. The unused paths are empty and are removed with the rest.
        """

        chunk_duration_ns = request.options.target_chunk_duration_ns
        async with AsyncExitStack() as stack:
            staged = tuple(
                [
                    await stack.enter_async_context(
                        self._artifact_store.stage(self._execution_context)
                    )
                    for _ in range(MAX_CHUNKS_PER_REQUEST)
                ]
            )
            chunking = await self._video_chunker.chunk(
                ChunkPlan(
                    source_path=resolved.path,
                    output_paths=tuple(item.path for item in staged),
                    requested_chunk_duration_ns=chunk_duration_ns,
                    timeout_seconds=self._remaining_seconds(deadline_scope),
                )
            )
            observed.append(chunking)
            identities = tuple(
                self._artifact_id(resolved, chunk_duration_ns, index, chunk)
                for index, chunk in enumerate(chunking.chunks)
            )
            source = self._source_identity(request, resolved)
            stored = await self._artifact_store.finalize_many(
                self._execution_context,
                tuple(
                    ArtifactPublication(
                        staged=staged[chunk.output_index],
                        relative_path=PurePosixPath("chunks", f"{identity}.mp4"),
                        origin=ArtifactOrigin(
                            artifact_id=identity,
                            media_type=CHUNK_MEDIA_TYPE,
                            source_range=SourceTimeRange(
                                start_ns=chunk.start_ns,
                                end_ns=chunk.end_ns,
                                discontinuity=chunk.discontinuous,
                            ),
                            source=source,
                            tool_contract=TOOL_CONTRACT,
                        ),
                    )
                    for chunk, identity in zip(chunking.chunks, identities)
                ),
            )
            records = tuple(
                self._chunk_record(index, chunk, identity, item)
                for index, (chunk, identity, item) in enumerate(
                    zip(chunking.chunks, identities, stored)
                )
            )
        return _PublishedChunks(
            chunking=chunking,
            records=records,
            source=source,
            source_duration_ns=duration_ns,
        )

    @staticmethod
    def _chunk_record(
        index: int,
        chunk: ObservedChunk,
        identity: str,
        stored: StoredArtifact,
    ) -> VideoChunkRecord:
        source_range = SourceTimeRange(
            start_ns=chunk.start_ns,
            end_ns=chunk.end_ns,
            discontinuity=chunk.discontinuous,
        )
        return VideoChunkRecord(
            chunk_id=identity,
            index=index,
            source_range=source_range,
            frame_count=chunk.frame_count,
            artifact=ArtifactRef(
                artifact_id=identity,
                uri=stored.uri,
                media_type=CHUNK_MEDIA_TYPE,
                size_bytes=stored.size_bytes,
                sha256=f"sha256:{stored.sha256}",
                source_range=source_range,
            ),
        )

    def _success_result(
        self,
        request: ChunkVideoRequest,
        operation_id: str,
        execution: ExecutionRef,
        started_ns: int,
        published: _PublishedChunks,
    ) -> ChunkVideoResult:
        records = published.records
        chunk_duration_ns = request.options.target_chunk_duration_ns
        final = records[-1].source_range
        actual_range = SourceTimeRange(
            start_ns=records[0].source_range.start_ns,
            end_ns=final.end_ns,
            discontinuity=any(
                record.source_range.discontinuity for record in records
            ),
        )
        return ChunkVideoResult(
            status="ok",
            operation_id=operation_id,
            source=published.source,
            data=ChunkVideoData(
                requested_chunk_duration_ns=chunk_duration_ns,
                requested_source_range=self._requested_source_range(published),
                actual_source_range=actual_range,
                chunk_count=len(records),
                final_chunk_is_short=(final.end_ns - final.start_ns)
                < chunk_duration_ns,
                chunks=list(records),
            ),
            artifacts=[record.artifact for record in records],
            execution=execution,
            pipeline=self._pipeline_lineage(published.chunking.gstreamer_version),
            metrics=ChunkVideoMetrics(
                elapsed_ns=monotonic_ns() - started_ns,
                bus_outcome=published.chunking.bus_outcome,
                pipeline_final_state=published.chunking.pipeline_final_state,
                chunk_count=len(records),
            ),
        )

    @staticmethod
    def _requested_source_range(published: _PublishedChunks) -> SourceTimeRange:
        """The whole source, which is what a chunking request asks for.

        Reported beside the covered extent rather than instead of it: a container whose audio track
        outlasts its video track has a longer duration than any video-only chunk set can cover, and
        that difference is information a caller needs rather than something to round away.
        """

        return SourceTimeRange(start_ns=0, end_ns=published.source_duration_ns)

    @staticmethod
    def _validate_discovered_media(discovered: DiscoveredMedia) -> int:
        """Admit the source against the frozen envelope, before any pipeline exists.

        Returns the container's duration, which is both the requested extent and what bounds the
        number of fragments the run may produce.
        """

        if not discovered.video_streams:
            raise VideoChunkingError(
                "NO_VIDEO_STREAM",
                "The media source does not contain a video stream to chunk.",
            )
        if (
            not discovered.seekable
            or discovered.duration_ns is None
            or discovered.container is None
            or "video/quicktime" not in discovered.container
            or "video/x-h264" not in discovered.video_streams[0].codec
        ):
            raise VideoChunkingError(
                "UNSUPPORTED_MEDIA", "The media source is not supported for chunking."
            )
        if discovered.duration_ns > MAX_SOURCE_DURATION_NS:
            raise VideoChunkingError(
                "SOURCE_LIMIT_EXCEEDED",
                "The requested source exceeds configured limits.",
            )
        validate_video_envelope(discovered.video_streams[0], VideoChunkingError)
        return discovered.duration_ns

    @staticmethod
    def _validate_chunk_count(duration_ns: int, chunk_duration_ns: int) -> None:
        """Refuse a request whose answer certainly would not fit in one response.

        The contract bounds the chunk *count*, because that is what the frozen 1 MiB response ceiling
        actually constrains — a short duration is perfectly serviceable on a short source and
        impossible on a long one. Deciding it here, from the discovered duration, is what keeps the
        refusal a typed result with no pipeline behind it rather than a truncated answer.

        `ceil(duration / requested)` is the **fewest** chunks the request can produce, because the
        muxer packs whole groups of pictures inside the requested maximum. A source whose groups are
        long enough to force more than that is caught by the adapter instead, once the run has shown
        how many fragments the source really admits.
        """

        if -(-duration_ns // chunk_duration_ns) > MAX_CHUNKS_PER_REQUEST:
            # The message carries the remedy, because the code cannot: the registry's
            # `UNSUPPORTED_MEDIA` reads as "this source cannot be chunked", while the truth is that
            # one argument is too small for it. Naming the smallest value that works turns a dead end
            # into one retry.
            smallest_usable_ns = -(-duration_ns // MAX_CHUNKS_PER_REQUEST)
            raise VideoChunkingError(
                "UNSUPPORTED_MEDIA",
                f"At most {MAX_CHUNKS_PER_REQUEST} chunks fit in one response. This source needs "
                f"target_chunk_duration_ns of at least {smallest_usable_ns} ns; "
                f"{chunk_duration_ns} ns was requested.",
            )

    @staticmethod
    def _remaining_seconds(deadline_scope: CancelScope) -> float:
        remaining_seconds = deadline_scope.deadline - current_time()
        if remaining_seconds <= 0:
            raise TimeoutError
        return remaining_seconds

    @staticmethod
    def _execution_ref() -> ExecutionRef:
        return ExecutionRef(
            tool_contract=TOOL_CONTRACT,
            pipeline="gstreamer-video-chunk",
            configuration=CONFIGURATION,
            reproducibility="deterministic",
        )

    @staticmethod
    def _request_hash(request: ChunkVideoRequest) -> str:
        payload = request.model_dump(mode="json")
        payload.pop("idempotency_key")
        canonical = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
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
    def _artifact_id(
        resolved: ResolvedSource,
        chunk_duration_ns: int,
        index: int,
        chunk: ObservedChunk,
    ) -> str:
        """Identity over everything that decides one chunk's bytes.

        The index and the measured boundary both take part, so no two chunks of one run can collide
        however the source is cut, and the requested duration takes part because it is what decided
        where the cuts fell.
        """

        identity = {
            "source_id": resolved.source_id,
            "tool_contract": TOOL_CONTRACT,
            "configuration": CONFIGURATION,
            "role": "playable-chunk",
            "requested_chunk_duration_ns": chunk_duration_ns,
            "index": index,
            "actual_start_ns": chunk.start_ns,
            "actual_end_ns": chunk.end_ns,
        }
        canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        return sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _source_identity(
        request: ChunkVideoRequest, resolved: ResolvedSource
    ) -> SourceIdentity:
        return SourceIdentity(
            uri=request.source.uri,
            source_id=resolved.source_id,
            sha256=resolved.sha256,
            size_bytes=resolved.size_bytes,
        )

    @staticmethod
    def _optional_source_identity(
        request: ChunkVideoRequest, resolved: ResolvedSource | None
    ) -> SourceIdentity | None:
        if resolved is None:
            return None
        return ChunkVideoService._source_identity(request, resolved)

    @staticmethod
    def _pipeline_lineage(gstreamer_version: str) -> ChunkPipelineLineage:
        return ChunkPipelineLineage(
            image=RUNTIME_IMAGE,
            gstreamer=gstreamer_version,
            elements=list(CHUNK_ELEMENTS),
        )

    @staticmethod
    def _error_result(
        execution: ExecutionRef,
        operation_id: str,
        source: SourceIdentity | None,
        started_ns: int,
        failure: OperationFailure,
    ) -> ChunkVideoResult:
        return ChunkVideoResult(
            status=failure.status,
            operation_id=operation_id,
            source=source,
            data=None,
            artifacts=[],
            execution=execution,
            pipeline=(
                ChunkVideoService._pipeline_lineage(failure.gstreamer_version)
                if failure.gstreamer_version is not None
                else None
            ),
            metrics=ChunkVideoMetrics(
                elapsed_ns=monotonic_ns() - started_ns,
                bus_outcome=failure.bus_outcome,
                pipeline_final_state=failure.pipeline_final_state,
            ),
            error=failure.structured_error,
        )
