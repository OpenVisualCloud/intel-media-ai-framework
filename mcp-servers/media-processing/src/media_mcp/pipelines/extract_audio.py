# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path, PurePosixPath
from secrets import token_urlsafe
from time import monotonic_ns
from typing import cast

from anyio import CancelScope, current_time, fail_after
from pydantic import ValidationError

from media_mcp.artifacts.provenance import ArtifactOrigin
from media_mcp.artifacts.workspace import (
    ArtifactPublication,
    ArtifactStore,
    ArtifactStoreError,
)
from media_mcp.contracts.artifact import ArtifactRef, SourceTimeRange
from media_mcp.contracts.audio import (
    MAX_AUDIO_PIECES_PER_RESULT,
    AudioPipelineLineage,
    ExtractAudioData,
    ExtractAudioMetrics,
    ExtractAudioRequest,
    ExtractAudioResult,
    next_whole_sample,
    quantize_to_sample,
)
from media_mcp.contracts.common import BusOutcome, ExecutionRef, PipelineFinalState, SourceIdentity
from media_mcp.execution import LocalExecutionContext
from media_mcp.idempotency.memory import IdempotencyRepository
from media_mcp.pipelines.audio import (
    AudioExtraction,
    AudioExtractionCancelled,
    AudioExtractionError,
    AudioExtractor,
    AudioPieceOutput,
    AudioPiecePlan,
    audio_piece_spans,
)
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
from media_mcp.pipelines.operation import OperationFailure, request_scope, run_idempotent_operation
from media_mcp.sources.workspace import (
    ResolvedSource,
    SourcePolicyError,
    WorkspaceSourceResolver,
)

TOOL_CONTRACT = "extract_audio@0.1.0"
# One configuration identity for the one thing this tool does: normalize the selected audio stream
# to 16 kHz mono S16LE PCM. It is both what `execution.configuration` reports and what is hashed
# into the artifact id, and those are the same fact — spelling it twice let the published identity
# and the reported configuration drift apart with every test still green.
CONFIGURATION = "pcm-s16le-mono-16000-source-timeline-finite-video-poc-v2"
PIPELINE_ELEMENTS = [
    "filesrc",
    "qtdemux",
    "decodebin3",
    "audioconvert",
    "audiorate",
    "audioresample",
    "capsfilter",
    "wavenc",
    "filesink",
]
RUNTIME_IMAGE = "intel/dlstreamer@sha256:2380ef0ae8564e63e07bb8764d198bddee0f872ac675f52f158989a1087b34cb"
ProgressReporter = Callable[[float, float | None, str | None], Awaitable[None]]


def _first_validation_message(error: ValidationError) -> str:
    """The first rule a refused model named, for a caller who cannot see a stack trace.

    A pydantic error renders as a multi-line report with a documentation URL, which is diagnostics
    rather than a message; the rule that failed is the part a caller can act on.
    """
    errors = error.errors()
    return str(errors[0]["msg"]) if errors else str(error)


@dataclass(frozen=True)
class _PiecePublication:
    """One measured piece as publication needs it, decided before anything is linked.

    The covered range is computed here rather than after finalization because the store records it
    beside the bytes: an artifact that cannot say which span of the source it holds is one no later
    tool may cite. `output_index` says which staged slot holds the bytes, so a run that filled fewer
    slots than it was given still publishes the right file under the right span.
    """

    output_index: int
    artifact_id: str
    source_range: SourceTimeRange


class ExtractAudioService:
    def __init__(  # pylint: disable=too-many-arguments  # keyword-only collaborators, one per dependency
        self,
        *,
        execution_context: LocalExecutionContext,
        source_resolver: WorkspaceSourceResolver,
        discoverer: MediaDiscoverer,
        artifact_store: ArtifactStore,
        idempotency_repository: IdempotencyRepository,
        audio_extractor: AudioExtractor,
        capacity: MediaOperationCapacity,
    ) -> None:
        self._execution_context = execution_context
        self._source_resolver = source_resolver
        self._discoverer = discoverer
        self._artifact_store = artifact_store
        self._idempotency_repository = idempotency_repository
        self._audio_extractor = audio_extractor
        self._capacity = capacity

    async def extract(
        self,
        request: ExtractAudioRequest,
        progress: ProgressReporter | None = None,
    ) -> ExtractAudioResult:
        started_ns = monotonic_ns()
        execution = ExecutionRef(
            tool_contract=TOOL_CONTRACT,
            pipeline="gstreamer-audio-extraction",
            configuration=CONFIGURATION,
            reproducibility="deterministic",
        )

        def error_result(operation_id: str, failure: OperationFailure) -> ExtractAudioResult:
            return self._error_result(operation_id, execution, None, started_ns, failure)

        if request.workspace_id != self._execution_context.workspace_handle.workspace_id:
            return error_result(token_urlsafe(18), OperationFailure.source_unavailable())

        return await run_idempotent_operation(
            repository=self._idempotency_repository,
            scope=request_scope(self._execution_context, TOOL_CONTRACT, request.idempotency_key),
            request_hash=self._request_hash(request),
            capacity=self._capacity,
            execute=lambda operation_id: self._execute(request, operation_id, execution, started_ns, progress),
            error_result=error_result,
            cancelled_error_type=AudioExtractionCancelled,
        )

    async def _execute(  # pylint: disable=too-many-return-statements  # one early return per refusal
        self,
        request: ExtractAudioRequest,
        operation_id: str,
        execution: ExecutionRef,
        started_ns: int,
        progress: ProgressReporter | None,
    ) -> ExtractAudioResult:
        resolved_for_error: ResolvedSource | None = None
        extracted_for_error: AudioExtraction | None = None
        deadline_scope: CancelScope | None = None

        def failed(failure: OperationFailure) -> ExtractAudioResult:
            return self._error_result(
                operation_id,
                execution,
                self._optional_source_identity(request, resolved_for_error),
                started_ns,
                failure,
            )

        try:
            with fail_after(request.execution.timeout_seconds) as deadline_scope:
                async with self._source_resolver.lease(self._execution_context, request.source) as resolved:
                    resolved_for_error = resolved
                    source = self._source_identity(request, resolved)
                    await self._report_progress(progress, 25, "Source verified.")
                    discovered = await self._discoverer.discover(resolved.path, self._remaining_seconds(deadline_scope))
                    duration_ns = self._validate_discovered_media(discovered, request)
                    spans = self._piece_spans(duration_ns, request)
                    self._validate_servable_geometry(spans, request)
                    await self._report_progress(progress, 40, "Media admitted.")
                    async with AsyncExitStack() as stack:
                        # One staged file per span the geometry admits. Nothing sits anywhere but a
                        # private staging file until the whole set is published in one transaction,
                        # which is what makes a failure leave no piece of a set behind.
                        staged = tuple(
                            [
                                await stack.enter_async_context(self._artifact_store.stage(self._execution_context))
                                for _ in spans
                            ]
                        )
                        extracted = await self._audio_extractor.extract(
                            self._piece_plan(
                                resolved.path,
                                request,
                                duration_ns,
                                tuple(item.path for item in staged),
                                self._remaining_seconds(deadline_scope),
                            )
                        )
                        extracted_for_error = extracted
                        await self._report_progress(progress, 90, "Audio emitted.")
                        publications = self._piece_publications(resolved, request, extracted)
                        # Both gates run **before** any byte is committed. The result's own validators
                        # would catch the same faults after `finalize_many`, where a ValidationError
                        # escapes untyped and leaves a published set that no result references.
                        self._verify_the_measured_set(extracted, publications, len(staged), request)
                        data = self._data_block(request, publications)
                        stored_artifacts = await self._artifact_store.finalize_many(
                            self._execution_context,
                            tuple(
                                ArtifactPublication(
                                    staged=staged[publication.output_index],
                                    relative_path=PurePosixPath("audio", f"{publication.artifact_id}.wav"),
                                    origin=ArtifactOrigin(
                                        artifact_id=publication.artifact_id,
                                        media_type="audio/wav",
                                        source_range=publication.source_range,
                                        source=source,
                                        tool_contract=TOOL_CONTRACT,
                                    ),
                                )
                                for publication in publications
                            ),
                        )
                    artifacts = [
                        ArtifactRef(
                            artifact_id=publication.artifact_id,
                            uri=stored.uri,
                            media_type="audio/wav",
                            size_bytes=stored.size_bytes,
                            sha256=f"sha256:{stored.sha256}",
                            source_range=publication.source_range,
                        )
                        for publication, stored in zip(publications, stored_artifacts)
                    ]
                    return ExtractAudioResult(
                        status="ok",
                        operation_id=operation_id,
                        source=source,
                        data=data,
                        artifacts=artifacts,
                        execution=execution,
                        pipeline=self._pipeline_lineage(extracted.gstreamer_version),
                        metrics=ExtractAudioMetrics(
                            elapsed_ns=monotonic_ns() - started_ns,
                            bus_outcome=cast(BusOutcome, extracted.bus_outcome),
                            pipeline_final_state=cast(PipelineFinalState, extracted.pipeline_final_state),
                        ),
                        warnings=self._silence_warnings(extracted),
                        error=None,
                    )
        except SourcePolicyError as error:
            return failed(OperationFailure.source_policy(error.code, str(error)))
        except AudioExtractionCancelled as error:
            if deadline_scope is None or not deadline_scope.cancel_called:
                raise
            return failed(OperationFailure.deadline_exceeded(error))
        except (AudioExtractionError, MediaDiscoveryError) as error:
            return failed(OperationFailure.media_stage(error))
        except ArtifactStoreError as error:
            return failed(
                OperationFailure.artifact_write_error(
                    error,
                    "The audio artifacts could not be written.",
                    extracted_for_error,
                )
            )
        except ValidationError as error:
            # The backstop, not the gate. `_verify_the_measured_set` and the data block are built
            # before publication precisely so a rule they cover refuses the run with nothing written;
            # this catches a rule they do not anticipate, so even then the caller reads a typed result
            # instead of an untyped transport error. If it fires, the gate above is missing a rule.
            return failed(
                OperationFailure.media_stage(
                    self._measurement_refused(
                        extracted_for_error,
                        "The extracted audio could not be described as a valid result: "
                        f"{_first_validation_message(error)}",
                    )
                )
            )
        except TimeoutError:
            return failed(OperationFailure.deadline_exceeded())

    @staticmethod
    def _remaining_seconds(deadline_scope: CancelScope) -> float:
        """What is left of the wall-clock budget, refusing to start a stage with none.

        Recomputed before each awaited stage rather than once, because a scope-level timeout cannot
        promptly interrupt a worker that must not be abandoned: the remainder is what the adapter
        converts to its own monotonic bound. Named once so the two stages cannot disagree about what
        an exhausted budget does.
        """
        remaining_seconds = deadline_scope.deadline - current_time()
        if remaining_seconds <= 0:
            raise TimeoutError
        return remaining_seconds

    @staticmethod
    def _piece_spans(source_duration_ns: int, request: ExtractAudioRequest) -> tuple[tuple[int, int], ...]:
        """Every span the requested geometry publishes, in source order.

        Pure arithmetic on the request and the discovered duration, so the shape of the answer is
        settled before any pipeline exists — which is what lets an unservable request be refused
        rather than half-produced. It is `audio_piece_spans` and nothing local, so the count the
        ceiling is checked against, the number of files staged, and the tiling the adapter re-derives
        from what it measured are one definition rather than three that must agree.
        """
        requested = request.options.source_range
        start_ns, end_ns = (requested.start_ns, requested.end_ns) if requested is not None else (0, source_duration_ns)
        return audio_piece_spans(
            start_ns=start_ns,
            end_ns=end_ns,
            piece_duration_ns=ExtractAudioService._applied_piece_duration_ns(request),
            overlap_ns=quantize_to_sample(request.options.overlap_ns or 0),
        )

    @staticmethod
    def _applied_piece_duration_ns(request: ExtractAudioRequest) -> int | None:
        """The piece length the set is actually built at: the requested one, on the sample grid.

        None stays None, because naming no length asks for the whole range as one piece rather than
        for a length this tool chose. Quantizing here rather than at each use is what keeps the
        planned spans, the length the adapter tiles by, and the length the result reports one figure.
        """
        if request.options.piece_duration_ns is None:
            return None
        return quantize_to_sample(request.options.piece_duration_ns)

    @staticmethod
    def _validate_servable_geometry(spans: tuple[tuple[int, int], ...], request: ExtractAudioRequest) -> None:
        """Refuse a set that one response cannot carry, before opening a pipeline.

        Permanently impossible rather than merely unbuilt, so the message names the smallest piece
        length that would fit, the way `chunk_video` refuses one. Every other geometry the contract
        admits is served.
        """
        if len(spans) <= MAX_AUDIO_PIECES_PER_RESULT:
            return
        span_ns = spans[-1][1] - spans[0][0]
        overlap = quantize_to_sample(request.options.overlap_ns or 0)
        stride = -(-(span_ns - overlap) // MAX_AUDIO_PIECES_PER_RESULT)
        # Rounded **up** onto the sample grid. The service quantizes a requested length downward, so
        # naming a remedy below the next whole sample would be rounded straight back under the stride
        # the ceiling needs, and the caller would be refused again with the same figure.
        remedy = next_whole_sample(stride + overlap)
        raise AudioExtractionError(
            "UNSUPPORTED_MEDIA",
            f"At most {MAX_AUDIO_PIECES_PER_RESULT} pieces fit in one response. This range needs "
            f"piece_duration_ns of at least {remedy} ns; "
            f"{request.options.piece_duration_ns} ns was requested.",
        )

    @staticmethod
    def _piece_plan(
        source_path: Path,
        request: ExtractAudioRequest,
        source_duration_ns: int,
        output_paths: tuple[Path, ...],
        timeout_seconds: float,
    ) -> AudioPiecePlan:
        """What the adapter needs to fill the staged slots.

        The geometry travels as the two figures rather than as the spans above, because the adapter
        re-derives the tiling from the origin it *measured*: a piece placed by the requested origin can
        fall outside its own measured span once a seek drifts, and the result's geometry validator would
        then reject the whole set for one piece's drift.

        **Both figures are the quantized ones — what the result publishes, not what was requested.**
        The adapter plans each span from them and refuses a piece whose measured span is not exactly its
        planned one, so an off-grid requested length would put every planned boundary between two
        samples and a split request would be refused for drift it did not have. The published length has
        to be the planned length for the same reason the request bounds the overlap against the
        quantized half: one figure, decided once.
        """
        requested = request.options.source_range
        return AudioPiecePlan(
            source_path=source_path,
            output_paths=output_paths,
            requested_range=(None if requested is None else (requested.start_ns, requested.end_ns)),
            source_duration_ns=source_duration_ns,
            piece_duration_ns=ExtractAudioService._applied_piece_duration_ns(request),
            overlap_ns=quantize_to_sample(request.options.overlap_ns or 0),
            stream_index=request.options.stream_index,
            timeout_seconds=timeout_seconds,
        )

    @staticmethod
    def _piece_publications(
        resolved: ResolvedSource,
        request: ExtractAudioRequest,
        extracted: AudioExtraction,
    ) -> tuple[_PiecePublication, ...]:
        """Every measured piece as publication needs it, in the order the run reported them.

        The run's own records decide this, not the plan: the adapter may fill fewer slots than it was
        given, and a piece's span is what its samples measured rather than what was asked for.
        """
        return tuple(
            _PiecePublication(
                output_index=piece.output_index,
                artifact_id=ExtractAudioService._artifact_id(resolved, request, piece),
                source_range=SourceTimeRange(start_ns=piece.actual_start_ns, end_ns=piece.actual_end_ns),
            )
            for piece in extracted.pieces
        )

    @staticmethod
    def _silence_warnings(extracted: AudioExtraction) -> list[str]:
        """One note per piece for what it holds in place of the source's audio, and what it leaves out.

        The piece is published whole, because the timeline is what a transcript is placed on, so the
        silence is said out loud rather than passed off as audio the source had, and so is overlapping
        audio dropped to keep that timeline. Each note speaks of its own piece: overlapping pieces
        that share one gap each say they hold it, which is true of both and not two gaps.
        """
        notes = []
        for piece in extracted.pieces:
            if piece.silence_ns:
                notes.append(
                    f"Audio piece {piece.output_index} contains {piece.silence_ns} ns of silence in place "
                    "of audio the source does not have, where its audio timestamps leave a gap."
                )
            if piece.dropped_ns:
                notes.append(
                    f"Audio piece {piece.output_index} leaves out {piece.dropped_ns} ns of the source's "
                    "audio, whose timestamps overlap the audio before it."
                )
        return notes

    @staticmethod
    def _measurement_refused(extracted: AudioExtraction | None, message: str) -> AudioExtractionError:
        """A refusal decided from what a run measured, carrying that run's own diagnostics.

        The pipeline has reached its terminal state by the time the service can compare the set
        against the geometry, and a failure is exactly when a caller needs the bus outcome and the
        final state, so they travel with the refusal rather than being dropped for it.
        """
        return AudioExtractionError(
            "UNSUPPORTED_MEDIA",
            message,
            bus_outcome=None if extracted is None else extracted.bus_outcome,
            pipeline_final_state=(None if extracted is None else extracted.pipeline_final_state),
            gstreamer_version=(None if extracted is None else extracted.gstreamer_version),
        )

    @staticmethod
    def _verify_the_measured_set(
        extracted: AudioExtraction,
        publications: tuple[_PiecePublication, ...],
        staged_count: int,
        request: ExtractAudioRequest,
    ) -> None:
        """Refuse a measured set that is not the geometry the result would claim, before publishing.

        The comparison is against `audio_piece_spans` re-derived from the boundaries the run itself
        measured, so this adds no second copy of the tiling arithmetic: a set that equals those spans
        satisfies every rule `validate_the_pieces_tile_the_range_as_described` enforces — uniform
        interiors, an exact overlap on every adjacent pair, source order, a tail that stops at the end
        and extends its predecessor — and a set that does not is refused here rather than published and
        then found unserializable.

        The index rules are the two the span comparison cannot see: publication reads each piece's
        bytes from `staged[output_index]`, so a repeated index would publish one file's bytes under two
        spans and an index past the staged slots would fail on the lookup.
        """
        if not publications:
            raise ExtractAudioService._measurement_refused(
                extracted,
                "The selected audio stream produced no audio for the requested range.",
            )
        indexes = [publication.output_index for publication in publications]
        if len(set(indexes)) != len(indexes) or not all(0 <= index < staged_count for index in indexes):
            raise ExtractAudioService._measurement_refused(
                extracted,
                f"The extraction reported pieces at output indexes {indexes}, which do not each "
                f"name one of the {staged_count} staged outputs.",
            )
        measured = tuple(
            (publication.source_range.start_ns, publication.source_range.end_ns) for publication in publications
        )
        promised = audio_piece_spans(
            start_ns=measured[0][0],
            end_ns=measured[-1][1],
            piece_duration_ns=ExtractAudioService._applied_piece_duration_ns(request),
            overlap_ns=quantize_to_sample(request.options.overlap_ns or 0),
        )
        for index, (measured_span, promised_span) in enumerate(zip_longest(measured, promised)):
            if measured_span != promised_span:
                raise ExtractAudioService._measurement_refused(
                    extracted,
                    f"The extracted audio does not tile the range as uniform pieces: piece {index} "
                    f"covers {measured_span} where the set's own geometry places {promised_span}.",
                )

    @staticmethod
    def _data_block(request: ExtractAudioRequest, publications: tuple[_PiecePublication, ...]) -> ExtractAudioData:
        """The geometry of the set, read off the measured pieces before any of them is published.

        `piece_count` is how many pieces exist rather than how many were planned, and
        `actual_source_range` runs from the first piece's start to the last piece's end, so a run that
        landed late or ended early reports what it covered instead of what it hoped to.

        Built from the publication records rather than from published artifacts so that this model's own
        validators — the sample grid, the length never exceeding the requested one, the overlap never
        exceeding half — are answered while nothing has been committed yet.
        """
        covered = SourceTimeRange(
            start_ns=publications[0].source_range.start_ns,
            end_ns=publications[-1].source_range.end_ns,
        )
        applied = ExtractAudioService._applied_piece_duration_ns(request)
        return ExtractAudioData(
            piece_count=len(publications),
            requested_piece_duration_ns=request.options.piece_duration_ns,
            # With no length named, the one piece published *is* the whole range, so its own measured
            # span is the applied length.
            piece_duration_ns=(covered.end_ns - covered.start_ns if applied is None else applied),
            overlap_ns=quantize_to_sample(request.options.overlap_ns or 0),
            requested_source_range=request.options.source_range,
            actual_source_range=covered,
        )

    @staticmethod
    def _request_hash(request: ExtractAudioRequest) -> str:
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
    def _validate_discovered_media(discovered: DiscoveredMedia, request: ExtractAudioRequest) -> int:
        """Admit the source, and return the duration the geometry is then planned against.

        The admitted duration comes back rather than being read again downstream, for the reason
        `sample_frames` returns its admitted dimensions: a container reporting no duration is refused
        here, and returning the figure is what stops a second reader having to re-decide what an
        absent one means.
        """
        if (  # pylint: disable=too-many-boolean-expressions  # the admitted envelope, one clause per field
            not discovered.seekable
            or discovered.duration_ns is None
            or not discovered.video_streams
            or discovered.container is None
            or "video/quicktime" not in discovered.container
            or "video/x-h264" not in discovered.video_streams[0].codec
        ):
            raise AudioExtractionError(
                "UNSUPPORTED_MEDIA",
                "The media source is not supported for audio extraction.",
            )
        if discovered.duration_ns > MAX_SOURCE_DURATION_NS:
            raise AudioExtractionError(
                "SOURCE_LIMIT_EXCEEDED",
                "The requested source exceeds configured limits.",
            )
        validate_video_envelope(discovered.video_streams[0], AudioExtractionError)
        if request.options.stream_index >= len(discovered.audio_streams):
            raise AudioExtractionError(
                "NO_AUDIO_STREAM",
                "The media source does not contain the requested audio stream.",
            )
        audio_stream = discovered.audio_streams[request.options.stream_index]
        if (
            "audio/mpeg" not in audio_stream.codec
            or "mpegversion" not in audio_stream.codec
            or audio_stream.channels not in {1, 2}
            or audio_stream.sample_rate_hz is None
            or not 8_000 <= audio_stream.sample_rate_hz <= 48_000
        ):
            raise AudioExtractionError(
                "UNSUPPORTED_MEDIA",
                "The selected audio stream is not supported.",
            )
        requested_range = request.options.source_range
        if requested_range is not None and requested_range.end_ns > discovered.duration_ns:
            raise AudioExtractionError(
                "UNSUPPORTED_MEDIA",
                "The requested audio range is outside the source duration.",
            )
        return discovered.duration_ns

    @staticmethod
    def _artifact_id(
        resolved: ResolvedSource,
        request: ExtractAudioRequest,
        piece: AudioPieceOutput,
    ) -> str:
        # The piece index and the requested span join the measured one because a set publishes
        # several pieces of one source under one contract: without them two pieces that happen to
        # measure the same range would collide, and a piece could not be told from the whole-range
        # extraction it was cut from. With no length named there is one piece, its index is 0, and the
        # requested span is what the caller named.
        identity = {
            "source_id": resolved.source_id,
            "tool_contract": TOOL_CONTRACT,
            "configuration": CONFIGURATION,
            "role": "analysis-ready-audio",
            "stream_index": request.options.stream_index,
            "piece_index": piece.output_index,
            "requested_start_ns": (
                None if request.options.source_range is None else request.options.source_range.start_ns
            ),
            "requested_end_ns": (None if request.options.source_range is None else request.options.source_range.end_ns),
            "actual_start_ns": piece.actual_start_ns,
            "actual_end_ns": piece.actual_end_ns,
        }
        canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        return sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _source_identity(request: ExtractAudioRequest, resolved: ResolvedSource) -> SourceIdentity:
        return SourceIdentity(
            uri=request.source.uri,
            source_id=resolved.source_id,
            sha256=resolved.sha256,
            size_bytes=resolved.size_bytes,
        )

    @staticmethod
    def _optional_source_identity(
        request: ExtractAudioRequest, resolved: ResolvedSource | None
    ) -> SourceIdentity | None:
        if resolved is None:
            return None
        return ExtractAudioService._source_identity(request, resolved)

    @staticmethod
    def _pipeline_lineage(gstreamer_version: str) -> AudioPipelineLineage:
        return AudioPipelineLineage(
            image=RUNTIME_IMAGE,
            gstreamer=gstreamer_version,
            elements=PIPELINE_ELEMENTS,
        )

    @staticmethod
    def _error_result(
        operation_id: str,
        execution: ExecutionRef,
        source: SourceIdentity | None,
        started_ns: int,
        failure: OperationFailure,
    ) -> ExtractAudioResult:
        return ExtractAudioResult(
            status=failure.status,
            operation_id=operation_id,
            source=source,
            data=None,
            artifacts=[],
            execution=execution,
            pipeline=(
                ExtractAudioService._pipeline_lineage(failure.gstreamer_version)
                if failure.gstreamer_version is not None
                else None
            ),
            metrics=ExtractAudioMetrics(
                elapsed_ns=monotonic_ns() - started_ns,
                bus_outcome=cast(BusOutcome | None, failure.bus_outcome),
                pipeline_final_state=cast(PipelineFinalState | None, failure.pipeline_final_state),
            ),
            warnings=[],
            error=failure.structured_error,
        )
