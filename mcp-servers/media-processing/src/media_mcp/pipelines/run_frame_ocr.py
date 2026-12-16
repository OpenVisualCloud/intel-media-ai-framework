# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The `run_frame_ocr` service: read caller-named regions of one video at caller-named instants.

The order of its side effects is the contract. The profile is looked up in the installed set before
anything else, so an unknown identifier or version is refused with nothing resolved. Then, inside the
deadline, the profile's bytes are verified and its alphabet read, so a profile that cannot read the
requested mode is refused before the source is opened. Then the source is leased and verified, its
video discovered, and every region converted to pixels and admitted. Only then does the recogniser run.
A refusal at any of those steps has no pipeline and no final state to report.

**Two categories, by stage.** A refusal decided from discovered metadata, before any model stage, is the
media's (`media`); once the recogniser runs, every failure is the local inference stage's (`inference`),
including a frame never reached, a bus error, and a reply the contract cannot carry, which is refused
rather than shortened. That last follows `detect_objects` and `track_objects` and the registry's rule:
the category names the stage that ran and answered, not the media it answered about.
"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from secrets import token_urlsafe
from time import monotonic_ns
from typing import cast

from anyio import CancelScope, current_time, fail_after, to_thread

from media_mcp.contracts.common import BusOutcome, ExecutionRef, PipelineFinalState, SourceIdentity
from media_mcp.contracts.detections import PipelineLineage
from media_mcp.contracts.ocr import (
    MAX_OCR_CHARACTERS,
    MAX_TEXT_CHARACTERS,
    OcrInstantRead,
    OcrLineage,
    OcrRegionRead,
    RunFrameOcrData,
    RunFrameOcrMetrics,
    RunFrameOcrRequest,
    RunFrameOcrResult,
)
from media_mcp.execution import LocalExecutionContext
from media_mcp.idempotency.memory import IdempotencyRepository, IdempotencyScope
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.ctc import CtcRead
from media_mcp.pipelines.discover import DiscoveredMedia, MediaDiscoverer, MediaDiscoveryError
from media_mcp.pipelines.envelope import MAX_SOURCE_DURATION_NS, validate_video_envelope
from media_mcp.pipelines.models import (
    ModelProfileError,
    ModelProfileResolver,
    ResolvedModelProfile,
)
from media_mcp.pipelines.ocr import (
    AlphabetUnavailable,
    FrameOcrCancelled,
    FrameOcrError,
    FrameRecogniser,
    FrameRecognition,
    OcrPlan,
    RecogniserSpec,
    plan_reads,
    recognition_alphabet,
    serves_mode,
)
from media_mcp.pipelines.ocr_canvas import CANVAS_FILL
from media_mcp.pipelines.operation import OperationFailure, run_idempotent_operation
from media_mcp.sources.workspace import (
    ResolvedSource,
    SourcePolicyError,
    WorkspaceSourceResolver,
)

TOOL_CONTRACT = "run_frame_ocr@0.1.0"
RUNTIME_IMAGE = "intel/dlstreamer@sha256:2380ef0ae8564e63e07bb8764d198bddee0f872ac675f52f158989a1087b34cb"
#: One configuration identity for the one way this tool reads: decode the first frame at or after each
#: instant, place each region on a mid-grey canvas at the recogniser's aspect, infer on it, and decode
#: the raw output with greedy CTC. Reads made any other way are not comparable with these.
CONFIGURATION = "grey-canvas-gvainference-ctc-greedy-finite-video-v1"
PIPELINE = "frame-ocr"
DECODER = "ctc-greedy-v1"
#: The one pre-processing backend a recognition profile may name. Measured in the pinned image with
#: `gvainference`: only `ie` applies a model-proc's `input_preproc`, which is where this tool's profiles
#: state their normalisation. `opencv` either ignores it or fails pre-processing in a way that leaves
#: the element wedged in PAUSED, which no teardown order releases, so such a profile is refused before
#: any element exists rather than run.
PREPROCESSING_BACKEND = "ie"


class RecognitionProfileUnsupported(RuntimeError):
    """A profile outside the installed set, or one that cannot read the requested mode."""

    code = "ANALYSIS_PROFILE_UNSUPPORTED"
    retryable = False


class FrameOcrRefused(FrameOcrError):
    """A call refused because of its media, decided from discovered metadata before any model stage."""


@dataclass(frozen=True)
class FrameOcrDependencies:
    """`run_frame_ocr`'s collaborators: the installed recognition profiles and the recogniser.

    Defined beside the service because the service consumes it whole, so the registration cannot
    assemble it wrongly.
    """

    profiles: Mapping[tuple[str, int], ModelProfileResolver]
    recogniser: FrameRecogniser


@dataclass(frozen=True)
class SourceAccess:
    """How the service reaches a source: authorize and verify it, then discover what it holds."""

    resolver: WorkspaceSourceResolver
    discoverer: MediaDiscoverer


@dataclass(frozen=True)
class _Call:
    """One call's identity, which every result it produces carries."""

    request: RunFrameOcrRequest
    operation_id: str
    execution: ExecutionRef
    started_ns: int


@dataclass(frozen=True)
class _Recognition:
    """What a verified profile settles for one call: how to run it, and what to report it as."""

    spec: RecogniserSpec
    lineage: OcrLineage
    dl_streamer: str


@dataclass
class _Progress:
    """What one call has established so far, kept where an error result can still report it."""

    recognition: _Recognition | None = None
    source: SourceIdentity | None = None
    plan: OcrPlan | None = None


class RunFrameOcrService:
    def __init__(
        self,
        *,
        execution_context: LocalExecutionContext,
        source: SourceAccess,
        frame_ocr: FrameOcrDependencies,
        idempotency_repository: IdempotencyRepository,
        capacity: MediaOperationCapacity | None = None,
    ) -> None:
        self._execution_context = execution_context
        self._source = source
        self._frame_ocr = frame_ocr
        self._idempotency_repository = idempotency_repository
        self._capacity = capacity or MediaOperationCapacity(1)

    async def read(self, request: RunFrameOcrRequest) -> RunFrameOcrResult:
        started_ns = monotonic_ns()
        execution = _execution_ref(request)

        def error_result(operation_id: str, failure: OperationFailure) -> RunFrameOcrResult:
            call = _Call(request, operation_id, execution, started_ns)
            return _error_result(call, failure, _Progress())

        if request.workspace_id != self._execution_context.workspace_handle.workspace_id:
            return error_result(token_urlsafe(18), OperationFailure.source_unavailable())
        options = request.options
        resolver = self._frame_ocr.profiles.get((options.recognition_profile_id, options.recognition_profile_version))
        if resolver is None:
            return error_result(
                token_urlsafe(18),
                OperationFailure.inference_stage(
                    RecognitionProfileUnsupported("The recognition profile is not installed.")
                ),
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
            execute=lambda operation_id: self._execute(_Call(request, operation_id, execution, started_ns), resolver),
            error_result=error_result,
            cancelled_error_type=FrameOcrCancelled,
        )

    async def _execute(self, call: _Call, resolver: ModelProfileResolver) -> RunFrameOcrResult:
        request = call.request
        progress = _Progress()
        deadline: CancelScope | None = None
        try:
            with fail_after(request.execution.timeout_seconds) as deadline:
                remaining = _remaining(deadline)
                progress.recognition = await _resolve(request, resolver)
                async with self._source.resolver.lease(self._execution_context, request.source) as resolved:
                    progress.source = _source_identity(request, resolved)
                    progress.plan = await self._admit(request, resolved, progress.recognition.spec, remaining())
                    recognition = await self._frame_ocr.recogniser.recognise(
                        resolved.path, progress.plan, progress.recognition.spec, remaining()
                    )
                    return _result(call, progress, recognition)
        except FrameOcrCancelled as error:
            if deadline is None or not deadline.cancel_called:
                raise
            failure = OperationFailure.deadline_exceeded(error)
        except Exception as error:  # pylint: disable=broad-exception-caught  # `_failure` maps every registered error and re-raises the rest
            # Every registered failure is mapped; anything else is a defect and `_failure` re-raises it.
            failure = _failure(error)
        return _error_result(
            call,
            failure,  # pylint: disable=used-before-assignment  # every except arm assigns it or raises; the try body returns
            progress,
        )

    async def _admit(
        self,
        request: RunFrameOcrRequest,
        resolved: ResolvedSource,
        spec: RecogniserSpec,
        timeout_seconds: float,
    ) -> OcrPlan:
        """Discover the video and decide everything that can be decided before a pipeline exists."""
        discovered = await self._source.discoverer.discover(resolved.path, timeout_seconds)
        width, height = _admitted_frame_size(discovered)
        try:
            return plan_reads(
                request.options.instants,
                width,
                height,
                input_width=spec.input_width,
                input_height=spec.input_height,
            )
        except FrameOcrError as error:
            raise FrameOcrRefused(error.code, str(error)) from error


def _remaining(deadline: CancelScope) -> Callable[[], float]:
    def remaining() -> float:
        seconds = deadline.deadline - current_time()
        if seconds <= 0:
            raise TimeoutError
        return seconds

    return remaining


def _failure(error: Exception) -> OperationFailure:
    """The typed failure for every exception a stage of this call may raise. Order matters here.

    `FrameOcrRefused` is a `FrameOcrError`, so it is matched first; `TimeoutError` is an `OSError`,
    which nothing below catches. Anything unregistered is a defect and is re-raised.
    """
    if isinstance(error, SourcePolicyError):
        return OperationFailure.source_policy(error.code, str(error))
    if isinstance(error, (FrameOcrRefused, MediaDiscoveryError)):
        return OperationFailure.media_stage(error)
    if isinstance(error, (FrameOcrError, ModelProfileError, RecognitionProfileUnsupported)):
        return OperationFailure.inference_stage(error)
    if isinstance(error, TimeoutError):
        return OperationFailure.deadline_exceeded()
    raise error


async def _resolve(request: RunFrameOcrRequest, resolver: ModelProfileResolver) -> _Recognition:
    """Verify the profile, read its alphabet, and refuse one that cannot read the requested mode."""
    options = request.options
    profile = await resolver.resolve(
        options.recognition_profile_id, profile_version=options.recognition_profile_version
    )
    shape = profile.manifest.input
    if profile.model_proc_path is None or profile.model_proc_sha256 is None or shape.kind != "static":
        raise RecognitionProfileUnsupported("The recognition profile records no alphabet or no fixed input geometry.")
    if profile.manifest.inference.preprocessing_backend != PREPROCESSING_BACKEND:
        raise RecognitionProfileUnsupported(
            "The recognition profile names a pre-processing backend that does not apply its model-proc."
        )
    model_proc = await to_thread.run_sync(_verified_bytes, profile.model_proc_path, profile.model_proc_sha256)
    try:
        alphabet = recognition_alphabet(model_proc)
    except AlphabetUnavailable as error:
        raise RecognitionProfileUnsupported(
            "The recognition profile names no alphabet this tool can decode."
        ) from error
    if not serves_mode(alphabet, options.mode):
        raise RecognitionProfileUnsupported(f"The recognition profile's alphabet cannot read {options.mode} mode.")
    spec = RecogniserSpec(
        network_path=profile.network_path,
        model_proc_path=profile.model_proc_path,
        device=profile.manifest.inference.device,
        preprocessing_backend=profile.manifest.inference.preprocessing_backend,
        color_order=shape.color_order,
        input_width=shape.width,
        input_height=shape.height,
        alphabet=alphabet,
        mode=options.mode,
        inference_precision=profile.manifest.inference.precision_hint,
    )
    return _Recognition(
        spec=spec,
        lineage=_lineage(profile, spec),
        dl_streamer=profile.manifest.compatibility.dl_streamer,
    )


def _verified_bytes(path: Path, expected_sha256: str) -> bytes:
    """The model-proc's bytes, hashed as read: the resolver verified the path, this the content used."""
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected_sha256:
        raise ModelProfileError("The model profile is unavailable.")
    return content


def _lineage(profile: ResolvedModelProfile, spec: RecogniserSpec) -> OcrLineage:
    manifest = profile.manifest
    return OcrLineage(
        profile_id=manifest.profile_id,
        # From the document rather than the request: the resolver refuses a mismatch, and lineage says
        # what answered rather than what was asked for.
        profile_version=manifest.profile_version,
        model_family=manifest.model_family,
        network_sha256=profile.network_sha256,
        weights_sha256=profile.weights_sha256,
        alphabet_sha256=spec.alphabet.sha256,
        alphabet_size=len(spec.alphabet.symbols),
        decoder=DECODER,
        input_width=spec.input_width,
        input_height=spec.input_height,
        canvas_fill=CANVAS_FILL,
        device=spec.device,
    )


def _admitted_frame_size(discovered: DiscoveredMedia) -> tuple[int, int]:
    """The decoded frame size, once the source is one the decode graph reads and the envelope admits.

    The same admission `sample_frames` makes for its interval graph, which this tool's decode graph
    is: a seekable MP4 holding H.264 as its first video stream, inside the frozen envelope.
    """
    if (
        not discovered.seekable
        or discovered.duration_ns is None
        or discovered.container is None
        or "video/quicktime" not in discovered.container
    ):
        raise FrameOcrRefused("UNSUPPORTED_MEDIA", "The media source is not supported for frame OCR.")
    if discovered.duration_ns > MAX_SOURCE_DURATION_NS:
        raise FrameOcrRefused("SOURCE_LIMIT_EXCEEDED", "The requested source exceeds configured limits.")
    if not discovered.video_streams:
        raise FrameOcrRefused("NO_VIDEO_STREAM", "The media source does not contain a video stream.")
    stream = discovered.video_streams[0]
    if "video/x-h264" not in stream.codec:
        raise FrameOcrRefused("UNSUPPORTED_MEDIA", "The selected video stream is not supported.")
    return validate_video_envelope(stream, FrameOcrRefused)


def _region_read(region_id: str, read: CtcRead) -> OcrRegionRead:
    return OcrRegionRead(
        region_id=region_id,
        status=read.status,
        text=read.text,
        confidence=read.confidence,
        character_confidences=list(read.character_confidences),
    )


def _refuse_unreportable(recognition: FrameRecognition) -> None:
    """Refuse reads the contract cannot carry, rather than shortening any of them.

    Checked against what the recogniser read, before any result model exists: a text longer than one
    region may hold, and characters past the whole reply's bound, are both answers this response cannot
    describe, and a shortened one would read exactly like a complete one.
    """
    texts = [read.text or "" for instant in recognition.instants for read in instant.reads]
    if any(len(text) > MAX_TEXT_CHARACTERS for text in texts) or (sum(map(len, texts)) > MAX_OCR_CHARACTERS):
        # The model stage ran and answered, so this is that stage's refusal (`inference`), as it is for
        # `detect_objects` and `track_objects`: the category names the stage, not the media.
        raise FrameOcrError(
            "UNSUPPORTED_MEDIA",
            "The regions hold more text than one result can carry; name fewer regions or instants.",
            bus_outcome=recognition.bus_outcome,
            pipeline_final_state=recognition.pipeline_final_state,
            gstreamer_version=recognition.gstreamer_version,
        )


def _result(call: _Call, progress: _Progress, recognition: FrameRecognition) -> RunFrameOcrResult:
    request = call.request
    assert progress.recognition is not None and progress.plan is not None
    _refuse_unreportable(recognition)
    instants = [
        OcrInstantRead(
            requested_pts_ns=requested.requested_pts_ns,
            source_pts_ns=answered.source_pts_ns,
            regions=[
                _region_read(region.region_id, read)
                for region, read in zip(requested.regions, answered.reads, strict=True)
            ],
        )
        for requested, answered in zip(request.options.instants, recognition.instants, strict=True)
    ]
    return RunFrameOcrResult(  # pyright: ignore[reportCallIssue]  # the default of `warnings` sits in its Annotated Field, which pyright does not read
        status="ok",
        operation_id=call.operation_id,
        source=progress.source,
        data=RunFrameOcrData(
            mode=request.options.mode,
            frame_width=progress.plan.frame_width,
            frame_height=progress.plan.frame_height,
            instants=instants,
        ),
        lineage=progress.recognition.lineage,
        pipeline=_pipeline(progress.recognition, recognition.gstreamer_version),
        execution=call.execution,
        metrics=RunFrameOcrMetrics(
            elapsed_ns=monotonic_ns() - call.started_ns,
            decoded_frame_count=recognition.decoded_frame_count,
            recognised_region_count=recognition.recognised_region_count,
            bus_outcome=cast(BusOutcome, recognition.bus_outcome),
            pipeline_final_state=cast(PipelineFinalState, recognition.pipeline_final_state),
        ),
        error=None,
    )


def _pipeline(recognition: _Recognition, gstreamer_version: str) -> PipelineLineage:
    return PipelineLineage(image=RUNTIME_IMAGE, gstreamer=gstreamer_version, dl_streamer=recognition.dl_streamer)


def _error_result(call: _Call, failure: OperationFailure, progress: _Progress) -> RunFrameOcrResult:
    """A failed or cancelled call, carrying whatever it had established: source, lineage, teardown."""
    recognition = progress.recognition
    return RunFrameOcrResult(  # pyright: ignore[reportCallIssue]  # the defaults of `warnings` and `error` sit in their Annotated Fields, which pyright does not read
        status=failure.status,
        operation_id=call.operation_id,
        source=progress.source,
        data=None,
        lineage=None if recognition is None else recognition.lineage,
        pipeline=(
            _pipeline(recognition, failure.gstreamer_version)
            if recognition is not None and failure.gstreamer_version is not None
            else None
        ),
        execution=call.execution,
        metrics=RunFrameOcrMetrics(
            elapsed_ns=monotonic_ns() - call.started_ns,
            bus_outcome=cast(BusOutcome | None, failure.bus_outcome),
            pipeline_final_state=cast(PipelineFinalState | None, failure.pipeline_final_state),
        ),
        error=failure.structured_error,
    )


def _execution_ref(request: RunFrameOcrRequest) -> ExecutionRef:
    """Built before the first possible failure, naming the requested profile, so every result has it."""
    return ExecutionRef(
        tool_contract=TOOL_CONTRACT,
        pipeline=PIPELINE,
        configuration=CONFIGURATION,
        reproducibility="model_bound",
        model_profile=request.options.recognition_profile_id,
    )


def _request_hash(request: RunFrameOcrRequest) -> str:
    payload = request.model_dump(mode="json", exclude={"idempotency_key"})
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(canonical.encode("utf-8")).hexdigest()


def _source_identity(request: RunFrameOcrRequest, resolved: ResolvedSource) -> SourceIdentity:
    return SourceIdentity(
        uri=request.source.uri,
        source_id=resolved.source_id,
        sha256=resolved.sha256,
        size_bytes=resolved.size_bytes,
    )
