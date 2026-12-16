# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The `transcribe_audio` service: speech in a published WAV, as text on the video's own timeline.

The first tool here whose model runs somewhere else, and the orderings below are what that costs.

**Everything that can refuse the audio runs before the audio leaves the process.** The workspace, the
artifact's bytes and provenance, its wave format, and whether its recorded span can carry a timeline at
all are all settled first, because refusing after the reply arrives does not undo having uploaded
somebody's media to another team's service.

**The reply is placed on the source timeline from the record, never from the request.** The offset
comes from the provenance the store wrote beside the bytes, so a caller cannot relabel where its audio
sat in the video, and `map_transcript_to_source_time` refuses anything that still will not fit.

**One hosted call means one deadline.** The operation's remaining budget is handed to the client, so
the transport bound and the operation bound cannot contradict each other — a tool that kept them apart
would report its own deadline while a socket was still waiting, or let a request outlive the call that
made it.

No GStreamer graph is built anywhere here, which is why the result carries no pipeline block and no bus
outcome, and why this tool holds a bound of its own rather than the shared media capacity gate.
"""

import json
import wave
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
from pathlib import PurePosixPath
from secrets import token_urlsafe
from time import monotonic_ns

from anyio import current_time, fail_after, get_cancelled_exc_class, to_thread

from media_mcp.artifacts.provenance import ArtifactOrigin
from media_mcp.artifacts.read import ResolvedArtifact, WorkspaceArtifactReader
from media_mcp.artifacts.workspace import (
    ArtifactPublication,
    ArtifactStore,
    ArtifactStoreError,
)
from media_mcp.contracts.artifact import ArtifactRef
from media_mcp.contracts.common import ExecutionMetrics, SourceIdentity
from media_mcp.contracts.transcript import (
    ArtifactTranscriptData,
    ExternalExecutionLineage,
    TranscribeAudioRequest,
    TranscriptData,
    TranscriptResult,
)
from media_mcp.execution import LocalExecutionContext
from media_mcp.idempotency.memory import IdempotencyRepository, IdempotencyScope
from media_mcp.inference.client import (
    TRANSCRIPTION_CONTRACT_VERSION,
    HttpInferenceClient,
    InferenceFailure,
    SilentAudio,
    TranscriptionRequest,
    TranscriptionResult,
)
from media_mcp.inference.endpoint import HostedModel, InferenceEndpoint, ModelProfileUnsupported
from media_mcp.inference.speed import DeadlinePolicy, DeadlineTooShort, Observation, SpeedBook, admit, speed_key
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.operation import (
    DEADLINE_EXCEEDED,
    MediaOperationCancelled,
    MediaOperationError,
    OperationFailure,
    run_idempotent_operation,
)
from media_mcp.sources.workspace import SourcePolicyError
from media_mcp.subtitles import WEBVTT_MEDIA_TYPE, webvtt_document
from media_mcp.transcripts import TranscriptTimeMappingError, map_transcript_to_source_time

TOOL_CONTRACT = "transcribe_audio@0.1.0"

#: One configuration identity for the one thing this tool does: send a published mono 16 kHz WAV to the
#: configured speech capability and place the reply on the source timeline. Hashed into the sidecar's
#: artifact id, so changing how a sidecar is produced changes the id a caller may have recorded.
CONFIGURATION = "hosted-transcription-source-time-finite-video-poc-v1"

#: The audio this tool accepts, which is exactly what `extract_audio` publishes and what the
#: transcription route was measured against on 2026-08-25. Anything else is refused rather than sent
#: and hoped for.
REQUIRED_CHANNELS = 1
REQUIRED_SAMPLE_RATE_HZ = 16_000
REQUIRED_SAMPLE_WIDTH_BYTES = 2

#: How many transcriptions one server runs at once. **Not the shared media capacity gate**: no native
#: pipeline is built here, so taking that gate would block real media work behind a network call, and
#: the invariant it protects — one live pipeline — is not this tool's to hold. A bound of its own is
#: still worth having on one replica, because each call holds a whole audio artifact in memory while it
#: waits; a second concurrent caller is refused with the retryable capacity code rather than queued
#: behind an unbounded wait.
MAX_CONCURRENT_TRANSCRIPTIONS = 1

#: What the caller is told when the model heard nothing. Silence is a successful answer — an empty
#: transcript is the fact a search index wants — but it is not something to leave a caller to infer
#: from an empty list, which reads identically to a bug.
NO_SPEECH_WARNING = "the audio carried no speech, so the transcript is empty"


@dataclass(frozen=True)
class TranscriptionDependencies:
    """`transcribe_audio`'s collaborators: the hosted capability, and how to read one artifact.

    Bundled, and bundled *here* rather than beside the server factory's other dependency values,
    because the service consumes it whole — a value the service defines is one the registration cannot
    assemble wrongly.

    `open_client` is a factory rather than a client because the client owns an HTTP connection pool it
    must close on every terminal path, so one is opened per call inside an `async with`. A test
    substitutes a factory that puts a faked **transport** behind the real client; substituting the
    client itself would remove the boundary the whole evidence for this tool rests on.
    """

    endpoint: InferenceEndpoint
    open_client: Callable[[InferenceEndpoint], HttpInferenceClient] = HttpInferenceClient
    artifact_reader: WorkspaceArtifactReader = field(default_factory=WorkspaceArtifactReader)
    #: How fast each speech model has been on this machine, behind every computed deadline.
    speed: SpeedBook = field(default_factory=SpeedBook)
    deadlines: DeadlinePolicy = field(default_factory=DeadlinePolicy)


@dataclass(frozen=True)
class _Run:
    """Everything one call carries once the audio is verified, so stages pass a value not a list."""

    request: TranscribeAudioRequest
    model: HostedModel
    audio: ArtifactRef
    audio_bytes: bytes
    source: SourceIdentity
    operation_id: str
    remaining_seconds: Callable[[], float]


def wave_format_of(audio_bytes: bytes) -> tuple[int, int, int]:
    """The channel count, sample rate, and sample width of a WAV, or a refusal.

    Parsed with the standard library rather than by reading the header by hand: a chunk layout is a
    format somebody else already implemented correctly, and a hand-rolled offset would accept a file
    whose `fmt ` chunk is not where it was assumed to be.
    """
    try:
        with closing(wave.open(BytesIO(audio_bytes), "rb")) as opened:
            return (
                opened.getnchannels(),
                opened.getframerate(),
                opened.getsampwidth(),
            )
    except (wave.Error, EOFError) as error:
        raise MediaOperationError(
            "UNSUPPORTED_MEDIA",
            "The submitted artifact is not a readable WAV audio file.",
        ) from error


def require_transcribable_audio(audio_bytes: bytes) -> None:
    """Refuse audio the speech route was never measured against, before any of it is sent.

    A pure decision on bytes we already hold, so the unit layer proves it without a request. The
    numbers are `extract_audio`'s own output rather than a preference: a caller that resampled or
    remixed a WAV elsewhere is submitting audio nothing here has evidence about, and the honest answer
    is a refusal rather than a transcript whose timings may be stretched by the ratio.
    """
    channels, sample_rate, sample_width = wave_format_of(audio_bytes)
    if (channels, sample_rate, sample_width) != (
        REQUIRED_CHANNELS,
        REQUIRED_SAMPLE_RATE_HZ,
        REQUIRED_SAMPLE_WIDTH_BYTES,
    ):
        raise MediaOperationError(
            "UNSUPPORTED_MEDIA",
            "The audio must be mono 16 kHz 16-bit PCM, as extract_audio publishes it.",
        )


def require_mappable_audio(audio: ArtifactRef) -> int:
    """The length of the audio inside the artifact, or a refusal that it cannot be placed at all.

    Two facts come out of one check. The span of the recorded `source_range` **is** the audio's own
    duration, because `extract_audio` derives its end from the sample count at the natural rate — so
    nothing here parses a header for a duration, and the number the segments are bounded against is
    the same number they are offset by.

    A discontinuous artifact is refused here rather than in the mapper. One offset cannot place a
    segment inside audio that skips, so the transcript would be refused anyway — after a model call had
    already been paid for.
    """
    if audio.source_range.discontinuity:
        raise MediaOperationError(
            "UNSUPPORTED_MEDIA",
            "A discontinuous audio artifact cannot be placed on the source timeline.",
        )
    return audio.source_range.end_ns - audio.source_range.start_ns


class TranscribeAudioService:
    def __init__(
        self,
        *,
        execution_context: LocalExecutionContext,
        transcription: TranscriptionDependencies,
        artifact_store: ArtifactStore,
        idempotency_repository: IdempotencyRepository,
    ) -> None:
        self._execution_context = execution_context
        self._transcription = transcription
        self._artifact_store = artifact_store
        self._idempotency_repository = idempotency_repository
        self._capacity = MediaOperationCapacity(MAX_CONCURRENT_TRANSCRIPTIONS)
        if transcription.endpoint.transcribe_model is None:
            # Misconfiguration fails at construction, never at the first call: the registration gate
            # already declines to advertise this tool without a speech model, so reaching here without
            # one is our own wiring defect and there is no runtime "tool unavailable" path to take.
            raise ValueError("transcribe_audio requires a configured transcription model")

    async def transcribe(self, request: TranscribeAudioRequest) -> TranscriptResult:
        started_ns = monotonic_ns()
        # The workspace first, as in caption_image: a caller addressing another workspace learns nothing
        # about this one, not even which models it offers.
        if request.workspace_id != self._execution_context.workspace_handle.workspace_id:
            return self._error_result(token_urlsafe(18), None, started_ns, OperationFailure.source_unavailable())
        try:
            model = self._transcription.endpoint.transcribe_for(request.options.model_profile)
        except ModelProfileUnsupported as error:
            # Refused before any reservation and with no lineage: a name this deployment does not offer
            # resolves to no model a lineage could truthfully name.
            return self._error_result(token_urlsafe(18), None, started_ns, OperationFailure.inference_stage(error))
        lineage = self._lineage(model)

        def error_result(operation_id: str, failure: OperationFailure) -> TranscriptResult:
            return self._error_result(operation_id, lineage, started_ns, failure)

        # Taken with the model as resolved: omitting model_profile and naming the default are one request.
        request_hash = self._request_hash(request, model.name)
        return await run_idempotent_operation(
            repository=self._idempotency_repository,
            scope=IdempotencyScope(
                principal_id=self._execution_context.identity.principal_id,
                tenant_id=self._execution_context.identity.tenant_id,
                workspace_id=request.workspace_id,
                tool_contract=TOOL_CONTRACT,
                key=request.idempotency_key,
            ),
            request_hash=request_hash,
            capacity=self._capacity,
            execute=lambda operation_id: self._execute(request, model, operation_id, lineage, started_ns),
            error_result=error_result,
            # This operation owns no pipeline, so it has no cancellation of its own to name. The base
            # is passed because the protocol requires a type; a caller's cancel is handled by the
            # helper's own arm, which records the cancelled outcome and re-raises the original.
            cancelled_error_type=MediaOperationCancelled,
        )

    async def _execute(
        self,
        request: TranscribeAudioRequest,
        model: HostedModel,
        operation_id: str,
        lineage: ExternalExecutionLineage,
        started_ns: int,
    ) -> TranscriptResult:
        # Held across the except arms so a failure raised after the read still says which artifact and
        # which video it was about. `None` means nothing was verified, and the two facts arrive
        # together because the reader establishes them together.
        verified: ResolvedArtifact | None = None
        try:
            # Bounds reading the artifact; the model call gets its own deadline once its length is known.
            limit = request.execution.timeout_seconds or self._transcription.deadlines.ceiling_seconds
            with fail_after(limit) as deadline:
                async with self._transcription.artifact_reader.lease(
                    self._execution_context,
                    artifact_uri=request.audio.artifact_uri,
                    expected_sha256=request.audio.expected_sha256,
                ) as resolved:
                    verified = resolved
                    run = _Run(
                        request=request,
                        model=model,
                        audio=resolved.reference,
                        audio_bytes=await self._verified_audio(resolved),
                        source=resolved.provenance.source,
                        operation_id=operation_id,
                        remaining_seconds=lambda: deadline.deadline - current_time(),
                    )
                    return await self._transcribed(run, lineage, started_ns)
        except SourcePolicyError as error:
            failure = OperationFailure.source_policy(error.code, str(error))
        except MediaOperationError as error:
            failure = OperationFailure.media_stage(error)
        except InferenceFailure as error:
            failure = OperationFailure.external_stage(error)
        except DeadlineTooShort as error:
            failure = OperationFailure.deadline_too_short(str(error))
        except TranscriptTimeMappingError as error:
            # The client places every segment inside the audio it was told the length of, so reaching
            # here means the reply still cannot be read as a timeline over this artifact. That is a
            # reply we cannot use rather than a fact about the media, and refusing it is what stops
            # evidence that looks correct and is not.
            failure = OperationFailure.external_stage(MediaOperationError("EXTERNAL_CONTRACT_INVALID", str(error)))
        # `TimeoutError` is a subclass of `OSError`, so it is caught first or not at all — ordered the
        # other way round an expired deadline is reported as bytes that could not be persisted.
        except TimeoutError:
            failure = OperationFailure.deadline_exceeded()
        except (ArtifactStoreError, OSError) as error:
            failure = OperationFailure.artifact_write_error(error)
        # Every except arm above assigns it, and the try returns.
        # pylint: disable-next=used-before-assignment
        return self._error_result(operation_id, lineage, started_ns, failure, verified=verified)

    @staticmethod
    async def _verified_audio(resolved: ResolvedArtifact) -> bytes:
        """The artifact's bytes, off the event loop, and refused unless they are transcribable.

        Read in a worker thread because the file is up to tens of megabytes and this coroutine holds
        the event loop for every other request while it runs.
        """
        audio_bytes = await to_thread.run_sync(resolved.path.read_bytes, abandon_on_cancel=False)
        require_transcribable_audio(audio_bytes)
        return audio_bytes

    async def _transcribed(self, run: _Run, lineage: ExternalExecutionLineage, started_ns: int) -> TranscriptResult:
        duration_ns = require_mappable_audio(run.audio)
        outcome = await self._within_its_deadline(run, duration_ns)
        transcript = map_transcript_to_source_time(run.audio, outcome.transcript, language=outcome.language)
        artifacts = await self._publish_subtitles(run, transcript)
        return TranscriptResult(
            status="ok",
            operation_id=run.operation_id,
            source=run.source,
            audio_artifact=run.audio,
            data=transcript,
            artifacts=artifacts,
            warnings=list(outcome.warnings),
            # The model the reply named, which may be a specific revision of the capability alias we
            # asked for. Lineage records what answered, not what was requested.
            execution=lineage.model_copy(update={"model": outcome.model}),
            metrics=ExecutionMetrics(elapsed_ns=monotonic_ns() - started_ns),
            error=None,
        )

    async def _within_its_deadline(self, run: _Run, duration_ns: int) -> TranscriptionResult:
        """The model call, under a deadline computed for this much audio, and timed for the next one.

        Refused before the call when the predicted time does not fit what the caller allowed. A call that runs
        out of time is kept as "at least this long", so the next deadline for this model is longer.
        """
        key = speed_key("transcribe_audio", run.model.model)
        audio_seconds = duration_ns / 1_000_000_000
        speed = self._transcription.speed
        admission = admit(
            self._transcription.deadlines,
            speed.estimate(key),
            audio_seconds,
            run.request.execution.timeout_seconds,
            unit_name="seconds of audio",
        )
        if admission.refusal is not None:
            raise DeadlineTooShort(admission.refusal)
        started = current_time()
        try:
            with fail_after(admission.deadline_seconds) as call:
                outcome = await self._ask_for_speech(
                    run, duration_ns, lambda: min(run.remaining_seconds(), call.deadline - current_time())
                )
        except TimeoutError:
            speed.record(key, Observation(audio_seconds, current_time() - started, finished=False))
            raise
        except get_cancelled_exc_class():
            # The caller's own budget, which started before the audio was read, can end the call first: that
            # is running out of time too, and it must raise the next estimate as the inner deadline would.
            if run.remaining_seconds() <= 0:
                speed.record(key, Observation(audio_seconds, current_time() - started, finished=False))
            raise
        except InferenceFailure as failure:
            if failure.code == DEADLINE_EXCEEDED:
                speed.record(key, Observation(audio_seconds, current_time() - started, finished=False))
            raise
        speed.record(key, Observation(audio_seconds, current_time() - started))
        return outcome

    async def _ask_for_speech(
        self, run: _Run, duration_ns: int, remaining_seconds: Callable[[], float]
    ) -> TranscriptionResult:
        """One call to the endpoint, with silence translated into an answer rather than a failure.

        The client raises `NO_SPEECH_DETECTED`, and is right to: it has to tell silence from a reply it
        cannot read. A tool is the wrong place to keep that distinction as a failure, because "nothing
        was said here" is a fact worth storing and an error whose retry can never succeed is a trap —
        the same audio holds the same silence however often it is sent.
        """
        async with self._transcription.open_client(self._transcription.endpoint) as client:
            try:
                return await client.transcribe(
                    TranscriptionRequest(
                        artifact_id=run.audio.artifact_id,
                        audio_bytes=run.audio_bytes,
                        duration_ns=duration_ns,
                        language=run.request.options.language,
                        model=run.model.model,
                        # The part's media type is left at the client's default rather than echoed
                        # from the record. `audio/wav` is the exact value the real gateway was
                        # measured accepting, and the format gate above has already established that
                        # these bytes are a WAV — so a record naming a synonym would send an unprobed
                        # value for no gain.
                    ),
                    timeout_seconds=remaining_seconds(),
                )
            except SilentAudio as silence:
                return self._silence(silence)

    @staticmethod
    def _silence(silence: SilentAudio) -> TranscriptionResult:
        """The empty transcript, attributed to whatever actually answered.

        **A reply was read.** Silence is decided from the segments the endpoint returned, so the model
        it named and the language it reported are both in hand at the moment the client raises — and
        discarding them for the configured alias would make two stored rows from one deployment
        disagree about what answered, blanking the field an operator reads to spot a gateway reroute
        exactly where it costs least to keep. The client's own fallbacks still apply, so a reply
        naming no model is attributed to the one that was asked.

        The language is carried too, for the same reason and because
        `TranscriptData.language` promises the language the model reported "or null when it reported
        none": on a silent clip it reported one, so null would be a false statement about the reply.
        A language beside zero segments claims nothing about speech — the segments are the evidence,
        and there are none — while a language that disappeared with the speech would leave a
        consumer unable to tell a route that detects a language from one that never reports any.
        """
        return TranscriptionResult(
            transcript=ArtifactTranscriptData(segments=[]),
            language=silence.language,
            model=silence.model,
            warnings=(NO_SPEECH_WARNING,),
        )

    async def _publish_subtitles(self, run: _Run, transcript: TranscriptData) -> list[ArtifactRef]:
        """Write the sidecar, or fail the call. There is no third outcome.

        A transcript returned beside a sidecar that was asked for and is missing would be
        indistinguishable from one whose subtitles were never requested, so the write is part of the
        operation rather than a best effort after it.
        """
        if not run.request.options.publish_subtitles:
            return []
        document = webvtt_document(transcript)
        artifact_id = self._subtitle_id(run, document)
        origin = ArtifactOrigin(
            artifact_id=artifact_id,
            media_type=WEBVTT_MEDIA_TYPE,
            # The sidecar describes the same span of the source as the audio it was derived from.
            source_range=run.audio.source_range,
            source=run.source,
            tool_contract=TOOL_CONTRACT,
        )
        async with self._artifact_store.stage(self._execution_context) as staged:
            await to_thread.run_sync(
                lambda: staged.path.write_text(document, encoding="utf-8"),
                abandon_on_cancel=False,
            )
            (stored,) = await self._artifact_store.finalize_many(
                self._execution_context,
                (
                    ArtifactPublication(
                        staged=staged,
                        relative_path=PurePosixPath("subtitles", f"{artifact_id}.vtt"),
                        origin=origin,
                    ),
                ),
            )
        return [
            ArtifactRef(
                artifact_id=artifact_id,
                uri=stored.uri,
                media_type=WEBVTT_MEDIA_TYPE,
                size_bytes=stored.size_bytes,
                sha256=f"sha256:{stored.sha256}",
                source_range=origin.source_range,
            )
        ]

    def _subtitle_id(self, run: _Run, document: str) -> str:
        """A function of the audio, the request's options, this tool's contract, **and the bytes**.

        The inputs alone cannot identify this artifact, because they did not decide it: the cues come
        from a hosted model, and this tool's `reproducibility` is `model_bound` precisely because the
        same call can answer differently. An id derived from the inputs only is therefore a
        deterministic name for non-deterministic bytes — and the store refuses to rewrite a published
        artifact, so a second observation under a fresh idempotency key aimed different bytes at the
        first one's path and lost a paid-for transcription to a conflict no retry could clear.

        Hashing the rendered document makes a differing reply a *different* artifact, which is the
        honest answer for a `model_bound` producer: a second observation is another reading, not an
        illegal rewrite of the first. An identical reply still yields the same id, so a re-run that
        genuinely agrees still publishes once — the id follows the answer rather than the attempt.
        """
        payload = {
            "artifact_id": run.audio.artifact_id,
            "artifact_sha256": run.audio.sha256,
            "configuration": CONFIGURATION,
            "content_sha256": sha256(document.encode("utf-8")).hexdigest(),
            "language": run.request.options.language,
            "tool_contract": TOOL_CONTRACT,
        }
        return sha256(_canonical(payload)).hexdigest()

    @staticmethod
    def _lineage(model: HostedModel) -> ExternalExecutionLineage:
        """Built before the first possible failure, so even the earliest error carries it.

        The model here is the configured one, because an error result exists for calls that never read
        a reply. `_transcribed` replaces it with the model the reply named.

        `model_revision` is always null. The transcription route reports no revision, and the one
        consumer who would use that field keys re-embedding on it — a synthesized value there is worse
        than an absent one.
        """
        return ExternalExecutionLineage(
            contract_version=TRANSCRIPTION_CONTRACT_VERSION,
            tool_contract=TOOL_CONTRACT,
            model=model.model,
            model_revision=None,
            model_profile=model.name,
            configuration=CONFIGURATION,
            reproducibility="model_bound",
        )

    @staticmethod
    def _request_hash(request: TranscribeAudioRequest, model_profile: str) -> str:
        """The hash a reused key is compared on, with the model named as resolved.

        Omitting `model_profile` and naming the default are one request, as omitting and naming the default
        prompt profile already are, so a retry that spells the name out replays rather than conflicting.
        """
        payload = request.model_dump(mode="json", exclude={"idempotency_key"})
        payload["options"]["model_profile"] = model_profile
        return sha256(_canonical(payload)).hexdigest()

    @staticmethod
    def _error_result(
        operation_id: str,
        lineage: ExternalExecutionLineage | None,
        started_ns: int,
        failure: OperationFailure,
        verified: ResolvedArtifact | None = None,
    ) -> TranscriptResult:
        """The failure a caller sees, naming the artifact and the video whenever those were verified.

        Both are read from `verified` rather than from the request, so an error result cannot echo an
        artifact identity or a source this workspace never confirmed.
        """
        return TranscriptResult(
            status=failure.status,
            operation_id=operation_id,
            source=None if verified is None else verified.provenance.source,
            audio_artifact=None if verified is None else verified.reference,
            data=None,
            warnings=[],
            execution=lineage,
            metrics=ExecutionMetrics(elapsed_ns=monotonic_ns() - started_ns),
            error=failure.structured_error,
        )


def _canonical(payload: object) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
