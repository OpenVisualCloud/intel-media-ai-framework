# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""One HTTP client for the OpenAI-compatible endpoint that serves the bigger models.

**This is the only module in the repository allowed to know a provider's payload shape.** A service, a
pipeline, or a contract model that mentions `choices`, `image_url`, or a `Bearer` header is a defect:
that containment is what lets the endpoint be replaced without touching a tool contract, and it is the
lesson from the seven external bindings this module replaced.

Failures leave here as `InferenceFailure`, already carrying a code from the registry in
`docs/using/error-codes.md`. A caller of this module never sees an HTTP status, and a caller of the
*server* never sees a provider's error text — see `_failure_for_status` for why that is a rule rather
than a courtesy.
"""
# pylint: disable=too-many-lines  # one client for both routes and the reply checks they share

from __future__ import annotations

import base64
import json
import math
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from types import TracebackType

import httpx2

from media_mcp.contracts.transcript import (
    MAX_TRANSCRIPT_SEGMENTS,
    ArtifactTimeRange,
    ArtifactTranscriptData,
    ArtifactTranscriptEvidence,
    ArtifactTranscriptSegment,
    require_within_transcript_text_budget,
    validate_segment_text,
)
from media_mcp.inference.endpoint import DEFAULT_TIMEOUT_SECONDS, InferenceEndpoint
from media_mcp.transcripts import MAX_TIME_NS

CHAT_COMPLETIONS_PATH = "chat/completions"
MODELS_PATH = "models"
AUDIO_TRANSCRIPTIONS_PATH = "audio/transcriptions"
NANOSECONDS_PER_SECOND = 1_000_000_000

#: The largest timestamp in seconds `_seconds_to_ns` will convert, floor-divided from the
#: signed-nanosecond ceiling every contract downstream holds so the whole accepted range stays inside
#: it exactly. Integer division rather than float, because a float quotient of `MAX_TIME_NS` rounds
#: *up* and would admit one nanosecond past the ceiling. The cost is under a second of range at the
#: far end of a 292-year span.
MAX_TIMESTAMP_SECONDS = MAX_TIME_NS // NANOSECONDS_PER_SECOND

#: What whisper returns as the transcription of silence. Text in shape, no content in fact.
SILENCE_SENTINEL = "[BLANK_AUDIO]"

#: The same marker as a pattern, because one exact spelling recognised one implementation. Case and
#: inner spacing vary between serving implementations, and every variant is a marker rather than
#: words: `[blank_audio]` and `[BLANK_AUDIO ]` both reached evidence verbatim while only the canonical
#: spelling was matched.
_SILENCE_MARKER = re.compile(r"\[\s*BLANK_AUDIO\s*\]", re.IGNORECASE)

#: Unicode general categories with no visible glyph: control, format, and the three separators. What
#: `_carries_speech` treats as nothing, so a segment of zero-width spaces is silence rather than a
#: claim about the audio.
_INVISIBLE_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp", "Zs"})

#: The only transcription reply format this client can use, because it is the one carrying segment
#: times. The default format is specified to return text alone, which cannot support evidence.
VERBOSE_TRANSCRIPTION_FORMAT = "verbose_json"

#: What a transcript's lineage reports as the **external** contract it was validated against, which
#: is deliberately not the tool's own contract version: the two move independently.
#:
#: **The endpoint publishes no version of its own, so this is not one.** It names the route and reply
#: format this module requires, plus a revision of *our* reading of them — the segment fields, the
#: clamp, the silence rules, and the bounds above. Reporting a provider version we were never given
#: would be inventing the one field a consumer would use to tell two reply shapes apart, so this says
#: what we can actually stand behind, and it is bumped whenever the rules in this module change what a
#: conforming reply is.
TRANSCRIPTION_CONTRACT_VERSION = "openai-audio-transcriptions-verbose-json@1"

#: The same kind of statement for the vision route, and it is not a provider version either: the
#: endpoint publishes none. It names the route and the reply this module requires — one chat completion
#: carrying an image, answered with usable assistant text — plus a revision of *our* reading of it.
#: Bumped whenever the rules here change what a conforming vision reply is.
VISION_CONTRACT_VERSION = "openai-chat-completions-vision-text@1"

# Every code below is registered in `docs/using/error-codes.md`. Adding one here without adding
# the row there fails `make check-docs`, which is the point.
EXTERNAL_UNAVAILABLE = "EXTERNAL_UNAVAILABLE"
EXTERNAL_RATE_LIMITED = "EXTERNAL_RATE_LIMITED"
EXTERNAL_CONTRACT_INVALID = "EXTERNAL_CONTRACT_INVALID"
MODEL_POLICY_DENIED = "MODEL_POLICY_DENIED"
DEADLINE_EXCEEDED = "DEADLINE_EXCEEDED"
#: The one code here that reports a call which worked. Valid audio, a model that ran, and nothing to
#: hear is a different fact from a reply this module cannot use, and only the registry keeps them
#: apart: a caller may not branch on a message.
NO_SPEECH_DETECTED = "NO_SPEECH_DETECTED"


class InferenceFailure(Exception):
    """A failed call to the endpoint, already translated into this repository's vocabulary.

    The message is ours. The provider's own text is deliberately absent: forwarding it would move the
    oracle a caller relies on from the stable code into an unstable string, and would leak the
    provider's vocabulary through our contract. Where a provider detail is worth keeping for
    diagnosis, it belongs in bounded redacted diagnostics rather than here.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.retry_after_seconds = retry_after_seconds


class SilentAudio(InferenceFailure):
    """`NO_SPEECH_DETECTED`, carrying the model and language the reply that said so reported.

    A subclass rather than two codes: the code, the message and the retryability are the ones every
    other caller branches on, so nothing that handles an `InferenceFailure` sees a difference.

    What it adds is the attribution. Silence is decided from segments the endpoint *returned*, so by
    then the reply has already named a model and may have reported a language — and a tool that turns
    this into a successful empty transcript would otherwise have to fall back to the alias it asked
    for, making two stored rows from one deployment disagree about what answered.
    """

    def __init__(self, *, model: str, language: str | None) -> None:
        super().__init__(
            NO_SPEECH_DETECTED,
            "the audio carried no speech to transcribe",
            retryable=False,
        )
        self.model = model
        self.language = language


@dataclass(frozen=True)
class ResponseSchema:
    """A JSON Schema the reply must conform to, enforced by the gateway rather than hoped for.

    There is no loose mode. A schema the gateway is free to ignore is not a constraint, so this shape
    always asks for the strict form: a caller that could switch it off would be holding a guarantee
    this repository cannot keep. The schema itself belongs to the tool that asks for it and is
    versioned with that tool's contract, exactly as its prompt is.
    """

    name: str
    schema: Mapping[str, object]


@dataclass(frozen=True)
class VisionRequest:
    """One image and the instruction to apply to it.

    The bytes travel in the request rather than as a URL, because the endpoint has no access to our
    workspace and must never be handed one: a URL would either not resolve or would be a path leak.
    """

    prompt: str
    image_bytes: bytes
    media_type: str
    response_schema: ResponseSchema | None = None
    #: The model to ask, already resolved from the caller's choice against the endpoint's approved list,
    #: or `None` for the endpoint's default vision model. Never a caller's raw string.
    model: str | None = None
    #: The approved prompt's length cap and sampling temperature, sent only when it sets them.
    max_tokens: int | None = None
    temperature: float | None = None


@dataclass(frozen=True)
class VisionResult:
    """What the model said, which model said it, and which build of that model.

    `revision` is the reply's `system_fingerprint` when it carries one — the field whose documented
    purpose is exactly this, telling one backend configuration of a model from another — and otherwise
    the model identity itself. **Neither is synthesized**: a gateway that reports no fingerprint has
    told us nothing finer than the model name, and a placeholder constant there would be worse than a
    coarse truth for the consumer who keys re-embedding on it. A model change always changes this
    value; a silent rebuild behind an unchanged name is visible only where a fingerprint is served.
    """

    text: str
    model: str
    revision: str


@dataclass(frozen=True)
class TranscriptionRequest:
    """One already-extracted audio artifact, and the artifact time it occupies.

    `duration_ns` is supplied by the caller rather than read from the reply, because the artifact is
    ours and its length is a measured fact, while the reply's `duration` is the provider's opinion —
    and a real reply has already been observed disagreeing with both its own segments and the audio.
    It is the length of the audio *inside* the artifact, and everything below clamps against it, so a
    caller that guesses it makes every timestamp here a guess too. `_require_usable_duration` states
    what is checked and why the check is ours rather than the endpoint's.

    **It is not the artifact's source-time span, and the two are worth keeping apart.**
    `map_transcript_to_source_time` bounds every segment against
    `source_range.end_ns - source_range.start_ns`, which says where the audio sits in the *source*,
    while this says how long the audio itself runs. They agree only when the extraction covered that
    span at its natural rate, which is what `extract_audio` does today. Pass a `duration_ns` larger
    than that span and the clamp below still emits a segment the mapper then refuses, with nothing in
    between to explain why. Both numbers have to come from the same artifact.
    """

    artifact_id: str
    audio_bytes: bytes
    duration_ns: int
    media_type: str = "audio/wav"
    filename: str = "audio.wav"
    #: A caller's language hint, or `None` to let the model detect one. Omitted from the request
    #: entirely when absent, because an empty field is a value the model would have to interpret and
    #: detection is what saying nothing is supposed to buy.
    language: str | None = None
    #: The model to ask, resolved against the endpoint's approved list, or `None` for its default.
    model: str | None = None


@dataclass(frozen=True)
class TranscriptionResult:
    """What was said in artifact nanoseconds, which model said it, and what we had to adjust.

    The transcript is this repository's own artifact-time shape rather than a provider one, so the
    float seconds the endpoint speaks stop at this module's edge.
    """

    transcript: ArtifactTranscriptData
    language: str | None
    model: str
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class EndpointReport:
    """What a gateway advertises, gathered without needing it to behave.

    **This is a diagnostic, not a tool result, and it never raises.** The question it answers — what
    does this gateway actually support — is precisely the case where a 404 or a refused connection is a
    *finding*. A probe that raised on those would report nothing in exactly the situation it exists for,
    so every failure becomes a note instead.
    """

    models_endpoint_available: bool
    models: tuple[str, ...]
    missing_models: tuple[str, ...]
    notes: tuple[str, ...]


class HttpInferenceClient:
    """An `InferenceEndpoint` reached over HTTP.

    Owns its `httpx2.AsyncClient` and closes it on every terminal path, so use it as an async context
    manager. A `transport` may be injected, which is how every test exercises this class: the boundary
    worth faking is the transport, not the client.
    """

    def __init__(
        self,
        endpoint: InferenceEndpoint,
        *,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        self._endpoint = endpoint
        self._client = httpx2.AsyncClient(
            # The probe's and route check's bound; a tool's call is bounded by its own deadline instead.
            timeout=httpx2.Timeout(endpoint.timeout_seconds or DEFAULT_TIMEOUT_SECONDS),
            transport=transport,
            headers=_authorization_headers(endpoint),
        )

    async def __aenter__(self) -> "HttpInferenceClient":
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def describe_image(self, request: VisionRequest, *, timeout_seconds: float | None = None) -> VisionResult:
        """Send one image and its prompt, and return the text the model produced.

        Every vision tool — captioning, frame analysis, visual question answering, document and
        diagram reading — is this one call with a different prompt. What differs between them is what
        the prompt asks for and how the tool validates the answer, not the request shape.

        `timeout_seconds` is the calling operation's *remaining* budget, and a batch is why it exists:
        an operation making sixty-four of these calls must not let one of them hold the whole budget
        under a transport bound that knows nothing about the other sixty-three.
        """
        payload = _vision_payload(self._endpoint, request)
        response = await self._post(CHAT_COMPLETIONS_PATH, payload, timeout_seconds=timeout_seconds)
        body = _decoded_body(response)
        model = _reported_model(body, request.model or self._endpoint.vision_model)
        return VisionResult(
            text=_message_content(body),
            model=model,
            revision=_reported_revision(body, model),
        )

    async def transcribe(
        self, request: TranscriptionRequest, *, timeout_seconds: float | None = None
    ) -> TranscriptionResult:
        """Send one audio artifact and return what was said, in artifact nanoseconds.

        This is the only call here that is not JSON: the route takes `multipart/form-data` with the
        audio as a file part. The bytes travel in the request for the same reason an image does — the
        endpoint has no access to our workspace and must never be handed a path.

        `timeout_seconds` is the calling operation's *remaining* budget. Passing it is what keeps the
        two deadlines from contradicting each other: a tool that makes exactly one hosted call has one
        deadline, and a transport bounded only by the configured per-request timeout would either
        outlive that budget or report a timeout the caller had already given up on.
        """
        model = request.model or self._transcribe_model()
        _require_usable_artifact_id(request.artifact_id)
        _require_usable_duration(request.duration_ns)
        timeout = self._request_timeout(timeout_seconds)
        http_request = _transcription_http_request(self._client, self._endpoint, request, model, timeout)
        response = await self._send(http_request)
        return _transcription_result(_decoded_body(response), request, model)

    def _request_timeout(self, remaining_seconds: float | None) -> float:
        """The shorter of what the caller has left and what this deployment allows one request.

        Shared by both routes, so a batch of vision calls and a single transcription bound a request
        the same way and neither can report a deadline the other's rule would not have reported.

        Both are ceilings, so the smaller one is the answer: taking the caller's number
        unconditionally would raise the operator's bound from inside a tool, and ignoring it would let
        a request outlive the operation that made it.

        Nothing left is refused here rather than sent. `httpx` reads a non-positive timeout as an
        immediate failure, which arrives as an unreachable endpoint — the wrong fact, and reported
        after the audio has already been uploaded.
        """
        configured = self._endpoint.timeout_seconds
        if remaining_seconds is None:
            return configured or DEFAULT_TIMEOUT_SECONDS
        if remaining_seconds <= 0:
            raise InferenceFailure(
                DEADLINE_EXCEEDED,
                "no time remained to reach the inference endpoint",
                retryable=True,
            )
        # No per-request cap configured: the call's own deadline, computed for this model and machine, is it.
        return remaining_seconds if configured is None else min(remaining_seconds, configured)

    def _transcribe_model(self) -> str:
        """Fail loudly when this deployment serves no speech model.

        A tool needing a capability is registered only when it is configured, so reaching here with
        nothing configured is a wiring defect in our own code rather than a caller's failure — and it
        must not become the literal string `None` in a form field.
        """
        model = self._endpoint.transcribe_model
        if model is None:
            raise ValueError("no transcription model is configured for this endpoint")
        return model

    async def probe(self) -> EndpointReport:
        """Ask the gateway what it serves, and compare that with what we are configured to use.

        A configured model name the gateway does not serve is otherwise indistinguishable from a model
        outage at the first tool call — a bad failure to debug and a trivial one to detect up front.
        """
        try:
            response = await self._client.get(self._endpoint.url_for(MODELS_PATH))
            if response.status_code >= 400:
                raise _failure_for_status(response)
            advertised = _advertised_models(_decoded_body(response))
        except InferenceFailure as failure:
            return EndpointReport(
                models_endpoint_available=False,
                models=(),
                missing_models=(),
                notes=(f"{failure.code}: {failure}",),
            )
        except httpx2.HTTPError as error:
            return EndpointReport(
                models_endpoint_available=False,
                models=(),
                missing_models=(),
                notes=(f"{EXTERNAL_UNAVAILABLE}: {error.__class__.__name__}",),
            )
        return EndpointReport(
            models_endpoint_available=True,
            models=advertised,
            missing_models=self._configured_models_absent_from(advertised),
            notes=(),
        )

    async def route_exists(self, path: str) -> bool:
        """Whether the gateway serves `path` at all, learned without a usable request body.

        **A 400 is a yes.** Only 404 means the route is not served, so posting a deliberately empty body
        separates "this gateway does not do audio transcription" from "it does, and my body was wrong"
        for the cost of one request and no model compute. That is the cheapest available answer to the
        open question about `/v1/audio/transcriptions`, and it needs no valid audio to give it.

        A gateway that cannot be reached at all reports `False` with no distinction, because a probe
        that raised here would tell an operator less than one that reports.
        """
        try:
            response = await self._client.post(self._endpoint.url_for(path), json={})
        except httpx2.HTTPError:
            return False
        return response.status_code != 404

    def _configured_models_absent_from(self, advertised: tuple[str, ...]) -> tuple[str, ...]:
        served = set(advertised)
        return tuple(name for name in self._endpoint.configured_models if name not in served)

    async def _post(
        self,
        path: str,
        payload: dict[str, object],
        *,
        timeout_seconds: float | None = None,
    ) -> httpx2.Response:
        return await self._send(
            self._client.build_request(
                "POST",
                self._endpoint.url_for(path),
                json=payload,
                timeout=self._request_timeout(timeout_seconds),
            )
        )

    async def _send(self, request: httpx2.Request) -> httpx2.Response:
        """Send an already-built request and translate every outcome into our own vocabulary.

        Request *construction* differs per route — JSON for chat, multipart for audio — but failure
        translation must not, or one route would grow its own failure vocabulary.
        """
        try:
            response = await self._client.send(request)
        except httpx2.TimeoutException as error:
            # Our own deadline, not the endpoint failing. A caller can act on the difference, so the
            # registry keeps the two codes apart and this translation must too.
            raise InferenceFailure(
                DEADLINE_EXCEEDED,
                "the inference request exceeded its configured timeout",
                retryable=True,
            ) from error
        except httpx2.HTTPError as error:
            raise InferenceFailure(
                EXTERNAL_UNAVAILABLE,
                "the inference endpoint could not be reached",
                retryable=True,
            ) from error
        if response.status_code >= 400:
            raise _failure_for_status(response)
        return response


def _authorization_headers(endpoint: InferenceEndpoint) -> dict[str, str]:
    """Omit the header entirely when no key is configured.

    Sending `Bearer None` is worse than sending nothing, because it looks like a credential to
    everything that logs or inspects the request.
    """
    if endpoint.api_key is None:
        return {}
    return {"Authorization": f"Bearer {endpoint.api_key}"}


def _vision_payload(endpoint: InferenceEndpoint, request: VisionRequest) -> dict[str, object]:
    encoded = base64.b64encode(request.image_bytes).decode("ascii")
    payload: dict[str, object] = {
        "model": request.model or endpoint.vision_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": request.prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{request.media_type};base64,{encoded}"},
                    },
                ],
            }
        ],
    }
    if request.max_tokens is not None:
        payload["max_tokens"] = request.max_tokens
    if request.temperature is not None:
        payload["temperature"] = request.temperature
    if request.response_schema is not None:
        payload["response_format"] = _response_format(request.response_schema)
    return payload


def _response_format(schema: ResponseSchema) -> dict[str, object]:
    """The provider's structured-output shape, in the one module allowed to spell it.

    The caller's mapping is copied at its top level, so adding or replacing a key in it afterwards
    cannot change a payload already built. **It is not a defensive copy and must not be read as one**:
    the nested `properties` dictionaries are shared with the caller, so mutating one does change the
    payload. Nothing needs more today, because `_vision_payload`'s result is serialized inside the same
    call and no payload outlives it — but a change that starts retaining or reusing a payload needs a
    deep copy here, and the shallow one will not tell it so.
    """
    return {
        "type": "json_schema",
        "json_schema": {"name": schema.name, "schema": dict(schema.schema), "strict": True},
    }


def _require_usable_artifact_id(artifact_id: str) -> None:
    """Refuse our own missing identifier here, for the reason the duration check below exists.

    Every segment's evidence carries this id and the evidence model requires it non-empty, so an
    empty one fails inside the segment construction that translates a *provider's* mistakes — a
    well-formed reply then leaves here as `EXTERNAL_CONTRACT_INVALID` complaining about the segment's
    time range, which was never the problem. Wrong twice over: it blames the endpoint for our wiring,
    and it does so after the audio was already sent.
    """
    if not artifact_id:
        raise ValueError("the audio artifact id must not be empty")


def _require_usable_duration(duration_ns: int) -> None:
    """Refuse our own bad number before any audio leaves the process, and as our fault not theirs.

    `duration_ns` reaches here from our own measurement and carries the whole clamp, so an unchecked
    one fails in two ways that both look like the endpoint's doing. Zero or negative makes every
    well-formed reply fail the clamp, so a correct transcription becomes `EXTERNAL_CONTRACT_INVALID`
    against the provider. Above the signed-nanosecond ceiling it *is* the clamp target, so a
    hallucinated timestamp leaves here as a time no contract downstream can hold, and the ceiling
    becomes the caller's to keep.

    `ValueError` for both, exactly as an unconfigured speech model raises: neither is a fact a caller
    or the endpoint can act on, and neither belongs in the failure vocabulary reserved for the
    endpoint's own behaviour.
    """
    if duration_ns <= 0:
        raise ValueError("the audio artifact duration must be a positive number of nanoseconds")
    if duration_ns > MAX_TIME_NS:
        raise ValueError("the audio artifact duration exceeds signed nanosecond time")


def _transcription_http_request(
    client: httpx2.AsyncClient,
    endpoint: InferenceEndpoint,
    request: TranscriptionRequest,
    model: str,
    timeout_seconds: float,
) -> httpx2.Request:
    """Build the one multipart request in this repository, asking for the reply shape we require.

    `build_request` rather than a direct `post` so the client's merged headers still apply while the
    body encoding and the deadline differ from every other call here.

    `response_format` is sent explicitly because the reply reader below requires per-segment times and
    the default format is specified not to carry them. The gateway measured on 2026-08-25 answers
    verbosely whichever format is asked for, so this changes nothing against it today. Sending it
    anyway is the whole point. Depending on that courtesy would make every transcription fail the day
    the proxy is reconfigured, or replaced by a gateway that follows the specification.
    """
    fields = {"model": model, "response_format": VERBOSE_TRANSCRIPTION_FORMAT}
    if request.language is not None:
        fields["language"] = request.language
    return client.build_request(
        "POST",
        endpoint.url_for(AUDIO_TRANSCRIPTIONS_PATH),
        files={"file": (request.filename, request.audio_bytes, request.media_type)},
        data=fields,
        timeout=timeout_seconds,
    )


def _transcription_result(
    body: dict[str, object],
    request: TranscriptionRequest,
    model: str,
) -> TranscriptionResult:
    language = _reply_language(body)
    reported = _reported_model(body, model)
    segments, warnings = _artifact_segments(body, request, language, reported)
    return TranscriptionResult(
        transcript=ArtifactTranscriptData(segments=segments),
        language=language,
        model=reported,
        warnings=warnings,
    )


def _reply_language(body: dict[str, object]) -> str | None:
    language = body.get("language")
    if isinstance(language, str) and language.strip():
        return language.strip()
    return None


def _artifact_segments(
    body: dict[str, object],
    request: TranscriptionRequest,
    language: str | None,
    model: str,
) -> tuple[list[ArtifactTranscriptSegment], tuple[str, ...]]:
    entries = body.get("segments")
    if not isinstance(entries, list):
        # A reply that never mentions segments has not said the audio was silent; it has failed to
        # answer in the shape `verbose_json` was requested for. An *empty* array is the opposite —
        # a specification-following gateway reports silence exactly that way — so the two are kept
        # apart below rather than sharing one code, which is what made a silent recording read as a
        # broken reply on any serving implementation that does not use a marker.
        raise _unusable_transcription("no segments")
    if not entries:
        raise _no_speech_detected(model=model, language=language)
    if len(entries) > MAX_TRANSCRIPT_SEGMENTS:
        # The bound belongs to the contract, and this is where a reply meets it. Refused on what
        # arrived rather than on what survives the drops below, so an unbounded provider list is
        # never converted segment by segment first: a repetition loop is how a real reply grows,
        # and there is no ceiling on how far it goes. Refusing here also keeps the outcome a
        # translated failure — reaching the model with an overlong list raises a bare pydantic
        # `ValidationError` from inside this module instead.
        raise _unusable_transcription(
            f"more than {MAX_TRANSCRIPT_SEGMENTS} segments, more than one transcript can carry"
        )
    if _reports_silence_throughout(entries):
        raise _no_speech_detected(model=model, language=language)
    segments: list[ArtifactTranscriptSegment] = []
    notes: list[str] = []
    for index, entry in enumerate(entries):
        segment, note = _artifact_segment(index, entry, request, language)
        if segment is not None:
            segments.append(segment)
        if note is not None:
            notes.append(note)
    if not segments:
        # Nothing this artifact can carry, and by here the reason cannot be silence throughout: the
        # model transcribed words and described them at times the audio does not contain. An empty
        # transcript would read as a successful observation of nothing, so this refuses instead —
        # `_artifact_segment` owns which segments get dropped.
        raise _unusable_transcription("no usable speech")
    _require_ordered_non_overlapping(segments)
    _require_carriable_transcript(segments)
    return segments, tuple(notes)


def _require_ordered_non_overlapping(segments: list[ArtifactTranscriptSegment]) -> None:
    """Refuse a reply whose segments cannot be read as a timeline, ours or the provider's.

    Two different faults land here. A reply can arrive out of order or overlapping on its own, and the
    artifact-time transcript shape does not check for that, unlike its source-time counterpart, so
    nothing between here and `map_transcript_to_source_time` would notice. That mapper then raises a
    bare `ValueError` from a module that knows nothing about a provider. `_clamped_end_ns` can also
    *create* an overlap: a segment pulled back to the artifact's end may then cover the segment after
    it, so the correction manufactures the violation it exists to prevent.

    This checks what is being returned rather than what arrived, which is the only version that catches
    both. It refuses the whole reply rather than trimming it, because an overlap does not say which of
    the two times is wrong. Contrast `_artifact_segment`, where the segment to drop is never in doubt.
    """
    previous_end_ns = 0
    for segment in segments:
        artifact_range = segment.evidence.artifact_range
        if artifact_range.start_ns < previous_end_ns:
            raise _unusable_transcription("segments that are out of order or overlapping")
        previous_end_ns = artifact_range.end_ns


def _require_carriable_transcript(segments: list[ArtifactTranscriptSegment]) -> None:
    """Refuse a reply whose segments together outgrow one response, in our vocabulary not theirs.

    The per-segment bound cannot answer this — every segment here can be legal while the transcript is
    not, which is the shape that reached 1.19 MiB past a frozen 1 MiB ceiling. The rule itself lives
    with the contract that owns the budget; this asks it before the model does, so the outcome is a
    registered code rather than the contract's own `ValueError` escaping from inside this module. The
    reason text is ours, so it is safe to carry.
    """
    try:
        require_within_transcript_text_budget(segment.text for segment in segments)
    except ValueError as error:
        raise _unusable_transcription(f"more text than one response can carry ({error})") from error


def _artifact_segment(
    index: int,
    entry: object,
    request: TranscriptionRequest,
    language: str | None,
) -> tuple[ArtifactTranscriptSegment | None, str | None]:
    """Turn one provider segment into our own artifact-time shape, plus any note about correcting it.

    **A `None` segment is one this artifact cannot carry, and it is dropped with a note rather than
    refusing the reply.** Two shapes reach that outcome and they are treated alike on purpose: a
    segment the model reported no speech in, and a segment beginning at or after the end of the audio.
    Whisper's repetition loop produces the second on a short file, restating the last words at a time
    the audio never reached. In both, which segment to discard is obvious, and refusing the whole reply
    would throw away the speech beside it. Compare `_require_ordered_non_overlapping`, which does
    refuse in whole, because there the reply does not say which of two segments is wrong.

    A segment that begins past the end is dropped rather than clamped: clamping would move text to a
    time nothing was said at, which is worse than losing it and visible nowhere.

    The identifier is positional rather than the provider's own `id`, so a gateway that renumbers or
    omits it cannot change what a caller sees.
    """
    if not isinstance(entry, dict):
        raise _unusable_transcription("a segment that is not an object")
    text = _segment_text(entry)
    if text is None:
        return None, f"segment {index} reported no speech and was dropped"
    start_ns = _seconds_to_ns(entry.get("start"))
    if start_ns >= request.duration_ns:
        return None, (
            f"segment {index} began at {start_ns} ns, at or after the end of the "
            f"{request.duration_ns} ns audio artifact, and was dropped"
        )
    end_ns, note = _clamped_end_ns(_seconds_to_ns(entry.get("end")), request.duration_ns, index)
    try:
        segment = ArtifactTranscriptSegment(
            segment_id=f"segment-{index}",
            text=text,
            language=language,
            # No confidence: whisper reports an average log probability, and rescaling that onto the
            # contract's 0-1 confidence would be inventing a number rather than reporting one.
            evidence=ArtifactTranscriptEvidence(
                artifact_id=request.artifact_id,
                artifact_range=ArtifactTimeRange(start_ns=start_ns, end_ns=end_ns),
            ),
        )
    except ValueError as error:
        raise _unusable_transcription("a segment whose time range is not usable") from error
    return segment, note


def _clamped_end_ns(end_ns: int, duration_ns: int, index: int) -> tuple[int, str | None]:
    """Hold a segment inside the audio it describes, and say so whenever it did not already fit.

    This corrects a measured provider quirk rather than a hypothetical one: a real reply reported
    `duration: 1.0` for a one-second file alongside a segment ending at 10.0 seconds. It is corrected
    here because this module is the only one allowed to know how a provider behaves, and the
    artifact-time invariant every contract downstream relies on then holds without exception.

    The correction is returned as a note rather than applied silently. A clamp discards a timestamp
    the model reported, and a discarded timestamp nobody can see is its own defect.

    The caller has already established that the segment starts inside the artifact, so the clamped
    range is never empty or inverted. Whether it now overlaps its neighbour is a question about the
    whole sequence, which is why `_require_ordered_non_overlapping` asks it there and not here.
    """
    if end_ns <= duration_ns:
        return end_ns, None
    return duration_ns, (
        f"segment {index} ended at {end_ns} ns, past the {duration_ns} ns audio artifact, and was clamped to it"
    )


def _segment_text(entry: dict[str, object]) -> str | None:
    """The words, or `None` when the segment holds no content a reader could see.

    Two things are stripped. The leading space is a tokenizer artifact of the model rather than part
    of what was said. The silence marker is the decision worth recording: whisper returns
    `[BLANK_AUDIO]` for silence, so it is a sentinel and not a transcription. It passes an emptiness
    check and fails everything that check exists for — kept, it would put a provider token into our own
    evidence and read as words somebody spoke. It is recognised in this module because a provider's
    sentinel is a provider payload detail, and this is the only place allowed to hold one.

    **The marker is removed wherever it appears, in any casing or inner spacing, rather than matched as
    a whole string.** Matching the whole stripped string kept `[BLANK_AUDIO] [BLANK_AUDIO]` and
    `[BLANK_AUDIO] Thank you.` verbatim; matching one spelling exactly kept `[blank_audio]` and
    `[BLANK_AUDIO ]`. Removing the token treats it exactly as the leading space is treated, and it
    drops nothing a caller would want: a segment that also carries words keeps them, so this is not a
    widening of the *drop* rule, which would discard real speech beside a marker.

    A segment left with nothing visible is then dropped as silence — see `_carries_speech` for why
    "nothing visible" rather than "nothing at all".
    """
    text = entry.get("text")
    if not isinstance(text, str):
        raise _unusable_transcription("a segment whose text is not a string")
    spoken = text.strip()
    if _SILENCE_MARKER.search(spoken):
        # Collapsed rather than only stripped, because removing a marker from the middle of a sentence
        # would otherwise leave a gap in the words around it.
        spoken = " ".join(_SILENCE_MARKER.sub(" ", spoken).split())
    if not _carries_speech(spoken):
        return None
    return _carriable_text(spoken)


def _carries_speech(text: str) -> bool:
    """Whether any character here is one a reader could see.

    **Emptiness has to mean this rather than "no whitespace left".** `" [BLANK_AUDIO]\u200b"` became a
    zero-width space after the marker was removed, which is not whitespace to `str.split`, so it
    returned success with a segment claiming a full second of unreadable speech — a provider that said
    "silence" turned into our own claim that something was said. A soft hyphen and a byte-order mark
    behave the same way. The removal path manufactures the case, and `_reports_silence_throughout` asks
    this same question, so one such segment among silent ones also flipped a whole reply from
    `NO_SPEECH_DETECTED` into a transcript.

    Unicode categories rather than a character list: `Cc` control, `Cf` format, and the three `Z`
    separators are exactly the characters with no visible glyph, and a list would go stale against a
    provider's next surprise.
    """
    return any(unicodedata.category(char) not in _INVISIBLE_CATEGORIES for char in text)


def _carriable_text(spoken: str) -> str:
    """The words, once the contract agrees a transcript can hold them.

    The rule belongs to the contract that owns the budget and the inline-media refusal, so this calls
    it rather than restating it, and translates its `ValueError` into a registered code. Without the
    translation the outcome is worse than untyped: the one `except ValueError` around the segment
    construction reports *the segment's time range* as the problem, which is how an empty artifact id
    used to be blamed on the provider's timestamps.
    """
    try:
        return validate_segment_text(spoken)
    except ValueError as error:
        raise _unusable_transcription(f"unusable segment text ({error})") from error


def _seconds_to_ns(value: object) -> int:
    """Float seconds in, integer nanoseconds out, and no float travels any further than this.

    Rounding rather than truncating: a truncated boundary is systematically early, which would show
    up later as a citation that starts just before the word it quotes.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _unusable_transcription("a segment without a usable timestamp")
    if isinstance(value, float) and not math.isfinite(value):
        raise _unusable_transcription("a segment whose timestamp is not a finite number")
    # An integer is always finite, so `math.isfinite` is asked only of a float — it raises
    # `OverflowError` on an integer too large to convert, which is one of the two escapes this
    # magnitude bound closes. The other is a *finite* float above about 9.2e9 seconds: the multiply
    # below overflows it to infinity, and `round(inf)` raises `OverflowError` too. Neither is a
    # `ValueError`, so both would leave this module untranslated, which is the one thing it exists
    # to prevent.
    if abs(value) > MAX_TIMESTAMP_SECONDS:
        raise _unusable_transcription("a segment whose timestamp is outside representable time")
    return round(value * NANOSECONDS_PER_SECOND)


def _reports_silence_throughout(entries: list[object]) -> bool:
    """Whether the reply says nothing was said, decided from the text before any timestamp work.

    "The model heard nothing" and "the reply cannot be placed in the audio" both end with no segment
    left to return, and they are different facts a caller acts on differently — only the first is
    `NO_SPEECH_DETECTED`. Separating them here rather than at the empty-result check is what keeps
    them apart, because by then both look identical.

    A malformed entry among the silence still raises from `_segment_text`, which is correct: a reply
    is not silent audio because one of its segments is unreadable.
    """
    return all(isinstance(entry, dict) and _segment_text(entry) is None for entry in entries)


def _no_speech_detected(*, model: str, language: str | None) -> SilentAudio:
    """The one outcome here where the call worked and there was simply nothing to hear.

    Not retryable: the same audio contains the same silence however often it is sent. It carries what
    answered, because it is raised from a reply that has already been read — see `SilentAudio`.
    """
    return SilentAudio(model=model, language=language)


def _unusable_transcription(detail: str) -> InferenceFailure:
    """One wording for every unusable transcription reply, in our vocabulary rather than theirs."""
    return InferenceFailure(
        EXTERNAL_CONTRACT_INVALID,
        f"the transcription reply carried {detail}",
        retryable=False,
    )


def _failure_for_status(response: httpx2.Response) -> InferenceFailure:
    """Translate an HTTP status into a registered code, reading no part of the provider's body.

    The body is not consulted on purpose. A provider's error text is unstable, may echo our own
    request back, and is the wrong thing for a caller to branch on; the status is what carries the
    stable meaning.
    """
    status = response.status_code
    if status == 429:
        return InferenceFailure(
            EXTERNAL_RATE_LIMITED,
            "the inference endpoint rate-limited the request",
            retryable=True,
            retry_after_seconds=_retry_after_seconds(response),
        )
    if status in (401, 403):
        return InferenceFailure(
            MODEL_POLICY_DENIED,
            "the inference endpoint refused the request for the requested model",
            retryable=False,
        )
    if status >= 500:
        return InferenceFailure(
            EXTERNAL_UNAVAILABLE,
            "the inference endpoint reported a server error",
            retryable=True,
        )
    return InferenceFailure(
        EXTERNAL_CONTRACT_INVALID,
        f"the inference endpoint rejected the request with status {status}",
        retryable=False,
    )


def _retry_after_seconds(response: httpx2.Response) -> float | None:
    """Read `Retry-After` only in its delay-seconds form.

    The header's HTTP-date form is legal and rare here, and guessing a delay from a date parsed
    against an unknown clock skew would produce a number worse than none at all.
    """
    raw = response.headers.get("retry-after")
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _decoded_body(response: httpx2.Response) -> dict[str, object]:
    try:
        body = json.loads(response.content)
    except ValueError as error:
        raise InferenceFailure(
            EXTERNAL_CONTRACT_INVALID,
            "the inference endpoint returned a body that is not JSON",
            retryable=False,
        ) from error
    if not isinstance(body, dict):
        raise InferenceFailure(
            EXTERNAL_CONTRACT_INVALID,
            "the inference endpoint returned a JSON body that is not an object",
            retryable=False,
        )
    return body


def _message_content(body: dict[str, object]) -> str:
    """Extract the assistant's text, refusing anything that is not usable content.

    An empty or whitespace-only reply is refused rather than returned. It would otherwise become an
    empty string in evidence, which reads as a successful observation of nothing.
    """
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise InferenceFailure(
            EXTERNAL_CONTRACT_INVALID,
            "the inference reply carried no choices",
            retryable=False,
        )
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise InferenceFailure(
            EXTERNAL_CONTRACT_INVALID,
            "the inference reply carried no usable content",
            retryable=False,
        )
    return content


def _advertised_models(body: dict[str, object]) -> tuple[str, ...]:
    """Read model identifiers out of a `GET /v1/models` reply, skipping anything unusable.

    A malformed entry is dropped rather than raised on: this is a diagnostic, and one bad row should
    not hide the good ones.
    """
    data = body.get("data")
    if not isinstance(data, list):
        return ()
    return tuple(
        entry["id"] for entry in data if isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry["id"]
    )


def _reported_revision(body: dict[str, object], model: str) -> str:
    """Which build of the model answered, as finely as the reply allows.

    `system_fingerprint` is the field whose documented purpose is exactly this — it identifies the
    backend configuration a completion ran with, so a change to it is a change that can change output.
    A gateway that omits it has told us nothing finer than the model identity, so that is what this
    reports: the alternative is a constant placeholder, and lineage's revision is the field a consumer
    keys re-embedding on, where an invented value is worse than a coarse one. See `VisionResult`.
    """
    fingerprint = body.get("system_fingerprint")
    if isinstance(fingerprint, str) and fingerprint.strip():
        return fingerprint.strip()
    return model


def _reported_model(body: dict[str, object], requested: str) -> str:
    """Prefer the model the reply names over the one we asked for.

    A gateway may route a capability alias to a specific revision, and lineage has to record what
    actually answered. Falling back to the requested name keeps lineage populated for an endpoint
    that omits the field, rather than leaving a hole where the audit trail should be.
    """
    reported = body.get("model")
    if isinstance(reported, str) and reported:
        return reported
    return requested
