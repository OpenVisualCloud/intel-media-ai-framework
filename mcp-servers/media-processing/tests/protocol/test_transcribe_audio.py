# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`transcribe_audio` end to end, over a faked HTTP transport and a real artifact store.

**The transport is what is faked, never the client.** The client's request construction, reply
validation, and failure translation are what a tool depends on, so a test that substituted the client
would prove the tool talks to a stub. What this file establishes is that our request is well formed,
that a conforming reply becomes source-time evidence, and that every failure arrives as its registered
code — and **not** that the real endpoint accepts any of it. Those two claims never merge.

The audio artifacts here are published through the real store, the way `extract_audio` publishes one,
because the timeline this tool reports comes from that recorded provenance rather than from anything a
caller says.
"""
# pylint: disable=too-many-lines,duplicate-code  # one tool's cases; the truth-table check mirrors caption_image's

import json
import wave
from dataclasses import replace
from io import BytesIO
from itertools import product
from pathlib import Path, PurePosixPath

import anyio
import httpx2
import pytest
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError
from mcp.client import Client
from mcp.types import TextResourceContents

from media_mcp.artifacts.provenance import ArtifactOrigin
from media_mcp.artifacts.workspace import (
    PROVENANCE_DIRECTORY,
    ArtifactPublication,
    WorkspaceArtifactStore,
)
from media_mcp.composition import build_server
from media_mcp.configuration import ServerConfiguration
from media_mcp.contracts.artifact import SourceTimeRange
from media_mcp.contracts.common import SourceIdentity
from media_mcp.contracts.transcript import (
    TranscribeAudioRequest,
    TranscriptAudioRef,
    TranscriptResult,
)
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.inference.client import HttpInferenceClient
from media_mcp.inference.endpoint import HostedModel, InferenceEndpoint
from media_mcp.inference.speed import DeadlinePolicy, Observation, SpeedBook, speed_key
from media_mcp.mcp.server import MODEL_PROFILES_URI, InferenceDependencies, create_server
from media_mcp.pipelines.transcribe_audio import (
    CONFIGURATION,
    TOOL_CONTRACT,
    TranscribeAudioService,
    TranscriptionDependencies,
)
from media_mcp.sources.workspace import WorkspaceSourceResolver

PROTOCOL_VERSION = "2026-07-28"

#: Where the extracted audio sits in the original video. Non-zero on purpose: with a zero offset the
#: mapped times and the reply's own times coincide, so every mapping assertion would pass for a tool
#: that did no mapping at all.
AUDIO_START_NS = 38_000_000_000
AUDIO_DURATION_NS = 10_000_000_000
SPEECH_MODEL = "a-speech-model"
PROFILE_ALIAS = "speech-to-text"


def _wav_bytes(*, channels: int = 1, sample_rate: int = 16_000, sample_width: int = 2, frames: int = 160) -> bytes:
    """A real WAV header over silence, so a format refusal is decided by a parser and not a guess.

    Constructed here rather than committed, because every case is a *degenerate* input — the wrong
    channel count, the wrong rate — and a fixture file cannot be varied one field at a time.
    """
    # pylint: disable=no-member  # mode "wb" opens a Wave_write, which pylint infers as a Wave_read
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(sample_width)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00" * (frames * channels * sample_width))
    return buffer.getvalue()


def _context(tmp_path):
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir(parents=True, exist_ok=True)
    return LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )


def _source(source_id: str = "c2" * 32) -> SourceIdentity:
    return SourceIdentity(
        uri="workspace://inputs/basketball.mp4",
        source_id=f"sha256:{source_id}",
        sha256=source_id,
        size_bytes=48_221_904,
    )


def _audio_range(
    *,
    start_ns: int = AUDIO_START_NS,
    duration_ns: int = AUDIO_DURATION_NS,
    discontinuity: bool = False,
) -> SourceTimeRange:
    """Where the audio sits in the source, as `extract_audio` records it.

    One value rather than three arguments on the publisher below, because the three are one fact: a
    half-open span of the original video's timeline, whose length is the audio's own duration.
    """
    return SourceTimeRange(
        start_ns=start_ns,
        end_ns=start_ns + duration_ns,
        discontinuity=discontinuity,
    )


async def _publish_audio(
    store,
    context,
    *,
    name: str = "audio-1",
    payload: bytes | None = None,
    source_range: SourceTimeRange | None = None,
) -> TranscriptAudioRef:
    """Publish one WAV the way `extract_audio` does, and return the reference a caller holds.

    The recorded `source_range` is what makes the artifact self-describing: its span is the audio's own
    length, because `extract_audio` derives the end from the sample count at the natural rate, which is
    why this tool needs no duration argument and parses no header for one.
    """
    async with store.stage(context) as staged:
        staged.path.write_bytes(payload if payload is not None else _wav_bytes())
        (stored,) = await store.finalize_many(
            context,
            (
                ArtifactPublication(
                    staged=staged,
                    relative_path=PurePosixPath("audio", f"{name}.wav"),
                    origin=ArtifactOrigin(
                        artifact_id=name,
                        # The exact media type `extract_audio` records, so what this tool sends is
                        # what a real chain would send.
                        media_type="audio/wav",
                        source_range=source_range or _audio_range(),
                        source=_source(),
                        tool_contract="extract_audio@0.1.0",
                    ),
                ),
            ),
        )
    return TranscriptAudioRef(artifact_uri=stored.uri, expected_sha256=f"sha256:{stored.sha256}")


def _reply(*segments: tuple[float, float, str], language: str = "english") -> dict[str, object]:
    """A `verbose_json` transcription reply, in the shape a real gateway produced."""
    return {
        "text": " ".join(text for _, _, text in segments),
        "language": language,
        "duration": AUDIO_DURATION_NS / 1_000_000_000,
        "segments": [
            {"id": index, "start": start, "end": end, "text": text} for index, (start, end, text) in enumerate(segments)
        ],
    }


class _Gateway:
    """A faked HTTP transport plus the factory that puts a real client in front of it.

    Records every request so a test can assert what was sent — and, more often, assert that nothing
    was: showing the endpoint was never reached is how the refusals prove their ordering.
    """

    def __init__(self, *responses: httpx2.Response, endpoint: InferenceEndpoint | None = None) -> None:
        self._responses = list(responses) or [httpx2.Response(200, json=_reply())]
        self.endpoint = endpoint or _endpoint()
        self.requests: list[httpx2.Request] = []
        self.clients_opened = 0

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self._responses[min(len(self.requests) - 1, len(self._responses) - 1)]

    def open_client(self, endpoint: InferenceEndpoint) -> HttpInferenceClient:
        self.clients_opened += 1
        return HttpInferenceClient(endpoint, transport=httpx2.MockTransport(self._handle))

    @property
    def only_request(self) -> httpx2.Request:
        assert len(self.requests) == 1, f"expected one request, got {len(self.requests)}"
        return self.requests[0]

    def dependencies(self) -> TranscriptionDependencies:
        return TranscriptionDependencies(endpoint=self.endpoint, open_client=self.open_client)


def _endpoint(**overrides: object) -> InferenceEndpoint:
    values: dict[str, object] = {
        "base_url": "https://gateway.invalid/v1",
        "api_key": "secret-key",
        "vision_model": "a-vision-model",
        "transcribe_model": SPEECH_MODEL,
        "transcribe_profile": PROFILE_ALIAS,
        "timeout_seconds": 60.0,
    }
    values.update(overrides)
    return InferenceEndpoint(**values)  # type: ignore[arg-type]


def _service(context, gateway: _Gateway) -> TranscribeAudioService:
    return TranscribeAudioService(
        execution_context=context,
        transcription=gateway.dependencies(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
    )


def _server(context, gateway: _Gateway):
    return create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        inference=InferenceDependencies(transcription=gateway.dependencies()),
    )


def _payload(audio: TranscriptAudioRef, key: str = "call-1", **options) -> dict[str, object]:
    payload: dict[str, object] = {
        "idempotency_key": key,
        "audio": audio.model_dump(),
    }
    if options:
        payload["options"] = options
    return payload


def _request(context, audio, key: str = "call-1", **options) -> TranscribeAudioRequest:
    return TranscribeAudioRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            **_payload(audio, key, **options),
        }
    )


@pytest.mark.anyio
async def test_a_transcript_comes_back_on_the_original_videos_own_timeline(tmp_path) -> None:
    """The whole reason this tool exists: the caller never adds an offset.

    The reply speaks in the WAV's own timeline, where the file starts at zero. This audio was cut from
    38 s into the video, so a segment the model placed at 4.2 s has to be reported at 42.2 s — and a
    tool that forgot to add the offset would return times that look entirely plausible.
    """
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _Gateway(
        httpx2.Response(
            200,
            json=_reply(
                (3.5, 6.2, " And he pulls up from just inside the arc."),
                (6.2, 8.9, " That is his fourth of the quarter."),
            ),
        )
    )

    result = await _service(context, gateway).transcribe(_request(context, audio))

    assert result.status == "ok", result.error
    assert result.data is not None
    assert result.data.segment_count == 2
    assert result.data.language == "english"
    assert [segment.text for segment in result.data.segments] == [
        "And he pulls up from just inside the arc.",
        "That is his fourth of the quarter.",
    ]
    assert [
        (segment.evidence.source_range.start_ns, segment.evidence.source_range.end_ns)
        for segment in result.data.segments
    ] == [
        (AUDIO_START_NS + 3_500_000_000, AUDIO_START_NS + 6_200_000_000),
        (AUDIO_START_NS + 6_200_000_000, AUDIO_START_NS + 8_900_000_000),
    ]
    for segment in result.data.segments:
        assert segment.evidence.source_range.time_domain == "source"
        assert segment.evidence.artifact_id == "audio-1"

    # The submitted artifact and the video it came from, both echoed from the record rather than the
    # request, so a stored transcript needs no second lookup to be citable.
    assert result.audio_artifact is not None
    assert result.audio_artifact.artifact_id == "audio-1"
    assert result.audio_artifact.source_range.start_ns == AUDIO_START_NS
    assert result.source is not None
    assert result.source.source_id == _source().source_id
    assert not result.artifacts
    assert not result.warnings
    assert result.metrics.elapsed_ns >= 0

    assert result.execution is not None
    assert result.execution.tool_contract == TOOL_CONTRACT
    assert result.execution.configuration == CONFIGURATION
    assert result.execution.reproducibility == "model_bound"
    assert result.execution.model_profile == PROFILE_ALIAS
    # The reply named no model, so lineage falls back to the capability's configured one rather than
    # leaving the field that identifies what answered empty.
    assert result.execution.model == SPEECH_MODEL
    assert result.execution.model_revision is None
    assert result.execution.contract_version


@pytest.mark.anyio
async def test_the_model_the_reply_names_is_what_lineage_records(tmp_path) -> None:
    """A gateway may route a capability to a specific model, and lineage must say which."""
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    reply = _reply((0.0, 1.0, " A rim and a ball.")) | {"model": "whisper-medium.en"}
    gateway = _Gateway(httpx2.Response(200, json=reply))

    result = await _service(context, gateway).transcribe(_request(context, audio))

    assert result.status == "ok", result.error
    assert result.execution is not None
    assert result.execution.model == "whisper-medium.en"


@pytest.mark.security
@pytest.mark.anyio
async def test_the_operations_remaining_deadline_bounds_the_model_call(tmp_path) -> None:
    """One hosted call means one deadline, so the caller's budget is what bounds the request.

    Read off the request the transport actually received: a service that held its own deadline and let
    the transport keep the operator's sixty seconds would answer `DEADLINE_EXCEEDED` while the socket
    was still waiting.
    """
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _Gateway(httpx2.Response(200, json=_reply((0.0, 1.0, " A rim."))))

    result = await _service(context, gateway).transcribe(
        TranscribeAudioRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                **_payload(audio),
                "execution": {"timeout_seconds": 30},
            }
        )
    )

    assert result.status == "ok", result.error
    assert 0 < gateway.only_request.extensions["timeout"]["read"] <= 30


@pytest.mark.anyio
async def test_a_language_hint_reaches_the_request_and_is_not_reported_as_a_finding(
    tmp_path,
) -> None:
    """A hint is passed on; the language in the result is still the model's own answer."""
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _Gateway(httpx2.Response(200, json=_reply((0.0, 1.0, " A rim."), language="french")))

    result = await _service(context, gateway).transcribe(_request(context, audio, language="en"))

    assert result.status == "ok", result.error
    assert b'name="language"' in gateway.only_request.content
    assert b"en" in gateway.only_request.content
    assert result.data is not None
    # Reported, not overridden: a hint is not a guarantee, and the model disagreeing with one is
    # information rather than something to correct.
    assert result.data.language == "french"


@pytest.mark.anyio
async def test_audio_with_no_speech_is_a_successful_empty_transcript(tmp_path) -> None:
    """Silence is a fact worth storing, so it is `ok` with no segments rather than a failure.

    The client raises `NO_SPEECH_DETECTED` and is right to: it must tell silence from a malformed
    reply. A tool surfacing that as an error would hand a search index a failure whose retry can never
    succeed, when the answer — nothing was said here — is exactly what the index wants to record.

    **The reply was read, so what answered is known and is reported.** Silence is detected from the
    segments the endpoint returned, which means the model it named and the language it reported are
    both in hand at that point — and the routed model here is not the configured alias. Reporting the
    alias instead would make two rows from one deployment disagree about what answered, and blank the
    one field an operator reads to spot a gateway reroute exactly where it is cheapest to lose.
    """
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _Gateway(httpx2.Response(200, json=_reply(language="english") | {"model": "whisper-medium.en"}))

    result = await _service(context, gateway).transcribe(_request(context, audio))

    assert result.status == "ok", result.error
    assert result.error is None
    assert result.data is not None
    assert not result.data.segments
    assert result.data.segment_count == 0
    # The model reported a language and no speech, which are two separate facts about one reply.
    assert result.data.language == "english"
    assert result.warnings, "silence must be reported to the caller, not left to be inferred"
    assert result.audio_artifact is not None
    assert result.execution is not None
    assert result.execution.model == "whisper-medium.en"


@pytest.mark.anyio
async def test_silence_from_an_endpoint_that_names_nothing_still_reports_lineage(
    tmp_path,
) -> None:
    """The fallbacks stay: an endpoint that reports neither is not made to look as if it did.

    A reply naming no model is attributed to the model that was asked, because a hole where the audit
    trail should be is worse; a reply reporting no language reports null, because that is the fact.
    """
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    reply = {key: value for key, value in _reply().items() if key != "language"}
    gateway = _Gateway(httpx2.Response(200, json=reply))

    result = await _service(context, gateway).transcribe(_request(context, audio))

    assert result.status == "ok", result.error
    assert result.data is not None
    assert result.data.language is None
    assert result.execution is not None
    assert result.execution.model == SPEECH_MODEL


@pytest.mark.anyio
async def test_a_correction_the_client_made_reaches_the_caller_as_a_warning(tmp_path) -> None:
    """A clamped segment is still a discarded timestamp, so the caller is told rather than trusted."""
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    # 20 s of speech reported inside a 10 s artifact, which a real reply has already done.
    gateway = _Gateway(httpx2.Response(200, json=_reply((1.0, 20.0, " A rim and a ball."))))

    result = await _service(context, gateway).transcribe(_request(context, audio))

    assert result.status == "ok", result.error
    assert result.data is not None
    assert result.data.segments[0].evidence.source_range.end_ns == (AUDIO_START_NS + AUDIO_DURATION_NS)
    assert any("clamped" in warning for warning in result.warnings)


@pytest.mark.anyio
async def test_a_webvtt_sidecar_restates_the_segments_in_source_time(tmp_path) -> None:
    """The sidecar is a published artifact, and its cues carry the same times as the segments.

    Millisecond precision rather than the second precision the consuming team's sketch asked for: two
    adjacent segments meeting at 44.2 s would round into each other at second precision and
    manufacture the overlap the mapper refuses to produce.
    """
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _Gateway(
        httpx2.Response(
            200,
            json=_reply(
                (3.5, 6.2, " And he pulls up."),
                (6.2, 8.9, " His fourth of the quarter."),
            ),
        )
    )

    result = await _service(context, gateway).transcribe(_request(context, audio, publish_subtitles=True))

    assert result.status == "ok", result.error
    (sidecar,) = result.artifacts
    assert sidecar.media_type == "text/vtt"
    assert sidecar.uri.startswith("workspace://artifacts/subtitles/")
    # The sidecar describes the same span of the source as the audio it was made from.
    assert sidecar.source_range.start_ns == AUDIO_START_NS
    assert sidecar.source_range.end_ns == AUDIO_START_NS + AUDIO_DURATION_NS

    published = context.workspace_root / "artifacts" / PurePosixPath(sidecar.uri.removeprefix("workspace://artifacts/"))
    document = published.read_text(encoding="utf-8")
    assert document.startswith("WEBVTT\n")
    assert "00:00:41.500 --> 00:00:44.200" in document
    assert "00:00:44.200 --> 00:00:46.900" in document
    assert "And he pulls up." in document
    # Source time, not artifact time: a sidecar at 00:00:03.500 would disagree with the segments it
    # was generated from, and whichever a consumer read first would be a coin toss.
    assert "00:00:03.500" not in document


@pytest.mark.anyio
async def test_a_second_observation_publishes_a_second_sidecar_rather_than_conflicting(
    tmp_path,
) -> None:
    """A `model_bound` producer's bytes are not a function of its inputs, so its ids must not be.

    Re-running with a fresh idempotency key is the documented way to ask for a second observation,
    and the same audio can come back said differently — that is what `model_bound` means. While the
    sidecar's id hashed only the inputs, the second call aimed different bytes at the first call's
    path, the store refused the rewrite of an immutable artifact, and the caller was handed
    `ARTIFACT_WRITE_FAILED` marked retryable for a condition no retry can fix. The paid-for
    transcription was discarded.

    So the rendered document is part of the identity: a differing reply becomes a *different*
    artifact, and an identical reply still lands on the same one.
    """
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _Gateway(
        httpx2.Response(200, json=_reply((3.5, 6.2, " And he pulls up."))),
        httpx2.Response(200, json=_reply((3.5, 6.2, " And he pulls back."))),
    )
    service = _service(context, gateway)

    first = await service.transcribe(_request(context, audio, key="observation-1", publish_subtitles=True))
    second = await service.transcribe(_request(context, audio, key="observation-2", publish_subtitles=True))

    assert first.status == "ok", first.error
    assert second.status == "ok", second.error
    (first_sidecar,) = first.artifacts
    (second_sidecar,) = second.artifacts
    assert first_sidecar.artifact_id != second_sidecar.artifact_id
    assert first_sidecar.uri != second_sidecar.uri
    subtitle_root = context.workspace_root / "artifacts" / "subtitles"
    assert len(sorted(subtitle_root.iterdir())) == 2
    # Both documents survive, so neither observation overwrote the other.
    assert "And he pulls up." in (
        context.workspace_root / "artifacts" / PurePosixPath(first_sidecar.uri.removeprefix("workspace://artifacts/"))
    ).read_text(encoding="utf-8")
    assert "And he pulls back." in (
        context.workspace_root / "artifacts" / PurePosixPath(second_sidecar.uri.removeprefix("workspace://artifacts/"))
    ).read_text(encoding="utf-8")


@pytest.mark.anyio
async def test_the_same_reply_publishes_the_same_sidecar_identity(tmp_path) -> None:
    """Folding the content in must not make the id a nonce: an unchanged answer keeps its id.

    Two workspaces so the second call is a genuine first publication rather than a replay, and the
    same reply in both — which is what the id has to be a function of.
    """
    gateways = (
        _Gateway(httpx2.Response(200, json=_reply((3.5, 6.2, " And he pulls up.")))),
        _Gateway(httpx2.Response(200, json=_reply((3.5, 6.2, " And he pulls up.")))),
    )
    identifiers = []
    for index, gateway in enumerate(gateways):
        context = _context(tmp_path / f"run-{index}")
        audio = await _publish_audio(WorkspaceArtifactStore(), context)
        result = await _service(context, gateway).transcribe(_request(context, audio, publish_subtitles=True))
        assert result.status == "ok", result.error
        identifiers.append(result.artifacts[0].artifact_id)

    assert identifiers[0] == identifiers[1]


@pytest.mark.anyio
async def test_a_second_observation_of_the_same_speech_republishes_one_sidecar(tmp_path) -> None:
    """The branch the content-addressed id actually relies on, which two workspaces cannot reach.

    One workspace, a fresh key, and a byte-identical reply, so the second publication meets the file
    the first one wrote. That takes the store's checksum-match branch, which accepts the republication
    instead of refusing it as an immutable conflict — the outcome the whole content-addressed identity
    exists to produce. The two-workspace test above proves the id is not a nonce; only this one proves
    a real second observation does not fail.
    """
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    reply = _reply((3.5, 6.2, " And he pulls up."))

    results = [
        await _service(context, _Gateway(httpx2.Response(200, json=reply))).transcribe(
            _request(context, audio, key=key, publish_subtitles=True)
        )
        for key in ("observation-1", "observation-2")
    ]

    for result in results:
        assert result.status == "ok", result.error
    assert results[0].artifacts[0].artifact_id == results[1].artifacts[0].artifact_id
    published = sorted((context.workspace_root / "artifacts" / "subtitles").iterdir())
    assert len(published) == 1, published


@pytest.mark.anyio
async def test_no_sidecar_is_published_unless_it_was_asked_for(tmp_path) -> None:
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _Gateway(httpx2.Response(200, json=_reply((0.0, 1.0, " A rim."))))

    result = await _service(context, gateway).transcribe(_request(context, audio))

    assert not result.artifacts
    assert not (context.workspace_root / "artifacts" / "subtitles").exists()


@pytest.mark.anyio
async def test_a_sidecar_that_cannot_be_written_fails_the_whole_call(tmp_path) -> None:
    """Publication is all or none, so a transcript is never returned beside a missing sidecar.

    A caller that asked for subtitles and received a successful result with no artifact would have no
    way to tell that from a result whose subtitles it forgot to ask for.
    """
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _Gateway(httpx2.Response(200, json=_reply((0.0, 1.0, " A rim."))))

    class UnwritableStore(WorkspaceArtifactStore):
        async def finalize_many(self, context, artifacts):
            raise OSError("the artifact volume is read-only")

    service = TranscribeAudioService(
        execution_context=context,
        transcription=gateway.dependencies(),
        artifact_store=UnwritableStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
    )

    result = await service.transcribe(_request(context, audio, publish_subtitles=True))

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "ARTIFACT_WRITE_FAILED"
    assert result.error.category == "artifact"
    assert result.data is None
    subtitle_root = context.workspace_root / "artifacts" / "subtitles"
    assert not subtitle_root.exists() or not list(subtitle_root.iterdir())
    staging_root = context.workspace_root / "artifacts" / ".staging"
    assert not staging_root.exists() or not list(staging_root.iterdir())


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        (_wav_bytes(channels=2), "two channels"),
        (_wav_bytes(sample_rate=44_100), "the wrong sample rate"),
        (_wav_bytes(sample_width=1), "eight-bit samples"),
        (b"\xff\xd8\xff-a-jpeg-not-audio", "not a WAV at all"),
    ],
    # Named, because a case identified by a whole WAV payload is unreadable in a failure report.
    ids=["stereo", "44.1-khz", "8-bit", "not-a-wav"],
)
async def test_audio_that_is_not_mono_16_khz_pcm_never_reaches_the_endpoint(
    tmp_path, payload: bytes, reason: str
) -> None:
    """Refused before the audio leaves the process, because refusing afterwards sends it anyway.

    The bound is what `extract_audio` publishes and what the route was measured against. The
    assertion that matters is the second one: no client was ever opened, so nothing was uploaded.
    """
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context, payload=payload)
    gateway = _Gateway()

    result = await _service(context, gateway).transcribe(_request(context, audio))

    assert result.status == "error", reason
    assert result.error is not None
    assert result.error.code == "UNSUPPORTED_MEDIA"
    assert result.error.category == "media"
    assert result.error.retryable is False
    assert not gateway.requests
    assert gateway.clients_opened == 0
    # The artifact was verified before it was rejected, so the caller can see which one was refused.
    assert result.audio_artifact is not None


@pytest.mark.anyio
async def test_a_discontinuous_audio_artifact_is_refused_before_the_model_call(
    tmp_path,
) -> None:
    """One offset cannot place a segment inside audio that skips.

    The mapper refuses such an artifact, and it does so *after* a reply has been paid for. Checking it
    here is what turns wasted model time into an immediate, explicable refusal.
    """
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context, source_range=_audio_range(discontinuity=True))
    gateway = _Gateway()

    result = await _service(context, gateway).transcribe(_request(context, audio))

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "UNSUPPORTED_MEDIA"
    assert gateway.clients_opened == 0


@pytest.mark.security
@pytest.mark.anyio
async def test_a_tampered_artifact_is_refused_before_the_endpoint(tmp_path) -> None:
    """The bytes transcribed are the ones the store measured, or the call fails."""
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    published = context.workspace_root / "artifacts" / "audio" / "audio-1.wav"
    published.chmod(0o600)
    published.write_bytes(_wav_bytes(frames=320))
    gateway = _Gateway()

    result = await _service(context, gateway).transcribe(_request(context, audio))

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "SOURCE_CHECKSUM_MISMATCH"
    assert result.audio_artifact is None
    assert result.source is None
    assert gateway.clients_opened == 0


@pytest.mark.security
@pytest.mark.anyio
async def test_an_artifact_this_workspace_never_published_is_unavailable(tmp_path) -> None:
    """An unknown artifact and another workspace's are the same answer, so neither can be probed."""
    context = _context(tmp_path)
    gateway = _Gateway()

    result = await _service(context, gateway).transcribe(
        _request(
            context,
            TranscriptAudioRef(
                artifact_uri="workspace://artifacts/audio/never-published.wav",
                expected_sha256=f"sha256:{'a' * 64}",
            ),
        )
    )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "SOURCE_UNAVAILABLE"
    assert result.error.category == "source"
    assert gateway.clients_opened == 0
    # Lineage is built before the first thing that can fail, so even this result carries it.
    assert result.execution is not None


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("status", "code", "retryable"),
    [
        (500, "EXTERNAL_UNAVAILABLE", True),
        (503, "EXTERNAL_UNAVAILABLE", True),
        (429, "EXTERNAL_RATE_LIMITED", True),
        (401, "MODEL_POLICY_DENIED", False),
        (403, "MODEL_POLICY_DENIED", False),
        (422, "EXTERNAL_CONTRACT_INVALID", False),
    ],
)
async def test_every_endpoint_failure_arrives_as_its_registered_code(
    tmp_path, status: int, code: str, retryable: bool
) -> None:
    """The endpoint's own failures reach a caller in our vocabulary, categorised by the stage.

    `external` for all of them, whatever the code says, because what failed is the call to the
    endpoint. A provider's error text never appears: the message is ours.
    """
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _Gateway(httpx2.Response(status, json={"error": "provider text nobody may read"}))

    result = await _service(context, gateway).transcribe(_request(context, audio))

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == code
    assert result.error.category == "external"
    assert result.error.retryable is retryable
    assert result.data is None
    assert "provider text nobody may read" not in result.error.message
    # The artifact was verified before the call, so a caller can still see what was submitted.
    assert result.audio_artifact is not None


@pytest.mark.anyio
async def test_a_reply_that_is_not_a_transcript_is_refused_as_a_contract_failure(
    tmp_path,
) -> None:
    """A 200 carrying no segments has not answered in the shape the request asked for."""
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _Gateway(httpx2.Response(200, json={"text": "A rim and a ball."}))

    result = await _service(context, gateway).transcribe(_request(context, audio))

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "EXTERNAL_CONTRACT_INVALID"
    assert result.error.category == "external"
    assert result.error.retryable is False


@pytest.mark.anyio
async def test_our_own_expired_deadline_is_not_the_endpoint_failing(tmp_path) -> None:
    """A budget we set and a service that is down are different facts a caller acts on differently.

    The transport here never answers, so the only thing that can end this call is the deadline — which
    is what makes the outcome the assertion rather than the timing.
    """
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)

    async def never_answer(request: httpx2.Request) -> httpx2.Response:
        await anyio.sleep_forever()
        raise AssertionError("unreachable")

    class StalledGateway(_Gateway):
        def open_client(self, endpoint: InferenceEndpoint) -> HttpInferenceClient:
            self.clients_opened += 1
            return HttpInferenceClient(endpoint, transport=httpx2.MockTransport(never_answer))

    gateway = StalledGateway()
    result = await _service(context, gateway).transcribe(
        TranscribeAudioRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                **_payload(audio, key="stalled"),
                "execution": {"timeout_seconds": 1},
            }
        )
    )

    assert gateway.clients_opened == 1, "the deadline must cover the call, not precede it"
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "DEADLINE_EXCEEDED"
    assert result.error.category == "execution"
    assert result.error.retryable is True
    assert result.data is None


@pytest.mark.anyio
async def test_the_transports_expired_read_is_the_same_deadline_fact_as_our_own(tmp_path) -> None:
    """One observable fact must not arrive under two categories depending on which clock won.

    The sibling above proves an operation budget that expired is `DEADLINE_EXCEEDED` with
    `category="execution"`. The transport bound is the *same* fact — a deadline this deployment
    imposed, not the endpoint failing — so it must arrive the same way. An operator who sets a
    per-request bound gets it whenever that bound is shorter than the call's computed deadline, which
    with nothing measured yet is the ceiling: `min(remaining, configured)` makes the transport's read
    timeout the one that fires.
    """
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)

    def read_times_out(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("the read timed out", request=request)

    class TimingOutGateway(_Gateway):
        def open_client(self, endpoint: InferenceEndpoint) -> HttpInferenceClient:
            self.clients_opened += 1
            return HttpInferenceClient(endpoint, transport=httpx2.MockTransport(read_times_out))

    gateway = TimingOutGateway(endpoint=_endpoint(timeout_seconds=60.0))
    request = _request(context, audio, key="read-timeout")
    assert request.execution.timeout_seconds is None, "the deadline is computed, so the ceiling with no data"
    assert gateway.endpoint.timeout_seconds is not None
    assert gateway.endpoint.timeout_seconds < DeadlinePolicy().ceiling_seconds, (
        "the transport bound must be the shorter one, or this case proves nothing"
    )

    result = await _service(context, gateway).transcribe(request)

    assert gateway.clients_opened == 1
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "DEADLINE_EXCEEDED"
    assert result.error.category == "execution"
    assert result.error.retryable is True
    assert result.data is None


@pytest.mark.security
@pytest.mark.anyio
async def test_a_workspace_that_does_not_match_is_refused_before_anything_is_read(
    tmp_path,
) -> None:
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _Gateway()

    result = await _service(context, gateway).transcribe(
        TranscribeAudioRequest.model_validate({"workspace_id": "another-workspace", **_payload(audio)})
    )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "SOURCE_UNAVAILABLE"
    assert gateway.clients_opened == 0


@pytest.mark.security
@pytest.mark.anyio
async def test_a_workspace_that_does_not_match_is_refused_before_the_model_name_is_checked(tmp_path) -> None:
    """Another workspace's caller gets SOURCE_UNAVAILABLE, never this deployment's list of model names."""
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _two_model_gateway()

    result = await _service(context, gateway).transcribe(
        TranscribeAudioRequest.model_validate(
            {"workspace_id": "another-workspace", **_payload(audio, model_profile="no-such-model")}
        )
    )

    assert result.status == "error" and result.error is not None
    assert result.error.code == "SOURCE_UNAVAILABLE"
    assert "accurate-speech" not in result.error.message
    assert gateway.clients_opened == 0


@pytest.mark.anyio
async def test_a_replayed_call_returns_the_recorded_result_without_a_second_model_call(
    tmp_path,
) -> None:
    """One idempotency key, one model call. This is the retry a caller pays for exactly once."""
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _Gateway(httpx2.Response(200, json=_reply((0.0, 1.0, " A rim."))))
    service = _service(context, gateway)

    first = await service.transcribe(_request(context, audio, key="same", publish_subtitles=True))
    second = await service.transcribe(_request(context, audio, key="same", publish_subtitles=True))

    assert first.status == second.status == "ok"
    assert first.operation_id == second.operation_id
    assert first.artifacts == second.artifacts
    assert len(gateway.requests) == 1


@pytest.mark.anyio
async def test_one_key_reused_with_different_arguments_is_refused(tmp_path) -> None:
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    audio = await _publish_audio(store, context)
    other = await _publish_audio(store, context, name="audio-2", source_range=_audio_range(start_ns=0))
    gateway = _Gateway(httpx2.Response(200, json=_reply((0.0, 1.0, " A rim."))))
    service = _service(context, gateway)

    await service.transcribe(_request(context, audio, key="same"))
    conflicting = await service.transcribe(_request(context, other, key="same"))

    assert conflicting.status == "error"
    assert conflicting.error is not None
    assert conflicting.error.code == "IDEMPOTENCY_CONFLICT"
    assert conflicting.error.category == "execution"


@pytest.mark.anyio
async def test_direct_service_and_mcp_results_have_equivalent_typed_semantics(
    tmp_path,
) -> None:
    """The handler translates and nothing else: status, evidence, lineage, artifacts, warnings."""
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    reply = httpx2.Response(200, json=_reply((3.5, 6.2, " And he pulls up.")))

    direct = await _service(context, _Gateway(reply)).transcribe(_request(context, audio, key="direct"))

    async with Client(_server(context, _Gateway(reply)), mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("transcribe_audio", _payload(audio, key="through-mcp"))

    through_mcp = TranscriptResult.model_validate(response.structured_content)
    assert response.is_error is False
    assert through_mcp.model_dump(exclude={"operation_id", "metrics"}) == direct.model_dump(
        exclude={"operation_id", "metrics"}
    )


@pytest.mark.anyio
async def test_a_failed_call_reaches_a_client_as_a_typed_error_result(tmp_path) -> None:
    """A stable failure is a result, not an exception escaping to the transport."""
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _Gateway(httpx2.Response(503, json={"error": "down"}))

    async with Client(_server(context, gateway), mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("transcribe_audio", _payload(audio))

    assert response.is_error is True
    result = TranscriptResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "EXTERNAL_UNAVAILABLE"


@pytest.mark.anyio
async def test_transcribe_audio_is_discoverable_and_its_schema_is_honest(tmp_path) -> None:
    """Read from a live server, because the SDK derives the schema and a copy could disagree."""
    context = _context(tmp_path)

    async with Client(_server(context, _Gateway()), mode=PROTOCOL_VERSION) as client:
        listing = await client.list_tools()

    tools = {tool.name: tool for tool in listing.tools}
    assert "transcribe_audio" in tools
    advertised = tools["transcribe_audio"]
    assert advertised.annotations is not None
    # It publishes a sidecar when asked, so read-only would be a lie.
    assert advertised.annotations.read_only_hint is False
    assert advertised.annotations.idempotent_hint is True
    assert advertised.annotations.open_world_hint is True
    schema = advertised.input_schema
    assert set(schema["required"]) == {"idempotency_key", "audio"}
    assert "workspace_id" not in schema.get("required", [])
    definitions = schema["$defs"]
    timeout = definitions["TranscribeAudioExecution"]["properties"]["timeout_seconds"]
    assert timeout["default"] is None
    assert timeout["anyOf"][0]["maximum"] == 3600
    assert (
        definitions["TranscriptAudioRef"]["properties"]["artifact_uri"]["pattern"]
        == r"^workspace://artifacts(/[A-Za-z0-9][A-Za-z0-9._-]*)+$"
    )


@pytest.mark.anyio
async def test_no_transcription_tool_is_advertised_without_a_configured_speech_model(
    tmp_path,
) -> None:
    """A deployment whose gateway serves no speech is a valid server with fewer tools.

    Both halves matter. A tool advertised without an endpoint would fail on its first call, and a
    server that refused to start because one capability was unconfigured would make every media tool
    depend on another team's gateway.
    """
    context = _context(tmp_path)

    async with Client(
        create_server(execution_context=context, source_resolver=WorkspaceSourceResolver()),
        mode=PROTOCOL_VERSION,
    ) as client:
        unconfigured = {tool.name for tool in (await client.list_tools()).tools}
    assert "transcribe_audio" not in unconfigured

    vision_only = _Gateway(endpoint=_endpoint(transcribe_model=None))
    async with Client(_server(context, vision_only), mode=PROTOCOL_VERSION) as client:
        listed = {tool.name for tool in (await client.list_tools()).tools}
    assert "transcribe_audio" not in listed


@pytest.mark.anyio
async def test_the_configured_endpoint_reaches_the_assembled_server(tmp_path) -> None:
    """The wiring nothing else covers: configuration, composition, and registration in one line.

    `inference_endpoint` was parsed at startup and then dropped on the floor — every model-backed tool
    was unreachable in a real deployment while every in-process test passed, because each of those
    supplies its dependencies directly.
    """
    workspace_root = tmp_path / "served"
    (workspace_root / "inputs").mkdir(parents=True)
    environment = {
        "MEDIA_MCP_WORKSPACE_ROOT": str(workspace_root),
        "MEDIA_MCP_INFERENCE_BASE_URL": "https://gateway.invalid/v1",
        "MEDIA_MCP_INFERENCE_VISION_MODEL": "a-vision-model",
    }

    async with Client(
        build_server(ServerConfiguration.from_environment(environment)),
        mode=PROTOCOL_VERSION,
    ) as client:
        without_speech = {tool.name for tool in (await client.list_tools()).tools}
    assert "transcribe_audio" not in without_speech

    async with Client(
        build_server(
            ServerConfiguration.from_environment(environment | {"MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL": SPEECH_MODEL})
        ),
        mode=PROTOCOL_VERSION,
    ) as client:
        with_speech = {tool.name for tool in (await client.list_tools()).tools}
    assert "transcribe_audio" in with_speech


@pytest.mark.anyio
async def test_the_advertised_schema_enforces_the_result_truth_table(tmp_path) -> None:
    """Every combination of status, data, and error, checked against the schema a caller receives.

    A half-visible result — an error carrying a transcript, or an `ok` carrying none — must be
    impossible in the published document and not merely unusual in practice.
    """
    context = _context(tmp_path)

    async with Client(_server(context, _Gateway()), mode=PROTOCOL_VERSION) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    schema = tools["transcribe_audio"].output_schema
    assert schema is not None
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    data = {
        "language": "english",
        "segment_count": 1,
        "segments": [
            {
                "segment_id": "seg_0001",
                "text": "A rim and a ball.",
                "language": "english",
                "confidence": None,
                "evidence": {
                    "artifact_id": "audio-1",
                    "source_range": {
                        "time_domain": "source",
                        "start_ns": AUDIO_START_NS,
                        "end_ns": AUDIO_START_NS + 1_000_000_000,
                        "discontinuity": False,
                    },
                },
            }
        ],
    }
    error = {
        "code": "EXTERNAL_UNAVAILABLE",
        "category": "external",
        "message": "The inference endpoint could not be reached.",
        "retryable": True,
    }
    payload = {
        "status": "ok",
        "operation_id": "operation-1",
        "source": None,
        "audio_artifact": None,
        "data": data,
        "artifacts": [],
        "warnings": [],
        "execution": {
            "contract_version": "openai-audio-transcriptions-verbose-json@1",
            "tool_contract": TOOL_CONTRACT,
            "model": SPEECH_MODEL,
            "model_revision": None,
            "model_profile": PROFILE_ALIAS,
            "configuration": CONFIGURATION,
            "reproducibility": "model_bound",
        },
        "metrics": {"elapsed_ns": 21_884_113_002},
        "error": None,
    }
    valid_states = {
        ("ok", True, False),
        ("partial", True, True),
        ("cancelled", False, True),
        ("error", False, True),
    }
    for status, has_data, has_error in product(("ok", "partial", "cancelled", "error"), (False, True), (False, True)):
        example = payload | {
            "status": status,
            "data": data if has_data else None,
            "error": error if has_error else None,
        }
        if (status, has_data, has_error) in valid_states:
            validator.validate(example)
        else:
            with pytest.raises(JsonSchemaValidationError):
                validator.validate(example)

    # A transcript may not claim determinism, and the schema is where a consumer reads that.
    with pytest.raises(JsonSchemaValidationError):
        execution = dict(payload["execution"])  # type: ignore[arg-type]
        validator.validate(payload | {"execution": execution | {"reproducibility": "deterministic"}})


@pytest.mark.anyio
async def test_the_multipart_request_carries_the_audio_and_asks_for_segment_times(
    tmp_path,
) -> None:
    """What we actually send, asserted once at this layer so the tool's own wiring is covered.

    The client's tests own the encoding in detail. What this adds is that the *tool* passes the
    artifact's own bytes and asks for the verbose format, rather than sending a path or the default
    format that carries no times.
    """
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _Gateway(httpx2.Response(200, json=_reply((0.0, 1.0, " A rim."))))

    await _service(context, gateway).transcribe(_request(context, audio))

    request = gateway.only_request
    assert str(request.url) == "https://gateway.invalid/v1/audio/transcriptions"
    assert request.headers["content-type"].startswith("multipart/form-data")
    assert b'name="response_format"' in request.content
    assert b"verbose_json" in request.content
    assert _wav_bytes() in request.content
    # No workspace path may travel to another team's service.
    assert str(context.workspace_root).encode() not in request.content


@pytest.mark.security
@pytest.mark.anyio
async def test_two_concurrent_transcriptions_do_not_run_at_once(tmp_path) -> None:
    """One hosted call at a time, and a refusal that leaves the slot free for the next caller.

    This bound is the tool's own rather than the shared media gate: no GStreamer pipeline is built
    here, so holding that gate would block real media work behind a network call — and admitting
    unboundedly would hold several whole audio artifacts in memory at once on a single replica.
    """
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    started = anyio.Event()
    release = anyio.Event()

    async def hold(request: httpx2.Request) -> httpx2.Response:
        started.set()
        await release.wait()
        return httpx2.Response(200, json=_reply((0.0, 1.0, " A rim.")))

    class HoldingGateway(_Gateway):
        def open_client(self, endpoint: InferenceEndpoint) -> HttpInferenceClient:
            self.clients_opened += 1
            return HttpInferenceClient(endpoint, transport=httpx2.MockTransport(hold))

    gateway = HoldingGateway()
    service = _service(context, gateway)

    refused = None
    async with anyio.create_task_group() as task_group:
        task_group.start_soon(lambda: service.transcribe(_request(context, audio, key="active")))
        # A deadlock breaker, not a timing assertion. The first call reaching the transport is what
        # holds the slot, so a first call that fails for an unrelated reason would otherwise leave
        # this waiting forever and take the whole suite with it — which it has already done once.
        with anyio.fail_after(30):
            await started.wait()
        refused = await service.transcribe(_request(context, audio, key="excess"))
        release.set()

    assert refused is not None
    assert refused.status == "error"
    assert refused.error is not None
    assert refused.error.code == "CAPACITY_EXCEEDED"
    assert refused.error.retryable is True

    accepted = await service.transcribe(_request(context, audio, key="accepted"))
    assert accepted.status == "ok", accepted.error


@pytest.mark.anyio
async def test_the_sidecar_and_its_provenance_are_recorded_together(tmp_path) -> None:
    """A published sidecar is readable back as this tool's own artifact, on the audio's own span.

    Provenance is what lets any later tool say where these bytes came from without being told, so a
    sidecar published without it would be an artifact nothing can place.
    """
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _Gateway(httpx2.Response(200, json=_reply((0.0, 1.0, " A rim."))))

    result = await _service(context, gateway).transcribe(_request(context, audio, publish_subtitles=True))

    (sidecar,) = result.artifacts
    relative = Path(sidecar.uri.removeprefix("workspace://artifacts/"))
    record = context.workspace_root / "artifacts" / PROVENANCE_DIRECTORY / f"{relative.as_posix()}.json"
    provenance = json.loads(record.read_text(encoding="utf-8"))
    assert provenance["tool_contract"] == TOOL_CONTRACT
    assert provenance["media_type"] == "text/vtt"
    assert provenance["source"]["source_id"] == _source().source_id
    assert provenance["source_range"]["start_ns"] == AUDIO_START_NS
    assert provenance["sha256"] == sidecar.sha256


#: Two selectable speech models, as an installer configures them: the first is the default.
SMALLER_SPEECH_MODEL = "a-smaller-speech-model"
TWO_SPEECH_MODELS = (
    HostedModel("accurate-speech", SPEECH_MODEL),
    HostedModel("quick-speech", SMALLER_SPEECH_MODEL),
)


def _two_model_gateway(*responses: httpx2.Response) -> _Gateway:
    return _Gateway(*responses, endpoint=_endpoint(transcribe_profiles=TWO_SPEECH_MODELS))


def _model_field(request: httpx2.Request) -> bytes:
    """The value of the multipart `model` field, which is how the transcription route names the model."""
    _, _, after = request.content.partition(b'name="model"\r\n\r\n')
    return after.partition(b"\r\n")[0]


@pytest.mark.anyio
async def test_a_chosen_speech_model_is_the_one_asked_and_the_one_lineage_names(tmp_path) -> None:
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _two_model_gateway()

    result = await _service(context, gateway).transcribe(_request(context, audio, model_profile="quick-speech"))

    assert result.status == "ok", result.error
    assert _model_field(gateway.only_request) == SMALLER_SPEECH_MODEL.encode()
    assert result.execution is not None
    assert result.execution.model_profile == "quick-speech"
    assert result.execution.model == SMALLER_SPEECH_MODEL


@pytest.mark.anyio
async def test_naming_no_speech_model_asks_the_first_listed_one(tmp_path) -> None:
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _two_model_gateway()

    result = await _service(context, gateway).transcribe(_request(context, audio))

    assert result.status == "ok", result.error
    assert _model_field(gateway.only_request) == SPEECH_MODEL.encode()
    assert result.execution is not None
    assert result.execution.model_profile == "accurate-speech"


@pytest.mark.anyio
async def test_a_single_configured_speech_model_keeps_its_alias_in_lineage(tmp_path) -> None:
    """A deployment that lists no models keeps exactly the lineage it reported before lists existed."""
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _Gateway()

    result = await _service(context, gateway).transcribe(_request(context, audio))

    assert result.status == "ok", result.error
    assert result.execution is not None
    assert (result.execution.model_profile, result.execution.model) == (PROFILE_ALIAS, SPEECH_MODEL)


@pytest.mark.security
@pytest.mark.anyio
async def test_a_speech_model_the_deployment_does_not_offer_is_refused_before_a_client_exists(
    tmp_path,
) -> None:
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _two_model_gateway()

    result = await _service(context, gateway).transcribe(_request(context, audio, model_profile="another-model"))

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "ANALYSIS_PROFILE_UNSUPPORTED"
    assert result.error.retryable is False
    assert "accurate-speech, quick-speech" in result.error.message
    assert gateway.clients_opened == 0
    assert result.execution is None


@pytest.mark.anyio
async def test_the_same_key_with_another_speech_model_is_a_conflict_not_a_replay(tmp_path) -> None:
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    service = _service(context, _two_model_gateway())

    first = await service.transcribe(_request(context, audio, "same-key", model_profile="accurate-speech"))
    second = await service.transcribe(_request(context, audio, "same-key", model_profile="quick-speech"))

    assert first.status == "ok", first.error
    assert second.status == "error"
    assert second.error is not None
    assert second.error.code == "IDEMPOTENCY_CONFLICT"


@pytest.mark.anyio
async def test_naming_the_default_speech_model_replays_a_call_that_omitted_it(tmp_path) -> None:
    """Omitted and named-as-the-default are one request, as they are for the prompt profile."""
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    gateway = _two_model_gateway()
    service = _service(context, gateway)

    first = await service.transcribe(_request(context, audio, "same-key"))
    second = await service.transcribe(_request(context, audio, "same-key", model_profile="accurate-speech"))

    assert first.status == "ok", first.error
    assert second.status == "ok", second.error
    assert second.operation_id == first.operation_id
    assert gateway.clients_opened == 1


@pytest.mark.anyio
async def test_the_offered_speech_models_are_named_in_the_description_and_the_resource(tmp_path) -> None:
    context = _context(tmp_path)

    async with Client(_server(context, _two_model_gateway()), mode=PROTOCOL_VERSION) as client:
        listing = await client.list_tools()
        read = await client.read_resource(MODEL_PROFILES_URI)

    description = {tool.name: tool for tool in listing.tools}["transcribe_audio"].description or ""
    assert "Models offered as options.model_profile: accurate-speech (default), quick-speech." in description
    contents = read.contents[0]
    assert isinstance(contents, TextResourceContents)
    assert json.loads(contents.text)["transcribe_audio"] == {
        "default": "accurate-speech",
        "profiles": [
            {"name": "accurate-speech", "model": SPEECH_MODEL, "default": True, "concurrency": 1, "speed": None},
            {
                "name": "quick-speech",
                "model": SMALLER_SPEECH_MODEL,
                "default": False,
                "concurrency": 1,
                "speed": None,
            },
        ],
    }


def _measured_service(context, gateway: _Gateway, book: SpeedBook) -> TranscribeAudioService:
    return TranscribeAudioService(
        execution_context=context,
        transcription=replace(gateway.dependencies(), speed=book),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
    )


SPEECH_KEY = speed_key("transcribe_audio", SPEECH_MODEL)


@pytest.mark.security
@pytest.mark.anyio
async def test_audio_that_cannot_fit_its_budget_is_refused_before_the_model_call(tmp_path) -> None:
    """Measured at 3 s per second of audio, ten seconds cannot fit in 20 s: refused, saying how much would."""
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    book = SpeedBook()
    book.record(SPEECH_KEY, Observation(10, 30.0))
    gateway = _Gateway()
    request = TranscribeAudioRequest.model_validate(
        {"workspace_id": context.workspace_handle.workspace_id, **_payload(audio), "execution": {"timeout_seconds": 20}}
    )

    result = await _measured_service(context, gateway, book).transcribe(request)

    assert result.status == "error"
    assert result.error is not None
    assert (result.error.code, result.error.retryable) == ("DEADLINE_TOO_SHORT", False)
    assert "about 6 seconds of audio fit" in result.error.message
    assert not gateway.requests


@pytest.mark.anyio
async def test_every_transcription_is_timed_by_its_seconds_of_audio(tmp_path) -> None:
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    book = SpeedBook()

    result = await _measured_service(context, _Gateway(), book).transcribe(_request(context, audio))

    assert result.status == "ok", result.error
    known = book.estimate(SPEECH_KEY)
    assert known is not None and known.observations == 1


@pytest.mark.anyio
async def test_a_transcription_that_ran_out_of_time_raises_the_next_estimate(tmp_path) -> None:
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    book = SpeedBook()

    def read_times_out(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("the read timed out", request=request)

    class TimingOutGateway(_Gateway):
        def open_client(self, endpoint: InferenceEndpoint) -> HttpInferenceClient:
            return HttpInferenceClient(endpoint, transport=httpx2.MockTransport(read_times_out))

    result = await _measured_service(context, TimingOutGateway(), book).transcribe(_request(context, audio))

    assert result.error is not None and result.error.code == "DEADLINE_EXCEEDED"
    known = book.estimate(SPEECH_KEY)
    assert known is not None and known.observations == 1


@pytest.mark.anyio
async def test_running_out_of_the_callers_own_budget_raises_the_next_estimate(tmp_path) -> None:
    """The caller's budget starts before the audio is read, so it ends the call before the model's own
    deadline does; that is running out of time all the same, and it is measured."""
    context = _context(tmp_path)
    audio = await _publish_audio(WorkspaceArtifactStore(), context)
    book = SpeedBook()

    async def never_answers(request: httpx2.Request) -> httpx2.Response:
        await anyio.sleep_forever()
        raise AssertionError("unreachable")

    class HangingGateway(_Gateway):
        def open_client(self, endpoint: InferenceEndpoint) -> HttpInferenceClient:
            return HttpInferenceClient(endpoint, transport=httpx2.MockTransport(never_answers))

    request = TranscribeAudioRequest.model_validate(
        {"workspace_id": context.workspace_handle.workspace_id, **_payload(audio), "execution": {"timeout_seconds": 1}}
    )
    with anyio.fail_after(10):
        result = await _measured_service(context, HangingGateway(), book).transcribe(request)

    assert result.error is not None and result.error.code == "DEADLINE_EXCEEDED"
    known = book.estimate(SPEECH_KEY)
    assert known is not None and known.observations == 1
