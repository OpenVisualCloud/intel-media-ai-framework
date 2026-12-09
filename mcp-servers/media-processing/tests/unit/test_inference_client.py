# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The inference client, exercised against a faked HTTP transport.

**The transport is what is faked, never the client.** The client's whole job is request construction,
reply validation, and failure translation, so a test that replaced it would prove nothing. This is the
required level of evidence for every model-backed tool, and it is deliberately not evidence that the
real endpoint accepts what we send.
"""
# pylint: disable=too-many-lines  # one client's behaviour, route by route

import email
import email.message
import json

import anyio
import httpx2
import pytest

from media_mcp.contracts.artifact import ArtifactRef
from media_mcp.contracts.transcript import (
    MAX_SEGMENT_TEXT_BYTES,
    MAX_TRANSCRIPT_SEGMENTS,
    MAX_TRANSCRIPT_TEXT_BYTES,
    ArtifactTranscriptData,
)
from media_mcp.inference.client import (
    HttpInferenceClient,
    InferenceFailure,
    ResponseSchema,
    SilentAudio,
    TranscriptionRequest,
    VisionRequest,
)
from media_mcp.inference.endpoint import HostedModel, InferenceEndpoint
from media_mcp.transcripts import MAX_TIME_NS, map_transcript_to_source_time


def _endpoint(**overrides: object) -> InferenceEndpoint:
    values: dict[str, object] = {
        "base_url": "https://gateway.invalid/v1",
        "api_key": "secret-key",
        "vision_model": "a-vision-model",
        "transcribe_model": "a-speech-model",
        "timeout_seconds": 5.0,
    }
    values.update(overrides)
    return InferenceEndpoint(**values)  # type: ignore[arg-type]


def _chat_reply(content: str) -> dict[str, object]:
    return {
        "id": "chatcmpl-1",
        "model": "a-vision-model-v3",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
    }


class _Recorder:
    """A transport that records what it was asked to send and replies with a canned response."""

    def __init__(self, response: httpx2.Response) -> None:
        self.response = response
        self.requests: list[httpx2.Request] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.response

    @property
    def only_request(self) -> httpx2.Request:
        assert len(self.requests) == 1, f"expected exactly one request, got {len(self.requests)}"
        return self.requests[0]

    def payload(self) -> dict[str, object]:
        body = json.loads(self.only_request.content)
        assert isinstance(body, dict)
        return body


def _client(recorder: _Recorder, endpoint: InferenceEndpoint | None = None) -> HttpInferenceClient:
    return HttpInferenceClient(
        endpoint or _endpoint(),
        transport=httpx2.MockTransport(recorder.handle),
    )


def _describe(
    client: HttpInferenceClient,
    *,
    prompt: str = "Describe this frame.",
    image_bytes: bytes = b"\xff\xd8\xff-not-really-a-jpeg",
    media_type: str = "image/jpeg",
    response_schema: ResponseSchema | None = None,
    timeout_seconds: float | None = None,
) -> object:
    async def run() -> object:
        async with client:
            return await client.describe_image(
                VisionRequest(
                    prompt=prompt,
                    image_bytes=image_bytes,
                    media_type=media_type,
                    response_schema=response_schema,
                ),
                timeout_seconds=timeout_seconds,
            )

    return anyio.run(run)


def test_vision_request_carries_the_prompt_the_image_and_the_configured_model() -> None:
    recorder = _Recorder(httpx2.Response(200, json=_chat_reply("A rim and a ball.")))

    result = _describe(_client(recorder))

    assert result.text == "A rim and a ball."  # type: ignore[attr-defined]
    # The reply's model, not the configured alias: lineage must record what actually answered, or a
    # gateway silently routing to a different revision would be invisible in our output.
    assert result.model == "a-vision-model-v3"  # type: ignore[attr-defined]

    request = recorder.only_request
    assert request.method == "POST"
    assert str(request.url) == "https://gateway.invalid/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer secret-key"

    payload = recorder.payload()
    assert payload["model"] == "a-vision-model"
    parts = payload["messages"][0]["content"]  # type: ignore[index]
    assert parts[0] == {"type": "text", "text": "Describe this frame."}
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_a_requested_json_schema_is_sent_as_a_strict_response_format() -> None:
    """A schema-constrained reply is what makes a structured answer enforceable rather than parsed.

    `strict` is not a caller's choice: a schema the gateway may ignore is not a constraint, and
    offering the loose form would hand a caller a guarantee we cannot keep.
    """
    recorder = _Recorder(httpx2.Response(200, json=_chat_reply('{"colour": "blue"}')))
    schema: dict[str, object] = {
        "type": "object",
        "properties": {"colour": {"type": "string"}},
        "required": ["colour"],
        "additionalProperties": False,
    }

    result = _describe(
        _client(recorder),
        response_schema=ResponseSchema(name="colour_report", schema=schema),
    )

    assert result.text == '{"colour": "blue"}'  # type: ignore[attr-defined]
    response_format = recorder.payload()["response_format"]
    assert response_format == {
        "type": "json_schema",
        "json_schema": {"name": "colour_report", "schema": schema, "strict": True},
    }


def test_no_response_format_is_sent_when_no_schema_was_requested() -> None:
    # An unconstrained request must stay byte-for-byte what it was: a caller asking for prose should
    # not acquire a schema field, and a gateway that rejects unknown keys would say so.
    recorder = _Recorder(httpx2.Response(200, json=_chat_reply("A rim and a ball.")))

    _describe(_client(recorder))

    assert "response_format" not in recorder.payload()


def test_a_trailing_slash_on_the_base_url_does_not_change_the_request_url() -> None:
    # Operators write it both ways and neither is wrong, so the difference must not reach the wire.
    recorder = _Recorder(httpx2.Response(200, json=_chat_reply("ok")))

    _describe(_client(recorder, _endpoint(base_url="https://gateway.invalid/v1/")))

    assert str(recorder.only_request.url) == "https://gateway.invalid/v1/chat/completions"


def test_no_authorization_header_is_sent_when_no_key_is_configured() -> None:
    # Sending `Bearer None` would be worse than sending nothing: it looks like a credential.
    recorder = _Recorder(httpx2.Response(200, json=_chat_reply("ok")))

    _describe(_client(recorder, _endpoint(api_key=None)))

    assert "authorization" not in recorder.only_request.headers


@pytest.mark.parametrize(
    ("status", "expected_code"),
    [
        (429, "EXTERNAL_RATE_LIMITED"),
        (500, "EXTERNAL_UNAVAILABLE"),
        (502, "EXTERNAL_UNAVAILABLE"),
        (503, "EXTERNAL_UNAVAILABLE"),
        (403, "MODEL_POLICY_DENIED"),
        (401, "MODEL_POLICY_DENIED"),
        (400, "EXTERNAL_CONTRACT_INVALID"),
        (404, "EXTERNAL_CONTRACT_INVALID"),
    ],
)
def test_http_status_maps_to_its_registered_code(status: int, expected_code: str) -> None:
    recorder = _Recorder(httpx2.Response(status, json={"error": {"message": "provider detail"}}))

    with pytest.raises(InferenceFailure) as raised:
        _describe(_client(recorder))

    assert raised.value.code == expected_code


@pytest.mark.parametrize(
    ("status", "retryable"),
    [(429, True), (503, True), (403, False), (400, False)],
)
def test_retryability_follows_whether_a_retry_could_succeed(status: int, retryable: bool) -> None:
    recorder = _Recorder(httpx2.Response(status, json={"error": {"message": "detail"}}))

    with pytest.raises(InferenceFailure) as raised:
        _describe(_client(recorder))

    assert raised.value.retryable is retryable


@pytest.mark.security
def test_a_providers_error_text_never_reaches_the_failure_message() -> None:
    """Forwarding a provider's message moves the oracle from the code into the message.

    It also leaks the provider's vocabulary into our contract, which is the thing one client behind one
    boundary exists to prevent. The text may only appear in bounded redacted diagnostics.
    """
    recorder = _Recorder(httpx2.Response(400, json={"error": {"message": "unsupported image dimensions 4096x4096"}}))

    with pytest.raises(InferenceFailure) as raised:
        _describe(_client(recorder))

    assert "4096" not in str(raised.value)
    assert "unsupported image dimensions" not in str(raised.value)


def test_a_rate_limit_preserves_retry_after_when_the_endpoint_supplies_one() -> None:
    recorder = _Recorder(httpx2.Response(429, headers={"retry-after": "12"}, json={}))

    with pytest.raises(InferenceFailure) as raised:
        _describe(_client(recorder))

    assert raised.value.retry_after_seconds == 12.0


def test_an_unparseable_retry_after_is_dropped_rather_than_guessed() -> None:
    recorder = _Recorder(httpx2.Response(429, headers={"retry-after": "Wed, 21 Oct 2026 07:28"}, json={}))

    with pytest.raises(InferenceFailure) as raised:
        _describe(_client(recorder))

    assert raised.value.retry_after_seconds is None


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"choices": []},
        {"choices": [{"message": {}}]},
        {"choices": [{"message": {"content": ""}}]},
        {"choices": [{"message": {"content": "   "}}]},
        {"choices": [{"message": {"content": None}}]},
    ],
)
def test_a_reply_with_no_usable_content_is_refused(body: dict[str, object]) -> None:
    # An empty caption is not a caption. Returning one would put an empty string into evidence and
    # look like a successful observation of nothing.
    recorder = _Recorder(httpx2.Response(200, json=body))

    with pytest.raises(InferenceFailure) as raised:
        _describe(_client(recorder))

    assert raised.value.code == "EXTERNAL_CONTRACT_INVALID"


def test_a_reply_that_is_not_json_is_refused() -> None:
    recorder = _Recorder(httpx2.Response(200, content=b"<html>gateway error page</html>"))

    with pytest.raises(InferenceFailure) as raised:
        _describe(_client(recorder))

    assert raised.value.code == "EXTERNAL_CONTRACT_INVALID"


def test_a_transport_failure_is_retryable_and_unavailable() -> None:
    def explode(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("no route to host", request=request)

    client = HttpInferenceClient(_endpoint(), transport=httpx2.MockTransport(explode))

    with pytest.raises(InferenceFailure) as raised:
        _describe(client)

    assert (raised.value.code, raised.value.retryable) == ("EXTERNAL_UNAVAILABLE", True)


def test_a_request_timeout_is_reported_as_our_deadline_not_an_endpoint_failure() -> None:
    """A deadline we imposed and an endpoint that is down are different facts.

    A caller can act on the difference — waiting longer helps one and not the other — so collapsing
    them into one code would discard information the registry deliberately keeps apart.
    """

    def stall(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("timed out", request=request)

    client = HttpInferenceClient(_endpoint(), transport=httpx2.MockTransport(stall))

    with pytest.raises(InferenceFailure) as raised:
        _describe(client)

    assert raised.value.code == "DEADLINE_EXCEEDED"


def test_the_configured_timeout_reaches_the_request() -> None:
    recorder = _Recorder(httpx2.Response(200, json=_chat_reply("ok")))

    _describe(_client(recorder, _endpoint(timeout_seconds=2.5)))

    assert recorder.only_request.extensions["timeout"]["read"] == 2.5


@pytest.mark.security
def test_a_callers_remaining_deadline_bounds_the_vision_request() -> None:
    """A batch of images is why this exists: sixty-four calls share one operation's budget.

    Bounded only by the operator's per-request timeout, one image in a batch could wait as long as the
    whole operation may — so the batch would report its own deadline with a socket still waiting, and
    the images after it would never be attempted or reported.
    """
    recorder = _Recorder(httpx2.Response(200, json=_chat_reply("ok")))

    _describe(_client(recorder, _endpoint(timeout_seconds=60.0)), timeout_seconds=2.5)

    assert recorder.only_request.extensions["timeout"]["read"] == 2.5


def test_the_operators_timeout_still_bounds_one_image_when_it_is_shorter() -> None:
    """Both numbers are ceilings, so the smaller one wins on this route exactly as on the other."""
    recorder = _Recorder(httpx2.Response(200, json=_chat_reply("ok")))

    _describe(_client(recorder, _endpoint(timeout_seconds=5.0)), timeout_seconds=120.0)

    assert recorder.only_request.extensions["timeout"]["read"] == 5.0


@pytest.mark.security
def test_an_exhausted_deadline_is_refused_before_an_image_is_sent() -> None:
    """Nothing left is not a request worth making, and it is our deadline rather than theirs.

    Sending it would spend the image upload on a request that cannot be answered in time, and `httpx`
    reads a non-positive timeout as an immediate failure a caller could not tell from an unreachable
    gateway.
    """
    recorder = _Recorder(httpx2.Response(200, json=_chat_reply("ok")))

    with pytest.raises(InferenceFailure) as raised:
        _describe(_client(recorder), timeout_seconds=0.0)

    assert raised.value.code == "DEADLINE_EXCEEDED"
    assert raised.value.retryable is True
    assert not recorder.requests, "no image may leave when there is no time to answer"


def test_vision_lineage_records_the_build_the_reply_fingerprints() -> None:
    """`system_fingerprint` is the finest revision this route can report, so it is what is reported.

    A consumer keys re-embedding on the revision, so a gateway that reroutes to a different build of
    the same model name has to be visible there — the model name alone cannot show it.
    """
    recorder = _Recorder(
        httpx2.Response(200, json=_chat_reply("A rim and a ball.") | {"system_fingerprint": "fp_d5f2c1"})
    )

    result = _describe(_client(recorder))

    assert result.model == "a-vision-model-v3"  # type: ignore[attr-defined]
    assert result.revision == "fp_d5f2c1"  # type: ignore[attr-defined]


@pytest.mark.parametrize("fingerprint", [None, "", "   "], ids=["absent", "empty", "blank"])
def test_vision_lineage_falls_back_to_the_model_identity_when_no_build_is_named(
    fingerprint: str | None,
) -> None:
    """A gateway naming no build has told us nothing finer than the model, so that is what is said.

    **Not a placeholder constant.** The revision is the field a consumer keys re-embedding on, and an
    invented value there is worse than a coarse true one: the model identity still changes whenever the
    model does, which is the invalidation that field exists to drive.
    """
    reply = _chat_reply("A rim and a ball.")
    if fingerprint is not None:
        reply["system_fingerprint"] = fingerprint
    recorder = _Recorder(httpx2.Response(200, json=reply))

    result = _describe(_client(recorder))

    assert result.revision == "a-vision-model-v3"  # type: ignore[attr-defined]


def _probe(client: HttpInferenceClient) -> object:
    async def run() -> object:
        async with client:
            return await client.probe()

    return anyio.run(run)


def test_probe_reports_the_models_the_gateway_advertises() -> None:
    recorder = _Recorder(
        httpx2.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"id": "qwen3-vl-8b", "object": "model"},
                    {"id": "whisper-large-v3", "object": "model"},
                ],
            },
        )
    )

    report = _probe(_client(recorder))

    assert report.models == ("qwen3-vl-8b", "whisper-large-v3")  # type: ignore[attr-defined]
    assert str(recorder.only_request.url) == "https://gateway.invalid/v1/models"
    assert recorder.only_request.method == "GET"


def test_probe_reports_which_configured_models_are_missing() -> None:
    """The whole point of probing at all: a configured name the gateway does not serve.

    That failure is otherwise indistinguishable from a model outage at the first tool call, which is a
    bad thing to debug and a trivial thing to detect up front.
    """
    recorder = _Recorder(httpx2.Response(200, json={"data": [{"id": "some-other-model"}]}))

    report = _probe(_client(recorder))

    assert report.missing_models == ("a-vision-model", "a-speech-model")  # type: ignore[attr-defined]


def test_probe_reports_no_missing_models_when_both_are_served() -> None:
    recorder = _Recorder(httpx2.Response(200, json={"data": [{"id": "a-vision-model"}, {"id": "a-speech-model"}]}))

    report = _probe(_client(recorder))

    assert report.missing_models == ()  # type: ignore[attr-defined]


def test_probe_checks_every_model_a_caller_may_choose() -> None:
    """A listed model the gateway does not serve fails only when a caller picks it, so it is checked too."""
    recorder = _Recorder(httpx2.Response(200, json={"data": [{"id": "a-vision-model"}, {"id": "a-speech-model"}]}))
    endpoint = _endpoint(
        vision_profiles=(HostedModel("default", "a-vision-model"), HostedModel("larger", "a-larger-vision-model")),
        transcribe_profiles=(HostedModel("speech", "a-speech-model"), HostedModel("small", "a-small-speech-model")),
    )

    report = _probe(_client(recorder, endpoint))

    assert report.missing_models == ("a-larger-vision-model", "a-small-speech-model")  # type: ignore[attr-defined]


def test_probe_survives_a_gateway_that_does_not_serve_the_models_endpoint() -> None:
    """A probe that raises tells an operator less than a probe that reports.

    The question this answers — what does this gateway actually support — is exactly the case where a
    404 is a finding rather than an error, so it must not be raised as one.
    """
    recorder = _Recorder(httpx2.Response(404, json={"error": {"message": "not found"}}))

    report = _probe(_client(recorder))

    assert report.models == ()  # type: ignore[attr-defined]
    assert report.models_endpoint_available is False  # type: ignore[attr-defined]
    assert "EXTERNAL_CONTRACT_INVALID" in report.notes[0]  # type: ignore[attr-defined]


def test_probe_reports_a_transport_failure_without_raising() -> None:
    def explode(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("no route to host", request=request)

    client = HttpInferenceClient(_endpoint(), transport=httpx2.MockTransport(explode))

    report = _probe(client)

    assert report.models_endpoint_available is False  # type: ignore[attr-defined]
    assert "EXTERNAL_UNAVAILABLE" in report.notes[0]  # type: ignore[attr-defined]


def _route_check(client: HttpInferenceClient, path: str = "audio/transcriptions") -> object:
    async def run() -> object:
        async with client:
            return await client.route_exists(path)

    return anyio.run(run)


def test_a_route_that_answers_404_is_reported_absent() -> None:
    recorder = _Recorder(httpx2.Response(404, json={"error": {"message": "Not Found"}}))

    assert _route_check(_client(recorder)) is False
    assert str(recorder.only_request.url) == "https://gateway.invalid/v1/audio/transcriptions"


@pytest.mark.parametrize("status", [200, 400, 415, 422, 500])
def test_a_route_that_answers_anything_but_404_is_reported_present(status: int) -> None:
    """A 400 proves the route exists, which is the whole point of asking this way.

    Learning whether a gateway serves audio transcription would otherwise need real audio and real
    model compute. Sending a deliberately unusable body and reading the status separates "this route is
    not served" from "this route is served and rejected my input" for the cost of one request.
    """
    recorder = _Recorder(httpx2.Response(status, json={"error": {"message": "no file provided"}}))

    assert _route_check(_client(recorder)) is True


def test_an_unreachable_gateway_reports_a_route_as_absent_rather_than_raising() -> None:
    def explode(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("no route to host", request=request)

    client = HttpInferenceClient(_endpoint(), transport=httpx2.MockTransport(explode))

    assert _route_check(client) is False


def _transcription_reply(**overrides: object) -> dict[str, object]:
    """The reply shape a real gateway produced, whose fields these tests then vary one at a time."""
    body: dict[str, object] = {
        "text": " A rim and a ball.",
        "language": "english",
        "duration": 3.5,
        "segments": [{"id": 0, "start": 0.0, "end": 3.5, "text": " A rim and a ball."}],
    }
    body.update(overrides)
    return body


def _audio_artifact(*, duration_ns: int, start_ns: int = 0) -> ArtifactRef:
    return ArtifactRef.model_validate(
        {
            "artifact_id": "audio-1",
            "uri": "workspace://artifacts/audio/clip.wav",
            "media_type": "audio/x-wav",
            "size_bytes": 16,
            "sha256": f"sha256:{'c' * 64}",
            "source_range": {"start_ns": start_ns, "end_ns": start_ns + duration_ns},
        }
    )


def _multipart_parts(request: httpx2.Request) -> dict[str, email.message.Message]:
    """Parse what was actually sent, rather than matching substrings inside the encoded body.

    A substring assertion passes for a body whose part names are right and whose framing is not,
    which is the failure a gateway rejecting our request would show.
    """
    raw = (
        b"MIME-Version: 1.0\r\nContent-Type: "
        + request.headers["content-type"].encode("ascii")
        + b"\r\n\r\n"
        + request.content
    )
    parsed = email.message_from_bytes(raw)
    assert parsed.is_multipart(), "the transcription request body was not multipart"
    return {
        str(part.get_param("name", header="content-disposition")): part
        for part in parsed.get_payload()
        if isinstance(part, email.message.Message)
    }


def _transcribe(
    client: HttpInferenceClient,
    *,
    audio_bytes: bytes = b"RIFF\x00\x00\x00\x00WAVEfmt ",
    duration_ns: int = 3_500_000_000,
    artifact_id: str = "audio-1",
    language: str | None = None,
    timeout_seconds: float | None = None,
) -> object:
    async def run() -> object:
        async with client:
            return await client.transcribe(
                TranscriptionRequest(
                    artifact_id=artifact_id,
                    audio_bytes=audio_bytes,
                    duration_ns=duration_ns,
                    language=language,
                ),
                timeout_seconds=timeout_seconds,
            )

    return anyio.run(run)


def test_a_language_hint_travels_as_its_own_form_part() -> None:
    """The route takes the hint as a field, so a caller's tag reaches the model that detects one.

    Asserted as a parsed part rather than a substring, for the reason the part-set test above is:
    a hint encoded into the wrong frame is a hint the gateway never sees.
    """
    recorder = _Recorder(httpx2.Response(200, json=_transcription_reply()))

    _transcribe(_client(recorder), language="en-GB")

    parts = _multipart_parts(recorder.only_request)
    assert sorted(parts) == ["file", "language", "model", "response_format"]
    assert parts["language"].get_payload(decode=True) == b"en-GB"


def test_no_language_part_is_sent_when_no_hint_was_given() -> None:
    """Omitted rather than sent empty, because an empty tag is a value the model would have to read.

    Detection is what a caller gets by saying nothing, and a blank `language` field is not the same
    request as no field at all.
    """
    recorder = _Recorder(httpx2.Response(200, json=_transcription_reply()))

    _transcribe(_client(recorder))

    assert sorted(_multipart_parts(recorder.only_request)) == [
        "file",
        "model",
        "response_format",
    ]


def test_a_callers_remaining_deadline_bounds_the_transcription_request() -> None:
    """The operation's remaining budget reaches the transport, so the two cannot contradict.

    Without it the request is bounded only by the operator's per-request timeout, so an operation
    with two seconds left would sit in a sixty-second read and report *its* deadline long after the
    caller's had passed — or, worse, outlive it.
    """
    recorder = _Recorder(httpx2.Response(200, json=_transcription_reply()))

    _transcribe(_client(recorder, _endpoint(timeout_seconds=60.0)), timeout_seconds=2.5)

    assert recorder.only_request.extensions["timeout"]["read"] == 2.5


def test_the_operators_own_timeout_still_wins_when_it_is_the_shorter_one() -> None:
    """A remaining deadline is a ceiling on the wait, never a licence to wait longer than configured.

    An operation may have 120 seconds left while the deployment bounds one request at 5. Taking the
    caller's number unconditionally would quietly raise the operator's bound from inside a tool.
    """
    recorder = _Recorder(httpx2.Response(200, json=_transcription_reply()))

    _transcribe(_client(recorder, _endpoint(timeout_seconds=5.0)), timeout_seconds=120.0)

    assert recorder.only_request.extensions["timeout"]["read"] == 5.0


def test_an_exhausted_deadline_is_refused_before_the_audio_is_sent() -> None:
    """Zero or less left is not a request worth making, and it is our deadline rather than theirs.

    Sending it would spend the audio upload on a request that cannot be answered in time, and
    `httpx` reads a non-positive timeout as an immediate failure whose cause a caller could not tell
    from an unreachable gateway.
    """
    recorder = _Recorder(httpx2.Response(200, json=_transcription_reply()))

    with pytest.raises(InferenceFailure) as raised:
        _transcribe(_client(recorder), timeout_seconds=0.0)

    assert raised.value.code == "DEADLINE_EXCEEDED"
    assert raised.value.retryable is True
    assert not recorder.requests


def test_transcription_is_sent_as_multipart_asking_for_the_reply_shape_it_requires() -> None:
    """`POST /v1/audio/transcriptions` takes a file part, not a JSON body, plus a `response_format`.

    Every other call this client makes posts `json=`, so this is the one request shape a mistake in
    would be answered by a rejection rather than a wrong answer. The part set is asserted exactly:
    a request that also carried a part nobody decided to send is a different request from this one.

    `response_format` is required here even though the gateway probed on 2026-08-25 returned segments
    without being asked, because it ignores the field. A gateway following the OpenAI specification
    answers `{"text": …}` under the default format, and the reply reader requires segments, so leaving
    the field out makes every transcription depend on a non-standard courtesy. That probe did send
    `verbose_json` and got 200. This test proves only that we now ask for it, because a faked transport
    can never say what the endpoint accepts.
    """
    recorder = _Recorder(httpx2.Response(200, json=_transcription_reply()))

    _transcribe(_client(recorder), audio_bytes=b"RIFF\x00\x00\x00\x00WAVEfmt ")

    request = recorder.only_request
    assert request.method == "POST"
    assert str(request.url) == "https://gateway.invalid/v1/audio/transcriptions"
    assert request.headers["content-type"].startswith("multipart/form-data")
    assert request.headers["authorization"] == "Bearer secret-key"

    parts = _multipart_parts(request)
    assert sorted(parts) == ["file", "model", "response_format"]
    assert parts["file"].get_payload(decode=True) == b"RIFF\x00\x00\x00\x00WAVEfmt "
    assert parts["file"].get_content_type() == "audio/wav"
    assert parts["model"].get_payload(decode=True) == b"a-speech-model"
    assert parts["response_format"].get_payload(decode=True) == b"verbose_json"


def test_a_reply_carrying_only_text_is_refused_rather_than_evidence_without_times() -> None:
    """What a spec-compliant gateway answers when no verbose format is requested.

    A flat transcript cannot support evidence: there is no time to cite. Refusing it here is what
    keeps that reply from becoming a segment-shaped guess, and it is the reply the request above
    exists to avoid asking for.
    """
    recorder = _Recorder(httpx2.Response(200, json={"text": " A rim and a ball.", "duration": 3.5}))

    with pytest.raises(InferenceFailure) as raised:
        _transcribe(_client(recorder))

    assert raised.value.code == "EXTERNAL_CONTRACT_INVALID"
    assert raised.value.retryable is False


def _artifact_bounds(result: object) -> list[tuple[int, int]]:
    return [
        (segment.evidence.artifact_range.start_ns, segment.evidence.artifact_range.end_ns)
        for segment in result.transcript.segments  # type: ignore[attr-defined]
    ]


def test_float_second_segments_arrive_as_integer_nanoseconds() -> None:
    """The provider speaks float seconds and every contract downstream is integer nanoseconds.

    Converting here is what lets `map_transcript_to_source_time` stay a pure mapping over our own
    shapes, with no float anywhere behind it.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                segments=[
                    {"id": 0, "start": 0.0, "end": 1.44, "text": " A rim"},
                    {"id": 1, "start": 1.44, "end": 3.5, "text": " and a ball."},
                ]
            ),
        )
    )

    result = _transcribe(_client(recorder))

    assert isinstance(result.transcript, ArtifactTranscriptData)  # type: ignore[attr-defined]
    assert _artifact_bounds(result) == [(0, 1_440_000_000), (1_440_000_000, 3_500_000_000)]
    segments = result.transcript.segments  # type: ignore[attr-defined]
    # The leading space is a tokenizer artifact of the provider, not part of what was said.
    assert [segment.text for segment in segments] == ["A rim", "and a ball."]
    assert [segment.evidence.artifact_id for segment in segments] == ["audio-1", "audio-1"]
    assert [segment.language for segment in segments] == ["english", "english"]
    assert result.language == "english"  # type: ignore[attr-defined]
    assert result.warnings == ()  # type: ignore[attr-defined]


def test_the_client_output_is_accepted_by_the_existing_source_time_mapper() -> None:
    """The composition that matters: what the client returns must map without being reshaped.

    The mapper is deliberately untouched by this work, so this is the test that would fail if the
    client started emitting anything it does not already accept.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(segments=[{"id": 0, "start": 0.5, "end": 3.5, "text": " A rim and a ball."}]),
        )
    )

    result = _transcribe(_client(recorder))

    mapped = map_transcript_to_source_time(
        _audio_artifact(duration_ns=3_500_000_000, start_ns=10_000_000_000),
        result.transcript,  # type: ignore[attr-defined]
    )

    assert [
        (segment.evidence.source_range.start_ns, segment.evidence.source_range.end_ns) for segment in mapped.segments
    ] == [(10_500_000_000, 13_500_000_000)]


def test_transcription_lineage_records_the_speech_model_the_reply_names() -> None:
    """A gateway may route a capability alias to one specific revision, and lineage must show which.

    This is the only observation separating "we asked for `a-speech-model`" from "`a-speech-model` is
    what answered". Without it a proxy quietly serving a different build is invisible in our output,
    and the fallback below would satisfy every other test in this file on its own.
    """
    recorder = _Recorder(httpx2.Response(200, json=_transcription_reply(model="a-speech-model-20260401")))

    result = _transcribe(_client(recorder))

    assert result.model == "a-speech-model-20260401"  # type: ignore[attr-defined]


def test_transcription_lineage_falls_back_to_the_configured_model_when_the_reply_names_none() -> None:
    """The normal path on this route rather than an edge case: a verbose reply carries no `model`.

    So the alias we configured is what lineage records nearly every time, which makes it a declared
    behaviour rather than an accident of a fallback. A blank model would leave a hole exactly where the
    audit trail belongs.
    """
    assert "model" not in _transcription_reply(), "this test is vacuous if the reply names a model"
    recorder = _Recorder(httpx2.Response(200, json=_transcription_reply()))

    result = _transcribe(_client(recorder))

    assert result.model == "a-speech-model"  # type: ignore[attr-defined]


def test_a_segment_ending_past_the_artifact_is_clamped_and_the_clamp_is_reported() -> None:
    """The numbers a real gateway produced: `duration: 1.0` and a segment ending at 10.0 seconds.

    Uncorrected, that reply makes `map_transcript_to_source_time` raise — so the first real
    transcription would have failed validation with the whole mock suite green behind it. The clamp
    keeps the artifact invariant, and the warning keeps the discarded timestamp visible: a silent
    clamp trades one defect for a quieter one.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                duration=1.0,
                segments=[{"id": 0, "start": 0.0, "end": 10.0, "text": " A rim and a ball."}],
            ),
        )
    )

    result = _transcribe(_client(recorder), duration_ns=1_000_000_000)

    assert _artifact_bounds(result) == [(0, 1_000_000_000)]
    warnings = result.warnings  # type: ignore[attr-defined]
    assert len(warnings) == 1
    assert "10000000000" in warnings[0], warnings[0]
    assert "1000000000" in warnings[0], warnings[0]

    mapped = map_transcript_to_source_time(
        _audio_artifact(duration_ns=1_000_000_000),
        result.transcript,  # type: ignore[attr-defined]
    )
    assert [segment.evidence.source_range.end_ns for segment in mapped.segments] == [1_000_000_000]


def test_a_hallucinated_repeat_past_the_audio_is_dropped_and_the_real_speech_kept() -> None:
    """Whisper's repetition loop on a short file: the true words, then the same words past the end.

    **The two corrections in this module now agree.** An unplaceable segment among usable ones is
    dropped and reported, exactly as a silent one is, and only a reply with nothing usable left is
    refused. Refusing this shape in whole threw away speech the model really did transcribe, the
    opposite of what the `[BLANK_AUDIO]` case decided about the same situation. The shape is likely on
    the short files where that quirk shows up in the first place.

    The drop is not the clamp's job: clamping a segment that begins after the audio ends would move
    text to a time nothing was said at, which is worse than losing it and says so nowhere.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                duration=1.0,
                segments=[
                    {"id": 0, "start": 0.0, "end": 10.0, "text": " A rim and a ball."},
                    {"id": 1, "start": 10.0, "end": 20.0, "text": " and a ball."},
                ],
            ),
        )
    )

    result = _transcribe(_client(recorder), duration_ns=1_000_000_000)

    segments = result.transcript.segments  # type: ignore[attr-defined]
    assert [segment.text for segment in segments] == ["A rim and a ball."]
    assert _artifact_bounds(result) == [(0, 1_000_000_000)]
    warnings = result.warnings  # type: ignore[attr-defined]
    assert len(warnings) == 2, warnings
    assert "segment 0" in warnings[0] and "clamped" in warnings[0], warnings[0]
    assert "segment 1" in warnings[1] and "dropped" in warnings[1], warnings[1]

    mapped = map_transcript_to_source_time(
        _audio_artifact(duration_ns=1_000_000_000),
        result.transcript,  # type: ignore[attr-defined]
    )
    assert [segment.text for segment in mapped.segments] == ["A rim and a ball."]


def test_a_reply_whose_only_segment_begins_after_the_audio_leaves_nothing_usable() -> None:
    """Dropping the unplaceable segment is not the same as returning an empty transcript.

    When every segment describes time the artifact does not contain there is nothing left to report,
    and an empty transcript would read as a successful observation of nothing. It gets the same refusal
    an all-silent reply gets, for the same reason.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                duration=1.0,
                segments=[{"id": 0, "start": 4.0, "end": 10.0, "text": " A rim and a ball."}],
            ),
        )
    )

    with pytest.raises(InferenceFailure) as raised:
        _transcribe(_client(recorder), duration_ns=1_000_000_000)

    assert raised.value.code == "EXTERNAL_CONTRACT_INVALID"
    assert raised.value.retryable is False


def test_segments_that_run_backwards_are_refused_here_rather_than_failing_downstream() -> None:
    """A reply whose segments are out of order cannot become ordered evidence, so it stops here.

    Unrefused it returns success and then raises `TranscriptTimeMappingError` from the mapper, a bare
    `ValueError` in a module that has no idea a provider was involved. It reaches a caller as neither a
    registered code nor a translated failure. The artifact-time transcript shape carries no ordering
    validator of its own, unlike its source-time counterpart, so this boundary is the last one that can
    still name the reply as the cause.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                segments=[
                    {"id": 0, "start": 5.0, "end": 6.0, "text": " and a ball."},
                    {"id": 1, "start": 1.0, "end": 2.0, "text": " A rim"},
                ]
            ),
        )
    )

    with pytest.raises(InferenceFailure) as raised:
        _transcribe(_client(recorder), duration_ns=10_000_000_000)

    assert raised.value.code == "EXTERNAL_CONTRACT_INVALID"
    assert raised.value.retryable is False


def test_a_clamp_that_would_overlap_the_next_segment_is_refused_rather_than_reported() -> None:
    """The clamp must not manufacture the violation it exists to prevent.

    A one-second artifact with segments 0.1-10.0 and 0.4-0.9: clamping the first to the artifact's own
    end makes it swallow the second, so the ordering the result promises is broken by our own
    correction. The whole reply is refused rather than partly kept, because a reply that stacks two
    segments on top of each other does not say which of the two times is wrong. A segment past the end
    of the audio is the opposite case: there, what to discard is obvious.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                duration=1.0,
                segments=[
                    {"id": 0, "start": 0.1, "end": 10.0, "text": " A rim"},
                    {"id": 1, "start": 0.4, "end": 0.9, "text": " and a ball."},
                ],
            ),
        )
    )

    with pytest.raises(InferenceFailure) as raised:
        _transcribe(_client(recorder), duration_ns=1_000_000_000)

    assert raised.value.code == "EXTERNAL_CONTRACT_INVALID"
    assert raised.value.retryable is False


def test_audio_the_model_heard_no_speech_in_is_refused_rather_than_transcribed() -> None:
    """Whisper answers silence with the sentinel `[BLANK_AUDIO]`, which is text and not content.

    It passes an emptiness check and fails what that check is for. Returning it would put a provider
    token into our evidence; returning an empty transcript instead would read as a successful
    observation of nothing. Both are worse than a named refusal, and a retry of the same silence
    produces the same sentinel, so the refusal is not retryable.

    **The code is `NO_SPEECH_DETECTED` rather than `EXTERNAL_CONTRACT_INVALID`.** Nothing went wrong
    here: the audio was valid and the model answered. Sharing the malformed-reply code left the two
    outcomes separable only by a message `docs/using/error-codes.md` forbids a caller branching
    on, so "there was nothing to hear" now has a code of its own.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                text=" [BLANK_AUDIO]",
                duration=1.0,
                segments=[{"id": 0, "start": 0.0, "end": 1.0, "text": " [BLANK_AUDIO]"}],
            ),
        )
    )

    with pytest.raises(InferenceFailure) as raised:
        _transcribe(_client(recorder), duration_ns=1_000_000_000)

    assert raised.value.code == "NO_SPEECH_DETECTED"
    assert raised.value.retryable is False
    # The provider's own token is part of its vocabulary, so it stops here like any other.
    assert "BLANK_AUDIO" not in str(raised.value)


def test_a_reply_of_empty_text_throughout_is_no_speech_rather_than_a_broken_reply() -> None:
    """The sentinel is not the only shape silence arrives in, and both mean the same thing.

    A gateway that answers empty or whitespace-only text per segment reports the same fact as one
    that answers `[BLANK_AUDIO]`, so it must reach a caller as the same code — otherwise which code a
    silent recording produces depends on which serving implementation is behind the proxy.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                text="",
                duration=1.0,
                segments=[{"id": 0, "start": 0.0, "end": 1.0, "text": "   "}],
            ),
        )
    )

    with pytest.raises(InferenceFailure) as raised:
        _transcribe(_client(recorder), duration_ns=1_000_000_000)

    assert raised.value.code == "NO_SPEECH_DETECTED"
    assert raised.value.retryable is False


def test_a_reply_whose_segment_array_is_empty_is_no_speech_rather_than_a_broken_reply() -> None:
    """The shape a specification-following gateway returns for silence, and the one this missed.

    `verbose_json` says segments is an array; for audio with nothing in it, the array is empty. That
    was reported as `EXTERNAL_CONTRACT_INVALID` "carried no segments" — the identical code and message
    a reply *missing* the key gets, so a caller was told their reply was broken when their recording
    was silent. `[BLANK_AUDIO]` is the whisper.cpp shape of the same fact, and the registry documents
    this gateway as a proxy in front of separate model services, so leaving these apart made the code
    depend on which implementation answered.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json={"text": "", "language": "english", "duration": 1.0, "segments": []},
        )
    )

    with pytest.raises(InferenceFailure) as raised:
        _transcribe(_client(recorder), duration_ns=1_000_000_000)

    assert raised.value.code == "NO_SPEECH_DETECTED"
    assert raised.value.retryable is False


def test_silence_is_raised_carrying_the_model_and_language_the_reply_reported() -> None:
    """The reply *was* read, so what answered is known and must not be dropped on the way out.

    Silence is decided from segments the endpoint returned, which means it has already named a model
    and may already have reported a language. A failure carrying neither forces a caller assembling
    a successful empty transcript to fall back to the alias it asked for, so one deployment's stored
    rows disagree about what answered depending only on whether anybody spoke.

    The code, message and retryability are unchanged, so nothing branching on the code sees a
    subclass.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json={
                "text": "",
                "language": "english",
                "duration": 1.0,
                "segments": [],
                "model": "whisper-medium.en",
            },
        )
    )

    with pytest.raises(SilentAudio) as raised:
        _transcribe(_client(recorder), duration_ns=1_000_000_000)

    assert raised.value.code == "NO_SPEECH_DETECTED"
    assert raised.value.retryable is False
    assert raised.value.model == "whisper-medium.en"
    assert raised.value.language == "english"


def test_silence_from_a_reply_that_names_nothing_falls_back_as_lineage_does() -> None:
    """The attribution keeps the client's existing fallbacks rather than inventing values.

    A reply naming no model is attributed to the model that was asked, because a hole where the audit
    trail should be is worse than the requested name; a reply reporting no language carries null,
    because that is the fact and nothing here may synthesize one.
    """
    recorder = _Recorder(httpx2.Response(200, json={"text": "", "duration": 1.0, "segments": []}))

    with pytest.raises(SilentAudio) as raised:
        _transcribe(_client(recorder), duration_ns=1_000_000_000)

    assert raised.value.model == "a-speech-model"
    assert raised.value.language is None


def test_a_reply_with_no_segments_key_at_all_is_still_a_broken_reply() -> None:
    """The distinction the case above rests on: an empty array is an answer, a missing key is not.

    A reply that never mentions segments has not said the audio was silent — it has failed to answer
    in the shape the request asked for, which is the one thing `verbose_json` was requested to
    guarantee. Collapsing both onto one code would make the silence code unfalsifiable.
    """
    recorder = _Recorder(httpx2.Response(200, json={"text": " A rim and a ball.", "duration": 3.5}))

    with pytest.raises(InferenceFailure) as raised:
        _transcribe(_client(recorder))

    assert raised.value.code == "EXTERNAL_CONTRACT_INVALID"


def test_a_reply_whose_speech_cannot_be_placed_is_a_broken_reply_not_silence() -> None:
    """The two refusals with nothing left to return must not collapse into one code.

    Every segment describing time the audio does not contain is a reply this module cannot use — the
    model did transcribe words. Reporting that as `NO_SPEECH_DETECTED` would tell a caller their
    recording was silent when it was the reply that was wrong, and the caller's next step differs.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                duration=1.0,
                segments=[{"id": 0, "start": 4.0, "end": 10.0, "text": " A rim and a ball."}],
            ),
        )
    )

    with pytest.raises(InferenceFailure) as raised:
        _transcribe(_client(recorder), duration_ns=1_000_000_000)

    assert raised.value.code == "EXTERNAL_CONTRACT_INVALID"


def test_the_silence_marker_never_reaches_evidence_even_beside_real_speech() -> None:
    """A repeated marker, and a marker in front of words, both used to be kept verbatim.

    The exact-match drop rule matched only a segment that *is* the sentinel after stripping, so
    `[BLANK_AUDIO] [BLANK_AUDIO]` and `[BLANK_AUDIO] Thank you.` both reached published evidence with
    a provider token in them, which a calling model reads as words somebody spoke. The policy is that
    the marker is a provider token rather than speech — removed exactly as the leading space is — and
    a segment left with nothing after removal is dropped as silence. That way no segment carrying real
    speech is ever dropped, which widening the match would have risked.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                duration=4.0,
                segments=[
                    {"id": 0, "start": 0.0, "end": 1.0, "text": " [BLANK_AUDIO] [BLANK_AUDIO]"},
                    {"id": 1, "start": 1.0, "end": 2.0, "text": " [BLANK_AUDIO] Thank you."},
                    {"id": 2, "start": 2.0, "end": 3.0, "text": " A rim [BLANK_AUDIO] and a ball."},
                ],
            ),
        )
    )

    result = _transcribe(_client(recorder), duration_ns=4_000_000_000)

    segments = result.transcript.segments  # type: ignore[attr-defined]
    assert [segment.text for segment in segments] == ["Thank you.", "A rim and a ball."]
    assert all("BLANK_AUDIO" not in segment.text for segment in segments)


@pytest.mark.parametrize(
    ("marker", "described"),
    [
        ("[BLANK_AUDIO]", "the canonical spelling"),
        ("[blank_audio]", "lower case"),
        ("[Blank_Audio]", "mixed case"),
        ("[BLANK_AUDIO ]", "a trailing space inside the brackets"),
        ("[ BLANK_AUDIO ]", "spaces inside the brackets"),
    ],
)
def test_every_spelling_of_the_silence_marker_is_treated_as_silence(marker: str, described: str) -> None:
    """The marker is recognised as a pattern, because an exact string recognised only one spelling.

    `[blank_audio]` and `[BLANK_AUDIO ]` reached published evidence verbatim as speech, which a calling
    model reads as words somebody spoke. Whether a caller's silent recording is reported as silence
    must not depend on how the serving implementation happens to capitalise its own marker.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                duration=2.0,
                segments=[
                    {"id": 0, "start": 0.0, "end": 1.0, "text": f" {marker}"},
                    {"id": 1, "start": 1.0, "end": 2.0, "text": f" {marker} Thank you."},
                ],
            ),
        )
    )

    result = _transcribe(_client(recorder), duration_ns=2_000_000_000)

    segments = result.transcript.segments  # type: ignore[attr-defined]
    assert [segment.text for segment in segments] == ["Thank you."], described


@pytest.mark.parametrize(
    ("invisible", "named"),
    [
        ("\u200b", "zero-width space"),
        ("­", "soft hyphen"),
        ("‍", "zero-width joiner"),
        ("﻿", "byte-order mark"),
    ],
)
def test_a_segment_of_only_invisible_characters_is_not_speech(invisible: str, named: str) -> None:
    """The emptiness test has to mean "nothing a reader could see", not "nothing str.split finds".

    `" [BLANK_AUDIO]\u200b"` returned success with one segment whose text was a single zero-width
    space, occupying the full second the provider had marked as silence. The removal path manufactured
    it: the marker went, and what was left passed an emptiness check built on whitespace alone. So the
    provider said "silence" and we published a claim of one second of speech nobody can read.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                duration=2.0,
                segments=[
                    {"id": 0, "start": 0.0, "end": 1.0, "text": f" [BLANK_AUDIO]{invisible}"},
                    {"id": 1, "start": 1.0, "end": 2.0, "text": " A rim and a ball."},
                ],
            ),
        )
    )

    result = _transcribe(_client(recorder), duration_ns=2_000_000_000)

    segments = result.transcript.segments  # type: ignore[attr-defined]
    assert [segment.text for segment in segments] == ["A rim and a ball."], named
    assert _artifact_bounds(result) == [(1_000_000_000, 2_000_000_000)]


def test_invisible_characters_among_silence_do_not_flip_the_reply_into_a_transcript() -> None:
    """The worst form of the defect above, because it changes the whole reply's outcome.

    `_reports_silence_throughout` asks the same helper whether each segment holds speech, so one
    segment of invisible characters among otherwise silent ones turned `NO_SPEECH_DETECTED` into a
    successful transcript of an unreadable utterance.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                duration=2.0,
                segments=[
                    {"id": 0, "start": 0.0, "end": 1.0, "text": " [BLANK_AUDIO]"},
                    {"id": 1, "start": 1.0, "end": 2.0, "text": " [BLANK_AUDIO]\u200b"},
                ],
            ),
        )
    )

    with pytest.raises(InferenceFailure) as raised:
        _transcribe(_client(recorder), duration_ns=2_000_000_000)

    assert raised.value.code == "NO_SPEECH_DETECTED"


def test_a_reply_of_nothing_but_repeated_silence_markers_is_no_speech() -> None:
    """The repeated form is silence as much as the single one, and must report it as such."""
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                duration=1.0,
                segments=[{"id": 0, "start": 0.0, "end": 1.0, "text": " [BLANK_AUDIO] [BLANK_AUDIO]"}],
            ),
        )
    )

    with pytest.raises(InferenceFailure) as raised:
        _transcribe(_client(recorder), duration_ns=1_000_000_000)

    assert raised.value.code == "NO_SPEECH_DETECTED"


def test_one_silent_segment_among_speech_is_dropped_and_reported() -> None:
    """Refusing the whole reply here would discard speech the model did transcribe.

    So the sentinel segment goes, the words stay, and the drop is reported rather than inferred from
    a gap in the timeline.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                segments=[
                    {"id": 0, "start": 0.0, "end": 1.5, "text": " [BLANK_AUDIO]"},
                    {"id": 1, "start": 1.5, "end": 3.5, "text": " A rim and a ball."},
                ]
            ),
        )
    )

    result = _transcribe(_client(recorder))

    segments = result.transcript.segments  # type: ignore[attr-defined]
    assert [segment.text for segment in segments] == ["A rim and a ball."]
    assert _artifact_bounds(result) == [(1_500_000_000, 3_500_000_000)]
    warnings = result.warnings  # type: ignore[attr-defined]
    assert len(warnings) == 1
    assert "segment 0" in warnings[0], warnings[0]


@pytest.mark.parametrize(
    ("status", "expected_code", "message_fragment"),
    [
        (429, "EXTERNAL_RATE_LIMITED", "rate-limited"),
        (500, "EXTERNAL_UNAVAILABLE", "server error"),
        (403, "MODEL_POLICY_DENIED", "refused"),
        (400, "EXTERNAL_CONTRACT_INVALID", "status 400"),
    ],
)
def test_a_failed_transcription_translates_like_every_other_call(
    status: int, expected_code: str, message_fragment: str
) -> None:
    """Request construction differs per route. Failure translation must not.

    A route that sent its body its own way and then read its own failures would grow a second failure
    vocabulary, which is the thing one client behind one boundary exists to prevent.

    The message fragment is asserted because the code alone cannot tell the two sources of
    `EXTERNAL_CONTRACT_INVALID` apart: an error body reaching the reply reader produces the same code
    from a completely unchecked status. The fragment is our own wording, never the provider's.
    """
    recorder = _Recorder(httpx2.Response(status, json={"error": {"message": "provider detail"}}))

    with pytest.raises(InferenceFailure) as raised:
        _transcribe(_client(recorder))

    assert raised.value.code == expected_code
    assert message_fragment in str(raised.value)
    assert "provider detail" not in str(raised.value)


@pytest.mark.parametrize(
    "segment",
    [
        {"start": 0.0, "end": 1.0},
        {"start": 0.0, "end": 1.0, "text": 12},
        {"start": "0.0", "end": 1.0, "text": " a word"},
        {"end": 1.0, "text": " a word"},
        {"start": -0.5, "end": 1.0, "text": " a word"},
        {"start": 0.9, "end": 0.4, "text": " a word"},
        # Finite, so a `math.isfinite` guard passes it, and large enough that multiplying by a
        # billion overflows to infinity — where `round` raises `OverflowError`, which is not a
        # `ValueError` and so escapes every translation this module does.
        {"start": 0.0, "end": 1e308, "text": " a word"},
        {"start": 1e300, "end": 1e300, "text": " a word"},
        # A JSON integer past the float range reaches the same place by the other door: `isfinite`
        # itself raises `OverflowError` on an integer it cannot convert.
        {"start": 0, "end": 10**400, "text": " a word"},
    ],
)
def test_a_malformed_segment_leaves_here_as_a_registered_code(segment: dict[str, object]) -> None:
    """A provider's malformed segment must not surface as a contract validation error.

    `InferenceFailure` is not a `ValueError`, so this passes only if the client translated the
    outcome rather than letting a model's own validation escape past this boundary. `OverflowError`
    is not one either, which is why the two enormous-but-finite timestamps are in this list.
    """
    recorder = _Recorder(httpx2.Response(200, json=_transcription_reply(segments=[segment])))

    with pytest.raises(InferenceFailure) as raised:
        _transcribe(_client(recorder), duration_ns=3_500_000_000)

    assert raised.value.code == "EXTERNAL_CONTRACT_INVALID"
    assert raised.value.retryable is False


@pytest.mark.security
def test_a_reply_with_more_segments_than_a_transcript_can_carry_is_refused_here() -> None:
    """A provider-driven list is what carries a result past the frozen 1 MiB response ceiling.

    Whisper's repetition loop — the measured quirk `_clamped_end_ns` exists for — is how a real reply
    reaches thousands of segments, and the transcript bound is the only thing enforcing that ceiling:
    nothing between here and a caller measures a response's size. Unrefused, the reply arrives whole,
    and the bound alone would surface as a bare pydantic `ValidationError` from inside this module,
    which is a `ValueError` no caller of ours is told to expect.
    """
    over_the_bound = MAX_TRANSCRIPT_SEGMENTS + 1
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                segments=[
                    {
                        "id": index,
                        "start": index * 0.002,
                        "end": index * 0.002 + 0.001,
                        "text": " a word",
                    }
                    for index in range(over_the_bound)
                ]
            ),
        )
    )

    with pytest.raises(InferenceFailure) as raised:
        _transcribe(_client(recorder), duration_ns=over_the_bound * 2_000_000)

    assert raised.value.code == "EXTERNAL_CONTRACT_INVALID"
    assert raised.value.retryable is False
    assert str(MAX_TRANSCRIPT_SEGMENTS) in str(raised.value)


def test_a_reply_at_the_segment_bound_is_still_transcribed() -> None:
    """The bound refuses past itself and nothing at it, which is the half a refusal test cannot show."""
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                segments=[
                    {
                        "id": index,
                        "start": index * 0.002,
                        "end": index * 0.002 + 0.001,
                        "text": " a word",
                    }
                    for index in range(MAX_TRANSCRIPT_SEGMENTS)
                ]
            ),
        )
    )

    result = _transcribe(_client(recorder), duration_ns=MAX_TRANSCRIPT_SEGMENTS * 2_000_000)

    segments = result.transcript.segments  # type: ignore[attr-defined]
    assert len(segments) == MAX_TRANSCRIPT_SEGMENTS


@pytest.mark.security
def test_a_reply_whose_segment_text_is_too_long_leaves_here_as_a_registered_code() -> None:
    """One segment can carry a result past the response ceiling on its own.

    The contract bounds a segment's text in UTF-8 bytes, and reaching the model with more raises a
    bare pydantic `ValidationError` from inside this module — a `ValueError` no caller of ours is told
    to expect. The wording must not blame the segment's *time* range either, which is what the one
    `except ValueError` on this path used to say about every model refusal.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                segments=[{"id": 0, "start": 0.0, "end": 1.0, "text": " " + "x" * (MAX_SEGMENT_TEXT_BYTES + 1)}]
            ),
        )
    )

    with pytest.raises(InferenceFailure) as raised:
        _transcribe(_client(recorder), duration_ns=3_500_000_000)

    assert raised.value.code == "EXTERNAL_CONTRACT_INVALID"
    assert raised.value.retryable is False
    assert "time range" not in str(raised.value)


@pytest.mark.security
def test_a_reply_whose_segments_together_outgrow_one_response_leaves_here_as_a_code() -> None:
    """The bound the ceiling actually needs: every segment legal, the transcript still too large.

    1024 segments of 1000 characters were accepted whole and serialized to 1.19 MiB, past a frozen
    ceiling that nothing between this module and a caller measures. Each of those segments is inside
    the per-segment bound, so only the aggregate refuses this reply — and it must refuse it as a
    translated code rather than as the contract's own `ValueError`.
    """
    per_segment = MAX_SEGMENT_TEXT_BYTES
    count = MAX_TRANSCRIPT_TEXT_BYTES // per_segment + 1
    assert count <= MAX_TRANSCRIPT_SEGMENTS, "this reply must be refused for its text, not its count"
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                segments=[
                    {
                        "id": index,
                        "start": index * 0.002,
                        "end": index * 0.002 + 0.001,
                        "text": " " + "x" * per_segment,
                    }
                    for index in range(count)
                ]
            ),
        )
    )

    with pytest.raises(InferenceFailure) as raised:
        _transcribe(_client(recorder), duration_ns=count * 2_000_000)

    assert raised.value.code == "EXTERNAL_CONTRACT_INVALID"
    assert raised.value.retryable is False


@pytest.mark.security
def test_a_reply_carrying_inline_media_in_a_segment_leaves_here_as_a_registered_code() -> None:
    """Media never travels inside a result, and a provider's text is a way in.

    The contract refuses it; this module is what turns that refusal into a code a caller was told to
    expect rather than a `ValueError` from two modules away. The message must not name the segment's
    time range, which is what the one `except ValueError` on this path said about every model refusal.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(
                segments=[
                    {
                        "id": 0,
                        "start": 0.0,
                        "end": 1.0,
                        "text": " data:image/png;base64,AAAA",
                    }
                ]
            ),
        )
    )

    with pytest.raises(InferenceFailure) as raised:
        _transcribe(_client(recorder), duration_ns=3_500_000_000)

    assert raised.value.code == "EXTERNAL_CONTRACT_INVALID"
    assert raised.value.retryable is False
    assert "time range" not in str(raised.value)


def test_a_transcription_timeout_is_our_deadline_not_the_endpoint_failing() -> None:
    def stall(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("timed out", request=request)

    client = HttpInferenceClient(_endpoint(), transport=httpx2.MockTransport(stall))

    with pytest.raises(InferenceFailure) as raised:
        _transcribe(client)

    assert raised.value.code == "DEADLINE_EXCEEDED"


def test_a_non_positive_artifact_duration_is_our_wiring_error_not_a_provider_failure() -> None:
    """`duration_ns` is a number we measured, so a bad one is our defect and must read as ours.

    Unchecked, a zero duration makes every well-formed reply fail the clamp, so the entire route
    reports `EXTERNAL_CONTRACT_INVALID`. That blames the provider for our own wiring, and does it after
    the audio was already sent. `InferenceFailure` is not a `ValueError`, so this passes only while the
    two stay distinguishable.
    """
    recorder = _Recorder(httpx2.Response(200, json=_transcription_reply()))

    with pytest.raises(ValueError) as raised:
        _transcribe(_client(recorder), duration_ns=0)

    assert not isinstance(raised.value, InferenceFailure)
    assert not recorder.requests, "the audio was sent before its own duration was checked"


def test_a_blank_artifact_id_is_our_wiring_error_not_a_provider_failure() -> None:
    """`artifact_id` is ours to supply, so an empty one must not be reported against the endpoint.

    `ArtifactTranscriptEvidence` requires a non-empty id, and that failure surfaces from inside the
    segment construction this module wraps — so unchecked, a well-formed reply is refused as
    `EXTERNAL_CONTRACT_INVALID` naming *the segment's time range*, which was fine. Wrong twice: it
    blames the endpoint for our own wiring, and after the audio was already sent.
    """
    recorder = _Recorder(httpx2.Response(200, json=_transcription_reply()))

    with pytest.raises(ValueError) as raised:
        _transcribe(_client(recorder), artifact_id="")

    assert not isinstance(raised.value, InferenceFailure)
    assert not recorder.requests, "the audio was sent before our own artifact id was checked"


def test_an_artifact_duration_beyond_signed_nanoseconds_is_refused_before_anything_is_sent() -> None:
    """The clamp is only as safe as the bound it clamps to.

    An unbounded duration becomes the clamp target, so a reply timestamp of 1e30 seconds leaves here as
    a time above `MAX_TIME_NS`. That makes the signed-nanosecond ceiling every contract downstream
    relies on the caller's to keep, discovered two modules away as a bare mapping error.
    """
    recorder = _Recorder(
        httpx2.Response(
            200,
            json=_transcription_reply(segments=[{"id": 0, "start": 0.0, "end": 1e30, "text": " A rim"}]),
        )
    )

    with pytest.raises(ValueError) as raised:
        _transcribe(_client(recorder), duration_ns=MAX_TIME_NS + 1)

    assert not isinstance(raised.value, InferenceFailure)
    assert not recorder.requests


def test_transcribing_without_a_configured_speech_model_never_reaches_the_gateway() -> None:
    """Reaching here unconfigured is our own wiring defect, not a caller's or an endpoint's failure.

    A tool is registered only when the capability it needs is configured, so this raises rather than
    posting the string `None` as a model name and letting the gateway answer for us.
    """
    recorder = _Recorder(httpx2.Response(200, json=_transcription_reply()))

    with pytest.raises(ValueError):
        _transcribe(_client(recorder, _endpoint(transcribe_model=None)))

    assert not recorder.requests
