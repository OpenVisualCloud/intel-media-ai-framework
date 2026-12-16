# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The startup measurement that gives each hosted model's first real call a measured deadline."""

import json

import anyio
import httpx2
import pytest
from mcp.client import Client

from media_mcp.artifacts.workspace import WorkspaceArtifactStore
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.inference.client import HttpInferenceClient
from media_mcp.inference.endpoint import HostedModel, InferenceEndpoint
from media_mcp.inference.prompts import DENSE_CAPTION_TEXT, FLORENCE_DENSE_CAPTION_TASK
from media_mcp.inference.speed import Observation, SpeedBook, speed_key
from media_mcp.inference.warmup import WARMUP_AUDIO_SECONDS, synthetic_jpeg, warm_up_speech, warm_up_vision
from media_mcp.mcp.server import InferenceDependencies, create_server
from media_mcp.pipelines.caption_image import CaptionDependencies
from media_mcp.pipelines.transcribe_audio import TranscriptionDependencies
from media_mcp.sources.workspace import WorkspaceSourceResolver

FLORENCE = "microsoft/Florence-2-base"
CHAT_VL = "Qwen/Qwen3-VL-30B-A3B-Instruct"


def _endpoint() -> InferenceEndpoint:
    return InferenceEndpoint(
        base_url="https://gateway.invalid/v1",
        api_key=None,
        vision_model=FLORENCE,
        transcribe_model="openai/whisper-small",
        vision_profiles=(HostedModel("florence2-base", FLORENCE), HostedModel("qwen3-vl", CHAT_VL)),
    )


class _Recorder:
    def __init__(self, response: httpx2.Response) -> None:
        self.response = response
        self.requests: list[httpx2.Request] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.response

    def open_client(self, endpoint: InferenceEndpoint) -> HttpInferenceClient:
        return HttpInferenceClient(endpoint, transport=httpx2.MockTransport(self.handle))

    def bodies(self) -> list[dict]:
        return [json.loads(request.content) for request in self.requests]


class _Sequence(_Recorder):
    """Answers with each response in turn, then keeps answering with the last."""

    def __init__(self, *responses: httpx2.Response) -> None:
        super().__init__(responses[-1])
        self.pending = list(responses)

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.pending.pop(0) if len(self.pending) > 1 else self.pending[0]


def _silent_reply() -> httpx2.Response:
    return httpx2.Response(200, json={"text": "", "language": "english", "segments": []})


def _caption_reply() -> httpx2.Response:
    return httpx2.Response(200, json={"model": FLORENCE, "choices": [{"message": {"content": "Noise."}}]})


def _concurrency(name: str) -> int:
    return 3 if name == "florence2-base" else 1


@pytest.mark.anyio
async def test_each_vision_model_is_timed_with_as_many_different_images_as_it_takes_at_once() -> None:
    recorder = _Recorder(_caption_reply())
    book = SpeedBook()

    await warm_up_vision(_endpoint(), book, _concurrency, recorder.open_client)

    sent = recorder.bodies()
    assert [body["model"] for body in sent].count(FLORENCE) == 3
    assert [body["model"] for body in sent].count(CHAT_VL) == 1
    images = {body["messages"][0]["content"][1]["image_url"]["url"] for body in sent if body["model"] == FLORENCE}
    assert len(images) == 3, "identical images could be answered once without running the model"
    prompts = {body["model"]: body["messages"][0]["content"][0]["text"] for body in sent}
    assert prompts == {FLORENCE: FLORENCE_DENSE_CAPTION_TASK, CHAT_VL: DENSE_CAPTION_TEXT}
    for model, concurrency in ((FLORENCE, 3), (CHAT_VL, 1)):
        known = book.estimate(speed_key("caption_image", model, concurrency=concurrency))
        assert known is not None and known.observations == 1


@pytest.mark.anyio
async def test_a_model_already_measured_is_not_measured_again() -> None:
    recorder = _Recorder(_caption_reply())
    book = SpeedBook()
    book.record(speed_key("caption_image", FLORENCE, concurrency=3), Observation(3, 2.0))

    await warm_up_vision(_endpoint(), book, _concurrency, recorder.open_client)

    assert {body["model"] for body in recorder.bodies()} == {CHAT_VL}


@pytest.mark.anyio
async def test_a_model_that_does_not_answer_is_reported_and_never_fails_startup(capsys) -> None:
    recorder = _Recorder(httpx2.Response(503, json={"error": "down"}))
    book = SpeedBook()

    # No patience: a model still down when it runs out is reported, never raised.
    await warm_up_vision(_endpoint(), book, _concurrency, recorder.open_client, patience_seconds=0)

    assert book.estimate(speed_key("caption_image", FLORENCE, concurrency=3)) is None
    assert "warm-up of florence2-base (microsoft/Florence-2-base) did not finish: EXTERNAL_UNAVAILABLE" in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize("not_ready", [503, 429])
@pytest.mark.anyio
async def test_a_model_not_up_yet_is_asked_again_until_it_answers(capsys, not_ready: int) -> None:
    """The server usually starts before its models finish downloading; giving up at once measured nothing."""
    down = httpx2.Response(not_ready, json={"error": "loading"})
    recorder = _Sequence(down, down, _caption_reply())
    book = SpeedBook()
    endpoint = InferenceEndpoint(
        base_url="https://gateway.invalid/v1", api_key=None, vision_model=FLORENCE, transcribe_model=None
    )

    await warm_up_vision(endpoint, book, lambda _: 1, recorder.open_client, retry_seconds=0.01)

    assert len(recorder.requests) == 3
    known = book.estimate(speed_key("caption_image", FLORENCE, concurrency=1))
    assert known is not None and known.observations == 1, "only the attempt that answered is a measurement"
    err = capsys.readouterr().err
    assert err.count("is waiting for it") == 1 and "did not finish" not in err


@pytest.mark.anyio
async def test_a_refusal_that_will_not_change_is_reported_without_asking_again(capsys) -> None:
    recorder = _Recorder(httpx2.Response(401, json={"error": "no"}))
    book = SpeedBook()
    endpoint = InferenceEndpoint(
        base_url="https://gateway.invalid/v1", api_key=None, vision_model=FLORENCE, transcribe_model=None
    )

    await warm_up_vision(endpoint, book, lambda _: 1, recorder.open_client, retry_seconds=0.01)

    assert len(recorder.requests) == 1
    assert "did not finish: MODEL_POLICY_DENIED" in capsys.readouterr().err


@pytest.mark.anyio
async def test_a_speech_model_not_up_yet_is_waited_for_too() -> None:
    recorder = _Sequence(httpx2.Response(502, json={"error": "loading"}), _silent_reply())
    book = SpeedBook()

    await warm_up_speech(_endpoint(), book, recorder.open_client, retry_seconds=0.01)

    assert len(recorder.requests) == 2
    known = book.estimate(speed_key("transcribe_audio", "openai/whisper-small"))
    assert known is not None and known.observations == 1


@pytest.mark.anyio
async def test_hearing_no_speech_in_the_noise_still_times_the_speech_model() -> None:
    recorder = _Recorder(_silent_reply())
    book = SpeedBook()

    await warm_up_speech(_endpoint(), book, recorder.open_client)

    assert len(recorder.requests) == 1
    known = book.estimate(speed_key("transcribe_audio", "openai/whisper-small"))
    assert known is not None and known.observations == 1
    assert b'name="model"\r\n\r\nopenai/whisper-small' in recorder.requests[0].content
    assert WARMUP_AUDIO_SECONDS == 10


@pytest.mark.anyio
async def test_a_server_asked_to_warm_up_measures_its_models_without_being_called(tmp_path) -> None:
    recorder = _Recorder(_caption_reply())
    caption = CaptionDependencies(endpoint=_endpoint(), open_client=recorder.open_client)
    (tmp_path / "workspace").mkdir()
    server = create_server(
        execution_context=LocalExecutionContextProvider().provision(
            VerifiedIdentity(principal_id="developer", tenant_id="local"), tmp_path / "workspace"
        ),
        source_resolver=WorkspaceSourceResolver(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        inference=InferenceDependencies(caption=caption, warm_up=True),
    )

    async with Client(server):
        with anyio.fail_after(10):
            while len(recorder.requests) < 2:
                await anyio.sleep(0.01)

    assert caption.speed.estimate(speed_key("caption_image", CHAT_VL, concurrency=1)) is not None


@pytest.mark.anyio
async def test_a_vision_model_still_down_does_not_hold_back_the_speech_measurement(tmp_path) -> None:
    """Vision and speech are separate servers: one still loading must not keep the other unmeasured."""
    vision = _Recorder(httpx2.Response(503, json={"error": "loading"}))
    speech = _Recorder(_silent_reply())
    caption = CaptionDependencies(endpoint=_endpoint(), open_client=vision.open_client)
    transcription = TranscriptionDependencies(endpoint=_endpoint(), open_client=speech.open_client)
    (tmp_path / "workspace").mkdir()
    server = create_server(
        execution_context=LocalExecutionContextProvider().provision(
            VerifiedIdentity(principal_id="developer", tenant_id="local"), tmp_path / "workspace"
        ),
        source_resolver=WorkspaceSourceResolver(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        inference=InferenceDependencies(caption=caption, transcription=transcription, warm_up=True),
    )

    async with Client(server):
        with anyio.fail_after(10):
            while transcription.speed.estimate(speed_key("transcribe_audio", "openai/whisper-small")) is None:
                await anyio.sleep(0.01)

    assert vision.requests, "the vision model was asked, and is still being waited for"


def test_the_synthetic_image_is_a_real_jpeg_and_differs_per_seed() -> None:
    assert synthetic_jpeg(0).startswith(b"\xff\xd8")
    assert synthetic_jpeg(0) != synthetic_jpeg(1)
