# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What the server lets through its tool boundary: arguments in, error text out.

A stand-in store records every call, so a refused argument is shown not to have reached it.
"""

import json
import logging

import pytest
from fastmcp import Client
from starlette.requests import Request

from curation import server
from tests.fakes import MEDIA_TOOLS, FakeMedia

pytestmark = pytest.mark.security

START = {
    "source_uri": "workspace://inputs/clip.mp4",
    "source_sha256": "a" * 64,
    "classification": "internal",
    "plan": "frames-captioned",
}
LEAK = "connection to server at db.internal (10.1.2.3), port 5432 failed: password=hunter2"


class RecordingStore:
    def __init__(self, error: Exception | None = None):
        self.calls: list[tuple[str, object]] = []
        self.error = error

    async def create(self, **kwargs):
        self.calls.append(("create", kwargs))
        if self.error:
            raise self.error
        return {"job_id": "cur_1", "status": "queued", "plan_hash": kwargs["plan_hash"]}, False

    async def get(self, job_id):
        self.calls.append(("get", job_id))
        if self.error:
            raise self.error

    async def cancel(self, job_id):
        self.calls.append(("cancel", job_id))
        if self.error:
            raise self.error


class IdleWorker:
    def wake(self):
        pass


@pytest.fixture
def store(monkeypatch):
    recording = RecordingStore()
    monkeypatch.setattr(server, "store", recording)
    monkeypatch.setattr(server, "worker", IdleWorker())
    return recording


async def _call(name: str, arguments: dict):
    async with Client(server.mcp) as client:
        return await client.call_tool(name, arguments, raise_on_error=False)


def _text(result) -> str:
    return result.content[0].text


@pytest.mark.parametrize(
    "uri",
    [
        "workspace://inputs//etc/hostname",
        "workspace://inputs/a//b.mp4",
        "workspace://inputs/../x.mp4",
        "workspace://inputs/a/./b.mp4",
        "workspace://inputs/a/../../b.mp4",
        "workspace://inputs/%2e%2e/x.mp4",
        "workspace://inputs/a%2F%2Fb.mp4",
        "workspace://inputs/a%2f..%2fb.mp4",
        "workspace://inputs/clip.mp4/",
        "workspace://inputs/a\x00b.mp4",
        "workspace://inputs/a%00b.mp4",
        "workspace://inputs/a\nb.mp4",
        "workspace://inputs/a%0Ab.mp4",
        "workspace://inputs/a\x7fb.mp4",
        "workspace://inputs/a\\b.mp4",
        "workspace://inputs/a%5Cb.mp4",
        "workspace://inputs/clip.mp4?x=1",
        "workspace://inputs/clip.mp4#frag",
        "workspace://inputs/clip.mp4?",
        "workspace://inputs/clip.mp4#",
        "workspace://inputs/clip.mp4?#",
        "workspace://inputs/a%2fb.mp4",
        "workspace://inputs/clip%ff.mp4",
        "workspace://inputs/" + "a" * 2048,
    ],
)
async def test_a_source_that_is_not_a_plain_relative_name_never_reaches_the_store(store, uri):
    result = await _call("start_curation", {**START, "source_uri": uri})
    assert result.is_error
    assert store.calls == []


@pytest.mark.parametrize(
    "uri", ["workspace://inputs/clip.mp4", "workspace://inputs/shows/a.mp4", "workspace://inputs/my%20clip.mp4"]
)
async def test_a_plain_relative_source_is_forwarded(store, uri):
    result = await _call("start_curation", {**START, "source_uri": uri})
    assert not result.is_error
    assert store.calls[0][1]["source_uri"] == uri


@pytest.mark.parametrize("tool", ["get_curation_job", "cancel_curation_job"])
@pytest.mark.parametrize("job_id", ["cur_\x00", "cur_\n1", "cur_\x1f", "\x7fcur", "cur_\x00x"])
async def test_a_job_id_with_a_control_character_never_reaches_the_store(store, tool, job_id):
    result = await _call(tool, {"job_id": job_id})
    assert result.is_error
    assert store.calls == []


async def test_a_plain_job_id_still_reaches_the_store(store):
    await _call("get_curation_job", {"job_id": "cur_" + "0" * 32})
    assert store.calls == [("get", "cur_" + "0" * 32)]


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("start_curation", START),
        ("get_curation_job", {"job_id": "cur_1"}),
        ("cancel_curation_job", {"job_id": "cur_1"}),
    ],
)
async def test_a_store_failure_is_masked_and_logged(store, caplog, tool, arguments):
    store.error = RuntimeError(LEAK)
    with caplog.at_level(logging.ERROR):
        result = await _call(tool, arguments)
    assert result.is_error
    for secret in ("hunter2", "db.internal", "10.1.2.3", "RuntimeError"):
        assert secret not in _text(result)
    assert "hunter2" in caplog.text


async def test_a_refusal_made_on_purpose_keeps_its_message(store):
    result = await _call("start_curation", {**START, "plan": "everything"})
    assert "unknown preset" in _text(result)
    assert "frames-captioned" in _text(result)
    result = await _call("get_curation_job", {"job_id": "cur_1"})
    assert "no curation job 'cur_1'" in _text(result)


class _Pool:
    def connection(self, **_kwargs):
        raise OSError(LEAK)


async def test_health_reports_no_database_detail(monkeypatch, caplog):
    monkeypatch.setattr(server, "pool", _Pool())
    request = Request({"type": "http", "method": "GET", "path": "/health", "headers": []})
    with caplog.at_level(logging.WARNING):
        response = await server.health_check(request)
    assert response.status_code == 503
    assert json.loads(bytes(response.body)) == {"status": "unhealthy", "reason": "database unreachable"}
    assert "hunter2" in caplog.text


async def test_an_argument_failure_names_the_field_and_echoes_nothing(store):
    secret = "x" * 80 + "SECRET-VALUE"
    result = await _call("get_curation_job", {"job_id": secret})
    text = _text(result)
    assert result.is_error
    assert "job_id" in text
    for leaked in ("SECRET-VALUE", "input_value", "pydantic.dev", "validation error"):
        assert leaked not in text
    result = await _call("start_curation", {**START, "source_sha256": "SECRET-VALUE"})
    assert "source_sha256" in _text(result)
    assert "SECRET-VALUE" not in _text(result)
    result = await _call("start_curation", {**START, "plan": "SECRET-PRESET"})
    assert result.is_error
    assert "SECRET-PRESET" not in _text(result)
    result = await _call("start_curation", {**START, "plan": "x" * 200})
    assert result.is_error
    assert "xxx" not in _text(result)


@pytest.mark.parametrize(
    "plan",
    [
        {"frames": {}, "caption": {"prompt_profile": "ok\x00bad"}},
        {"frames": {}, "detect": {"detection_profile_id": "ok\x00bad"}},
        {"transcript": {"language": "en\x00us"}},
        {"frames": {}, "caption": {"prompt_profile": "a" * 200}},
        {"frames": {}, "detect": {"detection_profile_id": "a" * 200}},
        {"transcript": {"language": "a" * 64}},
    ],
)
async def test_plan_string_fields_refuse_control_characters_and_oversized_values(store, plan):
    result = await _call("start_curation", {**START, "plan": plan})
    assert result.is_error
    assert store.calls == []


async def test_root_plan_validation_error_has_no_leading_colon(store):
    result = await _call("start_curation", {**START, "plan": {}})
    assert result.is_error
    assert ": :" not in _text(result)
    assert "start_curation: :" not in _text(result)


async def test_models_named_beside_a_preset_are_stored_in_its_plan(store):
    result = await _call(
        "start_curation",
        {
            **START,
            "plan": "full",
            "vision_model": "florence2-base",
            "speech_model": "whisper-small",
            "embedding_model": "BAAI/bge-m3",
        },
    )

    assert not result.is_error
    ((kind, created),) = store.calls
    assert kind == "create"
    assert created["plan"]["caption"]["model_profile"] == "florence2-base"
    assert created["plan"]["transcript"]["model_profile"] == "whisper-small"
    assert created["plan"]["embedding_model"] == "BAAI/bge-m3"
    assert created["plan_hash"] != server.plans.resolve("full").digest()


async def test_a_model_for_a_step_the_preset_does_not_run_is_left_out_of_its_plan(store):
    expected = server.plans.with_models(server.plans.resolve("transcript"), speech_model="whisper-small")
    result = await _call(
        "start_curation",
        {**START, "plan": "transcript", "vision_model": "florence2-base", "speech_model": "whisper-small"},
    )

    assert not result.is_error
    ((kind, created),) = store.calls
    assert kind == "create"
    assert created["plan"]["caption"] is None
    assert created["plan"]["transcript"]["model_profile"] == "whisper-small"
    assert created["plan_hash"] == expected.digest()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (
            {"plan": {"frames": {}, "caption": {"model_profile": "florence2-base"}}, "vision_model": "other"},
            "name different models",
        ),
        ({"vision_model": "Florence2"}, "vision_model"),
        ({"plan": "transcript", "vision_model": "Florence2"}, "vision_model"),
        ({"speech_model": "x" * 65}, "speech_model"),
        ({"embedding_model": "a\x00b"}, "embedding_model"),
        ({"embedding_model": "a" * 257}, "embedding_model"),
    ],
)
async def test_a_model_choice_that_cannot_run_is_refused_before_any_job_exists(store, change, reason):
    result = await _call("start_curation", {**START, **change})

    assert result.is_error
    assert reason in _text(result)
    assert "validation error for" not in _text(result)
    assert store.calls == []


async def test_start_curation_says_at_once_that_object_detection_is_unavailable(store, monkeypatch):
    monkeypatch.setattr(server, "media", FakeMedia(offered=MEDIA_TOOLS - {"detect_objects"}))
    result = await _call("start_curation", {**START, "plan": "full"})
    assert result.structured_content is not None
    warnings = result.structured_content["warnings"]
    assert len(warnings) == 1 and "object detection is unavailable" in warnings[0]
    assert store.calls[0][1]["plan"]["detect"] is not None, "the job keeps the plan asked for and fits it when it runs"


async def test_start_curation_refuses_a_plan_with_nothing_to_run_without_detect_objects(store, monkeypatch):
    monkeypatch.setattr(server, "media", FakeMedia(offered=MEDIA_TOOLS - {"detect_objects"}))
    result = await _call("start_curation", {**START, "plan": {"frames": {}, "detect": {}}})
    assert result.is_error and "cannot run without it" in _text(result)
    assert store.calls == []


async def test_start_curation_warns_of_nothing_when_every_tool_is_offered(store):
    result = await _call("start_curation", {**START, "plan": "full"})
    assert result.structured_content is not None
    assert not result.structured_content["warnings"]
