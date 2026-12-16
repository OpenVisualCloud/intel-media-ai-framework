# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import asyncio
import io
import json
import logging
import os
from pathlib import Path

import pytest

from curation import calllog, config
from curation import plan as plans
from curation.pipeline import CurationPipeline, SourceRequest
from curation.upstream import call_media, call_once
from tests.fakes import SOURCE_SHA256, SOURCE_URI, FakeMedia, FakeSearch, MemoryJob, media_error

FIXTURE = Path(__file__).parents[1] / "fixtures" / "calllog_sample.jsonl"
FIELDS = {
    "event", "job", "unit", "stage", "tool", "attempt", "t_start", "t_end", "status", "error_code",
    "retryable", "elapsed_ns", "args_n", "result_n", "queued_ns",
}  # fmt: skip
OK = {"status": "ok", "data": {"frames": [1, 2, 3]}, "metrics": {"elapsed_ns": 7}}


class Scripted:
    def __init__(self, *payloads: dict):
        self._payloads = list(payloads)

    async def call(self, tool: str, arguments: dict, timeout_s: float) -> dict:
        await asyncio.sleep(0)
        return self._payloads.pop(0)


@pytest.fixture(name="lines")
def _lines():
    stream = io.StringIO()
    calllog.enable(stream)
    yield lambda: [json.loads(line) for line in stream.getvalue().splitlines()]
    calllog.disable()


def test_the_log_is_off_by_default_and_writes_nothing():
    assert config.CALL_LOG is False
    assert not calllog.enabled()
    assert not logging.getLogger(calllog.LOGGER_NAME).handlers


async def test_a_disabled_log_emits_nothing(capsys):
    await call_once(Scripted(OK), "sample_frames", {}, 1)
    assert capsys.readouterr().err == ""


async def test_a_line_has_exactly_the_documented_fields(lines):
    with calllog.scope("job-1", "frames:0000", "sample"):
        await call_once(Scripted(OK), "sample_frames", {"images": ["a", "b"], "n": 3}, 1)
    (line,) = lines()
    assert set(line) == FIELDS
    assert line["event"] == "upstream_call"
    assert (line["job"], line["unit"], line["stage"]) == ("job-1", "frames:0000", "sample")
    assert (line["tool"], line["attempt"], line["status"]) == ("sample_frames", 0, "ok")
    assert 0 < line["t_start"] <= line["t_end"]
    assert line["elapsed_ns"] == 7
    assert line["args_n"] == {"images": 2}
    assert line["result_n"] == {"frames": 3}
    assert line["error_code"] is None and line["retryable"] is None
    assert line["queued_ns"] == 0  # no curation-side gate on this branch: nothing waits before t_start


async def test_queued_ns_is_the_wait_between_asking_for_an_attempt_and_sending_it(lines):
    calllog.record_call("detect_objects", 0, 2_000, {}, OK, requested_ns=500)
    calllog.record_call("detect_objects", 0, 2_000, {}, OK)
    waited, unknown = lines()
    assert (waited["queued_ns"], unknown["queued_ns"]) == (1_500, 0)


async def test_a_retried_media_call_logs_each_attempt(lines):
    failure = media_error("caption_image", "CAPACITY_EXCEEDED", True)
    await call_media(Scripted(failure, OK), "caption_image", "key", {}, 10)
    first, second = lines()
    assert (first["attempt"], first["status"], first["error_code"], first["retryable"]) == (
        0,
        "error",
        "CAPACITY_EXCEEDED",
        True,
    )
    assert (second["attempt"], second["status"]) == (1, "ok")
    assert first["t_end"] <= second["t_start"]


async def test_the_indexed_count_is_a_result_length(lines):
    await call_once(Scripted({"status": "ok", "indexed": 4, "results": [{}] * 4}), "index_chunk", {}, 1)
    assert lines()[0]["result_n"] == {"results": 4, "indexed": 4}


async def test_a_partial_caption_call_logs_its_result_counts(lines):
    partial = {
        "status": "partial",
        "data": {"image_count": 3, "succeeded_count": 2, "failed_count": 1, "observations": [{}] * 3},
    }
    await call_media(Scripted(partial), "caption_image", "key", {"images": ["a", "b", "c"]}, 10)
    (line,) = lines()
    assert line["status"] == "ok"
    assert line["result_n"] == {"observations": 3, "image_count": 3, "succeeded_count": 2, "failed_count": 1}


class Hanging:
    def __init__(self):
        self.started = asyncio.Event()

    async def call(self, tool: str, arguments: dict, timeout_s: float) -> dict:
        self.started.set()
        await asyncio.Event().wait()
        raise AssertionError("never returns")


async def test_a_cancelled_attempt_still_writes_its_line(lines):
    """A call cancelled in flight (a sibling failed in run_together) may have reached the engine: it is logged."""
    caller = Hanging()
    with calllog.scope("job-1", "frames:0000", "caption"):
        task = asyncio.create_task(call_media(caller, "caption_image", "key", {"images": ["a", "b"]}, 10))
    await caller.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    (line,) = lines()
    assert set(line) == FIELDS
    assert (line["tool"], line["attempt"], line["status"]) == ("caption_image", 0, "cancelled")
    assert (line["job"], line["stage"], line["args_n"]) == ("job-1", "caption", {"images": 2})
    assert line["t_start"] <= line["t_end"] and line["error_code"] is None and line["result_n"] == {}


async def test_concurrent_tasks_keep_their_own_context(lines):
    async def work(name: str, stage: str):
        with calllog.scope(f"job-{name}", f"unit-{name}", stage):
            for _ in range(3):
                await call_once(Scripted(OK), f"tool_{name}", {}, 1)
                await asyncio.sleep(0)

    await asyncio.gather(work("a", "detect"), work("b", "caption"))
    by_tool = {}
    for line in lines():
        by_tool.setdefault(line["tool"], set()).add((line["job"], line["unit"], line["stage"]))
    assert by_tool == {
        "tool_a": {("job-a", "unit-a", "detect")},
        "tool_b": {("job-b", "unit-b", "caption")},
    }
    await call_once(Scripted(OK), "outside", {}, 1)
    assert lines()[-1]["job"] is None


async def test_a_nested_scope_inherits_and_restores(lines):
    with calllog.scope("job", "unit"):
        with calllog.scope(stage="index"):
            await call_once(Scripted(OK), "t", {}, 1)
        await call_once(Scripted(OK), "t", {}, 1)
    inner, outer = lines()
    assert (inner["job"], inner["unit"], inner["stage"]) == ("job", "unit", "index")
    assert outer["stage"] is None


async def test_enabling_leaves_the_root_logger_alone(lines):
    root = logging.getLogger()
    before = (root.level, list(root.handlers))
    await call_once(Scripted(OK), "t", {}, 1)
    assert (root.level, list(root.handlers)) == before
    assert not logging.getLogger(calllog.LOGGER_NAME).propagate
    assert lines()


async def test_a_pipeline_run_names_job_unit_and_stage_and_matches_the_shared_fixture(lines):
    job = MemoryJob()
    pipeline = CurationPipeline(
        FakeMedia(), FakeSearch(), job, SourceRequest(SOURCE_URI, SOURCE_SHA256), plans.resolve("full"), 60
    )
    await pipeline.run()
    emitted = lines()
    assert {line["job"] for line in emitted} == {job.job_id}
    assert all(line["stage"] for line in emitted)
    assert {line["stage"] for line in emitted} >= {"probe", "sample", "caption", "index", "transcribe"}
    assert all(line["unit"] for line in emitted if line["stage"] in ("sample", "detect", "caption", "index"))
    if os.environ.get("UPDATE_CALLLOG_FIXTURE"):
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text("".join(json.dumps(line, separators=(",", ":")) + "\n" for line in emitted))
    recorded = [json.loads(text) for text in FIXTURE.read_text().splitlines()]
    assert [_shape(line) for line in recorded] == [_shape(line) for line in emitted]


async def test_the_fallback_sampling_past_the_end_of_the_video_logs_the_sample_stage(lines):
    media = FakeMedia(duration_ns=10_500_000_000, last_frame_pts_ns=6_900_000_000, has_audio=False)
    pipeline = CurationPipeline(
        media,
        FakeSearch(),
        MemoryJob(),
        SourceRequest(SOURCE_URI, SOURCE_SHA256),
        plans.resolve("frames-captioned"),
        60,
    )
    await pipeline.run()
    sampled = [line for line in lines() if line["tool"] == "sample_frames"]
    assert len(sampled) > 1 and any(line["status"] == "error" for line in sampled)
    assert {(line["stage"], line["unit"]) for line in sampled} == {("sample", "frames:0000")}


def _shape(line: dict) -> dict:
    return {key: value for key, value in line.items() if key not in ("t_start", "t_end", "queued_ns")}
