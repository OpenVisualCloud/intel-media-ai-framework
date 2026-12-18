# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest

from curation import limits
from curation import plan as plans
from curation.jobs import StoredJob
from curation.pipeline import UnitReport
from curation.upstream import REFUSED, error_envelope
from curation.worker import Worker
from tests.fakes import MEDIA_TOOLS, SECOND, SOURCE_SHA256, SOURCE_URI, FakeMedia, FakeSearch, media_error


def _worker(store, media, search, **overrides):
    settings = {"concurrency": 1, "poll_interval_s": 0.05, "lease_s": 30, "index_timeout_s": 60}
    return Worker(store, media, search, **{**settings, **overrides})


async def _claim(store, owner, lease_s: float = 30) -> dict:
    row = await store.claim(owner, lease_s)
    assert row is not None
    return row


async def _finish(worker, claimed) -> dict:
    finished = await worker.run_job(claimed)
    assert finished is not None
    return finished


async def _queue(store, plan: str | dict | plans.Plan = "full", **overrides):
    resolved = plans.resolve(plan)
    fields = {
        "tenant": "local",
        "classification": "internal",
        "source_uri": SOURCE_URI,
        "source_sha256": SOURCE_SHA256,
        "plan": resolved.model_dump(mode="json"),
        "plan_hash": resolved.digest(),
    }
    row, _ = await store.create(**{**fields, **overrides})
    return row


async def test_a_job_runs_to_succeeded_with_its_counts_recorded(store):
    job = await _queue(store)
    media, search = FakeMedia(), FakeSearch()
    worker = _worker(store, media, search)
    finished = await _finish(worker, await _claim(store, worker.owner))
    assert finished["job_id"] == job["job_id"]
    assert finished["status"] == "succeeded"
    assert finished["indexed"] == 64 and finished["failed"] == 0
    assert finished["totals"] == {"frames": 1, "speech": 2}
    assert sorted(finished["completed_units"]) == ["frames:0000", "speech:0000", "speech:0001"]
    assert finished["lease_owner"] is None and finished["finished_at"] is not None
    assert len(search.moments) == 64


async def test_without_detect_objects_full_succeeds_with_whole_frames_and_records_why(store):
    job = await _queue(store, "full")
    media = FakeMedia(offered=MEDIA_TOOLS - {"detect_objects"})
    worker = _worker(store, media, FakeSearch())
    finished = await _finish(worker, await _claim(store, worker.owner))
    assert finished["job_id"] == job["job_id"]
    assert finished["status"] == "succeeded"
    assert finished["indexed"] == 64 and finished["failed"] == 0
    assert finished["warnings"] == [media_warning()]
    assert not media.calls_to("detect_objects")


async def test_without_detect_objects_a_plan_with_nothing_else_fails_with_the_reason(store):
    await _queue(store, plans.Plan(frames=plans.FramesPlan(), detect=plans.DetectPlan()))
    worker = _worker(store, FakeMedia(offered=MEDIA_TOOLS - {"detect_objects"}), FakeSearch())
    finished = await _finish(worker, await _claim(store, worker.owner))
    assert finished["status"] == "failed"
    assert finished["fatal_error"]["code"] == "DETECTION_UNAVAILABLE"
    assert "cannot run without it" in finished["fatal_error"]["message"]


def media_warning() -> str:
    _, warnings = plans.without_unavailable_steps(plans.PRESETS["full"], MEDIA_TOOLS - {"detect_objects"})
    return warnings[0]


async def test_failures_alongside_indexed_moments_finish_partial(store):
    # 20 frames in two caption calls of 16 and 4: the first call fails, the second's frames are indexed.
    plan = plans.resolve("frames-captioned").model_dump(mode="json")
    plan["caption"]["images_per_call"] = 16
    await _queue(store, plans.resolve(plan))
    media = FakeMedia(
        duration_ns=20 * SECOND,
        has_audio=False,
        scripted={"caption_image": [media_error("caption_image", "VLM_UNAVAILABLE", False)]},
    )
    worker = _worker(store, media, FakeSearch())
    finished = await _finish(worker, await _claim(store, worker.owner))
    assert finished["status"] == "partial"
    assert finished["failed"] == 16 and finished["indexed"] == 4
    assert finished["error_count"] == 17


async def test_a_source_that_cannot_be_probed_fails_with_the_reason(store):
    await _queue(store)
    media = FakeMedia(scripted={"probe_video": [media_error("probe_video", "SOURCE_UNAVAILABLE", False)]})
    worker = _worker(store, media, FakeSearch())
    finished = await _finish(worker, await _claim(store, worker.owner))
    assert finished["status"] == "failed"
    assert finished["fatal_error"]["code"] == "SOURCE_UNAVAILABLE"


async def test_a_tenant_embedding_with_another_model_fails_the_job_at_its_first_index_call(store):
    mismatch = f"{limits.EMBEDDING_MODEL_MISMATCH}: model_id 'BAAI/bge-m3' is not tenant 'local''s embedding model"
    await _queue(store, plans.with_models(plans.resolve("full"), embedding_model="BAAI/bge-m3"))
    media = FakeMedia(duration_ns=300 * SECOND)
    search = FakeSearch(scripted=[error_envelope(REFUSED, mismatch, retryable=False)])
    worker = _worker(store, media, search)

    finished = await _finish(worker, await _claim(store, worker.owner))

    assert finished["status"] == "failed"
    assert finished["fatal_error"] == {"code": "EMBEDDING_MODEL_MISMATCH", "message": mismatch}
    assert finished["indexed"] == 0
    assert len(search.calls) == 1
    assert not search.moments


async def test_an_unexpected_exception_fails_the_job_rather_than_losing_it(store):
    await _queue(store)
    media = FakeMedia(scripted={"probe_video": [lambda arguments: {"status": "ok"}]})
    worker = _worker(store, media, FakeSearch())
    finished = await _finish(worker, await _claim(store, worker.owner))
    assert finished["status"] == "failed"
    assert finished["fatal_error"]["code"] == "INTERNAL"


async def test_a_cancel_request_stops_a_running_job(store):
    job = await _queue(store, "frames-captioned")
    worker = _worker(store, FakeMedia(duration_ns=400 * SECOND, has_audio=False), FakeSearch())
    claimed = await _claim(store, worker.owner)
    await store.cancel(job["job_id"])
    finished = await _finish(worker, claimed)
    assert finished["status"] == "cancelled"
    assert finished["completed_units"] == []


async def test_a_job_resumed_after_its_lease_lapsed_skips_finished_units(store, pool):
    job = await _queue(store, "frames-captioned")
    claimed = await _claim(store, "w1")
    stored = StoredJob(store, claimed, "w1")
    await stored.finish_unit("frames:0000", UnitReport(indexed=128))
    async with pool.connection() as conn:
        await conn.execute("UPDATE curation.job SET lease_until = NOW() - interval '1 second'")
    media = FakeMedia(duration_ns=200 * SECOND, has_audio=False)
    second = _worker(store, media, FakeSearch(), owner="w2")
    finished = await _finish(second, await _claim(store, "w2"))
    assert finished["job_id"] == job["job_id"]
    assert len(media.calls_to("sample_frames")) == 1
    assert finished["indexed"] == 128 + 72
    assert finished["status"] == "succeeded"


async def test_a_worker_that_loses_its_lease_stops_without_finishing(store, pool):
    await _queue(store, "frames-captioned")

    class Stalling(FakeMedia):
        async def call(self, tool, arguments, timeout_s):
            if tool == "sample_frames":
                async with pool.connection() as conn:
                    await conn.execute("UPDATE curation.job SET lease_owner = 'someone-else'")
                await asyncio.sleep(1)
            return await super().call(tool, arguments, timeout_s)

    worker = _worker(store, Stalling(duration_ns=10 * SECOND, has_audio=False), FakeSearch(), lease_s=0.3)
    assert await worker.run_job(await _claim(store, worker.owner, 0.3)) is None


async def test_the_background_loop_picks_up_and_finishes_queued_jobs(store):
    first = await _queue(store, "transcript")
    second = await _queue(store, "transcript", source_sha256=SOURCE_SHA256, tenant="other")
    worker = _worker(store, FakeMedia(duration_ns=30 * SECOND), FakeSearch())
    worker.start()
    rows: list = []
    try:
        # A deadlock breaker, not a speed claim: a fixed 5 s of polling leaves a loaded host little room
        # for two jobs' worth of database round trips, so the bound is generous and the loop ends as
        # soon as both jobs finish.
        deadline = asyncio.get_running_loop().time() + 30
        while True:
            rows = [await store.get(j["job_id"]) for j in (first, second)]
            if all(r["status"] == "succeeded" for r in rows):
                break
            if asyncio.get_running_loop().time() > deadline:
                pytest.fail(f"jobs did not finish: {[r['status'] for r in rows]}")
            await asyncio.sleep(0.05)
    finally:
        await worker.stop()
