# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import psycopg
import pytest

from curation.jobs import LeaseLost, final_status, public_view
from curation.pipeline import UnitReport


def _job(**overrides):
    fields = {
        "tenant": "local",
        "classification": "internal",
        "source_uri": "workspace://inputs/a.mp4",
        "source_sha256": "a" * 64,
        "plan": {"transcript": {}},
        "plan_hash": "sha256:p1",
    }
    return {**fields, **overrides}


async def test_an_identical_active_job_is_returned_instead_of_a_second(store):
    first, deduplicated = await store.create(**_job())
    assert not deduplicated and first["status"] == "queued"
    again, deduplicated = await store.create(**_job())
    assert deduplicated and again["job_id"] == first["job_id"]


@pytest.mark.parametrize(
    "change",
    [
        {"tenant": "other"},
        {"classification": "public"},
        {"plan_hash": "sha256:p2"},
        {"source_sha256": "b" * 64},
    ],
)
async def test_a_different_job_is_not_deduplicated(store, change):
    first, _ = await store.create(**_job())
    other, deduplicated = await store.create(**_job(**change))
    assert not deduplicated and other["job_id"] != first["job_id"]


async def test_a_finished_job_does_not_block_a_new_one(store):
    first, _ = await store.create(**_job())
    claimed = await store.claim("w1", 60)
    await store.finish(claimed["job_id"], "w1", "succeeded")
    second, deduplicated = await store.create(**_job())
    assert not deduplicated and second["job_id"] != first["job_id"]


async def test_jobs_are_claimed_oldest_first_and_once(store):
    first, _ = await store.create(**_job())
    second, _ = await store.create(**_job(source_sha256="b" * 64))
    assert (await store.claim("w1", 60))["job_id"] == first["job_id"]
    assert (await store.claim("w2", 60))["job_id"] == second["job_id"]
    assert await store.claim("w3", 60) is None


async def test_a_lapsed_lease_is_taken_over_and_the_old_owner_locked_out(store, pool):
    job, _ = await store.create(**_job())
    await store.claim("w1", 60)
    async with pool.connection() as conn:
        await conn.execute("UPDATE curation.job SET lease_until = NOW() - interval '1 second'")
    taken = await store.claim("w2", 60)
    assert taken["job_id"] == job["job_id"] and taken["lease_owner"] == "w2"
    with pytest.raises(LeaseLost):
        await store.renew(job["job_id"], "w1", 60)
    with pytest.raises(LeaseLost):
        await store.finish_unit(job["job_id"], "w1", "frames:0000", UnitReport())
    with pytest.raises(LeaseLost):
        await store.finish(job["job_id"], "w1", "succeeded")


@pytest.mark.security
async def test_units_accumulate_counts_and_cap_recorded_errors(store):
    job, _ = await store.create(**_job())
    await store.claim("w1", 60)
    await store.set_total(job["job_id"], "w1", "frames", 3)
    await store.describe_source(job["job_id"], "w1", "sha256:" + "a" * 64, 5_000)
    report = UnitReport(indexed=10, skipped=2, failed=1, warnings=["w"])
    for n in range(2):
        report.error("frames:0000", "index_chunk", "upstream_failed", f"m{n}")
    await store.finish_unit(job["job_id"], "w1", "frames:0000", report)
    second = UnitReport(indexed=5, failed=2)
    for n in range(3):
        second.error("frames:0001", "caption_image", "VLM_TIMEOUT", f"n{n}")
    await store.finish_unit(job["job_id"], "w1", "frames:0001", second)
    row = await store.get(job["job_id"])
    assert (row["indexed"], row["skipped"], row["failed"]) == (15, 2, 3)
    assert row["error_count"] == 5
    assert row["error_kinds"] == {"index_chunk:upstream_failed": 2, "caption_image:VLM_TIMEOUT": 3}
    assert [e["message"] for e in row["errors"]] == ["m0", "m1", "n0"]
    assert row["completed_units"] == ["frames:0000", "frames:0001"]
    view = public_view(row)
    assert view["progress"] == {"frames": {"done": 2, "total": 3}}
    assert view["content_id"] == "sha256:" + "a" * 64
    assert view["error_kinds"] == row["error_kinds"]


async def test_a_warning_reported_again_is_kept_once(store):
    job, _ = await store.create(**_job())
    await store.claim("w1", 60)
    await store.note(job["job_id"], "w1", UnitReport(warnings=["object detection is unavailable"]))
    # A resumed job reports its job-level warnings again.
    await store.note(job["job_id"], "w1", UnitReport(warnings=["object detection is unavailable", "other"]))
    row = await store.get(job["job_id"])
    assert row["warnings"] == ["object detection is unavailable", "other"]


@pytest.mark.security
async def test_error_kinds_merge_across_units_and_survive_the_error_cap(store):
    job, _ = await store.create(**_job())
    await store.claim("w1", 60)
    for unit in ("frames:0000", "frames:0001"):
        report = UnitReport()
        for n in range(5):
            report.error(unit, "index_chunk", "upstream_failed", str(n))
        report.error(unit, "transcribe_audio", "ASR_FAILED", "x")
        await store.finish_unit(job["job_id"], "w1", unit, report)
    row = await store.get(job["job_id"])
    assert len(row["errors"]) == 3 and row["error_count"] == 12
    assert {e["code"] for e in row["errors"]} == {"upstream_failed"}
    assert row["error_kinds"] == {"index_chunk:upstream_failed": 10, "transcribe_audio:ASR_FAILED": 2}


async def test_cancelling_a_queued_job_finishes_it(store):
    job, _ = await store.create(**_job())
    row = await store.cancel(job["job_id"])
    assert row["status"] == "cancelled" and row["finished_at"] is not None
    assert await store.claim("w1", 60) is None


async def test_cancelling_a_running_job_asks_it_to_stop(store):
    job, _ = await store.create(**_job())
    await store.claim("w1", 60)
    row = await store.cancel(job["job_id"])
    assert row["status"] == "running" and row["cancel_requested"]
    assert (await store.renew(job["job_id"], "w1", 60))["cancel_requested"]


async def test_cancelling_an_unknown_job_returns_nothing(store):
    assert await store.cancel("cur_missing") is None


async def test_finish_refuses_a_non_terminal_status(store):
    job, _ = await store.create(**_job())
    await store.claim("w1", 60)
    with pytest.raises(ValueError):
        await store.finish(job["job_id"], "w1", "running")


async def test_the_table_refuses_an_unfinished_terminal_status(pool):
    async with pool.connection() as conn:
        with pytest.raises(psycopg.errors.CheckViolation):
            await conn.execute(
                "INSERT INTO curation.job (job_id, tenant, classification, source_uri, source_sha256,"
                " plan, plan_hash, status) VALUES ('j', 't', 'internal', 'u', 's', '{}', 'h', 'succeeded')"
            )


@pytest.mark.parametrize(
    ("counts", "fatal", "cancelled", "expected"),
    [
        ({"indexed": 5, "failed": 0, "error_count": 0}, False, False, "succeeded"),
        ({"indexed": 0, "failed": 0, "error_count": 0}, False, False, "failed"),
        ({"indexed": 0, "failed": 0, "error_count": 1}, False, False, "failed"),
        ({"indexed": 0, "failed": 0, "error_count": 0}, False, True, "cancelled"),
        ({"indexed": 5, "failed": 1, "error_count": 1}, False, False, "partial"),
        ({"indexed": 5, "failed": 0, "error_count": 1}, False, False, "partial"),
        ({"indexed": 0, "failed": 3, "error_count": 3}, False, False, "failed"),
        ({"indexed": 5, "failed": 0, "error_count": 0}, True, False, "failed"),
        ({"indexed": 5, "failed": 0, "error_count": 0}, False, True, "cancelled"),
    ],
)
def test_final_status(counts, fatal, cancelled, expected):
    assert final_status(counts, fatal=fatal, cancelled=cancelled) == expected
