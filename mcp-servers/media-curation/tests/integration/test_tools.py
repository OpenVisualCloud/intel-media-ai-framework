# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
from fastmcp import Client

from curation import server
from curation.contracts import CurationJob

START = {
    "source_uri": "workspace://inputs/clip.mp4",
    "source_sha256": "a" * 64,
    "classification": "internal",
    "plan": "full",
}


@pytest.fixture
async def client(store, monkeypatch):
    monkeypatch.setattr(server, "store", store)
    async with Client(server.mcp) as client:
        yield client


async def test_start_curation_queues_a_job_under_the_default_tenant(client, store, monkeypatch):
    monkeypatch.setattr(server.config, "DEFAULT_TENANT", "local")
    result = (await client.call_tool("start_curation", START)).structured_content
    assert result["status"] == "queued" and not result["deduplicated"]
    row = await store.get(result["job_id"])
    assert row["tenant"] == "local"
    assert row["plan_hash"] == result["plan_hash"]


async def test_starting_the_same_work_again_joins_the_active_job(client):
    first = (await client.call_tool("start_curation", START)).structured_content
    second = (await client.call_tool("start_curation", START)).structured_content
    assert second["deduplicated"] and second["job_id"] == first["job_id"]
    other = (await client.call_tool("start_curation", {**START, "tenant": "acme"})).structured_content
    assert other["job_id"] != first["job_id"]


async def test_a_plan_object_is_accepted(client, store):
    plan = {"frames": {"interval_ns": 2_000_000_000}, "caption": {}}
    result = (await client.call_tool("start_curation", {**START, "plan": plan})).structured_content
    row = await store.get(result["job_id"])
    assert row["plan"]["frames"]["interval_ns"] == 2_000_000_000


@pytest.mark.security
async def test_an_invalid_plan_object_is_refused(client):
    result = await client.call_tool("start_curation", {**START, "plan": {"frames": {}}}, raise_on_error=False)
    assert result.is_error


async def test_get_curation_job_reports_the_published_shape(client):
    started = (await client.call_tool("start_curation", START)).structured_content
    job = (await client.call_tool("get_curation_job", {"job_id": started["job_id"]})).structured_content
    CurationJob.model_validate(job)
    assert job["status"] == "queued"
    assert job["counts"] == {"indexed": 0, "skipped": 0, "failed": 0}


async def test_cancel_curation_job_cancels_a_queued_job(client):
    started = (await client.call_tool("start_curation", START)).structured_content
    job = (await client.call_tool("cancel_curation_job", {"job_id": started["job_id"]})).structured_content
    assert job["status"] == "cancelled"


@pytest.mark.parametrize("tool", ["get_curation_job", "cancel_curation_job"])
async def test_an_unknown_job_is_an_error(client, tool):
    result = await client.call_tool(tool, {"job_id": "cur_missing"}, raise_on_error=False)
    assert result.is_error
    assert "no curation job" in result.content[0].text


@pytest.mark.security
@pytest.mark.parametrize(
    "change",
    [
        {"source_uri": "workspace://artifacts/x.jpg"},
        {"source_sha256": "sha256:" + "a" * 64},
        {"classification": "secret"},
        {"tenant": "bad tenant"},
    ],
)
async def test_invalid_arguments_are_refused(client, change):
    result = await client.call_tool("start_curation", {**START, **change}, raise_on_error=False)
    assert result.is_error
