# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""delete_content advertises a narrow, address-only surface and states what it removes.

It is the one destructive tool, so its arguments name exactly one asset and an optional kind of moment
within it, and its description tells a calling model that the removal is permanent, leaves media files
alone, is safe to repeat, and is how a classification is changed.
"""

import asyncio

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from search import contracts, search_server


def _tool(name: str):
    async def collect():
        async with Client(search_server.mcp) as client:
            return {tool.name: tool for tool in await client.list_tools()}

    return asyncio.run(collect())[name]


DELETE_CONTENT = _tool("delete_content")
INPUT = DELETE_CONTENT.input_schema


def _branch(prop: dict) -> dict:
    (branch,) = [b for b in prop.get("anyOf", [prop]) if b.get("type") != "null"]
    return branch


def test_it_takes_one_asset_an_optional_kind_tenant_and_job_and_nothing_else():
    assert set(INPUT["properties"]) == {"content_id", "tenant", "source_type", "job_id"}
    assert INPUT.get("required") == ["content_id"]


def test_the_content_id_cannot_be_empty():
    assert INPUT["properties"]["content_id"]["minLength"] == 1


def test_the_source_type_names_the_three_moment_kinds_and_defaults_to_the_whole_asset():
    prop = INPUT["properties"]["source_type"]
    assert prop.get("default") is None
    assert sorted(_branch(prop)["enum"]) == ["transcript_segment", "video_event", "video_frame"]


def test_job_id_is_an_optional_bounded_string():
    prop = INPUT["properties"]["job_id"]
    assert prop.get("default") is None
    branch = _branch(prop)
    assert (branch["minLength"], branch["maxLength"]) == (1, contracts.MAX_JOB_ID_LENGTH)


@pytest.mark.security
def test_no_classification_argument_is_accepted():
    assert not [name for name in INPUT["properties"] if "classification" in name]


def test_the_result_reports_every_count_as_a_required_non_negative_integer():
    output = DELETE_CONTENT.output_schema
    assert output is not None
    counts = output["properties"]["deleted"]
    names = {"assets", "moments", "artifacts", "observations", "detections", "events"}

    assert set(counts["properties"]) == names
    assert set(counts["required"]) == names
    assert all(prop["type"] == "integer" and prop["minimum"] == 0 for prop in counts["properties"].values())
    assert {"record_id", "content_id", "tenant", "deleted"} <= set(output["required"])


@pytest.mark.parametrize(
    "phrase",
    [
        "Permanently remove",
        "cannot be restored",
        "never deletes media files",
        "Repeating a deletion is safe and returns zero counts",
        "reclassifying is a whole-asset deletion followed by index_chunk",
        'source_type="transcript_segment"',
    ],
)
def test_the_description_states_what_a_deletion_does(phrase):
    assert DELETE_CONTENT.description is not None
    assert phrase in " ".join(DELETE_CONTENT.description.split())


@pytest.mark.security
def test_the_instructions_restrict_deletion_to_an_explicit_need():
    assert "delete_content is the only way anything leaves the index" in search_server.INSTRUCTIONS


@pytest.mark.security
@pytest.mark.parametrize(
    "arguments",
    [
        {"content_id": ""},
        {"content_id": "c", "source_type": "clip"},
        {"content_id": "c", "job_id": ""},
        {"content_id": "c", "job_id": "j" * (contracts.MAX_JOB_ID_LENGTH + 1)},
        {"content_id": "c", "classification": "public"},
    ],
)
def test_an_invalid_argument_is_refused_before_any_work_starts(monkeypatch, arguments):
    def refuse(*args, **kwargs):
        raise AssertionError("an invalid call reached the database")

    monkeypatch.setattr(search_server.db, "acquire", refuse)

    async def call():
        async with Client(search_server.mcp) as client:
            await client.call_tool("delete_content", arguments)

    with pytest.raises(ToolError, match="validation error"):
        asyncio.run(call())
