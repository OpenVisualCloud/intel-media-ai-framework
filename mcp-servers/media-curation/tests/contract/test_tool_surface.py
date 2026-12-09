# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
from fastmcp import Client
from mcp.types import TextContent

from curation import plan as plans
from curation import server

EXPECTED = {
    "start_curation": {"read_only_hint": False, "destructive_hint": False, "idempotent_hint": True},
    "get_curation_job": {"read_only_hint": True, "destructive_hint": False},
    "cancel_curation_job": {"read_only_hint": False, "destructive_hint": False, "idempotent_hint": True},
    "list_curation_plans": {"read_only_hint": True, "destructive_hint": False},
}


@pytest.fixture
async def tools():
    async with Client(server.mcp) as client:
        return {tool.name: tool for tool in await client.list_tools()}


async def test_the_tool_inventory_is_pinned(tools):
    assert set(tools) == set(EXPECTED)


@pytest.mark.parametrize("name", list(EXPECTED))
async def test_annotations(tools, name):
    annotations = tools[name].annotations.model_dump(exclude_none=True)
    for hint, value in EXPECTED[name].items():
        assert annotations[hint] == value


@pytest.mark.parametrize("name", list(EXPECTED))
async def test_every_tool_publishes_an_output_schema(tools, name):
    assert tools[name].output_schema and tools[name].output_schema.get("properties")


@pytest.mark.security
async def test_start_curation_requires_the_source_classification_and_plan(tools):
    schema = tools["start_curation"].input_schema
    assert set(schema["required"]) == {"source_uri", "source_sha256", "classification", "plan"}
    assert "tenant" in schema["properties"]
    for argument in ("vision_model", "speech_model", "embedding_model"):
        assert argument in schema["properties"]
        assert schema["properties"][argument]["description"]
    for preset in plans.PRESETS:
        assert preset in schema["properties"]["plan"]["description"]


async def test_list_curation_plans_reports_every_preset():
    async with Client(server.mcp) as client:
        result = await client.call_tool("list_curation_plans", {})
    assert result.structured_content is not None
    presets = result.structured_content["presets"]
    names = [p["name"] for p in presets]
    assert names == list(plans.PRESETS)
    for preset in presets:
        assert plans.Plan.model_validate(preset["plan"]).digest() == plans.PRESETS[preset["name"]].digest()


@pytest.mark.security
async def test_an_invalid_plan_is_refused_before_any_job_exists():
    async with Client(server.mcp) as client:
        result = await client.call_tool(
            "start_curation",
            {
                "source_uri": "workspace://inputs/clip.mp4",
                "source_sha256": "a" * 64,
                "classification": "internal",
                "plan": "everything",
            },
            raise_on_error=False,
        )
    assert result.is_error
    message = result.content[0]
    assert isinstance(message, TextContent)
    assert "unknown preset" in message.text


async def test_the_published_status_says_a_job_that_indexed_nothing_failed(tools):
    description = tools["get_curation_job"].output_schema["properties"]["status"]["description"]
    assert "succeeded: at least one moment indexed" in description
    assert "failed: nothing was indexed, even with no error" in description
