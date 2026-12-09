# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""How classification is advertised: the four upstream labels, required at index time, and a read
filter a caller can only narrow to labels that exist. A label outside the vocabulary is a validation
error at the schema rather than a silently empty result."""

import asyncio

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from search import contracts, search_server

pytestmark = pytest.mark.security

_VOCABULARY = ["public", "internal", "confidential", "restricted"]


def _advertised_tools() -> dict:
    async def collect():
        async with Client(search_server.mcp) as client:
            return {tool.name: tool for tool in await client.list_tools()}

    return asyncio.run(collect())


TOOLS = _advertised_tools()


def _enum(schema: dict) -> list[str] | None:
    if "enum" in schema:
        return schema["enum"]
    for option in schema.get("anyOf", []):
        if option.get("type") != "null":
            return _enum(option)
    return None


def test_the_vocabulary_is_upstreams():
    assert list(contracts.CLASSIFICATIONS) == _VOCABULARY


@pytest.mark.parametrize("name", sorted(TOOLS))
def test_no_tool_advertises_include_unclassified(name):
    assert "include_unclassified" not in TOOLS[name].input_schema.get("properties", {})


def test_index_chunk_requires_one_label_from_the_vocabulary():
    schema = TOOLS["index_chunk"].input_schema

    assert "classification" in schema["required"]
    assert _enum(schema["properties"]["classification"]) == _VOCABULARY


@pytest.mark.parametrize("name", ["search", "retrieve_evidence"])
def test_the_read_filter_is_an_optional_non_empty_list_of_vocabulary_labels(name):
    schema = TOOLS[name].input_schema
    allowed = schema["properties"]["allowed_classifications"]
    array = next(option for option in allowed["anyOf"] if option.get("type") == "array")

    assert "allowed_classifications" not in schema.get("required", [])
    assert allowed.get("default") is None
    assert array["minItems"] == 1
    assert _enum(array["items"]) == _VOCABULARY


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("search", {"query": "x", "allowed_classifications": ["secret"]}),
        ("search", {"query": "x", "allowed_classifications": []}),
        ("retrieve_evidence", {"content_id": "a", "chunk_id": "k", "allowed_classifications": ["Public"]}),
        ("retrieve_evidence", {"content_id": "a", "chunk_id": "k", "allowed_classifications": []}),
        ("index_chunk", {"bundles": [{}], "classification": "secret"}),
        ("index_chunk", {"bundles": [{}]}),
    ],
)
def test_a_label_outside_the_vocabulary_or_an_empty_filter_is_refused_at_the_schema(tool, arguments):
    async def call():
        async with Client(search_server.mcp) as client:
            await client.call_tool(tool, arguments)

    with pytest.raises(ToolError, match="validation error"):
        asyncio.run(call())


@pytest.mark.parametrize("model", [contracts.Chunk, contracts.Evidence])
def test_every_result_carries_a_vocabulary_label(model):
    """Each moment states its label once, inside the access policy that also names the filter which
    admitted it."""
    assert "access_policy" in model.model_json_schema()["required"]
    policy = contracts.AccessPolicy.model_json_schema()
    assert "classification" in policy["required"]
    assert _enum(policy["properties"]["classification"]) == _VOCABULARY


@pytest.mark.parametrize(
    "description",
    [
        contracts.ALLOWED_CLASSIFICATIONS_DESCRIPTION,
        contracts.INDEX_CLASSIFICATION_DESCRIPTION,
        contracts.BUNDLES_DESCRIPTION,
    ],
)
def test_no_description_still_calls_labels_free_form_or_unlabelled(description):
    lowered = description.lower()
    assert "free-form" not in lowered
    assert "unlabelled" not in lowered
    assert "no classification filter" not in lowered
