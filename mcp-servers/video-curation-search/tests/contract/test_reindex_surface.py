# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""reindex advertises one re-embedding pass onto the deployment's own vector namespace.

Its arguments name the tenant, the caller's job and how much work one call may do, and nothing that
picks rows: every moment outside the current namespace is re-embedded. Its report names the run the
call advanced, the caller's job, and how this call's rows came out, including the rows a newer write
or a deletion overtook while they were being embedded.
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


REINDEX = _tool("reindex")
INPUT = REINDEX.input_schema
_OUTPUT_SCHEMA = REINDEX.output_schema
assert _OUTPUT_SCHEMA is not None
OUTPUT: dict = _OUTPUT_SCHEMA


def _branch(prop: dict) -> dict:
    (branch,) = [b for b in prop.get("anyOf", [prop]) if b.get("type") != "null"]
    return branch


def _resolve(schema: dict, prop: dict) -> dict:
    ref = _branch(prop).get("$ref")
    if ref is None:
        return _branch(prop)
    return schema["$defs"][ref.rsplit("/", 1)[-1]]


REPORT = _resolve(OUTPUT, OUTPUT["properties"]["chunks"])


def test_it_takes_a_model_check_tenant_job_and_limit_and_nothing_that_selects_rows():
    assert set(INPUT["properties"]) == {"model", "tenant", "job_id", "limit"}
    assert not INPUT.get("required")


@pytest.mark.security
def test_job_id_is_an_optional_bounded_string():
    prop = INPUT["properties"]["job_id"]
    assert prop.get("default") is None
    branch = _branch(prop)
    assert (branch["minLength"], branch["maxLength"]) == (1, contracts.MAX_JOB_ID_LENGTH)


def test_the_report_names_the_run_the_job_and_every_outcome_of_this_call():
    assert set(OUTPUT["properties"]) == {"chunks"}
    assert set(REPORT["properties"]) == {
        "run_id",
        "job_id",
        "status",
        "total",
        "processed",
        "skipped",
        "failed",
    }
    assert {"total", "processed", "skipped", "failed"} <= set(REPORT["required"])


def test_the_run_id_is_an_integer_and_the_job_id_the_callers_string():
    assert _branch(REPORT["properties"]["run_id"])["type"] == "integer"
    assert _branch(REPORT["properties"]["job_id"])["type"] == "string"


def test_the_status_advertises_exactly_its_four_values():
    assert sorted(_branch(REPORT["properties"]["status"])["enum"]) == [
        "completed",
        "completed_with_errors",
        "running",
        "superseded",
    ]


@pytest.mark.parametrize(
    "phrase",
    [
        'When `status` is "running"',
        "call again",
        "vector namespace",
        "skipped",
    ],
)
def test_the_description_states_when_to_call_again_and_what_skipped_means(phrase):
    assert REINDEX.description is not None
    assert phrase in " ".join(REINDEX.description.split())


@pytest.mark.security
@pytest.mark.parametrize(
    "arguments",
    [
        {"job_id": ""},
        {"job_id": "j" * (contracts.MAX_JOB_ID_LENGTH + 1)},
        {"old_embedding_model": "BAAI/bge-small-en-v1.5"},
        {"limit": 0},
    ],
)
def test_an_invalid_argument_is_refused_before_any_work_starts(monkeypatch, arguments):
    async def refuse(*args, **kwargs):
        raise AssertionError("an invalid call reached the re-embedding pass")

    monkeypatch.setattr(search_server, "queue_reindex", refuse)

    async def call():
        async with Client(search_server.mcp) as client:
            await client.call_tool("reindex", arguments)

    with pytest.raises(ToolError, match="validation error"):
        asyncio.run(call())
