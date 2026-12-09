# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What the three read tools advertise about each moment and each asset.

A search result carries two scores, the one retrieval ordered the pool by and the reranker's, with the
leg that matched, whether its text is speech or visual, and the access-policy decision that let it
through. Evidence carries the same kind, modality and access-policy decision, and the discontinuity flag
upstream measured.
get_index_state answers by content_id, by job_id or both, as the job's outcome plus one summary per
asset. Each of search, retrieve_evidence and create_text_embedding takes the caller's job identifier
for its trace or audit.
"""

import asyncio

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from search import contracts, search_server
from search import search as search_module


def _advertised_tools() -> dict:
    async def collect():
        async with Client(search_server.mcp) as client:
            return {tool.name: tool for tool in await client.list_tools()}

    return asyncio.run(collect())


TOOLS = _advertised_tools()


def _branch(prop: dict) -> dict:
    (branch,) = [b for b in prop.get("anyOf", [prop]) if b.get("type") != "null"]
    return branch


def _schema(model) -> dict:
    return model.model_json_schema()


def _description(model, field: str) -> str:
    return " ".join(model.model_fields[field].description.split())


# ---------------------------------------------------------------------------
# Search results
# ---------------------------------------------------------------------------


def test_a_search_result_carries_its_retrieval_score_beside_its_rerank_score():
    schema = _schema(contracts.RankedChunk)

    assert _branch(schema["properties"]["retrieval_score"])["type"] == "number"
    assert "retrieval_score" in schema["required"]
    assert "rerank_score" in schema["properties"]
    assert not {"score", "dense_score", "sparse_score"} & set(schema["properties"])


def test_duplicate_count_states_the_collapse_gap_search_applies():
    seconds = search_module._COLLAPSE_GAP_NS / 1_000_000_000

    assert f"no more than {seconds:g} seconds after" in _description(
        contracts.RankedChunk,
        "duplicate_count",
    )


def test_what_only_the_trace_records_stays_out_of_the_advertised_search_result():
    """The trace records the per-leg scores, candidate counts, model revisions and a bare
    classification beside each moment; the advertised result carries none of them."""
    trace_only = {
        "dense_score",
        "sparse_score",
        "classification",
        "candidate_counts",
        "models",
        "reranker_revision",
        "embedding_revision",
        "vector_namespace",
        "exists_in_other_tenant",
    }
    output = TOOLS["search"].output_schema

    assert not trace_only & set(output["properties"])
    assert not trace_only & set(_schema(contracts.RankedChunk)["properties"])


@pytest.mark.parametrize(
    "phrase",
    ["Reciprocal Rank Fusion", "cosine similarity", "only against the other"],
)
def test_the_retrieval_score_says_what_it_is_under_each_strategy_and_what_it_is_comparable_to(phrase):
    assert phrase in _description(contracts.RankedChunk, "retrieval_score")


@pytest.mark.parametrize(
    ("field", "values"),
    [
        ("matched_by", ["both", "keyword", "semantic"]),
        ("modality", ["speech", "visual"]),
        ("source_type", ["transcript_segment", "video_event", "video_frame"]),
    ],
)
def test_every_moment_states_its_leg_modality_and_kind_from_a_closed_list(field, values):
    schema = _schema(contracts.Chunk)

    assert field in schema["required"]
    assert sorted(_branch(schema["properties"][field])["enum"]) == values


@pytest.mark.parametrize(
    ("field", "values"),
    [
        ("modality", ["speech", "visual"]),
        ("source_type", ["transcript_segment", "video_event", "video_frame"]),
    ],
)
def test_evidence_states_the_same_modality_and_kind_as_a_search_result(field, values):
    evidence = _schema(contracts.Evidence)
    chunk = _schema(contracts.Chunk)

    assert field in evidence["required"]
    assert sorted(_branch(evidence["properties"][field])["enum"]) == values
    assert _branch(evidence["properties"][field])["enum"] == _branch(chunk["properties"][field])["enum"]


def test_evidence_modality_is_told_apart_from_an_observations_modality():
    text = _description(contracts.Evidence, "modality")

    assert "observation" in text


# ---------------------------------------------------------------------------
# The access-policy object
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", [contracts.Chunk, contracts.Evidence])
def test_every_returned_moment_carries_its_access_policy_and_no_second_label(model):
    schema = _schema(model)

    assert "access_policy" in schema["required"]
    assert "classification" not in schema["properties"]


def test_the_access_policy_names_the_tenant_the_label_and_the_filter_that_admitted_it():
    schema = _schema(contracts.AccessPolicy)

    assert set(schema["properties"]) == {"tenant", "classification", "admitted_by"}
    assert set(schema["required"]) == {"tenant", "classification", "admitted_by"}
    assert sorted(schema["properties"]["admitted_by"]["enum"]) == ["caller", "default"]


@pytest.mark.security
def test_the_access_policy_describes_a_filter_and_never_an_authorization():
    text = " ".join(
        [" ".join((contracts.AccessPolicy.__doc__ or "").split()), _description(contracts.AccessPolicy, "admitted_by")]
    ).lower()

    assert "not a statement that the caller is authorized" in text
    assert "not a check of who is asking" in text


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------


def test_evidence_carries_the_discontinuity_upstream_measured():
    schema = _schema(contracts.Evidence)

    assert schema["properties"]["discontinuity"]["type"] == "boolean"
    assert "discontinuity" in schema["required"]


# ---------------------------------------------------------------------------
# The caller's job
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tool",
    ["search", "retrieve_evidence", "get_index_state", "create_text_embedding"],
)
def test_each_read_tool_takes_an_optional_bounded_job_id(tool):
    prop = TOOLS[tool].input_schema["properties"]["job_id"]

    assert prop.get("default") is None
    assert (_branch(prop)["minLength"], _branch(prop)["maxLength"]) == (
        1,
        contracts.MAX_JOB_ID_LENGTH,
    )


_VALID_ADDRESS = {
    "search": {"query": "a red car"},
    "retrieve_evidence": {"content_id": "sha256:" + "a" * 64, "chunk_id": "frame:x"},
    "get_index_state": {"content_id": "sha256:" + "a" * 64},
    "create_text_embedding": {"text": "a red car"},
}


@pytest.mark.security
@pytest.mark.parametrize("tool", sorted(_VALID_ADDRESS))
@pytest.mark.parametrize("job_id", ["", "j" * (contracts.MAX_JOB_ID_LENGTH + 1)])
def test_a_job_id_outside_its_bounds_is_refused_at_the_schema(monkeypatch, tool, job_id):
    async def refuse(*args, **kwargs):
        raise AssertionError("an invalid call reached the database")

    monkeypatch.setattr(search_server.db, "acquire", refuse)

    async def call():
        async with Client(search_server.mcp) as client:
            await client.call_tool(tool, {**_VALID_ADDRESS[tool], "job_id": job_id})

    with pytest.raises(ToolError, match="validation error"):
        asyncio.run(call())


# ---------------------------------------------------------------------------
# get_index_state
# ---------------------------------------------------------------------------


def test_get_index_state_takes_an_asset_a_job_or_both_and_requires_neither_alone():
    schema = TOOLS["get_index_state"].input_schema

    assert set(schema["properties"]) == {"content_id", "job_id", "tenant", "chunk_id"}
    assert not schema.get("required")


def test_get_index_state_reports_the_job_and_one_summary_per_asset():
    schema = _schema(contracts.IndexState)

    assert set(schema["properties"]) == {
        "tenant",
        "current_vector_namespace",
        "embedding_model",
        "tenant_moment_count",
        "job",
        "assets",
        "assets_truncated",
    }
    assert set(schema["required"]) == {
        "tenant",
        "current_vector_namespace",
        "embedding_model",
        "tenant_moment_count",
        "assets",
        "assets_truncated",
    }


def test_each_asset_summary_names_its_vector_namespaces_and_pipeline_versions():
    schema = _schema(contracts.AssetIndexState)

    assert set(schema["properties"]) == {
        "content_id",
        "chunk_id",
        "moment_count",
        "searchable",
        "pending",
        "stale",
        "vector_namespaces",
        "index_versions",
        "coverage",
        "covered_from_ns",
        "covered_to_ns",
        "source_type_counts",
    }


def test_the_job_summary_adds_up_the_jobs_indexing_records():
    schema = _schema(contracts.JobSummary)

    assert set(schema["properties"]) == {
        "job_id",
        "calls",
        "bundles",
        "indexed",
        "skipped",
        "failed",
        "reason_codes",
        "first_call_at",
        "last_update_at",
    }


def test_the_asset_bound_is_advertised_where_a_job_id_is_described():
    assert str(contracts.MAX_INDEX_STATE_ASSETS) in contracts.INDEX_STATE_JOB_ID_DESCRIPTION
    assert str(contracts.MAX_INDEX_STATE_ASSETS) in _description(contracts.IndexState, "assets_truncated")


# ---------------------------------------------------------------------------
# What the server tells a caller about scores and failed records
# ---------------------------------------------------------------------------


def _instructions() -> str:
    async def collect():
        async with Client(search_server.mcp) as client:
            return client.instructions

    return " ".join((asyncio.run(collect()) or "").split())


def test_the_instructions_no_longer_call_rerank_score_the_only_score():
    text = _instructions()

    assert "the one score present" not in text
    assert "retrieval_score" in text


@pytest.mark.parametrize(
    ("tool", "phrase"),
    [
        ("search", "cannot be recorded fails with an error"),
        ("retrieve_evidence", "cannot be audited fails with an error"),
        ("get_index_state", "cannot be audited fails with an error"),
        ("create_text_embedding", "cannot be audited fails with an error"),
    ],
)
def test_each_read_tool_says_a_lost_record_is_an_error_not_a_result(tool, phrase):
    assert phrase in " ".join(TOOLS[tool].description.split())
