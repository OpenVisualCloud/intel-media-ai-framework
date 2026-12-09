# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What this server advertises, as opposed to how each tool describes itself (test_advertised_descriptions.py).

Nine tools, and which nine is a design decision rather than an accident of what was easy to expose:
reranking is not a tool because a cross-encoder can only improve an order over candidates it was shown,
and shipping that pool out and back would cost a caller context for candidates it never keeps;
time-window lookup is not a tool because it is the same "what is at this address in the index" question
retrieve_evidence already answers, addressed by a window instead of a key. Both were separate tools
once, so this test exists to stop them drifting back in. Model selection is two tools rather than one
because they differ in risk: select_embedding_model changes no moment, while clear_index destroys a
whole tenant's index and is the second destructive tool.

The risk tiering has one rule with no exceptions: openWorldHint is true exactly when a tool calls a
model on the external gateway. That rule was violated once (search embedded every query through the
gateway while advertising
openWorldHint=false), which is what a table here catches and a per-tool review does not.
"""

import asyncio

import httpx
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from pydantic import BaseModel

from search import contracts, search_server

# Result models that publish their nulls on purpose, each with the reason the null is worth its key.
# A model belongs here only when a caller reads it once per call, where the saving is negligible, and
# the null answers something. Anything read once per item omits instead, by subclassing OmitNullFields.
KEEPS_ITS_NULLS = {
    "SearchResult": "reranker_model null is exactly the claim that no chunk was reranked",
    "IndexState": "the diagnostic read; job null is the claim that no job_id was asked about",
    "AssetIndexState": "the diagnostic read; its nulls answer 'nothing is indexed' and 'not narrowed'",
    "JobSummary": "read once per call; null times are the claim that the job recorded no call",
    "TextEmbedding": "embedding null states the vector was withheld, not that it failed",
    "ReindexScopeReport": "read once per call, by an operator diagnosing a run",
    "DeleteContentResult": "read once per call; source_type null is the claim the whole asset went",
    "EmbeddingModelSelection": "read once per call; record_id null is the claim nothing changed",
    "ClearIndexResult": "read once per call; job_id null is the claim no job was recorded",
}


# index_chunk's bundle models describe an argument, not a result: they are validated, never serialized
# to a caller.
_ARGUMENT_MODELS = {contracts.BundleSource, contracts._BundleBase, *contracts.BUNDLE_VARIANTS.values()}


def _result_models() -> dict[str, type]:
    """Every pydantic result model contracts.py defines, by name, excluding what it imports."""
    return {
        name: obj
        for name, obj in vars(contracts).items()
        if isinstance(obj, type)
        and issubclass(obj, BaseModel)
        and obj.__module__ == contracts.__name__
        and obj not in _ARGUMENT_MODELS
    }


def _all_subclasses(base: type) -> set[type]:
    found = set()
    for subclass in base.__subclasses__():
        found.add(subclass)
        found |= _all_subclasses(subclass)
    return found


EXPECTED_TOOLS = {
    # tool: (readOnlyHint, destructiveHint, idempotentHint, openWorldHint)
    "search": (True, False, True, True),  # reads only, but embeds and reranks off-box
    "retrieve_evidence": (True, False, True, False),  # this server's own store, closed domain
    "get_index_state": (True, False, True, False),  # likewise
    "index_chunk": (False, False, True, True),  # replaces a moment; others can find it
    "create_text_embedding": (True, False, True, True),  # writes nothing, calls the gateway
    "reindex": (False, False, True, True),  # re-embeds in place, via the gateway
    "delete_content": (False, True, True, False),  # removes for good; own store, no gateway
    "clear_index": (False, True, True, False),  # removes a whole tenant; own store
    "select_embedding_model": (False, False, True, False),  # one row of own store, empty index only
}

# Tools that are deliberately not advertised because another tool covers them. Named individually so a
# reintroduction has to argue with this list rather than slip in as "one more tool".
FOLDED_IN = {
    "rerank_results": "search reranks its own candidate pool",
    "list_chunks_in_time_range": "retrieve_evidence takes from_ns/to_ns instead of a chunk_id",
}


def _advertised_tools() -> dict:
    async def collect():
        async with Client(search_server.mcp) as client:
            return {tool.name: tool for tool in await client.list_tools()}

    return asyncio.run(collect())


TOOLS = _advertised_tools()


def test_the_server_advertises_exactly_the_intended_tools():
    assert set(TOOLS) == set(EXPECTED_TOOLS)


@pytest.mark.parametrize("name", sorted(FOLDED_IN))
def test_a_folded_in_capability_is_not_advertised_as_its_own_tool(name):
    assert name not in TOOLS, f"{name} is back as a tool, but {FOLDED_IN[name]}"


@pytest.mark.parametrize("name", sorted(EXPECTED_TOOLS))
def test_each_tool_is_risk_tiered_as_intended(name):
    annotations = TOOLS[name].annotations
    actual = (
        annotations.read_only_hint,
        annotations.destructive_hint,
        annotations.idempotent_hint,
        annotations.open_world_hint,
    )
    assert actual == EXPECTED_TOOLS[name], (
        f"{name} advertises (readOnly, destructive, idempotent, openWorld)={actual}, expected {EXPECTED_TOOLS[name]}"
    )


def test_search_owns_the_only_required_free_text_argument():
    """search is the only tool that takes a query, which is what makes the other read tools
    address-based: neither retrieve_evidence nor get_index_state can be used to search by description."""
    with_a_query = {name for name, tool in TOOLS.items() if "query" in tool.input_schema.get("properties", {})}
    assert with_a_query == {"search"}


def test_retrieve_evidence_requires_only_the_asset_it_resolves():
    """Its two modes are chunk_id or from_ns/to_ns, so none of the three can be schema-required; the
    handler enforces exactly-one instead, which a schema cannot express."""
    schema = TOOLS["retrieve_evidence"].input_schema

    assert set(schema.get("required", [])) == {"content_id"}
    assert {"chunk_id", "from_ns", "to_ns"} <= set(schema["properties"])


def test_reindex_has_one_scope_and_so_no_scope_argument():
    """Only moment embeddings exist, so there is nothing for a scope to choose between, and the
    report carries that one pass alone."""
    assert set(TOOLS["reindex"].input_schema["properties"]) == {
        "model",
        "tenant",
        "job_id",
        "limit",
    }
    assert set(TOOLS["reindex"].output_schema["properties"]) == {"chunks"}


# clear_index destroys a whole partition, so it never falls back to one the caller did not name.
_TENANT_REQUIRED = {"clear_index"}


@pytest.mark.parametrize("name", sorted(set(EXPECTED_TOOLS) - _TENANT_REQUIRED))
def test_every_tenant_argument_is_optional_and_falls_back_to_the_deployment(name):
    schema = TOOLS[name].input_schema

    assert "tenant" not in schema.get("required", [])
    assert schema["properties"]["tenant"].get("default") is None


@pytest.mark.security
def test_clearing_an_index_names_its_tenant_twice_with_no_default():
    schema = TOOLS["clear_index"].input_schema

    assert set(schema["required"]) == {"tenant", "confirm_tenant"}
    assert "default" not in schema["properties"]["tenant"]
    assert "default" not in schema["properties"]["confirm_tenant"]


@pytest.mark.security
@pytest.mark.parametrize(
    ("tool", "argument", "required"),
    [
        ("search", "model_id", False),
        ("index_chunk", "model_id", False),
        ("select_embedding_model", "model_id", True),
    ],
)
def test_model_id_is_the_one_name_for_a_model_argument(tool, argument, required):
    schema = TOOLS[tool].input_schema
    string = next(
        (option for option in schema["properties"][argument].get("anyOf", []) if option["type"] == "string"),
        schema["properties"][argument],
    )

    assert (argument in schema.get("required", [])) is required
    assert string["maxLength"] == contracts.MAX_MODEL_ID_LENGTH


@pytest.mark.parametrize(
    ("tool", "which"),
    [("search", "reranker"), ("select_embedding_model", "embedding model"), ("index_chunk", "embedding model")],
)
def test_each_model_id_says_which_model_it_means(tool, which):
    description = TOOLS[tool].input_schema["properties"]["model_id"]["description"]

    assert which in description


# How much work one call may ask for, per argument that decides it. Advertised rather than enforced
# only in the handler: a ceiling in the schema is a ceiling the calling model can read and size its
# request to, and a request over it is refused before it occupies the server at all.
ADVERTISED_CEILINGS = [
    ("search", "query", "maxLength", contracts.MAX_QUERY_LENGTH),
    ("index_chunk", "bundles", "maxItems", contracts.MAX_BUNDLES_PER_CALL),
    ("create_text_embedding", "text", "maxLength", contracts.MAX_EMBED_TEXT_LENGTH),
    ("reindex", "limit", "maximum", contracts.MAX_REINDEX_LIMIT),
]


@pytest.mark.security
@pytest.mark.parametrize(("tool", "argument", "keyword", "ceiling"), ADVERTISED_CEILINGS)
def test_every_argument_that_decides_a_calls_cost_advertises_its_ceiling(tool, argument, keyword, ceiling):
    schema = TOOLS[tool].input_schema["properties"][argument]
    assert schema.get(keyword) == ceiling


@pytest.mark.security
@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("search", {"query": "x" * (contracts.MAX_QUERY_LENGTH + 1)}),
        (
            "index_chunk",
            {"bundles": [{"content_id": "a" * 64}] * (contracts.MAX_BUNDLES_PER_CALL + 1)},
        ),
        ("create_text_embedding", {"text": "x" * (contracts.MAX_EMBED_TEXT_LENGTH + 1)}),
        ("reindex", {"limit": contracts.MAX_REINDEX_LIMIT + 1}),
    ],
)
def test_a_call_over_its_ceiling_is_refused_before_any_work_starts(tool, arguments):
    """The refusal has to come from the schema, not from the handler noticing part-way through: these
    are the write and gateway paths, so a request accepted and then abandoned has already spent model
    calls and, for index_chunk, already committed rows."""

    async def call():
        async with Client(search_server.mcp) as client:
            await client.call_tool(tool, arguments)

    with pytest.raises(ToolError, match="validation error"):
        asyncio.run(call())


@pytest.mark.security
def test_only_the_two_deleting_tools_are_destructive():
    destructive = {name for name, tool in TOOLS.items() if tool.annotations.destructive_hint}
    assert destructive == {"delete_content", "clear_index"}


@pytest.mark.security
def test_the_only_http_route_is_the_health_probe():
    """MCP is the interface. A REST mirror of the tools would be a second entry point, and
    every route added here is a second entry point to keep in step with its tool."""
    paths = {path for route in search_server.app.routes if isinstance(path := getattr(route, "path", None), str)}

    assert "/health" in paths
    assert not [path for path in paths if path.startswith("/v1")], f"REST routes are back: {paths}"


class _IdlePool:
    async def open(self):
        pass

    async def close(self):
        pass


def test_a_post_to_mcp_is_answered_with_one_json_body_not_an_event_stream(monkeypatch):
    """sse-starlette cancels every event-stream response as soon as uvicorn receives SIGTERM, which
    cuts off a call in flight; a JSON body is an ordinary response uvicorn lets finish before it
    stops (tests/integration/test_shutdown_drains_in_flight_calls.py drives the real shutdown)."""
    monkeypatch.setattr(search_server.db, "pool", _IdlePool())

    async def post():
        async with search_server.app.router.lifespan_context(search_server.app):
            transport = httpx.ASGITransport(app=search_server.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
                return await client.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
                    headers={"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": "2025-06-18"},
                )

    response = asyncio.run(post())

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert set(EXPECTED_TOOLS) == {tool["name"] for tool in response.json()["result"]["tools"]}


def test_no_field_a_result_may_omit_is_advertised_as_required():
    """Dropping a null field from a payload is only safe while no such field is schema-required.

    Result models omit their null fields, so a reader is not handed keys it has to rule out. That
    makes the payload a subset of what the schema declares, and the subset is only valid while every
    omittable field is optional. A field given both a null default and a required position would
    advertise a guarantee the serializer then breaks, and the caller that trusts the schema is an
    external model, which fails by misreading the result rather than by raising.
    """
    offenders = {}
    for model in _all_subclasses(contracts.OmitNullFields):
        required = set(model.model_json_schema().get("required", []))
        omittable = {
            name
            for name, field in model.model_fields.items()
            if field.default is None and name not in model.always_present
        }
        if required & omittable:
            offenders[model.__name__] = sorted(required & omittable)

    assert not offenders, f"required fields that serialization would drop: {offenders}"


def test_every_result_model_declares_whether_it_omits_its_nulls():
    """Two behaviors for null fields coexist deliberately, so each model has to say which it uses.

    A shape read once per item omits its nulls, because a redundant key there is paid for on every
    element of a list the caller does not bound. A shape read once per call keeps them, because the
    saving is a handful of keys and on the diagnostic tools the null is the answer being asked for.
    Both are defensible; what is not is leaving the choice to whichever model a new one was copied
    from. Every model keeping its nulls is named below with the reason, so adding a result model means
    joining a side on purpose, and a model that changes sides has to delete its reason to do it.
    """
    keeping, omitting = set(KEEPS_ITS_NULLS), _all_subclasses(contracts.OmitNullFields)
    has_a_null = {
        name
        for name, model in _result_models().items()
        if any(field.default is None for field in model.model_fields.values())
    }
    undeclared = has_a_null - keeping - {model.__name__ for model in omitting}
    contradictory = keeping & {model.__name__ for model in omitting}
    stale = keeping - has_a_null

    assert has_a_null, "found no result models with nullable fields; the scan is broken, not clean"
    assert not undeclared, (
        f"result models with nullable fields that declare neither behavior: {sorted(undeclared)}. "
        "Subclass OmitNullFields, or add it to KEEPS_ITS_NULLS with the reason its null is worth "
        "sending."
    )
    assert not contradictory, (
        f"models listed as keeping their nulls while inheriting the omitting base: {sorted(contradictory)}"
    )
    assert not stale, f"KEEPS_ITS_NULLS names models with no nullable field left to keep: {sorted(stale)}"
