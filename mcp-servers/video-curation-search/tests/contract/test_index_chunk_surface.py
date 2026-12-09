# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""index_chunk advertises a typed bundle schema while still judging each bundle on its own.

A caller can validate a bundle against the advertised schema before sending it, so the schema has to
name the three variants and the media-processing results each carries. The handler must still receive
an invalid bundle rather than the whole call being refused at the schema, because one bad moment may
cost only itself.
"""

import asyncio
import json
from contextlib import asynccontextmanager
from typing import get_args

import httpx
import jsonschema
import pytest
import vectors
from fastmcp import Client
from fastmcp.exceptions import ToolError
from mcp.server.transport_security import DEFAULT_MAX_REQUEST_BODY_SIZE
from media_payloads import (
    SOURCE_ID,
    caption_of,
    detect_objects_of,
    encoded_size,
    event_bundle,
    failed_own_caption,
    frame,
    frame_bundle,
    segment_bundle,
    sized_bundle,
    transcript_segment,
    video_event,
    worst_case_frame_bundle,
)

from search import contracts, search_server
from search.fuse import fuse_chunk

# What a call carries besides its bundles: the JSON-RPC envelope, the separators between bundles, and
# the other arguments at their longest, tenant included.
_REQUEST_HEADROOM_BYTES = 256 * 1024


def _tool(name: str):
    async def collect():
        async with Client(search_server.mcp) as client:
            return {tool.name: tool for tool in await client.list_tools()}

    return asyncio.run(collect())[name]


INDEX_CHUNK = _tool("index_chunk")


def _output_schema(tool) -> dict:
    assert tool.output_schema is not None
    return tool.output_schema


BUNDLE_ITEMS = INDEX_CHUNK.input_schema["properties"]["bundles"]["items"]
VARIANTS = BUNDLE_ITEMS["anyOf"]


def _upstream_built_bundles() -> dict[str, dict]:
    sampled = frame("frm_1s", 1_000_000_000)
    event = video_event("evt_1", 0, 2_000_000_000)
    return {
        "frame": frame_bundle(
            sampled,
            caption_of(sampled["artifact"], "A dog."),
            detect_objects_of(sampled["artifact"], "dog"),
        ),
        "event": event_bundle(event, caption_of(event["thumbnail"], "A cut.")),
        "transcript_segment": segment_bundle(
            transcript_segment("segment-0", "hello", "aud_1", 0, 1_000_000_000),
        ),
    }


def test_the_bundle_schema_is_the_three_moment_variants():
    required = sorted(tuple(sorted(variant["required"])) for variant in VARIANTS)

    assert required == sorted(
        [
            ("execution", "frame", "source"),
            ("event", "execution", "source"),
            ("audio_artifact", "execution", "source", "transcript_segment"),
        ]
    )


@pytest.mark.security
def test_every_variant_refuses_fields_it_does_not_declare():
    assert all(variant.get("unevaluatedProperties") is False for variant in VARIANTS)
    assert all(variant["properties"]["source"].get("unevaluatedProperties") is False for variant in VARIANTS)


@pytest.mark.parametrize("kind", ["frame", "event", "transcript_segment"])
def test_a_bundle_built_from_upstream_results_validates_against_the_advertised_schema(kind):
    jsonschema.validate(_upstream_built_bundles()[kind], BUNDLE_ITEMS)


@pytest.mark.security
@pytest.mark.parametrize(
    "malformed",
    [
        {**_upstream_built_bundles()["frame"], "transcript": {"segments": []}},
        {**_upstream_built_bundles()["frame"], "classification": "public"},
        {k: v for k, v in _upstream_built_bundles()["transcript_segment"].items() if k != "execution"},
    ],
    ids=["attached transcript", "own classification", "no execution"],
)
def test_a_malformed_bundle_fails_the_advertised_schema(malformed):
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(malformed, BUNDLE_ITEMS)


@pytest.mark.security
@pytest.mark.parametrize(
    ("location", "bound"),
    [
        (("frame", "frame_caption", "data", "observations", "description"), ("maxLength", 10_000)),
        (("transcript_segment", "transcript_segment", "text"), ("maxLength", 1024)),
        (("frame", "detect_objects", "data", "images", "detections"), ("maxItems", 256)),
        (("frame", "detect_objects", "data", "images"), ("maxItems", 32)),
        (("frame", "frame_caption", "data", "observations"), ("maxItems", 64)),
    ],
)
def test_the_upstream_bounds_are_advertised(location, bound):
    kind, *path = location
    (node,) = [variant for variant in VARIANTS if kind in variant["required"]]
    for name in path:
        node = node["properties"][name]
        node = next((b for b in node.get("anyOf", [node]) if b.get("type") != "null"), node)
        node = node.get("items", node) if name != path[-1] else node
    keyword, value = bound
    assert node[keyword] == value


@pytest.mark.security
def test_job_id_is_an_optional_bounded_string():
    schema = INDEX_CHUNK.input_schema
    assert "job_id" not in schema.get("required", [])
    (branch,) = [b for b in schema["properties"]["job_id"]["anyOf"] if b.get("type") == "string"]
    assert (branch["minLength"], branch["maxLength"]) == (1, contracts.MAX_JOB_ID_LENGTH)


def test_the_result_advertises_the_reason_code_vocabulary():
    entry = _output_schema(INDEX_CHUNK)["properties"]["results"]["items"]
    reason_code = entry["properties"]["reason_code"]
    (branch,) = [b for b in reason_code["anyOf"] if b.get("type") != "null"]
    assert sorted(branch["enum"]) == sorted(contracts.REASON_CODES)


def test_an_upstream_failure_is_a_failure_code_and_is_described_to_the_agent():
    assert "upstream_failed" in get_args(contracts.FailReasonCode)
    properties = _output_schema(INDEX_CHUNK)["properties"]["results"]["items"]["properties"]
    description = properties["reason_code"]["description"]
    assert '"upstream_failed"' in description
    assert "only when it is retryable" in description
    assert "only the entries that succeeded, if any remain" in description
    assert "without that result" in description


def test_the_bundle_description_says_a_failed_caption_fails_its_moment():
    """The agent reads this before deriving anything, so it must not promise to index a moment
    around a caption that failed upstream."""
    description = INDEX_CHUNK.input_schema["properties"]["bundles"]["description"]
    assert "ignored" not in description
    assert "fails that entry as upstream_failed" in description


@pytest.fixture
def stubbed_writes(monkeypatch):
    """The indexing record kwargs each call opened with; every write and embedding is stubbed."""
    records: list[dict] = []

    async def create(conn, **kwargs):
        records.append(kwargs)
        return "record-1"

    async def ingest(conn, descriptor, *args, **kwargs):
        return 1

    async def embed(texts, profile, is_query=False):
        return [vectors.constant() for _ in texts]

    class Connection:
        async def commit(self):
            return None

    @asynccontextmanager
    async def acquire(timeout=None):
        yield Connection()

    monkeypatch.setattr(search_server.db, "acquire", acquire)
    monkeypatch.setattr(search_server.sw, "create_indexing_record", create)
    monkeypatch.setattr(search_server, "ingest_chunk", ingest)
    monkeypatch.setattr(search_server, "generate_embeddings_batched", embed)
    return records


def _call_index_chunk(bundles) -> dict:
    async def call():
        async with Client(search_server.mcp) as client:
            return await client.call_tool(
                "index_chunk",
                {"bundles": bundles, "classification": "public"},
            )

    structured = asyncio.run(call()).structured_content
    assert structured is not None
    return structured


def test_an_invalid_bundle_reaches_the_handler_instead_of_failing_the_call(stubbed_writes):
    bundles = [{"not": "a bundle"}, _upstream_built_bundles()["frame"]]

    result = _call_index_chunk(bundles)

    assert [entry["status"] for entry in result["results"]] == ["failed", "indexed"]
    assert result["results"][0]["reason_code"] == "malformed_bundle"


def test_an_upstream_failure_reaches_the_agent_naming_its_moment_and_retryability(stubbed_writes):
    """Over the protocol, as an agent receives it: the entry names the frame to recaption, and the
    record lists it under the same key."""
    sampled = frame("frm_wire", 1_000_000_000)
    failed = frame_bundle(sampled, failed_own_caption(sampled["artifact"]))

    result = _call_index_chunk([failed, _upstream_built_bundles()["frame"]])

    entry = result["results"][0]
    assert (entry["status"], entry["reason_code"], entry["chunk_id"]) == (
        "failed",
        "upstream_failed",
        "frame:frm_wire",
    )
    assert "error 'VLM_TIMEOUT', retryable True" in entry["reason"]
    assert result["results"][1]["status"] == "indexed"
    assert stubbed_writes[0]["outcomes"] == [
        {
            "bundle": 0,
            "content_id": SOURCE_ID,
            "chunk_id": "frame:frm_wire",
            "status": "failed",
            "reason_code": "upstream_failed",
        }
    ]


@pytest.mark.parametrize(
    "entry",
    ["a frame", 42, 1.5, None, True, [], [{"frame": {}}]],
    ids=["string", "integer", "number", "null", "boolean", "empty array", "array"],
)
def test_an_entry_that_is_not_an_object_fails_alone_and_its_sibling_is_indexed(
    stubbed_writes,
    entry,
):
    result = _call_index_chunk([entry, _upstream_built_bundles()["frame"]])

    assert (result["indexed"], result["skipped"], result["failed"]) == (1, 0, 1)
    failed, indexed = result["results"]
    assert (failed["status"], failed["reason_code"], failed["reason"]) == (
        "failed",
        "malformed_bundle",
        "malformed bundle: bundle is not an object",
    )
    assert failed.get("chunk_id") is None
    assert indexed["status"] == "indexed"
    (record,) = stubbed_writes
    assert record["bundle_count"] == 2
    assert record["outcomes"] == [
        {
            "bundle": 0,
            "content_id": None,
            "chunk_id": None,
            "status": "failed",
            "reason_code": "malformed_bundle",
        }
    ]


@pytest.mark.security
@pytest.mark.parametrize(
    "bundles",
    ["not a list", {"frame": {}}, [], [{"not": "a bundle"}] * (contracts.MAX_BUNDLES_PER_CALL + 1)],
    ids=["string", "object", "empty", "over the ceiling"],
)
def test_a_bundles_argument_that_is_not_a_bounded_list_still_fails_the_call(
    stubbed_writes,
    bundles,
):
    with pytest.raises(ToolError):
        _call_index_chunk(bundles)

    assert stubbed_writes == []


@pytest.mark.security
def test_the_largest_call_allowed_fits_under_the_transports_request_body_limit():
    """The MCP transport refuses a body over its limit before the handler runs, so the call fails as a
    whole with no per-bundle outcomes. Every call within both bounds has to fit under it."""
    largest = contracts.MAX_BUNDLES_PER_CALL * contracts.MAX_BUNDLE_BYTES + _REQUEST_HEADROOM_BYTES

    assert largest <= DEFAULT_MAX_REQUEST_BODY_SIZE


def test_a_frame_bundle_at_upstreams_own_bounds_fits_the_bundle_limit():
    bundle = worst_case_frame_bundle()

    assert encoded_size(bundle) <= contracts.MAX_BUNDLE_BYTES
    assert fuse_chunk(bundle)["chunk_id"]


def test_the_advertised_bundles_argument_states_the_per_bundle_size_limit():
    description = INDEX_CHUNK.input_schema["properties"]["bundles"]["description"]

    assert f"{contracts.MAX_BUNDLE_BYTES // 1024} KiB" in description
    assert "only" in description and "own image" in description


@pytest.mark.security
def test_a_bundle_over_the_size_limit_fails_alone_and_its_sibling_is_indexed(stubbed_writes):
    oversized = sized_bundle(_upstream_built_bundles()["frame"], contracts.MAX_BUNDLE_BYTES + 1)

    result = _call_index_chunk([oversized, _upstream_built_bundles()["transcript_segment"]])

    failed, indexed = result["results"]
    assert (failed["status"], failed["reason_code"]) == ("failed", "bundle_too_large")
    assert indexed["status"] == "indexed"
    (record,) = stubbed_writes
    assert record["outcomes"][0]["reason_code"] == "bundle_too_large"


class _IdlePool:
    async def open(self):
        pass

    async def close(self):
        pass


def _post_index_chunk(monkeypatch, arguments: dict) -> tuple[int, httpx.Response]:
    monkeypatch.setattr(search_server.db, "pool", _IdlePool())
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "index_chunk", "arguments": arguments},
    }
    body = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    async def post():
        async with search_server.app.router.lifespan_context(search_server.app):
            transport = httpx.ASGITransport(app=search_server.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
                return await client.post(
                    "/mcp",
                    content=body,
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                        "MCP-Protocol-Version": "2025-06-18",
                    },
                )

    return len(body), asyncio.run(post())


def _largest_call() -> dict:
    """A call at both bounds: the most bundles, each of the largest size, and the longest job_id."""
    return {
        "bundles": [
            sized_bundle(frame_bundle(frame(f"frm_{i}", i * 1_000_000_000)), contracts.MAX_BUNDLE_BYTES)
            for i in range(contracts.MAX_BUNDLES_PER_CALL)
        ],
        "classification": "public",
        "tenant": "t" * 256,
        "job_id": "j" * contracts.MAX_JOB_ID_LENGTH,
    }


@pytest.mark.security
def test_the_largest_call_allowed_reaches_the_handler_over_http(monkeypatch, stubbed_writes):
    size, response = _post_index_chunk(monkeypatch, _largest_call())

    assert size <= DEFAULT_MAX_REQUEST_BODY_SIZE
    assert response.status_code == 200
    result = response.json()["result"]["structuredContent"]
    assert (result["indexed"], result["failed"]) == (0, 0)
    assert result["skipped"] == contracts.MAX_BUNDLES_PER_CALL
    assert len(stubbed_writes) == 1


@pytest.mark.security
def test_a_body_over_the_transports_limit_is_refused_before_the_handler(monkeypatch, stubbed_writes):
    """The control for the test above: the limit is real in this application, so passing there is
    the bounds fitting rather than nothing being enforced."""
    arguments = _largest_call()
    arguments["bundles"] = arguments["bundles"] * 2

    size, response = _post_index_chunk(monkeypatch, arguments)

    assert size > DEFAULT_MAX_REQUEST_BODY_SIZE
    assert response.status_code == 413
    assert stubbed_writes == []
