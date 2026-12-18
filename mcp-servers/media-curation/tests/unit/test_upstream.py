# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp.types import CallToolResult, TextContent

from curation import limits, upstream
from curation.upstream import McpToolCaller, call_media, call_once
from tests.fakes import media_error


def _server() -> FastMCP:
    server = FastMCP("stand-in")

    @server.tool()
    def envelope_error() -> CallToolResult:
        payload = media_error("detect_objects", "CAPACITY_EXCEEDED", True)
        return CallToolResult(
            content=[TextContent(type="text", text="failed")],
            structured_content=payload,
            is_error=True,
        )

    @server.tool()
    def ok(value: int) -> dict:
        return {"status": "ok", "data": {"value": value}, "error": None}

    @server.tool()
    def refuses() -> dict:
        raise ToolError("the request names an unknown profile")

    @server.tool()
    def refuses_the_model() -> dict:
        raise ToolError(f"{limits.EMBEDDING_MODEL_MISMATCH}: model_id 'a' is not tenant 't''s embedding model")

    return server


async def test_an_upstream_error_envelope_is_returned_not_raised():
    payload = await McpToolCaller(_server()).call("envelope_error", {}, 10)
    assert payload["status"] == "error"
    assert payload["error"]["code"] == "CAPACITY_EXCEEDED"
    assert upstream.is_retryable(payload)


async def test_a_successful_structured_result_is_returned():
    payload = await McpToolCaller(_server()).call("ok", {"value": 3}, 10)
    assert payload["data"] == {"value": 3}


async def test_a_refused_call_becomes_a_permanent_error():
    payload = await McpToolCaller(_server()).call("refuses", {}, 10)
    assert payload["error"]["code"] == upstream.REFUSED
    assert "unknown profile" in payload["error"]["message"]
    assert not upstream.is_retryable(payload)


async def test_a_refusal_keeps_its_text_from_the_first_character():
    """A job recognises search's embedding model refusal by how its text begins."""
    payload = await McpToolCaller(_server()).call("refuses_the_model", {}, 10)
    assert payload["error"]["code"] == upstream.REFUSED
    assert payload["error"]["message"].startswith(f"{limits.EMBEDDING_MODEL_MISMATCH}: ")


async def test_invalid_arguments_become_a_permanent_error():
    payload = await McpToolCaller(_server()).call("ok", {"value": "three"}, 10)
    assert payload["error"]["code"] == upstream.REFUSED
    assert not upstream.is_retryable(payload)


async def test_tool_names_lists_what_the_server_offers():
    names = await McpToolCaller(_server()).tool_names(10)
    assert names is not None and {"ok", "refuses", "envelope_error"} <= names


async def test_tool_names_of_an_unreachable_server_is_unknown_not_an_error():
    assert await McpToolCaller("http://127.0.0.1:9/mcp").tool_names(5) is None


async def test_tool_names_gives_up_at_its_timeout():
    async def never_answers(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.read()
        writer.close()

    listener = await asyncio.start_server(never_answers, "127.0.0.1", 0)
    port = listener.sockets[0].getsockname()[1]
    async with listener:
        started = asyncio.get_running_loop().time()
        assert await McpToolCaller(f"http://127.0.0.1:{port}/mcp").tool_names(0.5) is None
        assert asyncio.get_running_loop().time() - started < 5


async def test_an_unreachable_server_becomes_a_retryable_error():
    payload = await McpToolCaller("http://127.0.0.1:9/mcp").call("ok", {"value": 1}, 5)
    assert payload["error"]["code"] == upstream.UNREACHABLE
    assert upstream.is_retryable(payload)


class _Scripted:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    async def call(self, tool, arguments, timeout_s):
        self.calls.append((tool, arguments, timeout_s))
        return self.answers.pop(0)


async def test_call_media_gives_up_after_the_configured_attempts():
    failure = media_error("caption_image", "VLM_TIMEOUT", True)
    caller = _Scripted(failure, failure, failure)
    payload = await call_media(caller, "caption_image", "cur:j:u:caption:00", {}, 300, attempts=3)
    assert payload is failure
    assert [c[1]["idempotency_key"] for c in caller.calls] == [
        "cur:j:u:caption:00:a0",
        "cur:j:u:caption:00:a1",
        "cur:j:u:caption:00:a2",
    ]
    assert all(c[2] > 300 for c in caller.calls)


async def test_call_once_retries_only_an_unreachable_server():
    refused = upstream.error_envelope(upstream.REFUSED, "no", retryable=False)
    caller = _Scripted(refused)
    assert await call_once(caller, "index_chunk", {}, 10) is refused
    assert len(caller.calls) == 1

    unreachable = upstream.error_envelope(upstream.UNREACHABLE, "down", retryable=True)
    caller = _Scripted(unreachable, {"indexed": 1})
    assert await call_once(caller, "index_chunk", {}, 10) == {"indexed": 1}
    assert len(caller.calls) == 2


@pytest.mark.security
async def test_a_key_over_the_upstream_limit_is_refused():
    with pytest.raises(ValueError, match="over the upstream limit"):
        await call_media(_Scripted(), "x", "k" * 300, {}, 10)
