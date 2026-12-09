# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The HTTP surface's two disclosure guards: the Host/Origin check against DNS rebinding, and masked error
details. Both run in-process, without a database."""

import asyncio
import socket

import httpx
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from search import config, search_server

pytestmark = pytest.mark.security

_TOOLS_LIST = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
_MCP_HEADERS = {"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": "2025-06-18"}


class _IdlePool:
    async def open(self):
        pass

    async def close(self):
        pass


def _send(method: str, path: str, headers: dict[str, str], monkeypatch, **kwargs) -> httpx.Response:
    monkeypatch.setattr(search_server.db, "pool", _IdlePool())

    async def send():
        async with search_server.app.router.lifespan_context(search_server.app):
            transport = httpx.ASGITransport(app=search_server.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
                return await client.request(method, path, headers=headers, **kwargs)

    return asyncio.run(send())


@pytest.mark.parametrize("path", ["/mcp", "/health"])
def test_a_host_name_outside_the_list_is_misdirected_on_every_route(path, monkeypatch):
    """A page that rebinds its own domain to 127.0.0.1 still sends that domain as Host."""
    response = _send("POST" if path == "/mcp" else "GET", path, {**_MCP_HEADERS, "Host": "rebind.example:8000"},
                     monkeypatch, json=_TOOLS_LIST)  # fmt: skip
    assert response.status_code == 421


def test_a_foreign_browser_origin_is_forbidden(monkeypatch):
    response = _send("POST", "/mcp", {**_MCP_HEADERS, "Origin": "https://attacker.example"}, monkeypatch,
                     json=_TOOLS_LIST)  # fmt: skip
    assert response.status_code == 403


@pytest.mark.parametrize("host", ["localhost:8000", "127.0.0.1:18000", f"{socket.gethostname()}:8000"])
def test_loopback_and_this_machines_own_name_are_answered_on_any_port(host, monkeypatch):
    """The Compose service name (the container's hostname) and a host port up.sh remapped need no entry."""
    response = _send("POST", "/mcp", {**_MCP_HEADERS, "Host": host}, monkeypatch, json=_TOOLS_LIST)
    assert response.status_code == 200


@pytest.mark.parametrize("raw", ["a,,b", "*", "a, *"])
def test_an_allowed_list_that_would_switch_the_check_off_is_refused(raw):
    with pytest.raises(ValueError, match="SEARCH_MCP_HTTP_ALLOWED_HOSTS"):
        config.parse_http_names(raw, "SEARCH_MCP_HTTP_ALLOWED_HOSTS")


def test_allowed_names_are_trimmed_and_deduplicated():
    assert config.parse_http_names(" svc.ns.svc , svc.ns.svc,svc", "X") == ("svc.ns.svc", "svc")
    assert not config.parse_http_names("  ", "X")


def test_an_unexpected_failure_reaches_the_caller_without_its_text(monkeypatch):
    async def gateway_down(_text, _profile):
        raise RuntimeError("POST http://10.0.0.7:4000/embeddings with key sk-123 refused")

    monkeypatch.setattr(search_server, "generate_embedding_reporting_truncation", gateway_down)

    async def call():
        async with Client(search_server.mcp) as client:
            await client.call_tool("create_text_embedding", {"text": "a painting"})

    with pytest.raises(ToolError) as raised:
        asyncio.run(call())
    assert "10.0.0.7" not in str(raised.value) and "sk-123" not in str(raised.value)


def test_a_refusal_written_for_the_caller_keeps_its_message():
    async def call():
        async with Client(search_server.mcp) as client:
            await client.call_tool("get_index_state", {"chunk_id": "c"})

    with pytest.raises(ToolError, match="needs a content_id"):
        asyncio.run(call())
