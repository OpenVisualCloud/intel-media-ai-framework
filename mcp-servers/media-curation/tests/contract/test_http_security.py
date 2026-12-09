# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The HTTP surface's disclosure guards: the Host/Origin check against DNS rebinding, a health answer that
does not repeat the database driver's text, and masked tool error details. No database is needed."""

import asyncio
import json
import socket

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from curation import config, server

pytestmark = pytest.mark.security


class _Response:
    def __init__(self, status_code: int, body: bytes) -> None:
        self.status_code = status_code
        self.body = body

    def json(self):
        return json.loads(self.body)


def _get(path: str, headers: dict[str, str]) -> _Response:
    """One GET straight into the ASGI app, without its lifespan: the pool stays closed, so /health finds
    the database unreachable."""
    headers = {"host": "localhost", **{name.lower(): value for name, value in headers.items()}}
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(name.encode(), value.encode()) for name, value in headers.items()],
        "client": ("127.0.0.1", 50000),
        "server": ("0.0.0.0", 8000),
    }
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(server.app(scope, receive, send))
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    return _Response(status, b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body"))


@pytest.mark.parametrize("path", ["/mcp", "/health"])
def test_a_host_name_outside_the_list_is_misdirected_on_every_route(path):
    """A page that rebinds its own domain to 127.0.0.1 still sends that domain as Host."""
    assert _get(path, {"Host": "rebind.example:8766"}).status_code == 421


def test_a_foreign_browser_origin_is_forbidden():
    assert _get("/health", {"Origin": "https://attacker.example"}).status_code == 403


@pytest.mark.parametrize("host", ["localhost:8766", "127.0.0.1:18766", f"{socket.gethostname()}:8000"])
def test_health_reports_an_unreachable_database_without_the_drivers_text(host):
    """Loopback on any port and this machine's own name pass the guard; the reason is fixed text."""
    response = _get("/health", {"Host": host})
    assert (response.status_code, response.json()) == (503, {"status": "unhealthy", "reason": "database unreachable"})


@pytest.mark.parametrize("raw", ["a,,b", "*", "a, *"])
def test_an_allowed_list_that_would_switch_the_check_off_is_refused(raw, monkeypatch):
    monkeypatch.setenv("CURATION_MCP_HTTP_ALLOWED_HOSTS", raw)
    with pytest.raises(ValueError, match="CURATION_MCP_HTTP_ALLOWED_HOSTS"):
        config._http_names("CURATION_MCP_HTTP_ALLOWED_HOSTS")  # pylint: disable=protected-access


def test_an_unexpected_failure_reaches_the_caller_without_its_text(monkeypatch):
    async def down(_job_id):
        raise RuntimeError("connection to server at 10.0.0.7, port 5432 failed: password for agentuser")

    monkeypatch.setattr(server.store, "get", down)

    async def call():
        async with Client(server.mcp) as client:
            await client.call_tool("get_curation_job", {"job_id": "00000000-0000-0000-0000-000000000000"})

    with pytest.raises(ToolError) as raised:
        asyncio.run(call())
    assert "10.0.0.7" not in str(raised.value) and "agentuser" not in str(raised.value)
