# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The connection pool belongs to the running web application, not to the MCP server object.

A client connected in memory enters the MCP server's own lifespan, and a pool that has been closed
cannot be reopened, so a pool opened there would be spent by the first test client or in-process
caller. The pool opens when the ASGI application starts, before it serves a request, and closes
after the MCP session manager has shut down, so no in-flight call loses its connection.
"""

from contextlib import asynccontextmanager

import pytest
from fastmcp import Client

from search import search_server


class _RecordingPool:
    def __init__(self, events: list[str], open_error: Exception | None = None):
        self._events = events
        self._open_error = open_error

    async def open(self) -> None:
        self._events.append("pool opened")
        if self._open_error is not None:
            raise self._open_error

    async def close(self) -> None:
        self._events.append("pool closed")


@pytest.fixture
def events(monkeypatch) -> list[str]:
    recorded: list[str] = []
    monkeypatch.setattr(search_server.db, "pool", _RecordingPool(recorded))
    return recorded


@pytest.fixture
def mcp_lifespan(monkeypatch, events):
    @asynccontextmanager
    async def recording(_app):
        events.append("mcp started")
        try:
            yield
        finally:
            events.append("mcp stopped")

    monkeypatch.setattr(search_server, "_mcp_lifespan", recording)


async def _serve():
    async with search_server.app.router.lifespan_context(search_server.app):
        pass


async def test_an_in_memory_client_does_not_open_or_close_the_pool(events):
    for _ in range(2):
        async with Client(search_server.mcp) as client:
            await client.list_tools()

    assert events == []


async def test_the_pool_is_open_before_the_mcp_server_starts_and_closed_after_it_stops(
    events,
    mcp_lifespan,
):
    await _serve()

    assert events == ["pool opened", "mcp started", "mcp stopped", "pool closed"]


async def test_the_pool_is_closed_when_serving_fails(events, mcp_lifespan):
    with pytest.raises(RuntimeError, match="serving failed"):
        async with search_server.app.router.lifespan_context(search_server.app):
            raise RuntimeError("serving failed")

    assert events == ["pool opened", "mcp started", "mcp stopped", "pool closed"]


async def test_an_application_whose_pool_cannot_open_does_not_start_serving(
    monkeypatch,
    events,
    mcp_lifespan,
):
    monkeypatch.setattr(
        search_server.db,
        "pool",
        _RecordingPool(events, open_error=RuntimeError("pool unavailable")),
    )

    with pytest.raises(RuntimeError, match="pool unavailable"):
        await _serve()

    assert "mcp started" not in events


async def test_the_application_serves_the_mcp_endpoint_while_its_lifespan_is_open(events):
    async with search_server.app.router.lifespan_context(search_server.app):
        assert events == ["pool opened"]
        assert [path for route in search_server.app.routes if (path := getattr(route, "path", None)) == "/mcp"] == [
            "/mcp"
        ]
    assert events == ["pool opened", "pool closed"]
