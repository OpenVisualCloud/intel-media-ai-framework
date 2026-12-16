# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A call in flight when the server is told to stop finishes and is answered, against the real
application under real uvicorn and a real Postgres.

Uvicorn waits for open connections before it stops, but sse-starlette cancels every event-stream
response as soon as uvicorn receives SIGTERM, and the stateless transport then cancels the handler
behind it. A rolling deploy cut a 9-12 s search off mid-call that way, so the server answers each
POST with one JSON body instead, which uvicorn lets finish.

The server runs in its own process (slow_gateway_server.py), because SIGTERM is process-wide and
sse-starlette's shutdown flag is process-global; setting either here would reach every later test.
"""

import asyncio
import os
import pathlib
import signal
import socket
import subprocess
import sys

import httpx
import pytest

from .slow_gateway_server import EMBEDDING_STARTED

_SERVER_SCRIPT = pathlib.Path(__file__).with_name("slow_gateway_server.py")
_TESTS_DIR = _SERVER_SCRIPT.parent.parent
_SLOW_EMBED_S = 3.0
_STARTUP_TIMEOUT_S = 30.0
_EXIT_TIMEOUT_S = 30.0


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
async def server(pg_container):
    port = _free_port()
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(_TESTS_DIR.parent / "src"), str(_TESTS_DIR)]),
        "PGHOST": pg_container.get_container_host_ip(),
        "PGPORT": str(pg_container.get_exposed_port(5432)),
        "PGDATABASE": pg_container.dbname,
        "PGUSER": pg_container.username,
        "PGPASSWORD": pg_container.password,
        "PG_POOL_MIN_SIZE": "1",
        "SLOW_EMBED_S": str(_SLOW_EMBED_S),
    }
    env.pop("PGVECTOR_PASSWORD", None)
    process = subprocess.Popen(
        [sys.executable, str(_SERVER_SCRIPT), str(port)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None and process.stderr is not None
    url = f"http://127.0.0.1:{port}"
    try:
        async with httpx.AsyncClient(trust_env=False) as client:
            deadline = asyncio.get_running_loop().time() + _STARTUP_TIMEOUT_S
            while True:
                assert process.poll() is None, process.stderr.read()
                try:
                    if (await client.get(f"{url}/health")).status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                assert asyncio.get_running_loop().time() < deadline, "server never became ready"
                await asyncio.sleep(0.2)
        yield process, url
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        process.stdout.close()
        process.stderr.close()


async def test_a_search_in_flight_at_sigterm_is_answered_and_traced_before_the_server_exits(
    server,
    conn,
):
    process, url = server
    tenant, job_id = "shutdown-drain", "shutdown-drain-job"
    call = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "search", "arguments": {"query": "a red car", "tenant": tenant, "job_id": job_id}},
    }

    async with httpx.AsyncClient(trust_env=False, timeout=_EXIT_TIMEOUT_S) as client:
        in_flight = asyncio.create_task(
            client.post(
                f"{url}/mcp",
                json=call,
                headers={"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": "2025-06-18"},
            )
        )
        marker = await asyncio.wait_for(asyncio.to_thread(process.stdout.readline), _STARTUP_TIMEOUT_S)
        assert marker.strip() == EMBEDDING_STARTED
        process.send_signal(signal.SIGTERM)
        response = await in_flight

    returncode = await asyncio.to_thread(process.wait, _EXIT_TIMEOUT_S)
    server_log = process.stderr.read()

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    envelope = response.json()
    assert envelope["result"]["isError"] is False, envelope
    assert envelope["result"]["structuredContent"]["chunks"] == []
    assert returncode in (0, -signal.SIGTERM)
    assert "ASGI callable returned without completing response" not in server_log
    cursor = await conn.execute(
        "SELECT count(*) FROM search_trace WHERE tenant = %s AND job_id = %s",
        (tenant, job_id),
    )
    assert await cursor.fetchone() == (1,)
