# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The Streamable HTTP transport, over a real socket and a real subprocess.

Two claims live here, and separating them is the point of the file:

- **What this repository owns.** That `python -m media_mcp` serves the media tools over HTTP at all,
  that it issues no session identifier, that it announces the workspace an agent must address, and
  that a modern-envelope request with no `MCP-Protocol-Version` header is refused rather than quietly
  answered on the handshake-era path. That last rung is the only protocol decision of ours.
- **What the pinned SDK does, pinned so a version bump cannot change it silently.** Origin and Host
  validation, `405` on GET and DELETE, `-32020` on a disagreeing routing header, `-32022` naming the
  versions served, `404` with `-32601`, and the modern result envelope fields. None of it is
  reimplemented here; all of it is what this server requires of the transport, so
  a dependency upgrade that dropped one would break a documented requirement with nothing else to
  catch it.

An in-process client cannot prove any of this: it shares objects with the server, so it cannot tell a
working transport from an absent one, and it never produces a header. No media runs — listing and
discovery touch no pipeline, which is what lets this run on a bare host. Progress notifications on the
response stream and cancellation by stream close both need a slow media operation, so they belong to
the fault layer in the pinned container rather than here.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import anyio
import httpx2 as httpx
import pytest
from mcp import Client
from mcp_types.version import HANDSHAKE_PROTOCOL_VERSIONS

from media_mcp.configuration import HTTP_PATH

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
MODERN = "2026-07-28"
META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
READY_PREFIX = "media-mcp: bound to "
STARTUP_TIMEOUT_SECONDS = 30
MEDIA_TOOLS = (
    "list_workspace_inputs",
    "probe_video",
    "probe_audio",
    "extract_audio",
    "sample_frames",
    "clip_video",
    "chunk_video",
)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _environment(workspace_root: Path, port: int) -> dict[str, str]:
    return {
        "MEDIA_MCP_WORKSPACE_ROOT": str(workspace_root),
        "MEDIA_MCP_SOURCE_STAGING_ROOT": str(workspace_root / "staging"),
        "MEDIA_MCP_TRANSPORT": "http",
        "MEDIA_MCP_HTTP_PORT": str(port),
        # The subprocess needs the package importable and nothing else from this shell.
        "PYTHONPATH": str(REPOSITORY_ROOT / "src"),
        "PATH": os.environ.get("PATH", ""),
    }


def _announcement(process: subprocess.Popen[str]) -> tuple[str, list[str]]:
    """The endpoint the server bound, and every line it announced before it.

    Read line by line rather than after exit, because the process is meant to keep running.
    """
    assert process.stderr is not None
    lines: list[str] = []
    for line in process.stderr:
        lines.append(line.rstrip("\n"))
        if line.startswith(READY_PREFIX):
            url = line.removeprefix(READY_PREFIX).strip()
            # Three more announcement lines follow the address; read them so a test can assert them
            # without blocking on a stream nobody is draining.
            for _ in range(3):
                lines.append(process.stderr.readline().rstrip("\n"))
            return url, lines
    raise AssertionError("the server exited before announcing an endpoint: " + "; ".join(lines))


def _await_ready(process: subprocess.Popen[str]) -> tuple[str, list[str]]:
    """Return the announced endpoint once it accepts connections.

    The announcement is printed before the transport binds, so waiting for the line alone is a race.
    Polling the socket is the condition a client actually needs, and it fails fast if the process
    dies rather than waiting out the whole deadline.
    """
    url, lines = _announcement(process)
    host, _, port = urlsplit(url).netloc.rpartition(":")
    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise AssertionError(f"the server exited with {process.returncode}")
        try:
            with socket.create_connection((host, int(port)), timeout=1):
                return url, lines
        except OSError:
            time.sleep(0.05)
    raise AssertionError(f"the server never accepted a connection on {url}")


@pytest.fixture
def server(tmp_path: Path):
    """Run `python -m media_mcp` over HTTP until the test is done with it, then stop it."""
    workspace_root = tmp_path / "workspace"
    (workspace_root / "inputs").mkdir(parents=True)
    (workspace_root / "staging").mkdir()
    port = _free_port()
    with subprocess.Popen(
        [sys.executable, "-m", "media_mcp"],
        cwd=REPOSITORY_ROOT,
        env=_environment(workspace_root, port),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            url, announced = _await_ready(process)
            yield url, announced
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:  # pragma: no cover - a hung server is a test failure
                process.kill()
                process.wait(timeout=10)


def _request(method: str, params: dict | None = None, identifier: object = 1) -> dict:
    body_params = dict(params or {})
    body_params["_meta"] = {META_VERSION: MODERN, META_CAPABILITIES: {}}
    return {"jsonrpc": "2.0", "id": identifier, "method": method, "params": body_params}


def _headers(method: str, name: str | None = None, **overrides: str) -> dict[str, str]:
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "MCP-Protocol-Version": MODERN,
        "Mcp-Method": method,
    }
    if name is not None:
        headers["Mcp-Name"] = name
    headers.update(overrides)
    return {name: value for name, value in headers.items() if value != ""}


def _reply(response: httpx.Response) -> dict:
    """The JSON-RPC frame, whether it arrived as a JSON body or as one Server-Sent Event.

    The transport answers a request on an event stream, so a test that only understood
    `application/json` would pass on every error path and fail on every success.
    """
    if response.headers.get("content-type", "").startswith("application/json"):
        return json.loads(response.text)
    for line in response.text.splitlines():
        if line.startswith("data:"):
            return json.loads(line.removeprefix("data:").strip())
    raise AssertionError(f"no JSON-RPC frame in {response.text!r}")


def _post(url: str, body: dict, headers: dict[str, str]) -> httpx.Response:
    with httpx.Client(timeout=30) as client:
        return client.post(url, json=body, headers=headers)


def test_the_media_tools_are_served_over_a_real_socket(server) -> None:
    url, _ = server

    response = _post(url, _request("tools/list"), _headers("tools/list"))

    assert response.status_code == 200
    result = _reply(response)["result"]
    assert [tool["name"] for tool in result["tools"]] == list(MEDIA_TOOLS)
    # The modern result envelope. A request served on the handshake-era path carries none of these,
    # which is what makes their presence the evidence that the modern path was taken.
    assert result["resultType"] == "complete"
    assert "ttlMs" in result
    assert result["cacheScope"] == "private"


def test_discovery_advertises_the_protocol_revision_this_server_targets(server) -> None:
    url, _ = server

    response = _post(url, _request("server/discover"), _headers("server/discover"))

    assert response.status_code == 200
    assert _reply(response)["result"]["supportedVersions"] == [MODERN]


def test_a_tool_call_needs_no_discovery_and_no_handshake(server) -> None:
    # The first frame a client sends may be the call itself: no `initialize`, no `server/discover`, and
    # no session identifier to obtain first. This is one raw POST on a fresh connection.
    url, _ = server

    response = _post(
        url,
        _request("tools/call", {"name": "list_workspace_inputs", "arguments": {}}),
        _headers("tools/call", "list_workspace_inputs"),
    )

    assert response.status_code == 200
    result = _reply(response)["result"]
    assert result["isError"] is False
    assert result["structuredContent"]["status"] == "ok"


def test_a_notification_is_accepted_without_a_body_in_either_shape(server) -> None:
    """A notification is answered `202` with no body, handshake-era and modern envelope alike.

    `mcp==2.0.0` refused the modern per-request envelope as "not a single request object"; the SDK
    accepts it from 2.2.0 on. No owned behavior depends on an inbound modern notification — progress
    travels on the response stream, and cancellation on this transport is the stream closing — so this
    pins the SDK's behavior, as measured.
    """
    url, _ = server

    accepted = _post(
        url,
        {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}},
        {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"},
    )
    modern = _post(
        url,
        {
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": {
                "_meta": {META_VERSION: MODERN, META_CAPABILITIES: {}},
                "requestId": 1,
            },
        },
        _headers("notifications/cancelled"),
    )

    assert accepted.status_code == 202
    assert accepted.text == ""
    assert modern.status_code == 202
    assert modern.text == ""


@pytest.mark.security
def test_a_modern_request_without_the_version_header_is_refused(server) -> None:
    # The rung this repository owns. Without it the SDK routes the request to the handshake-era path
    # and answers it, so a client that omitted a required header would never learn that it did.
    url, _ = server

    response = _post(url, _request("tools/list"), _headers("tools/list", **{"MCP-Protocol-Version": ""}))

    assert response.status_code == 400
    error = _reply(response)["error"]
    assert error["code"] == -32020
    assert "mcp-protocol-version" in error["message"]


@pytest.mark.security
def test_a_routing_header_that_disagrees_with_the_body_is_refused(server) -> None:
    url, _ = server

    response = _post(url, _request("tools/list"), _headers("tools/call"))

    assert response.status_code == 400
    assert _reply(response)["error"]["code"] == -32020


def test_an_unsupported_protocol_version_names_what_is_served(server) -> None:
    url, _ = server
    body = _request("tools/list")
    body["params"]["_meta"][META_VERSION] = "1999-01-01"

    response = _post(url, body, _headers("tools/list", **{"MCP-Protocol-Version": "1999-01-01"}))

    assert response.status_code == 400
    error = _reply(response)["error"]
    assert error["code"] == -32022
    assert error["data"]["supported"] == [MODERN]
    assert error["data"]["requested"] == "1999-01-01"


def test_an_unknown_method_is_reported_as_not_found(server) -> None:
    url, _ = server

    response = _post(url, _request("nope/absent"), _headers("nope/absent"))

    assert response.status_code == 404
    assert _reply(response)["error"]["code"] == -32601


@pytest.mark.security
@pytest.mark.parametrize("method", ["GET", "DELETE"])
@pytest.mark.parametrize("version", [MODERN, "2025-06-18", ""])
def test_get_and_delete_are_refused_on_the_mcp_endpoint(server, method: str, version: str) -> None:
    # Whatever the version header says, including none: the SDK's stateless app opens an event
    # stream that nothing writes to for a GET on the handshake-era path, which holds a connection
    # open until the client leaves. The server has no stream to offer, so every version gets the same
    # `405`.
    url, _ = server
    headers = {"Accept": "text/event-stream", "MCP-Protocol-Version": version}

    # Streamed, so that a server which does open the idle event stream fails this test on the status
    # line instead of hanging it on a body that never ends.
    with httpx.Client(timeout=30) as client:
        with client.stream(method, url, headers={k: v for k, v in headers.items() if v}) as response:
            status, allow = response.status_code, response.headers.get("allow")

    assert status == 405
    assert allow == "POST"


def test_a_health_route_answers_without_a_handshake_or_a_session(server) -> None:
    """The one route a deployment can probe cheaply.

    Every other rung of this transport needs a JSON-RPC body, the routing header, and an SSE-capable
    `Accept`; a container healthcheck and a Kubernetes probe want none of that. It is a plain GET, it
    opens no session, and it says nothing about the media the server can reach — liveness only.
    """
    url, _ = server

    with httpx.Client(timeout=30) as client:
        response = client.get(url.replace(HTTP_PATH, "/health"))

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.security
def test_the_health_route_applies_the_same_host_and_origin_rule_as_the_tools(server) -> None:
    """A probe that answers `200` where the tools answer `421` hides exactly the misconfiguration it is for.

    The SDK registers a custom route outside its own transport-security middleware, so the rule is
    applied to `/health` here, by the SDK's own validator and the same configured lists, rather than
    by a second copy of the matching.
    """
    url, _ = server
    health_url = url.replace(HTTP_PATH, "/health")

    wrong_host = _get_with_host(health_url, "elsewhere.example")
    tools = _post(url, _request("tools/list"), _headers("tools/list", Host="elsewhere.example"))
    with httpx.Client(timeout=30) as client:
        wrong_origin = client.get(health_url, headers={"Origin": "http://evil.example"})

    assert wrong_host.status_code == tools.status_code == 421
    assert wrong_origin.status_code == 403
    assert "ok" not in wrong_host.text + wrong_origin.text


def _get_with_host(url: str, host: str) -> httpx.Response:
    with httpx.Client(timeout=30) as client:
        return client.get(url, headers={"Host": host})


@pytest.mark.security
def test_a_browser_origin_is_refused_while_a_server_side_client_is_served(server) -> None:
    # No origin is allowed by default, and a server-side client — the only kind that reaches this
    # server today — sends no Origin at all. So the defense refuses a browser without refusing them.
    url, _ = server

    refused = _post(url, _request("tools/list"), _headers("tools/list", Origin="http://evil.example"))
    served = _post(url, _request("tools/list"), _headers("tools/list"))

    assert refused.status_code == 403
    assert served.status_code == 200


@pytest.mark.security
def test_a_host_outside_the_allowed_list_is_refused(server) -> None:
    # The Host header is matched exactly, port included. This is the failure an integrator meets
    # first when they reach the server by a name the deployment never declared.
    url, _ = server

    response = _post(url, _request("tools/list"), _headers("tools/list", Host="evil.example"))

    assert response.status_code == 421


def test_no_session_identifier_is_ever_issued(server) -> None:
    # Cross-call state is an application handle in this system, never transport session state. The
    # SDK's stateful mode issues an identifier and then demands it back, so this is what proves the
    # stateless mode is the one being served.
    url, _ = server

    response = _post(url, _request("tools/list"), _headers("tools/list"))

    assert "mcp-session-id" not in {name.lower() for name in response.headers}


def test_a_handshake_era_client_reaches_the_same_tools(server) -> None:
    # Langflow is a handshake-era client, and the SDK routes it to the same handlers over the same
    # transport. Recording the version the two actually
    # negotiate is what turns a client's documentation into a measurement — the only authority on the
    # revision a particular client speaks is what it and this server agree on.
    url, _ = server

    async def collect():
        async with Client(url, mode="legacy") as client:
            listing = await client.list_tools()
            return (
                [tool.name for tool in listing.tools],
                client.instructions,
                client.protocol_version,
            )

    names, instructions, negotiated = anyio.run(collect)

    assert names == list(MEDIA_TOOLS)
    assert negotiated in HANDSHAKE_PROTOCOL_VERSIONS
    assert "list_workspace_inputs" in (instructions or "")


def test_the_server_announces_the_workspace_and_the_names_it_answers(server) -> None:
    # An operator diagnosing a 421 needs the allowed list without reading the code, and an agent
    # cannot address a source without the workspace identifier.
    _, announced = server

    assert any(line.startswith("media-mcp: allowed hosts ") for line in announced), announced
    assert any("workspace_id=" in line for line in announced), announced
    assert any("place sources under " in line for line in announced), announced
