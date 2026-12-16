# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""MCP result parsing, Langflow login, the demo UI stream, Docker logs, and redaction."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, TextContent
from pydantic import BaseModel

from maif_tests.clients import (
    REDACTED,
    DemoUi,
    Langflow,
    McpClient,
    answer_text,
    container_logs,
    demultiplex,
    docker_socket,
    redact,
)


class _Echo(BaseModel):
    value: str


class _Envelope(BaseModel):
    status: str
    data: dict[str, Any] | None = None
    error: dict[str, Any] | None = None


def _server() -> MCPServer:
    server = MCPServer("selftest")

    @server.tool()
    def echo(msg: str) -> _Echo:
        return _Echo(value=msg)

    @server.tool()
    def items() -> list[dict[str, int]]:
        return [{"n": 1}]

    @server.tool()
    def busy(retryable: bool) -> _Envelope:
        return _Envelope(status="error", error={"code": "CAPACITY_EXCEEDED", "message": "busy", "retryable": retryable})

    @server.tool()
    def refused() -> CallToolResult:
        # media-processing's shape: the envelope as structured content, with isError set on an error status.
        envelope = {"status": "error", "error": {"code": "ANALYSIS_PROFILE_UNSUPPORTED", "message": "no such model"}}
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(envelope))], structured_content=envelope, is_error=True
        )

    @server.tool()
    def unknown_plan() -> _Echo:
        raise ToolError("unknown plan 'bogus'")

    @server.resource("selftest://document", mime_type="application/json")
    def document() -> str:
        return json.dumps({"answer": 42})

    return server


def test_mcp_client_covers_both_error_styles() -> None:
    client = McpClient("http://in-process/mcp", server=_server())
    assert client.list_tools()["echo"]["type"] == "object"
    assert client.call("echo", {"msg": "hi"}).structured == {"value": "hi"}
    assert client.call("items").structured == [{"n": 1}]

    envelope = client.call("busy", {"retryable": True})
    assert (envelope.is_error, envelope.error_code, envelope.retryable, envelope.text) == (
        True,
        "CAPACITY_EXCEEDED",
        True,
        "busy",
    )
    flagged = client.call("refused")
    assert (flagged.is_error, flagged.error_code, flagged.retryable, flagged.text, flagged.status) == (
        True,
        "ANALYSIS_PROFILE_UNSUPPORTED",
        False,
        "no such model",
        "error",
    )
    raised = client.call("unknown_plan")
    assert raised.is_error and "unknown plan" in raised.text


def test_mcp_client_reads_descriptions_and_resources() -> None:
    client = McpClient("http://in-process/mcp", server=_server())
    assert set(client.tool_descriptions()) == {"echo", "items", "busy", "refused", "unknown_plan"}
    assert json.loads(client.read_resource("selftest://document")) == {"answer": 42}


def test_redact() -> None:
    text = "Authorization: Bearer abc.def x-api-key: k123 password hunter22-long"
    want = f"Authorization: Bearer {REDACTED} x-api-key: {REDACTED} password {REDACTED}"
    assert redact(text, ["hunter22-long"]) == want


def test_demultiplex_and_docker_socket(tmp_path: Path) -> None:
    frame = b"\x01\0\0\0\0\0\0\x03out" + b"\x02\0\0\0\0\0\0\x03err"
    assert demultiplex(frame) == "outerr"
    assert demultiplex(b"plain tty log") == "plain tty log"
    assert docker_socket({"DOCKER_HOST": "unix:///run/x.sock"}) == "/run/x.sock"
    with pytest.raises(OSError, match="not a local unix socket"):
        docker_socket({"DOCKER_HOST": "tcp://10.0.0.1:2375"})
    (tmp_path / "docker.sock").touch()
    assert docker_socket({"XDG_RUNTIME_DIR": str(tmp_path)}) == str(tmp_path / "docker.sock")
    assert docker_socket({}) == "/var/run/docker.sock"


def test_container_logs_only_from_this_checkout(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/containers/json":
            return httpx.Response(
                200,
                json=[
                    {"Names": ["/mine"], "Labels": {"com.docker.compose.project.working_dir": str(tmp_path / "ui")}},
                    {"Names": ["/other"], "Labels": {"com.docker.compose.project.working_dir": "/elsewhere"}},
                    # A sibling checkout whose path starts with this one's.
                    {"Names": ["/sibling"], "Labels": {"com.docker.compose.project.working_dir": f"{tmp_path}-2"}},
                ],
            )
        assert request.url.path == "/containers/mine/logs"
        assert request.url.params["since"] == "100"
        return httpx.Response(200, content=b"\x01\0\0\0\0\0\0\x05hello")

    assert list(container_logs(tmp_path, 100.9, transport=httpx.MockTransport(handler))) == [("mine", "hello")]


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state: dict[str, Any] = {}

    def log_message(self, format: str, *args: Any) -> None:  # pylint: disable=redefined-builtin
        del format, args

    def _reply(self, status: int, payload: Any = None, content_type: str = "application/json") -> None:
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802  # pylint: disable=invalid-name
        if self.path.startswith("/api/v1/flows/"):
            good = self.headers.get("x-api-key") == "good-key"
            self._reply(200 if good else 403, [])
        elif self.path == "/api/v1/auto_login":
            self._reply(200 if self.state["auto_login"] else 400, {"access_token": "tok"})
        else:
            self._reply(404, {})

    def do_POST(self) -> None:  # noqa: N802  # pylint: disable=invalid-name
        self.rfile.read(int(self.headers["Content-Length"]))
        result = {"session_id": "s1", "outputs": [{"outputs": [{"results": {"message": {"text": "Indexed it"}}}]}]}
        events = [{"event": "token", "data": {}}, {"event": "end", "data": {"result": result}}]
        if self.state.get("stream_error"):
            events.insert(1, {"event": "error", "data": "flow broke"})
        self._reply(200, "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode(), "text/event-stream")


@pytest.fixture(name="server_url")
def server_url_fixture() -> Iterator[str]:
    _Handler.state = {"auto_login": True}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_langflow_login_key_then_auto_login_then_failure(server_url: str) -> None:
    lf = Langflow(server_url, "good-key")
    lf.login()
    assert lf._headers == {"x-api-key": "good-key"}  # pylint: disable=protected-access
    lf = Langflow(server_url, "stale-key")
    lf.login()
    assert lf._headers == {"Authorization": "Bearer tok"}  # pylint: disable=protected-access
    _Handler.state["auto_login"] = False
    with pytest.raises(RuntimeError, match="LANGFLOW_API_KEY was rejected.*HTTP 400.*fix:"):
        Langflow(server_url, "stale-key").login()


def test_demo_ui_turn_answer_and_error_event(server_url: str) -> None:
    turn = DemoUi(server_url).run("Index clip.mp4", "s1")
    assert (turn.answer, turn.session_id, turn.error) == ("Indexed it", "s1", None)
    _Handler.state["stream_error"] = True
    assert DemoUi(server_url).run("Index clip.mp4", "s1").error == "flow broke"


def test_answer_text_reads_messages_fallback() -> None:
    assert answer_text({"outputs": [{"outputs": [{"messages": [{"message": "hi"}]}]}]}) == "hi"
    assert answer_text({}) == ""
