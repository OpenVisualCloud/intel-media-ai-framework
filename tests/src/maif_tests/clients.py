# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Clients for the stack's MCP servers, Langflow, the demo UI, and Docker container logs.

Every HTTP client sets ``trust_env=False`` so proxy variables never reroute calls to 127.0.0.1. No secret is
placed in an exception message; ``redact`` scrubs them from the logs attached to failures.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

TURN_TIMEOUT_S = 900.0
REDACTED = "[REDACTED]"
_ERROR_STATUSES = frozenset({"error", "failed", "cancelled"})
_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)[^\s\"']+")
_APIKEY_RE = re.compile(r"(?i)(x-api-key\s*[:=]\s*)[^\s\"',;]+")


def http(base_url: str, timeout_s: float = 30.0, headers: Mapping[str, str] | None = None) -> httpx.Client:
    """An httpx client that never reads proxy settings from the environment."""
    return httpx.Client(base_url=base_url, timeout=timeout_s, headers=dict(headers or {}), trust_env=False)


def redact(text: str, secrets: Sequence[str] = ()) -> str:
    """Remove bearer tokens, ``x-api-key`` values, and every value in ``secrets`` from ``text``."""
    out = _APIKEY_RE.sub(rf"\1{REDACTED}", _BEARER_RE.sub(rf"\1{REDACTED}", text))
    for secret in secrets:
        out = out.replace(secret, REDACTED)
    return out


@dataclass(frozen=True)
class ToolCall:
    """The result of one MCP tool call, covering both error styles the servers use.

    media-curation and video-curation-search raise ``ToolError`` (``isError``, a bare message); media-processing
    answers a ``{status, data, error}`` envelope, with ``isError`` set when the status is error or cancelled. Both
    end up as ``is_error=True`` here, and the envelope's code and retryability are kept.
    """

    tool: str
    structured: Any
    is_error: bool
    text: str
    error_code: str | None = None
    retryable: bool = False
    status: str = "ok"


def parse_tool_result(tool: str, result: Any) -> ToolCall:
    """Convert an MCP ``CallToolResult`` into a ``ToolCall``."""
    text = " ".join(getattr(block, "text", "") for block in result.content or []).strip()
    raw = result.structured_content
    if isinstance(raw, dict):
        structured: Any = raw["result"] if set(raw) == {"result"} else raw
    else:
        try:
            structured = json.loads(text) if text else None
        except ValueError:
            structured = text
    # An error envelope is read whether or not the server also set isError: the code is what callers branch on.
    is_envelope = isinstance(structured, Mapping) and "error" in structured
    if result.is_error and not is_envelope:
        return ToolCall(tool, None, True, text, status="error")
    if not isinstance(structured, Mapping):
        return ToolCall(tool, structured, False, text)
    status = str(structured.get("status", "error" if result.is_error else "ok"))
    if (status in _ERROR_STATUSES or result.is_error) and "error" in structured:
        err = structured.get("error")
        err = err if isinstance(err, Mapping) else {}
        code = str(err["code"]) if err.get("code") is not None else None
        return ToolCall(
            tool, structured, True, str(err.get("message") or text), code, bool(err.get("retryable")), status
        )
    return ToolCall(tool, structured, False, text, status=status)


class McpClient:
    """MCP over streamable HTTP, one session per call. ``server=`` runs an in-process server instead.

    The SDK validates every successful result against the tool's advertised ``outputSchema``, so a schema
    violation raises ``RuntimeError`` from ``call``.
    """

    def __init__(self, url: str, *, timeout_s: float = 600.0, server: Any = None) -> None:
        self.url = url
        self.timeout_s = timeout_s
        self._server = server

    async def _session(self, work: Callable[[Any], Awaitable[Any]]) -> Any:
        from mcp import Client  # pylint: disable=import-outside-toplevel

        if self._server is not None:
            async with Client(self._server) as client:
                return await work(client)
        import httpx2  # pylint: disable=import-outside-toplevel  # the HTTP library mcp 2.x is built on
        from mcp.client.streamable_http import streamable_http_client  # pylint: disable=import-outside-toplevel

        async with httpx2.AsyncClient(trust_env=False, timeout=self.timeout_s) as client_http:
            async with Client(streamable_http_client(self.url, http_client=client_http)) as client:
                return await work(client)

    def call(self, tool: str, arguments: Mapping[str, Any] | None = None) -> ToolCall:
        args = dict(arguments or {})

        async def work(client: Any) -> Any:
            return await client.call_tool(tool, args, read_timeout_seconds=self.timeout_s)

        return parse_tool_result(tool, asyncio.run(self._session(work)))

    def list_tools(self) -> dict[str, dict[str, Any]]:
        """Return ``{tool name: outputSchema}`` from ``tools/list`` (``{}`` for a tool without one)."""

        async def work(client: Any) -> Any:
            return await client.list_tools()

        listed = asyncio.run(self._session(work))
        return {
            tool.name: dict(tool.output_schema) if isinstance(tool.output_schema, Mapping) else {}
            for tool in listed.tools
        }

    def tool_descriptions(self) -> dict[str, str]:
        """Return ``{tool name: description}`` from ``tools/list``: the text a calling model reads."""

        async def work(client: Any) -> Any:
            return await client.list_tools()

        return {tool.name: tool.description or "" for tool in asyncio.run(self._session(work)).tools}

    def read_resource(self, uri: str) -> str:
        """Return the text of the MCP resource at ``uri``, which must be text."""

        async def work(client: Any) -> Any:
            return await client.read_resource(uri)

        contents = asyncio.run(self._session(work)).contents
        if not contents or not hasattr(contents[0], "text"):
            raise AssertionError(f"resource {uri!r} returned no text: {contents!r}")
        return str(contents[0].text)


def _event(line: str) -> Mapping[str, Any]:
    line = line.strip().removeprefix("data:").strip()
    try:
        value = json.loads(line) if line else {}
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def answer_text(result: Mapping[str, Any]) -> str:
    """The chat output's text in a Langflow run result ('' when absent)."""
    for outer in result.get("outputs") or []:
        for inner in (outer.get("outputs") or []) if isinstance(outer, Mapping) else []:
            if not isinstance(inner, Mapping):
                continue
            message = (inner.get("results") or {}).get("message") or {}
            if isinstance(message, Mapping) and message.get("text") is not None:
                return str(message["text"])
            for msg in inner.get("messages") or []:
                if isinstance(msg, Mapping) and msg.get("message") is not None:
                    return str(msg["message"])
    return ""


class Langflow:
    """Langflow API: the installed API key, falling back to ``auto_login``."""

    def __init__(self, url: str, api_key: str | None) -> None:
        self.url = url
        self._api_key = api_key
        self._headers: dict[str, str] = {}

    def login(self) -> None:
        """Authenticate; raises ``RuntimeError`` with a fix when neither the key nor auto_login works."""
        flows = {"get_all": "true", "header_flows": "true"}
        if self._api_key:
            with http(self.url, 60.0, {"x-api-key": self._api_key}) as client:
                if client.get("/api/v1/flows/", params=flows).is_success:
                    self._headers = {"x-api-key": self._api_key}
                    return
        with http(self.url, 60.0) as client:
            response = client.get("/api/v1/auto_login")
        if not response.is_success:
            problem = "the installed LANGFLOW_API_KEY was rejected" if self._api_key else "no LANGFLOW_API_KEY"
            raise RuntimeError(
                f"Langflow login failed: {problem} and auto_login answered HTTP {response.status_code}; "
                "fix: re-run ./installation.sh (it writes LANGFLOW_API_KEY to ui/demo/.env), "
                "or set MAIF_LANGFLOW_API_KEY"
            )
        self._headers = {"Authorization": "Bearer " + str(response.json()["access_token"])}

    def delete_session(self, session: str) -> None:
        """Delete the messages Langflow stored for ``session``."""
        if not self._headers:
            self.login()
        with http(self.url, 60.0, self._headers) as client:
            client.delete(f"/api/v1/monitor/messages/session/{quote(session)}").raise_for_status()


@dataclass(frozen=True)
class AgentTurn:
    """One chat turn through the demo UI."""

    answer: str
    session_id: str
    error: str | None


class DemoUi:
    """The demo UI server: the user's path to the agent (``POST /langflow/run``, ``GET /video/info``)."""

    def __init__(self, url: str, timeout_s: float = TURN_TIMEOUT_S, password: str | None = None) -> None:
        self.url = url
        self.timeout_s = timeout_s
        self.password = password
        self._cookie: str | None = None

    def _headers(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        """``extra`` plus the session cookie, signing in as admin on first use when a password is set."""
        if self.password and self._cookie is None:
            with http(self.url, 15.0) as client:
                response = client.post("/login", data={"username": "admin", "password": self.password})
            if response.status_code != 303:
                raise RuntimeError(f"Demo UI login failed: HTTP {response.status_code}; check IMF_DEMO_PASSWORD")
            self._cookie = response.headers["set-cookie"].split(";", 1)[0]
        return {**(extra or {}), **({"Cookie": self._cookie} if self._cookie else {})}

    def video_info(self) -> dict[str, Any]:
        """``{name, sizeBytes, url}`` of the newest workspace input the UI shows."""
        with http(self.url, 15.0, self._headers()) as client:
            return dict(client.get("/video/info").raise_for_status().json())

    def run(self, query: str, session_id: str) -> AgentTurn:
        """Send one chat message, streamed, with the request body ui/demo/src/api/langflow.ts sends."""
        body = {"output_type": "debug", "input_type": "chat", "input_value": query, "session_id": session_id}
        error: str | None = None
        result: Mapping[str, Any] = {}
        with http(self.url, self.timeout_s, self._headers({"Accept": "text/event-stream"})) as client:
            with client.stream("POST", "/langflow/run", params={"stream": "true"}, json=body) as response:
                response.raise_for_status()
                for event in map(_event, response.iter_lines()):
                    if event.get("event") == "end":
                        result = (event.get("data") or {}).get("result") or {}
                    elif event.get("event") == "error":
                        error = str(event.get("data") or "stream error")
                    elif "outputs" in event:
                        result = event
        return AgentTurn(answer_text(result), str(result.get("session_id") or session_id), error)


def docker_socket(environ: Mapping[str, str] | None = None) -> str:
    """The local Docker socket: ``DOCKER_HOST`` (unix://), else rootless, else rootful default."""
    env = os.environ if environ is None else environ
    host = env.get("DOCKER_HOST", "").strip()
    if host:
        if not host.startswith("unix://"):
            raise OSError(f"DOCKER_HOST {host!r} is not a local unix socket")
        return host.removeprefix("unix://")
    rootless = Path(env.get("XDG_RUNTIME_DIR") or "/nonexistent") / "docker.sock"
    return str(rootless) if rootless.exists() else "/var/run/docker.sock"


def demultiplex(raw: bytes) -> str:
    """Decode Docker's multiplexed log stream (8-byte frame header: stream, 0, 0, 0, size)."""
    if len(raw) < 8 or raw[0] not in (0, 1, 2) or raw[1:4] != b"\0\0\0":
        return raw.decode("utf-8", "replace")
    out, at = bytearray(), 0
    while at + 8 <= len(raw):
        size = int.from_bytes(raw[at + 4 : at + 8], "big")
        out += raw[at + 8 : at + 8 + size]
        at += 8 + size
    return out.decode("utf-8", "replace")


def container_logs(
    checkout: Path, since: float, transport: httpx.BaseTransport | None = None
) -> Iterator[tuple[str, str]]:
    """Yield ``(container, log text since ``since``)`` for every Compose container started from ``checkout``.

    Diagnostics only: raises ``httpx.HTTPError``/``OSError`` when Docker is not reachable.
    """
    root = str(checkout.resolve())
    with httpx.Client(
        base_url="http://docker",
        transport=transport or httpx.HTTPTransport(uds=docker_socket()),
        timeout=30.0,
        trust_env=False,
    ) as client:
        listed = client.get(
            "/containers/json", params={"filters": json.dumps({"label": ["com.docker.compose.project"]})}
        )
        for summary in listed.raise_for_status().json():
            labels = summary.get("Labels") or {}
            working_dir = str(labels.get("com.docker.compose.project.working_dir", ""))
            if working_dir != root and not working_dir.startswith(root + os.sep):
                continue
            name = str((summary.get("Names") or ["?"])[0]).lstrip("/")
            params = {"stdout": 1, "stderr": 1, "since": str(int(since))}
            raw = client.get(f"/containers/{quote(name)}/logs", params=params).raise_for_status().content
            text = demultiplex(raw).strip()
            if text:
                yield name, text
