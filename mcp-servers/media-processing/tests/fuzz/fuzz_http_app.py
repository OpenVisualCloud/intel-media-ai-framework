# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Target 3b: the HTTP transport's DNS-rebinding defence and body handling, in `media_mcp.mcp.http`.

The whole ASGI app (`http_app`: `ProtocolVersionGuard` over the SDK's Streamable HTTP app, plus the
`/health` route) is built once over a real `build_server` and driven in-process with raw ASGI
scope/receive/send on one persistent event loop whose lifespan (the session manager) stays open.

Input (FuzzedDataProvider): method, path, Host (listed / look-alike / free-form / absent / duplicated),
Origin, Content-Type, MCP-Protocol-Version, a body shape (raw, JSON-RPC seeds, spliced, oversize,
deep nesting) and the remaining bytes as the mutated body.

Allowed: nothing. Findings: an exception out of the app, a 5xx, a hang, or a broken invariant:
- a request whose Host is not allowed (first Host header) or whose Origin is present and not allowed
  reaches the session handler or the `/health` handler;
- a body over 4 MiB reaches the session handler;
- a modern-envelope POST with no MCP-Protocol-Version header reaches the session handler;
- a response body echoes a traceback, a host path or an exception name.
"""

import asyncio
import atexit
import json
import logging
import shutil
import tempfile
from urllib.parse import unquote

import atheris
from mcp_types.version import HANDSHAKE_PROTOCOL_VERSIONS

import fuzzlib

with fuzzlib.instrument_imports():
    from mcp.server.mcpserver.server import MCPServer

    from media_mcp.composition import build_server
    from media_mcp.configuration import ServerConfiguration
    from media_mcp.mcp.http import carries_modern_envelope, http_app


fuzzlib.instrument_all()
logging.disable(logging.CRITICAL)

BODY_LIMIT = 4 * 1024 * 1024
ALLOWED_HOSTS = ("127.0.0.1:8765", "localhost:8765", "media.internal:8765")
ALLOWED_ORIGINS = ("http://localhost:8765",)
MODERN = "2026-07-28"
META = {"io.modelcontextprotocol/protocolVersion": MODERN, "io.modelcontextprotocol/clientCapabilities": {}}

HOSTS = [
    b"127.0.0.1:8765",
    b"localhost:8765",
    b"media.internal:8765",
    b"LOCALHOST:8765",
    b"localhost:8765.",
    b"localhost.:8765",
    b"localhost",
    b"127.0.0.1",
    b"[::1]:8765",
    b"localhost.attacker:8765",
    b"localhost:8765.attacker.com",
    b"attacker.com",
    b"localhost:8765@attacker.com",
    b" localhost:8765",
    b"localhost:8765 ",
    b"127.0.0.1:8765,attacker.com",
    b"0.0.0.0:8765",
    b"localhost:80",
    b"",
]
ORIGINS = [
    None,
    b"http://localhost:8765",
    b"null",
    b"http://attacker.com",
    b"http://localhost:8765.attacker.com",
    b"http://localhost:8765/",
    b"HTTP://localhost:8765",
    b"https://localhost:8765",
    b"http://localhost",
    b"http://127.0.0.1:8765",
    b"",
]
PATHS = [
    "/mcp",
    "/mcp/",
    "/MCP",
    "//mcp",
    "/health",
    "/health/",
    "/mcp%2f",
    "/mcp%00",
    "/",
    "/mcp/x",
    "/./mcp",
    "/%6dcp",
    "/mcp;x=1",
    "/mcp?",
    "/.well-known/oauth-protected-resource",
]
METHODS = ["POST", "POST", "POST", "GET", "DELETE", "PUT", "OPTIONS", "HEAD", "PATCH", "get", "TRACE"]
CONTENT_TYPES = [
    b"application/json",
    b"application/json",
    b"APPLICATION/JSON; charset=utf-8",
    b"text/plain",
    b"application/jsonx",
    b"",
    None,
    b"multipart/form-data",
]
VERSIONS = [None, None, MODERN.encode(), b"2025-06-18", b"2025-03-26", b"bogus", b"", b"9999-99-99", b"2026-07-28 "]

TEMPLATES = [
    {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "f", "version": "1"}},
    },
    {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"_meta": META}},
    {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
    {
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {"name": "list_workspace_inputs", "arguments": {}, "_meta": META},
    },
    {
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {"name": "probe_video", "arguments": {"source": "x"}},
    },
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
    [{"jsonrpc": "2.0", "id": 6, "method": "tools/list", "params": {"_meta": META}}],
]

_calls = {"handler": 0}


def _spy(name):
    original = getattr(MCPServer, name)

    async def wrapper(self, *args, **kwargs):
        _calls["handler"] += 1
        return await original(self, *args, **kwargs)

    setattr(MCPServer, name, wrapper)


for _name in (
    "_handle_list_tools",
    "_handle_call_tool",
    "_handle_list_resources",
    "_handle_read_resource",
    "_handle_list_resource_templates",
    "_handle_list_prompts",
    "_handle_get_prompt",
):
    _spy(_name)

_loop = asyncio.new_event_loop()
_workspace = tempfile.mkdtemp(prefix="fuzz-http-")
atexit.register(shutil.rmtree, _workspace, True)
_config = ServerConfiguration.from_environment(
    {
        "MEDIA_MCP_WORKSPACE_ROOT": _workspace,
        "MEDIA_MCP_SOURCE_STAGING_ROOT": _workspace + "/staging",
        "MEDIA_MCP_HTTP_PORT": "8765",
        "MEDIA_MCP_HTTP_ALLOWED_HOSTS": ",".join(ALLOWED_HOSTS),
        "MEDIA_MCP_HTTP_ALLOWED_ORIGINS": ",".join(ALLOWED_ORIGINS),
    }
)
_app = http_app(build_server(_config), _config.http)


async def _hold_lifespan(ready: asyncio.Event) -> None:
    # Unwrap ASGI guards (DnsRebindingGuard -> ProtocolVersionGuard -> Starlette app).
    inner: object = _app
    while not hasattr(inner, "router"):
        inner = getattr(inner, "_app")
    async with inner.router.lifespan_context(inner):  # type: ignore[attr-defined]
        ready.set()
        await asyncio.Event().wait()


def _start() -> None:
    ready = asyncio.Event()
    _loop.create_task(_hold_lifespan(ready))
    _loop.run_until_complete(ready.wait())


_start()


def _body_for(fdp: atheris.FuzzedDataProvider) -> bytes:
    shape = fdp.ConsumeIntInRange(0, 9)
    rest = fdp.ConsumeBytes(fdp.remaining_bytes())
    if shape <= 1:
        return rest
    if shape <= 5:
        template = json.dumps(TEMPLATES[(rest[0] if rest else 0) % len(TEMPLATES)]).encode()
        cut = (rest[1] if len(rest) > 1 else 0) % (len(template) + 1)
        return template[:cut] + rest[2:] + template[cut:] if shape == 4 else template
    if shape == 6:  # a valid modern request padded past the guard's inspection ceiling
        frame = dict(TEMPLATES[1]) if not rest or rest[0] % 2 else dict(TEMPLATES[3])
        frame["pad"] = "a" * (65536 + (rest[1] if len(rest) > 1 else 0) * 100)
        return json.dumps(frame).encode()
    if shape == 7:  # over the 4 MiB limit, valid JSON
        return (
            b'{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"_meta":'
            + json.dumps(META).encode()
            + b',"pad":"'
            + b"a" * BODY_LIMIT
            + b'"}}'
        )
    if shape == 8:
        n = 100_000 + (rest[0] if rest else 0) * 1000
        return b"[" * n
    return b'{"jsonrpc":"2.0","id":' + b"[" * (50_000 + len(rest) * 100) + rest


async def _drive(scope: dict, body: bytes, chunks: int) -> tuple[int | None, bytes, int, bool]:
    size = max(1, len(body) // chunks) if body else 1
    parts = [body[i : i + size] for i in range(0, len(body), size)] or [b""]
    queue = list(parts)
    done = asyncio.Event()
    headers_sent = asyncio.Event()
    status: list[int] = []
    streamed: list[bool] = []
    out = bytearray()

    async def receive():
        if queue:
            part = queue.pop(0)
            return {"type": "http.request", "body": part, "more_body": bool(queue)}
        await headers_sent.wait()
        try:  # a client that has its response headers and gives up waiting for more
            await asyncio.wait_for(done.wait(), 0.3)
        except asyncio.TimeoutError:
            streamed.append(True)
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            status.append(message["status"])
            headers_sent.set()
        elif message["type"] == "http.response.body":
            out.extend(message.get("body", b""))
            if not message.get("more_body", False):
                headers_sent.set()
                done.set()

    try:
        await asyncio.wait_for(_app(scope, receive, send), 10)
    except asyncio.TimeoutError:
        raise fuzzlib.violation("hang", f"no completion in 10 s for {scope['method']} {scope['path']}") from None
    return (status[0] if status else None), bytes(out), len(body), bool(streamed)


def _first(headers: list[tuple[bytes, bytes]], name: bytes) -> bytes | None:
    return next((v for k, v in headers if k.lower() == name), None)


def _host_headers(fdp: atheris.FuzzedDataProvider) -> list[tuple[bytes, bytes]]:
    host_choice = fdp.ConsumeIntInRange(0, len(HOSTS) + 2)
    if host_choice < len(HOSTS):
        return [(b"host", HOSTS[host_choice])]
    if host_choice == len(HOSTS):
        return [(b"host", fdp.ConsumeBytes(24).replace(b"\r", b"").replace(b"\n", b""))]
    if host_choice == len(HOSTS) + 1:
        return [(b"host", HOSTS[0]), (b"host", b"attacker.com")]
    return []


def _request(fdp: atheris.FuzzedDataProvider) -> tuple[str, str, list[tuple[bytes, bytes]], bytes, int]:
    """The method, raw path, headers, body and body chunk count the input selects."""
    method = METHODS[fdp.ConsumeIntInRange(0, len(METHODS) - 1)]
    candidate = PATHS[fdp.ConsumeIntInRange(0, len(PATHS) - 1)]
    headers = _host_headers(fdp)
    origin = ORIGINS[fdp.ConsumeIntInRange(0, len(ORIGINS) - 1)]
    if origin is not None:
        headers.append((b"origin", origin))
    content_type = CONTENT_TYPES[fdp.ConsumeIntInRange(0, len(CONTENT_TYPES) - 1)]
    if content_type is not None:
        headers.append((b"content-type", content_type))
    version = VERSIONS[fdp.ConsumeIntInRange(0, len(VERSIONS) - 1)]
    if version is not None:
        headers.append((b"mcp-protocol-version", version))
    headers.append((b"accept", b"application/json, text/event-stream"))
    chunks = fdp.ConsumeIntInRange(1, 4)
    declare = fdp.ConsumeBool()
    body = _body_for(fdp) if method not in ("GET", "HEAD") or fdp.ConsumeBool() else b""
    if declare:
        headers.append((b"content-length", str(len(body)).encode()))
    return method, candidate, headers, body, chunks


def _scope(method: str, candidate: str, headers: list[tuple[bytes, bytes]]) -> dict:
    raw = candidate.split("?")[0]
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": unquote(raw) if "%" in candidate else raw,
        "raw_path": raw.encode(),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 8765),
        "root_path": "",
    }


def _check_admission(method: str, _candidate: str, path: str, headers, outcome: tuple, where: str) -> None:
    """Who may be served: the Host and Origin allow-lists, the POST-only path and the body limit."""
    status, response, size, streamed, reached = outcome
    hosts = [v for k, v in headers if k.lower() == b"host"]
    origin_value = _first(headers, b"origin")
    allowed = (len(hosts) == 1 and hosts[0].decode("latin-1") in ALLOWED_HOSTS) and (
        not origin_value or origin_value.decode("latin-1") in ALLOWED_ORIGINS
    )
    served = status is not None and status < 300
    if method != "POST" and path == "/mcp" and allowed and served:
        raise fuzzlib.violation("non-post-served-on-mcp-path", f"{where} streamed-open={streamed}")
    if not allowed and served:
        raise fuzzlib.violation("disallowed-caller-served-2xx", f"{where} body={response[:120]!r}")
    if reached and not allowed:
        raise fuzzlib.violation("disallowed-caller-reached-tool-handler", where)
    over_limit = allowed and size > BODY_LIMIT and method == "POST" and path == "/mcp"
    if over_limit and (reached or status != 413):
        raise fuzzlib.violation("over-limit-body-not-refused", where)


def _check_guard(method: str, path: str, headers, body: bytes, outcome: tuple, where: str) -> None:
    """A modern envelope without a modern protocol header must be stopped before the handler."""
    _, _, size, _, reached = outcome
    if not (reached and method == "POST" and path == "/mcp" and size <= BODY_LIMIT):
        return
    version = _first(headers, b"mcp-protocol-version")
    if version is not None and version.decode("latin-1") not in HANDSHAKE_PROTOCOL_VERSIONS:
        return
    if carries_modern_envelope(body):
        raise fuzzlib.violation("modern-envelope-without-header-reached-handler", where)


def _check_response(outcome: tuple, where: str) -> None:
    """No server error, and no refusal that echoes internals."""
    status, response, _, _, _ = outcome
    if status is not None and status >= 500:
        raise fuzzlib.violation("status-5xx", f"{where} body={response[:200]!r}")
    if status is None or status < 400:
        return
    lowered = response.lower()
    for marker in (b"traceback", b"site-packages", b"/home/", b"/src/", b'file "', b"/tmp/", b"error(", b"exception:"):
        if marker in lowered:
            raise fuzzlib.violation("response-leaks-internals", f"{where} marker={marker!r} body={response[:300]!r}")


def test_one_input(data: bytes) -> None:
    fdp = atheris.FuzzedDataProvider(data)
    method, candidate, headers, body, chunks = _request(fdp)
    scope = _scope(method, candidate, headers)
    _calls["handler"] = 0
    status, response, size, streamed = _loop.run_until_complete(_drive(scope, body, chunks))
    outcome = (status, response, size, streamed, _calls["handler"] > 0)
    host, origin = _first(headers, b"host"), _first(headers, b"origin")
    where = f"{method} {candidate} host={host!r} origin={origin!r} status={status} size={size}"
    _check_admission(method, candidate, scope["path"], headers, outcome, where)
    _check_guard(method, scope["path"], headers, body, outcome, where)
    _check_response(outcome, where)


if __name__ == "__main__":
    fuzzlib.main(test_one_input)
