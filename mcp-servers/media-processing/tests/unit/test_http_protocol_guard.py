# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The HTTP transport's own decisions, provable without a socket.

Everything the pinned SDK already does is pinned over a real socket in
`tests/protocol/test_http_transport.py` instead, because a decision this repository does not make
cannot be tested here.
"""

from __future__ import annotations

import json

import anyio
import pytest
from mcp.server.transport_security import DEFAULT_MAX_REQUEST_BODY_SIZE, TransportSecuritySettings

from media_mcp.mcp.http import (
    MAX_INSPECTED_BODY_BYTES,
    PROTOCOL_VERSION_HEADER,
    DnsRebindingGuard,
    ProtocolVersionGuard,
    carries_modern_envelope,
    request_id,
)

MODERN = "2026-07-28"
META_KEY = "io.modelcontextprotocol/protocolVersion"
MCP_PATH = "/mcp"


def _modern_body(identifier: object = 7) -> bytes:
    return json.dumps(
        {
            "jsonrpc": "2.0",
            "id": identifier,
            "method": "tools/list",
            "params": {"_meta": {META_KEY: MODERN}},
        }
    ).encode()


def _handshake_body() -> bytes:
    return json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-11-25", "capabilities": {}},
        }
    ).encode()


def test_a_modern_envelope_is_recognized_wherever_it_is_carried() -> None:
    assert carries_modern_envelope(_modern_body())
    # The specification forbids a batch, but recognising one keeps the guard from being bypassed by
    # wrapping the same frame in a list before the SDK rejects the shape.
    assert carries_modern_envelope(b"[" + _modern_body() + b"]")


@pytest.mark.parametrize(
    "body",
    [
        _handshake_body(),
        b"not json at all",
        b"[]",
        b'"a string"',
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode(),
        json.dumps({"jsonrpc": "2.0", "id": 1, "params": {"_meta": "not an object"}}).encode(),
    ],
)
def test_a_body_that_claims_nothing_modern_is_left_to_the_sdk(body: bytes) -> None:
    # A malformed body is deliberately not this guard's business: the SDK has a more accurate answer
    # for it, and answering first would replace that with a worse one.
    assert not carries_modern_envelope(body)


@pytest.mark.security
def test_a_body_too_deep_to_decode_claims_nothing() -> None:
    # `json.loads` raises RecursionError, not ValueError, on deep nesting. A body that cannot be
    # decoded claims nothing, exactly like any other malformed one, so the SDK answers it with its own
    # parse error instead of the guard turning a 10 KB request into a bare 500.
    deep = b"[" * 20_000

    assert not carries_modern_envelope(deep)
    assert request_id(deep) is None


def test_the_rejection_answers_the_identifier_the_request_used() -> None:
    assert request_id(_modern_body("abc")) == "abc"
    assert request_id(_modern_body(7)) == 7
    # A notification, a malformed body, a boolean, and a non-scalar identifier all answer with a null id.
    assert request_id(json.dumps({"jsonrpc": "2.0", "method": "x"}).encode()) is None
    assert request_id(b"{oops") is None
    assert request_id(_modern_body(True)) is None
    assert request_id(_modern_body(False)) is None
    assert request_id(_modern_body({"nested": True})) is None


class RecordingApp:
    """A stand-in for the SDK's app that records the body it was handed."""

    def __init__(self) -> None:
        self.bodies: list[bytes] = []
        self.calls = 0

    async def __call__(self, scope, receive, send) -> None:
        self.calls += 1
        payload = bytearray()
        while True:
            message = await receive()
            if message["type"] != "http.request":
                break
            payload += message.get("body", b"")
            if not message.get("more_body", False):
                break
        self.bodies.append(bytes(payload))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"served"})


def _scope(*, method: str = "POST", path: str = MCP_PATH, headers=()) -> dict:
    return {
        "type": "http",
        "method": method,
        "path": path,
        "headers": [(name.encode(), value.encode()) for name, value in headers],
    }


def _drive(scope: dict, chunks: list[bytes]) -> tuple[RecordingApp, list[dict]]:
    """Run the guard over one request whose body arrives in the given chunks."""
    app = RecordingApp()
    guard = ProtocolVersionGuard(app, path=MCP_PATH)
    pending = [
        {"type": "http.request", "body": chunk, "more_body": index < len(chunks) - 1}
        for index, chunk in enumerate(chunks)
    ]
    sent: list[dict] = []

    async def receive():
        return pending.pop(0)

    async def send(message):
        sent.append(message)

    anyio.run(guard, scope, receive, send)
    return app, sent


def _status(sent: list[dict]) -> int:
    return next(message["status"] for message in sent if message["type"].endswith("start"))


def _body(sent: list[dict]) -> dict:
    payload = b"".join(message.get("body", b"") for message in sent if message["type"].endswith("body"))
    return json.loads(payload)


@pytest.mark.security
def test_a_modern_request_without_the_version_header_is_refused_with_the_mismatch_code() -> None:
    # The SDK selects its modern path from that header, so without this the request is answered on
    # the handshake-era path and silently loses every modern result field.
    app, sent = _drive(_scope(), [_modern_body()])

    assert _status(sent) == 400
    assert _body(sent) == {
        "jsonrpc": "2.0",
        "id": 7,
        "error": {
            "code": -32020,
            "message": (
                "mcp-protocol-version header is required for a request carrying the "
                "io.modelcontextprotocol/protocolVersion envelope"
            ),
        },
    }
    assert app.calls == 0


def test_a_request_carrying_the_header_is_passed_through_without_its_body_being_read() -> None:
    app = RecordingApp()
    guard = ProtocolVersionGuard(app, path=MCP_PATH)
    scope = _scope(headers=[(PROTOCOL_VERSION_HEADER, MODERN)])
    reads = 0

    async def receive():
        nonlocal reads
        reads += 1
        return {"type": "http.request", "body": _modern_body(), "more_body": False}

    async def send(message):
        return None

    anyio.run(guard, scope, receive, send)

    assert app.calls == 1
    # One read, by the application itself. A read-ahead here would show two.
    assert reads == 1


def test_a_handshake_era_request_reaches_the_application_with_its_body_intact() -> None:
    # Langflow is a handshake-era client: the read-ahead must hand the application exactly what the
    # client sent.
    app, sent = _drive(_scope(), [_handshake_body()])

    assert app.bodies == [_handshake_body()]
    assert _status(sent) == 200


def test_a_chunked_body_is_reassembled_for_the_decision_and_replayed_in_order() -> None:
    body = _modern_body()
    app, sent = _drive(_scope(), [body[:10], body[10:]])

    assert _status(sent) == 400
    assert app.calls == 0

    handshake = _handshake_body()
    passed, served = _drive(_scope(), [handshake[:5], handshake[5:20], handshake[20:]])

    assert passed.bodies == [handshake]
    assert _status(served) == 200


@pytest.mark.security
def test_a_modern_envelope_padded_past_the_old_64_kib_ceiling_is_still_refused() -> None:
    # The guard exists so that a modern request is never silently answered on the handshake-era path.
    # A ceiling below what the SDK accepts lets a caller pad their way around it, so the ceiling is
    # the transport's own body limit and nothing the SDK will serve escapes inspection.
    padded = json.loads(_modern_body())
    padded["pad"] = "a" * 70_000
    app, sent = _drive(_scope(), [json.dumps(padded).encode()])

    assert _status(sent) == 400
    assert _body(sent)["error"]["code"] == -32020
    assert app.calls == 0


@pytest.mark.security
def test_the_inspection_ceiling_is_the_transports_body_limit() -> None:
    assert MAX_INSPECTED_BODY_BYTES == DEFAULT_MAX_REQUEST_BODY_SIZE


@pytest.mark.security
def test_a_body_past_the_transports_body_limit_is_passed_through_untouched() -> None:
    # The SDK refuses it with 413 before anything reads it, so nothing past this size can be served
    # and buffering it here to say so would be the defect.
    oversized = b"x" * (MAX_INSPECTED_BODY_BYTES + 1)
    app, sent = _drive(_scope(), [oversized])

    assert app.bodies == [oversized]
    assert _status(sent) == 200


@pytest.mark.parametrize(
    "scope",
    [
        _scope(path="/elsewhere"),
        _scope(method="GET", path="/health"),
        {"type": "lifespan"},
    ],
)
def test_a_request_to_another_path_or_of_another_type_is_not_inspected(scope: dict) -> None:
    app = RecordingApp()
    guard = ProtocolVersionGuard(app, path=MCP_PATH)
    reads = 0

    async def receive():
        nonlocal reads
        reads += 1
        return {"type": "http.request", "body": _modern_body(), "more_body": False}

    async def send(message):
        return None

    anyio.run(guard, scope, receive, send)

    assert app.calls == 1
    assert reads <= 1


@pytest.mark.security
@pytest.mark.parametrize("method", ["GET", "DELETE"])
@pytest.mark.parametrize("version", [None, "2025-06-18", MODERN])
def test_get_and_delete_on_the_mcp_path_are_refused_whatever_the_version_header(
    method: str, version: str | None
) -> None:
    # The SDK's stateless app opens an event stream for a GET that names a handshake-era version or
    # none, and nothing on this server ever writes to it, so each such request would hold a
    # connection and a task until the client left. The refusal is the same `405` the modern path gets.
    headers = [] if version is None else [(PROTOCOL_VERSION_HEADER, version)]
    app, sent = _drive(_scope(method=method, headers=headers), [b""])

    assert _status(sent) == 405
    assert dict(next(m for m in sent if m["type"].endswith("start"))["headers"])[b"allow"] == b"POST"
    assert app.calls == 0


@pytest.mark.security
@pytest.mark.parametrize("version", ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"])
def test_a_modern_request_with_a_handshake_era_version_header_is_refused(version: str) -> None:
    app, sent = _drive(_scope(headers=[(PROTOCOL_VERSION_HEADER, version)]), [_modern_body()])

    assert _status(sent) == 400
    assert _body(sent)["error"]["code"] == -32020
    assert app.calls == 0


@pytest.mark.security
def test_a_declared_over_limit_content_length_skips_read_ahead() -> None:
    app = RecordingApp()
    guard = ProtocolVersionGuard(app, path=MCP_PATH)
    scope = _scope(headers=[("content-length", str(MAX_INSPECTED_BODY_BYTES + 1))])
    reads = 0

    async def receive():
        nonlocal reads
        reads += 1
        return {"type": "http.request", "body": b"ignored", "more_body": False}

    async def send(_message):
        return None

    anyio.run(guard, scope, receive, send)

    assert app.calls == 1
    assert reads == 1


@pytest.mark.security
@pytest.mark.parametrize(
    ("method", "path", "headers", "expected"),
    [
        ("POST", MCP_PATH, [("host", "evil.example")], 421),
        ("GET", MCP_PATH, [("host", "evil.example")], 421),
        ("GET", "/mcp/", [("host", "evil.example")], 421),
        ("GET", "/health", [("host", "evil.example")], 421),
        ("POST", MCP_PATH, [("host", "127.0.0.1:8765"), ("host", "evil.example")], 421),
        ("POST", MCP_PATH, [("host", "127.0.0.1:8765"), ("origin", "http://evil.example")], 403),
    ],
)
def test_dns_rebinding_guard_refuses_before_protocol_guard_or_body_read(
    method: str, path: str, headers: list[tuple[str, str]], expected: int
) -> None:
    app = RecordingApp()
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=["127.0.0.1:8765"],
        allowed_origins=[],
    )
    wrapped = DnsRebindingGuard(ProtocolVersionGuard(app, path=MCP_PATH), security=security)
    reads = 0
    sent: list[dict] = []

    async def receive():
        nonlocal reads
        reads += 1
        return {"type": "http.request", "body": _modern_body(), "more_body": False}

    async def send(message):
        sent.append(message)

    anyio.run(wrapped, _scope(method=method, path=path, headers=headers), receive, send)

    assert _status(sent) == expected
    assert reads == 0
    assert app.calls == 0
