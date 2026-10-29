"""The HTTP transport's own decisions, provable without a socket.

Everything the pinned SDK already does is pinned over a real socket in
`tests/protocol/test_http_transport.py` instead, because a decision this repository does not make
cannot be tested here.
"""

from __future__ import annotations

import json

from media_mcp.mcp.http import (
    MAX_INSPECTED_BODY_BYTES,
    PROTOCOL_VERSION_HEADER,
    ProtocolVersionGuard,
    carries_modern_envelope,
    request_id,
)
import anyio
import pytest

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


def test_the_rejection_answers_the_identifier_the_request_used() -> None:
    assert request_id(_modern_body("abc")) == "abc"
    assert request_id(_modern_body(7)) == 7
    # A notification, a malformed body, and a non-scalar identifier all answer with a null id.
    assert request_id(json.dumps({"jsonrpc": "2.0", "method": "x"}).encode()) is None
    assert request_id(b"{oops") is None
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
    payload = b"".join(
        message.get("body", b"") for message in sent if message["type"].endswith("body")
    )
    return json.loads(payload)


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


def test_a_body_past_the_inspection_ceiling_is_passed_through_untouched() -> None:
    # Nothing this server accepts carries inline media, so a body this large is already outside the
    # contract. The SDK owns refusing it, and buffering it here to say so would be the defect.
    oversized = b"x" * (MAX_INSPECTED_BODY_BYTES + 1)
    app, sent = _drive(_scope(), [oversized])

    assert app.bodies == [oversized]
    assert _status(sent) == 200


@pytest.mark.parametrize(
    "scope",
    [
        _scope(method="GET"),
        _scope(method="DELETE"),
        _scope(path="/elsewhere"),
        {"type": "lifespan"},
    ],
)
def test_only_a_post_to_the_mcp_path_is_inspected(scope: dict) -> None:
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
