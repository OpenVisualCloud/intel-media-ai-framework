"""Serve the media tools over Streamable HTTP, on the requirements the SDK does not cover itself.

**Most of this transport is configuration, and that is a measured result rather than an assumption.**
`tests/protocol/test_http_transport.py` drives the pinned SDK over a real socket and pins what it
already does: `403` on a disallowed `Origin`, `421` on a `Host` outside the allowed list, `405` with
`Allow: POST` on GET and DELETE, `-32020` on a routing header that disagrees with the body, `-32022`
naming the supported versions, `404` with `-32601` for an unknown method, `202` with no body for an
accepted notification, and `resultType`, `ttlMs` and `cacheScope` on a list result. None of that is
ours to reimplement, and a copy of it here would be a second opinion for a client to trip over.

Two decisions are ours:

- **Stateless, so no `Mcp-Session-Id` is ever issued.** The protocol model represents cross-call
  state as application handles, not transport sessions, and the stateful mode of the SDK's app both
  issues a session identifier and then demands it back — measured, and the reason this is not merely
  a preference.
- **Two rungs of the validation ladder are missing, and this module supplies them.** The SDK selects the
  modern path from the `MCP-Protocol-Version` header, so a request carrying the modern `_meta`
  envelope with that header absent is served on the handshake-era path instead of being rejected:
  it gets a valid reply that silently lacks every modern result field. A missing routing header must
  be answered with `-32020`, so `ProtocolVersionGuard` answers that one case.
- **Any method but POST on the MCP path is refused whatever the version header says.** The SDK refuses
  one that names the modern version, but a stateless server has no stream to offer a GET that names
  a handshake-era version or none, and the SDK opens one anyway: an event stream nothing ever
  writes to, held until the client leaves.

The response stream is never wrapped, because progress notifications and the stream-close
cancellation signal both live on it.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, MutableMapping
from dataclasses import dataclass
from typing import Any

import uvicorn
from mcp.server import MCPServer
from mcp.server.transport_security import (
    DEFAULT_MAX_REQUEST_BODY_SIZE,
    TransportSecurityMiddleware,
    TransportSecuritySettings,
)
from mcp.types import HEADER_MISMATCH, PROTOCOL_VERSION_META_KEY
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from media_mcp.configuration import HttpTransport

#: The routing header the specification requires on every modern request, lowercased as ASGI
#: delivers it. Spelled here rather than imported, because the SDK's copy lives in a private module.
PROTOCOL_VERSION_HEADER = "mcp-protocol-version"
#: The most of a request body the guard reads, which is the most the SDK will accept. A request body
#: is JSON arguments and never media, so this is never large in practice, and it is bounded by the
#: transport's own limit rather than by a smaller number of ours because a ceiling below what the SDK
#: serves is a bypass: padding a modern-envelope request past it would have it answered on the
#: handshake-era path. Past this the SDK answers `413` before it reads a byte, so nothing it would
#: serve goes uninspected. It is also passed to the SDK app, so the two cannot drift apart.
MAX_INSPECTED_BODY_BYTES = DEFAULT_MAX_REQUEST_BODY_SIZE
_MISSING_VERSION_HEADER_MESSAGE = (
    f"{PROTOCOL_VERSION_HEADER} header is required for a request carrying the {PROTOCOL_VERSION_META_KEY} envelope"
)

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
AsgiApp = Callable[[Scope, Receive, Send], Awaitable[None]]


def carries_modern_envelope(body: bytes) -> bool:
    """Whether this body claims the modern protocol in its per-request envelope.

    The pure half of the guard: a decision over bytes, with no transport in sight. A body that is
    not JSON, or not an object, claims nothing — the SDK owns what to say about a malformed one, and
    answering it here would replace its error with a less accurate one. A body nested too deeply for
    the decoder is malformed in that sense: `RecursionError` is not a `ValueError`, and letting it out
    would turn a cheap request into a bare `500`.
    """
    try:
        decoded = json.loads(body)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return False
    frames = decoded if isinstance(decoded, list) else [decoded]
    return any(_frame_claims_modern(frame) for frame in frames)


def _frame_claims_modern(frame: object) -> bool:
    if not isinstance(frame, dict):
        return False
    meta = frame.get("params", {})
    meta = meta.get("_meta") if isinstance(meta, dict) else None
    return isinstance(meta, dict) and PROTOCOL_VERSION_META_KEY in meta


def request_id(body: bytes) -> object:
    """The `id` to answer a rejection with, or `None` when the body does not carry a usable one."""
    try:
        decoded = json.loads(body)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return None
    if not isinstance(decoded, dict):
        return None
    identifier = decoded.get("id")
    return identifier if isinstance(identifier, (str, int)) else None


@dataclass(frozen=True)
class _BufferedBody:
    """The body read ahead of the application, and the messages to hand it afterwards."""

    payload: bytes | None
    messages: tuple[Message, ...]


class ProtocolVersionGuard:
    """Reject a modern-envelope request whose `MCP-Protocol-Version` header is absent, and anything but a POST.

    No other body is inspected. A request that carries the header, is not a POST, or is not addressed
    to the MCP path is handed straight through without its body being read, so the only requests that
    pay for a read-ahead are the ones already outside the modern contract. A GET, DELETE or any other
    method on the MCP path is answered `405` without reaching the SDK, because for some version headers the SDK would
    answer it with a stream that never ends.
    """

    def __init__(self, app: AsgiApp, *, path: str) -> None:
        self._app = app
        self._path = path

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self._is_unserved_method(scope):
            await _refuse_method(send)
            return
        if not self._inspects(scope):
            await self._app(scope, receive, send)
            return
        buffered = await _read_ahead(receive)
        replay = _replaying(buffered.messages, receive)
        if buffered.payload is not None and carries_modern_envelope(buffered.payload):
            await _reject(send, request_id(buffered.payload))
            return
        await self._app(scope, replay, send)

    def _is_unserved_method(self, scope: Scope) -> bool:
        return scope.get("type") == "http" and scope.get("path") == self._path and scope.get("method") != "POST"

    def _inspects(self, scope: Scope) -> bool:
        if scope.get("type") != "http" or scope.get("method") != "POST":
            return False
        if scope.get("path") != self._path:
            return False
        return not any(name.lower() == PROTOCOL_VERSION_HEADER.encode() for name, _ in scope.get("headers", ()))


async def _read_ahead(receive: Receive) -> _BufferedBody:
    """Collect the request body, stopping at the inspection ceiling rather than buffering past it.

    Every message read is kept so the application still receives the request exactly as the client
    sent it. Past the ceiling the payload is reported as `None`, which means "not inspected" rather
    than "empty": the guard then passes the request through untouched.
    """
    messages: list[Message] = []
    payload = bytearray()
    truncated = False
    while True:
        message = await receive()
        messages.append(message)
        if message.get("type") != "http.request":
            break
        payload += message.get("body", b"")
        if len(payload) > MAX_INSPECTED_BODY_BYTES:
            truncated = True
            break
        if not message.get("more_body", False):
            break
    return _BufferedBody(None if truncated else bytes(payload), tuple(messages))


def _replaying(messages: tuple[Message, ...], receive: Receive) -> Receive:
    pending = list(messages)

    async def replay() -> Message:
        if pending:
            return pending.pop(0)
        return await receive()

    return replay


async def _refuse_method(send: Send) -> None:
    """The same `405` with `Allow: POST` the SDK gives a GET that names the modern version."""
    await send(
        {
            "type": "http.response.start",
            "status": 405,
            "headers": [(b"allow", b"POST"), (b"content-length", b"0")],
        }
    )
    await send({"type": "http.response.body", "body": b""})


async def _reject(send: Send, identifier: object) -> None:
    body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": identifier,
            "error": {"code": HEADER_MISMATCH, "message": _MISSING_VERSION_HEADER_MESSAGE},
        }
    ).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 400,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


def _register_health_route(server: MCPServer, security: TransportSecuritySettings) -> None:
    """Add the one route a deployment can probe without speaking the protocol.

    Every other rung of this transport needs a JSON-RPC body, the routing header and an SSE-capable
    `Accept`, which is a lot to ask of a container healthcheck or a Kubernetes probe — and asking it
    made both of them settle for a TCP connect instead, which passes against a server that answers
    `421` to every real request.

    It is registered on the server rather than wrapped around the app, but the SDK applies its Host
    and Origin check only inside its own transport, not to a custom route. So the route runs the SDK's
    validator over the same settings the transport was given, and a probe that reaches it under a
    name the tools refuse gets the same `421` or `403` rather than a `200` that hides the
    misconfiguration. A probe dials a loopback name, which the default list already covers.

    **It reports liveness and nothing else.** It opens no session, reads no media, and says nothing
    about which tools are registered or whether a model is reachable: `tools/list` answers that, and a
    health route that grew a second opinion would be one more thing to keep true.
    """

    validator = TransportSecurityMiddleware(security)

    @server.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> Response:
        refusal = await validator.validate_request(request)
        return refusal or JSONResponse({"status": "ok"})


def http_app(server: MCPServer, transport: HttpTransport) -> AsgiApp:
    """Wrap the SDK's Streamable HTTP app in the rungs it does not serve."""
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(transport.allowed_hosts),
        allowed_origins=list(transport.allowed_origins),
    )
    _register_health_route(server, security)
    app = server.streamable_http_app(
        streamable_http_path=transport.path,
        # Server-Sent Events rather than a single JSON body, because a request's progress
        # notifications travel on its own response stream and a plain body has no stream to carry
        # them. Closing that stream is also the cancellation signal on this transport.
        json_response=False,
        stateless_http=True,
        transport_security=security,
        max_request_body_size=MAX_INSPECTED_BODY_BYTES,
    )
    return ProtocolVersionGuard(app, path=transport.path)


def serve(server: MCPServer, transport: HttpTransport) -> None:
    """Run the wrapped app until the process is stopped.

    Uvicorn is driven directly rather than through `MCPServer.run`, because that helper builds its
    own app and so cannot be handed the wrapped one.
    """
    uvicorn.Server(
        uvicorn.Config(
            http_app(server, transport),
            host=transport.host,
            port=transport.port,
            log_level="warning",
        )
    ).run()
