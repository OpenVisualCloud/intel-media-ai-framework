# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Calls to the two MCP servers, always answered with a result envelope rather than an exception.

media-processing reports every failure as an envelope with status error or cancelled and a
structured error. Transport failures and calls refused before a tool runs are folded into the same
shape here, so the pipeline branches on one thing: status and error.retryable.
"""

import asyncio
import logging
import time
from typing import Any, Protocol

from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport

from . import calllog, config, limits

logger = logging.getLogger(__name__)

UNREACHABLE = "UPSTREAM_UNREACHABLE"
REFUSED = "CALL_REFUSED"


class ToolCaller(Protocol):
    async def call(self, tool: str, arguments: dict[str, Any], timeout_s: float) -> dict: ...


class MediaCaller(ToolCaller, Protocol):
    async def tool_names(self, timeout_s: float) -> frozenset[str] | None: ...


def error_envelope(code: str, message: str, retryable: bool) -> dict:
    return {
        "status": "error",
        "data": None,
        "error": {"code": code, "category": "external", "message": message, "retryable": retryable},
    }


def failed(payload: dict) -> bool:
    return payload.get("status") in ("error", "cancelled")


def is_retryable(payload: dict) -> bool:
    return failed(payload) and bool((payload.get("error") or {}).get("retryable"))


def describe(payload: dict) -> tuple[str, str]:
    error = payload.get("error") or {}
    return (
        error.get("code") or payload.get("status") or "UNKNOWN",
        error.get("message") or "no message",
    )


class McpToolCaller:
    """One MCP client session per call. A job makes tens of calls over minutes, and a fresh session
    each time means a restarted upstream costs one failed call rather than every call after it."""

    def __init__(self, target: Any):
        """target is the server's MCP URL, or for tests a server object fastmcp connects to in
        process."""
        self._target = target

    def _client(self, timeout_s: float) -> Client:
        transport = StreamableHttpTransport(self._target) if isinstance(self._target, str) else self._target
        return Client(transport, timeout=timeout_s)

    async def call(self, tool: str, arguments: dict[str, Any], timeout_s: float) -> dict:
        try:
            async with self._client(timeout_s) as client:
                result = await client.call_tool(tool, arguments, timeout=timeout_s, raise_on_error=False)
        # Every transport failure becomes an envelope.
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning("call to %s at %s failed: %s", tool, self._target, exc)
            return error_envelope(UNREACHABLE, f"{type(exc).__name__}: {exc}", retryable=True)
        payload = result.structured_content
        if isinstance(payload, dict) and not (result.is_error and "status" not in payload):
            return payload
        text = " ".join(getattr(block, "text", "") for block in result.content or []).strip()
        if result.is_error:
            return error_envelope(REFUSED, text or f"{tool} refused the call", retryable=False)
        return error_envelope(REFUSED, f"{tool} returned no structured result", retryable=False)

    async def tool_names(self, timeout_s: float) -> frozenset[str] | None:
        """The names of the tools the server offers now, or None when it cannot be asked in time."""
        try:
            async with asyncio.timeout(timeout_s), self._client(timeout_s) as client:
                tools = await client.list_tools()
        # Unknown rather than fatal: the job's own calls report an unreachable server.
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning("listing the tools at %s failed: %s: %s", self._target, type(exc).__name__, exc)
            return None
        return frozenset(tool.name for tool in tools)


async def _attempt(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    caller: ToolCaller,
    tool: str,
    arguments: dict[str, Any],
    timeout_s: float,
    attempt: int,
    requested_ns: int | None = None,
) -> dict:
    """One attempt, logged. requested_ns is when the attempt was asked for (default: now); whatever
    waits between then and sending the call, such as a curation-side gate, is the line's queued_ns."""
    started_ns = time.monotonic_ns()
    requested_ns = started_ns if requested_ns is None else requested_ns
    try:
        payload = await caller.call(tool, arguments, timeout_s)
    except asyncio.CancelledError:
        # Cancelled in flight (run_together cancels the siblings of a failed call): the request may
        # already have reached upstream, so the attempt still gets its line.
        calllog.record_call(tool, attempt, started_ns, arguments, {}, cancelled=True, requested_ns=requested_ns)
        raise
    calllog.record_call(tool, attempt, started_ns, arguments, payload, requested_ns=requested_ns)
    return payload


def media_timeout(tool_deadline_s: int) -> float:
    return tool_deadline_s + config.UPSTREAM_CALL_MARGIN_S


# One call's fields.
async def call_media(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    caller: ToolCaller,
    tool: str,
    key: str,
    arguments: dict[str, Any],
    deadline_s: int,
    attempts: int | None = None,
) -> dict:
    """Call a media-processing tool, retrying a retryable failure under a new idempotency key: an
    unchanged key would replay the recorded failure instead of trying again."""
    attempts = attempts or config.UPSTREAM_ATTEMPTS
    payload: dict = {}
    for attempt in range(attempts):
        attempt_key = f"{key}:a{attempt}"
        if len(attempt_key) > limits.MAX_IDEMPOTENCY_KEY_LENGTH:
            raise ValueError(f"idempotency key {attempt_key!r} is over the upstream limit")
        payload = await _attempt(
            caller, tool, {"idempotency_key": attempt_key, **arguments}, media_timeout(deadline_s), attempt
        )
        if not is_retryable(payload) or attempt == attempts - 1:
            return payload
        code, message = describe(payload)
        logger.info("%s failed with retryable %s (%s); retrying", tool, code, message)
        await asyncio.sleep(config.UPSTREAM_RETRY_BACKOFF_S * (attempt + 1))
    return payload


async def call_once(
    caller: ToolCaller, tool: str, arguments: dict[str, Any], timeout_s: float, attempts: int | None = None
) -> dict:
    """Call a tool that takes no idempotency key, retrying only when it could not be reached."""
    attempts = attempts or config.UPSTREAM_ATTEMPTS
    payload: dict = {}
    for attempt in range(attempts):
        payload = await _attempt(caller, tool, arguments, timeout_s, attempt)
        code, _ = describe(payload)
        if not (failed(payload) and code == UNREACHABLE) or attempt == attempts - 1:
            return payload
        await asyncio.sleep(config.UPSTREAM_RETRY_BACKOFF_S * (attempt + 1))
    return payload
