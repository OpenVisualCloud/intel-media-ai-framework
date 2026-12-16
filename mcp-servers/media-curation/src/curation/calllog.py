# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""An optional line per upstream call, for measuring where a job's time goes.

Off by default. With CURATION_CALL_LOG=1 each attempt at an upstream tool call writes one JSON
object to stderr through the dedicated logger `curation.calls`. The logger has its own handler and
does not propagate, so it works although uvicorn leaves the root logger at WARNING, and it adds no
line to any other logger. The job, unit and stage a call belongs to travel in a context variable,
so overlapping asyncio tasks each keep their own. Times are time.monotonic_ns(), which containers
on one host share.
"""

import json
import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, TextIO

from . import config

LOGGER_NAME = "curation.calls"
_logger = logging.getLogger(LOGGER_NAME)
_enabled = False  # pylint: disable=invalid-name


@dataclass(frozen=True)
class CallContext:
    job_id: str | None = None
    unit: str | None = None
    stage: str | None = None


_context: ContextVar[CallContext] = ContextVar("curation_call_context", default=CallContext())


def enable(stream: TextIO | None = None) -> None:
    """Start writing lines to stream (default stderr), replacing any handler of an earlier call."""
    global _enabled  # pylint: disable=global-statement
    disable()
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(handler)
    _logger.setLevel(logging.INFO)
    _logger.propagate = False
    _enabled = True


def disable() -> None:
    global _enabled  # pylint: disable=global-statement
    _enabled = False
    for handler in list(_logger.handlers):
        _logger.removeHandler(handler)


def enabled() -> bool:
    return _enabled


@contextmanager
def scope(job_id: str | None = None, unit: str | None = None, stage: str | None = None) -> Iterator[None]:
    """Name the job, unit and stage of the calls made inside; a field left None keeps its outer value."""
    current = _context.get()
    token = _context.set(
        replace(
            current,
            job_id=job_id or current.job_id,
            unit=unit or current.unit,
            stage=stage or current.stage,
        )
    )
    try:
        yield
    finally:
        _context.reset(token)


def _lengths(fields: dict[str, Any]) -> dict[str, int]:
    return {name: len(value) for name, value in fields.items() if isinstance(value, list)}


def _counts(fields: dict[str, Any]) -> dict[str, int]:
    """The result's own `*_count` integers, such as caption_image's succeeded_count and failed_count."""
    return {
        name: value
        for name, value in fields.items()
        if name.endswith("_count") and isinstance(value, int) and not isinstance(value, bool) and value >= 0
    }


def record_call(  # pylint: disable=too-many-arguments
    tool: str,
    attempt: int,
    t_start: int,
    arguments: dict[str, Any],
    payload: dict,
    *,
    cancelled: bool = False,
    requested_ns: int | None = None,
) -> None:
    """Write the line for one attempt. t_start is time.monotonic_ns() taken when the call is sent;
    requested_ns is when the pipeline asked for the attempt, so queued_ns (t_start - requested_ns) is
    its wait for a curation-side slot, 0 without one. cancelled means the attempt was cancelled here
    before upstream answered (status `cancelled`, no result)."""
    if not _enabled:
        return
    t_end = time.monotonic_ns()
    context = _context.get()
    error = payload.get("error") or {}
    failed = payload.get("status") in ("error", "cancelled")
    data = payload.get("data")
    result_n = {**_lengths(data), **_counts(data)} if isinstance(data, dict) else {}
    result_n.update(_lengths(payload))
    if isinstance(payload.get("indexed"), int):
        result_n["indexed"] = payload["indexed"]
    elapsed = (payload.get("metrics") or {}).get("elapsed_ns")
    line = {
        "event": "upstream_call",
        "job": context.job_id,
        "unit": context.unit,
        "stage": context.stage,
        "tool": tool,
        "attempt": attempt,
        "t_start": t_start,
        "t_end": t_end,
        "status": "cancelled" if cancelled else "error" if failed else "ok",
        "error_code": error.get("code") if failed else None,
        "retryable": bool(error.get("retryable")) if failed else None,
        "elapsed_ns": elapsed if isinstance(elapsed, int) else None,
        "args_n": _lengths(arguments),
        "result_n": result_n,
        "queued_ns": max(0, t_start - requested_ns) if requested_ns is not None else 0,
    }
    _logger.info(json.dumps(line, separators=(",", ":")))


if config.CALL_LOG:
    enable()
