"""Waiting for curation jobs and retrying refused-for-load calls, with deadlines scaled for slow hosts."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

from maif_tests.clients import McpClient, ToolCall

TERMINAL_JOB_STATUSES = frozenset({"succeeded", "partial", "failed", "cancelled"})
TIMEOUT_SCALE_ENV = "MAIF_TIMEOUT_SCALE"


def timeout_scale() -> float:
    """The deadline multiplier from ``MAIF_TIMEOUT_SCALE`` (default 1)."""
    raw = os.environ.get(TIMEOUT_SCALE_ENV, "").strip()
    scale = float(raw) if raw else 1.0
    if scale <= 0:
        raise ValueError(f"{TIMEOUT_SCALE_ENV} must be positive, got {raw!r}")
    return scale


def poll_curation_job(  # pylint: disable=too-many-arguments
    curation: McpClient,
    job_id: str,
    *,
    timeout_s: float = 600.0,
    poll_s: float = 1.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Poll ``get_curation_job`` until the job is terminal; cancel it and fail if the deadline passes."""
    deadline = clock() + timeout_s * timeout_scale()
    while True:
        call = curation.call("get_curation_job", {"job_id": job_id})
        if call.is_error or not isinstance(call.structured, dict):
            raise AssertionError(f"get_curation_job {job_id} failed: {call.text}")
        job = dict(call.structured)
        if job.get("status") in TERMINAL_JOB_STATUSES:
            return job
        if clock() >= deadline:
            curation.call("cancel_curation_job", {"job_id": job_id})
            raise AssertionError(
                f"curation job {job_id} still {job.get('status')!r} after {timeout_s * timeout_scale():.0f}s; "
                f"cancelled it (raise {TIMEOUT_SCALE_ENV} on a slow host)"
            )
        sleep(poll_s)


def retry_capacity(
    fn: Callable[[], ToolCall],
    *,
    timeout_s: float = 60.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> ToolCall:
    """Call ``fn`` again, with backoff, only while it is refused with retryable ``CAPACITY_EXCEEDED``."""
    deadline = clock() + timeout_s * timeout_scale()
    delay = 0.5
    while True:
        call = fn()
        if not (call.is_error and call.error_code == "CAPACITY_EXCEEDED" and call.retryable) or clock() >= deadline:
            return call
        sleep(min(delay, max(0.0, deadline - clock())))
        delay = min(delay * 2.0, 5.0)
