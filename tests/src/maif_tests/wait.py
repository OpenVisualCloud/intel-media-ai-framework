# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Waiting for curation jobs, winding them down, and retrying refused-for-load calls.

Every deadline is scaled for slow hosts by ``MAIF_TIMEOUT_SCALE``.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterable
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


def get_curation_job(curation: McpClient, job_id: str) -> dict[str, Any]:
    """``get_curation_job``'s answer; fail when the call does."""
    call = curation.call("get_curation_job", {"job_id": job_id})
    if call.is_error or not isinstance(call.structured, dict):
        raise AssertionError(f"get_curation_job {job_id} failed: {call.text}")
    return dict(call.structured)


def _wait_terminal(  # pylint: disable=too-many-arguments
    curation: McpClient,
    job_id: str,
    *,
    deadline: float,
    poll_s: float,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> tuple[dict[str, Any], bool]:
    """Poll ``get_curation_job`` until terminal or ``deadline``; returns ``(job, reached_terminal)``."""
    while True:
        job = get_curation_job(curation, job_id)
        if job.get("status") in TERMINAL_JOB_STATUSES:
            return job, True
        if clock() >= deadline:
            return job, False
        sleep(poll_s)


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
    scaled = timeout_s * timeout_scale()
    job, done = _wait_terminal(curation, job_id, deadline=clock() + scaled, poll_s=poll_s, clock=clock, sleep=sleep)
    if done:
        return job
    curation.call("cancel_curation_job", {"job_id": job_id})
    raise AssertionError(
        f"curation job {job_id} still {job.get('status')!r} after {scaled:.0f}s; "
        f"cancelled it (raise {TIMEOUT_SCALE_ENV} on a slow host)"
    )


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


def stop_curation_job(  # pylint: disable=too-many-arguments
    curation: McpClient,
    job_id: str,
    *,
    timeout_s: float = 600.0,
    poll_s: float = 1.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Cancel ``job_id`` and wait until it is terminal; fail if it is still going at the deadline.

    ``cancel_curation_job`` only flags a running job: the unit in flight still commits its index writes. So
    content is deleted only after this returns, or a late write would index it again.
    """
    call = curation.call("cancel_curation_job", {"job_id": job_id})
    if call.is_error:
        raise AssertionError(f"cancel_curation_job {job_id} failed: {call.text}")
    if isinstance(call.structured, dict) and call.structured.get("status") in TERMINAL_JOB_STATUSES:
        return dict(call.structured)
    scaled = timeout_s * timeout_scale()
    job, done = _wait_terminal(curation, job_id, deadline=clock() + scaled, poll_s=poll_s, clock=clock, sleep=sleep)
    if done:
        return job
    raise AssertionError(
        f"curation job {job_id} still {job.get('status')!r} {scaled:.0f}s after "
        f"cancel_curation_job (raise {TIMEOUT_SCALE_ENV} on a slow host)"
    )


def searchable(search: McpClient, content_id: str, tenant: str) -> bool:
    """Whether ``get_index_state`` reports ``content_id`` searchable in ``tenant``."""
    call = search.call("get_index_state", {"content_id": content_id, "tenant": tenant})
    if call.is_error or not isinstance(call.structured, dict):
        raise AssertionError(f"get_index_state {content_id} failed: {call.text}")
    assets = [a for a in call.structured.get("assets") or [] if a.get("content_id") == content_id]
    return bool(assets) and int(assets[0].get("searchable") or 0) > 0


def purge_content(  # pylint: disable=too-many-arguments
    search: McpClient,
    curation: McpClient,
    content_id: str,
    tenant: str,
    job_ids: Iterable[str],
    *,
    timeout_s: float = 600.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Stop every job in ``job_ids``, then delete ``content_id`` from ``tenant`` and check it is gone."""
    for job_id in job_ids:
        stop_curation_job(curation, job_id, timeout_s=timeout_s, clock=clock, sleep=sleep)
    call = search.call("delete_content", {"content_id": content_id, "tenant": tenant})
    if call.is_error:
        raise AssertionError(f"delete_content {content_id} in {tenant} failed: {call.text}")
    if searchable(search, content_id, tenant):
        raise AssertionError(f"{content_id} is still searchable in {tenant} after delete_content")
