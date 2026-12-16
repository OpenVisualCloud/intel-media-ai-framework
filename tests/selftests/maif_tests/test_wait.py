# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Curation job polling and capacity retries on a fake clock."""

from __future__ import annotations

from typing import Any

import pytest

from maif_tests.clients import ToolCall
from maif_tests.wait import poll_curation_job, purge_content, retry_capacity, stop_curation_job, timeout_scale


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(seconds, 0.01)


class _Curation:
    def __init__(self, statuses: list[str]) -> None:
        self.statuses = statuses
        self.calls: list[str] = []

    def call(self, tool: str, arguments: dict[str, Any]) -> ToolCall:
        self.calls.append(tool)
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        return ToolCall(tool, {"job_id": arguments["job_id"], "status": status}, False, "")


def test_poll_returns_the_terminal_job() -> None:
    clock = _Clock()
    cur = _Curation(["queued", "running", "succeeded"])
    job = poll_curation_job(cur, "j1", clock=clock, sleep=clock.sleep)  # type: ignore[arg-type]
    assert job["status"] == "succeeded"
    assert cur.calls == ["get_curation_job"] * 3


def test_poll_cancels_and_fails_at_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAIF_TIMEOUT_SCALE", "2")
    clock = _Clock()
    cur = _Curation(["running"])
    with pytest.raises(AssertionError, match=r"still 'running' after 20s; cancelled"):
        poll_curation_job(cur, "j1", timeout_s=10, clock=clock, sleep=clock.sleep)  # type: ignore[arg-type]
    assert cur.calls[-1] == "cancel_curation_job"
    assert clock.now >= 20


def test_poll_fails_on_a_tool_error() -> None:
    class _Broken:
        def call(self, tool: str, arguments: dict[str, Any]) -> ToolCall:
            del arguments
            return ToolCall(tool, None, True, "no curation job")

    with pytest.raises(AssertionError, match="no curation job"):
        poll_curation_job(_Broken(), "j1")  # type: ignore[arg-type]


def _busy(retryable: bool = True) -> ToolCall:
    return ToolCall("probe_video", {}, True, "busy", "CAPACITY_EXCEEDED", retryable, "error")


def test_retry_capacity_retries_only_retryable_capacity_refusals() -> None:
    clock = _Clock()
    answers = [_busy(), _busy(), ToolCall("probe_video", {"status": "ok"}, False, "")]
    assert not retry_capacity(lambda: answers.pop(0), clock=clock, sleep=clock.sleep).is_error

    other = [_busy(retryable=False), ToolCall("probe_video", {}, False, "")]
    assert retry_capacity(lambda: other.pop(0), clock=clock, sleep=clock.sleep).error_code == "CAPACITY_EXCEEDED"


def test_retry_capacity_gives_up_at_the_deadline() -> None:
    clock = _Clock()
    assert retry_capacity(_busy, timeout_s=3, clock=clock, sleep=clock.sleep).is_error
    assert 3 <= clock.now < 4


def test_timeout_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAIF_TIMEOUT_SCALE", raising=False)
    assert timeout_scale() == 1.0
    monkeypatch.setenv("MAIF_TIMEOUT_SCALE", "0")
    with pytest.raises(ValueError, match="positive"):
        timeout_scale()


class _Stack:
    """media-curation and video-curation-search, logging every call in one list, in order."""

    def __init__(
        self, statuses: list[str], *, cancel_status: str = "running", searchable_after_delete: int = 0
    ) -> None:
        self.statuses = statuses
        self.cancel_status = cancel_status
        self.searchable = 1
        self.searchable_after_delete = searchable_after_delete
        self.log: list[str] = []

    def call(self, tool: str, arguments: dict[str, Any]) -> ToolCall:
        self.log.append(tool)
        if tool == "cancel_curation_job":
            return ToolCall(tool, {"job_id": arguments["job_id"], "status": self.cancel_status}, False, "")
        if tool == "get_curation_job":
            status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
            return ToolCall(tool, {"job_id": arguments["job_id"], "status": status}, False, "")
        if tool == "delete_content":
            self.searchable = self.searchable_after_delete
        if tool == "get_index_state":
            asset = {"content_id": arguments["content_id"], "searchable": self.searchable}
            return ToolCall(tool, {"assets": [asset]}, False, "")
        return ToolCall(tool, {}, False, "")


def test_stop_returns_immediately_when_cancel_is_already_terminal() -> None:
    stack = _Stack([], cancel_status="cancelled")
    assert stop_curation_job(stack, "j1")["status"] == "cancelled"  # type: ignore[arg-type]
    assert stack.log == ["cancel_curation_job"]


def test_stop_waits_for_the_cancelled_job_to_end() -> None:
    clock = _Clock()
    stack = _Stack(["running", "running", "cancelled"])
    assert stop_curation_job(stack, "j1", clock=clock, sleep=clock.sleep)["status"] == "cancelled"  # type: ignore[arg-type]
    assert stack.log == ["cancel_curation_job"] + ["get_curation_job"] * 3


def test_stop_fails_when_the_job_does_not_end() -> None:
    clock = _Clock()
    with pytest.raises(AssertionError, match=r"still 'running' 10s after cancel_curation_job"):
        stop_curation_job(_Stack(["running"]), "j1", timeout_s=10, clock=clock, sleep=clock.sleep)  # type: ignore[arg-type]


def test_purge_deletes_only_after_every_job_ended() -> None:
    clock = _Clock()
    stack = _Stack(["running", "succeeded"])
    purge_content(stack, stack, "sha256:x", "t", ["j1", "j2"], clock=clock, sleep=clock.sleep)  # type: ignore[arg-type]
    assert stack.log == [
        "cancel_curation_job",
        "get_curation_job",
        "get_curation_job",
        "cancel_curation_job",
        "get_curation_job",
        "delete_content",
        "get_index_state",
    ]


def test_purge_fails_when_the_content_stays_searchable() -> None:
    stack = _Stack(["cancelled"], searchable_after_delete=1)
    with pytest.raises(AssertionError, match="still searchable in t after delete_content"):
        purge_content(stack, stack, "sha256:x", "t", [])  # type: ignore[arg-type]
