# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Assertion helpers for scenarios."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from maif_tests.clients import ToolCall

_CLOSED = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_OPEN = re.compile(r"<think>", re.IGNORECASE)
_CLOSE = re.compile(r"</think>", re.IGNORECASE)


def ok(call: ToolCall) -> Any:
    """Assert ``call`` succeeded and return its structured payload."""
    if call.is_error:
        code = f" [{call.error_code}]" if call.error_code else ""
        raise AssertionError(f"tool {call.tool!r} failed{code} (status={call.status}): {call.text}")
    return call.structured


def strip_think(text: str) -> str:
    """The visible part of a model answer: ``<think>`` blocks and stray tags removed."""
    rest = _CLOSED.sub("", text)
    if _CLOSE.search(rest):
        rest = _CLOSE.split(rest)[-1]
    return _OPEN.sub("", rest).strip()


def _keyword_found(keyword: str, text: str) -> bool:
    """Word-start match: 'man' does not match 'woman', 'digit' matches 'digits'."""
    pattern = r"(?<![a-z0-9])" + r"\s+".join(re.escape(part) for part in keyword.lower().split())
    return re.search(pattern, text) is not None


def check_keywords(text: str, groups: Sequence[Sequence[str]]) -> bool:
    """True when every group has at least one keyword at a word start in ``text`` (case-insensitive)."""
    body = re.sub(r"\s+", " ", strip_think(text).lower().replace("’", "'"))
    return all(any(_keyword_found(word, body) for word in group) for group in groups)


def evidence_within(rows: Sequence[Mapping[str, Any]], duration_ns: int, *, tolerance_ns: int = 0) -> None:
    """Assert ``rows`` is non-empty and every span lies within ``[0, duration_ns + tolerance_ns]``."""
    if not rows:
        raise AssertionError("expected at least one evidence row, got none")
    upper = duration_ns + tolerance_ns
    for idx, row in enumerate(rows):
        start, end = row.get("start_ns"), row.get("end_ns")
        if not isinstance(start, int) or not isinstance(end, int):
            raise AssertionError(f"evidence row {idx} has no integer start_ns/end_ns: {row!r}")
        if start < 0 or end < start or end > upper:
            raise AssertionError(f"evidence row {idx} span [{start}, {end}] is outside [0, {upper}]")
