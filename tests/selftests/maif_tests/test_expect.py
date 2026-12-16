# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Assertion helpers."""

from __future__ import annotations

import pytest

from maif_tests.clients import ToolCall
from maif_tests.expect import check_keywords, evidence_within, ok, strip_think


def test_ok_unwraps_or_names_the_error() -> None:
    assert ok(ToolCall("t", {"a": 1}, False, "")) == {"a": 1}
    with pytest.raises(AssertionError, match=r"tool 't' failed \[BAD\] \(status=error\): boom"):
        ok(ToolCall("t", None, True, "boom", "BAD", status="error"))


def test_strip_think() -> None:
    assert strip_think("<think>plan</think> Done.") == "Done."
    assert strip_think("leaked</think> answer") == "answer"
    assert strip_think("<THINK>open") == "open"


def test_check_keywords_matches_word_starts_in_every_group() -> None:
    assert check_keywords("Two DIGITS on white", [["digit"], ["white", "black"]])
    assert not check_keywords("a woman", [["man"]])
    assert not check_keywords("digits", [["digit"], ["home"]])
    assert check_keywords("<think>home</think> the digits", [["digit"]])
    assert not check_keywords("<think>home</think> the digits", [["home"]])


def test_evidence_within() -> None:
    evidence_within([{"start_ns": 0, "end_ns": 10}], 10)
    evidence_within([{"start_ns": 0, "end_ns": 15}], 10, tolerance_ns=5)
    for rows, match in (
        ([], "none"),
        ([{"start_ns": 0}], "integer"),
        ([{"start_ns": 5, "end_ns": 4}], "outside"),
        ([{"start_ns": 0, "end_ns": 11}], "outside"),
    ):
        with pytest.raises(AssertionError, match=match):
            evidence_within(rows, 10)
