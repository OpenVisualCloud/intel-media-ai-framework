# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""media-processing's fuzz harnesses: each replays its committed seeds once (the default), or fuzzes for
``--fuzz-seconds`` and fails on every finding not listed as known here. See mcp-servers/fuzzing/README.md."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

import fuzzrun

pytestmark = pytest.mark.security

#: Found, and deliberately not fixed: reported as a KnownFinding warning instead of a failure.
KNOWN = {
    "tool_arguments": {
        "Violation[sdk-validation-text-is-not-a-structured-error]": (
            "the MCP SDK validates arguments inside Tool.run, before any of this server's code, and offers no hook "
            "to turn the failure into the structured error"
        ),
    },
}
HARNESSES = fuzzrun.harnesses(Path(__file__).parent, KNOWN)


@pytest.mark.parametrize("harness", HARNESSES, ids=lambda h: h.target)
def test_harness_finds_nothing_new(harness: fuzzrun.Harness, fuzz_check: Callable[[fuzzrun.Harness], None]) -> None:
    fuzz_check(harness)


def test_every_harness_has_seeds() -> None:
    assert HARNESSES
    for harness in HARNESSES:
        assert any(harness.seeds.iterdir()), f"{harness.id} has no seeds in {harness.seeds}"
