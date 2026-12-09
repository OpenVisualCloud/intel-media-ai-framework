# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""video-curation-search's fuzz harnesses: each replays its committed seeds once (the default), or fuzzes for
``--fuzz-seconds`` and fails on every finding not listed as known here. See mcp-servers/fuzzing/README.md."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

import fuzzrun

pytestmark = pytest.mark.security

#: Found, and deliberately not fixed: reported as a KnownFinding warning instead of a failure. None so far.
KNOWN: dict[str, dict[str, str]] = {}
HARNESSES = fuzzrun.harnesses(Path(__file__).parent, KNOWN)


@pytest.mark.parametrize("harness", HARNESSES, ids=lambda h: h.target)
def test_harness_finds_nothing_new(harness: fuzzrun.Harness, fuzz_check: Callable[[fuzzrun.Harness], None]) -> None:
    fuzz_check(harness)


def test_every_harness_has_seeds() -> None:
    assert HARNESSES
    for harness in HARNESSES:
        assert any(harness.seeds.iterdir()), f"{harness.id} has no seeds in {harness.seeds}"
