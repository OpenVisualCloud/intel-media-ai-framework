# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The generated block in `docs/using/tool-api.md` must match what the server advertises.

A checked-in generated document is only trustworthy if something re-derives it. Without this, the
block would keep whatever it said on the day someone last ran the exporter, while the schemas moved
underneath it — which is exactly the drift that made the hand-written per-tool sections it replaced
unreliable.
"""

import pytest

from publication.tool_reference import (
    END_MARKER,
    START_MARKER,
    TOOL_API_PATH,
    replace_section,
    rewritten,
)
from publication.tool_surface import advertised_tools


def test_the_checked_in_block_matches_the_advertised_schemas() -> None:
    current = TOOL_API_PATH.read_text(encoding="utf-8")

    assert rewritten(TOOL_API_PATH) == current, "the generated tool reference is stale — run `make export-schemas`"


def test_the_block_is_regenerated_in_place_and_leaves_the_prose_alone() -> None:
    """The hand-written half of the document is the half a generator must never touch."""
    current = TOOL_API_PATH.read_text(encoding="utf-8")
    before, _, rest = current.partition(START_MARKER)
    _, _, after = rest.partition(END_MARKER)

    regenerated = rewritten(TOOL_API_PATH)

    assert regenerated.startswith(before)
    assert regenerated.endswith(after)
    assert before.strip() and after.strip(), (
        "the markers sit at a document boundary, so this test would pass vacuously; "
        "the block is meant to be surrounded by hand-written prose"
    )


def test_a_missing_marker_fails_loudly_rather_than_writing_nothing() -> None:
    """A silent no-op here would look like a document with nothing to regenerate.

    That is the failure mode the reference implementation guards with `markers not found`, and it is
    worth copying: a renamed heading must break the build rather than freeze the block.
    """
    with pytest.raises(SystemExit, match="markers not found"):
        replace_section("# A document with no markers at all\n", "body")


def test_every_advertised_tool_appears_in_the_block() -> None:
    """A tool the server serves but the document never names is a tool nobody can discover."""
    block = TOOL_API_PATH.read_text(encoding="utf-8")
    missing = sorted(tool.name for tool in advertised_tools() if f"### `{tool.name}`" not in block)

    assert not missing, "advertised but absent from the generated block: " + ", ".join(missing)
