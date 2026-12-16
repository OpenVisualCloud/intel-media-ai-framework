# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Every field a caller can see must say what it is.

The advertised schema is not one audience's copy of the documentation — it is the only description a
calling model ever receives, the thing a consuming team generates its types from, and the source of
the generated block in `docs/using/tool-api.md`. A field with no `description` is therefore
undocumented in all three places at once, which is how `options.interval_ns` went this long without
stating anywhere that it is nanoseconds.

This is a ratchet. It sits at zero tolerance, so a new contract field trips it immediately, and the
answer is to describe the field rather than to add an exemption.
"""

from publication.tool_surface import advertised_tools


# `title` is Pydantic's generated echo of the field name and says nothing a reader does not already
# see, so it never counts as a description.
def _undescribed(schema: dict, owner: str) -> list[str]:
    gaps: list[str] = []
    for name, definition in sorted(schema.get("$defs", {}).items()):
        gaps.extend(f"{owner}: {name}.{field}" for field in sorted(_missing(schema, definition)))
    gaps.extend(f"{owner}: <root>.{field}" for field in sorted(_missing(schema, schema)))
    return gaps


def _missing(root: dict, definition: dict) -> list[str]:
    return [name for name, field in definition.get("properties", {}).items() if not _describes(root, field)]


def _describes(root: dict, field: dict) -> bool:
    """A description beside the field, or on the shape it refers to.

    The second case matters because `source_range: SourceTimeRange` carries no text of its own and
    should not need any — the model's docstring documents every use of that shape, which is also how
    the generated block resolves it. Checked in the same order the renderer uses, so this test and
    the page can never disagree about whether a field is documented.
    """
    if field.get("description"):
        return True
    branches = [branch for branch in field.get("anyOf", ()) if branch.get("type") != "null"]
    reference = branches[0].get("$ref") if len(branches) == 1 else field.get("$ref")
    if not isinstance(reference, str):
        return False
    target = root.get("$defs", {}).get(reference.rsplit("/", 1)[-1], {})
    return bool(target.get("description"))


def test_every_advertised_field_carries_a_description() -> None:
    tools = advertised_tools()
    assert tools, "no tools were advertised; the default configuration changed"

    gaps: list[str] = []
    for tool in tools:
        gaps.extend(_undescribed(tool.input_schema, f"{tool.name} request"))
        if tool.output_schema is not None:
            gaps.extend(_undescribed(tool.output_schema, f"{tool.name} result"))

    # Deduplicated: one shared shape is advertised by several tools, and describing it once fixes
    # every copy, so a per-tool list would overstate the work by a factor of six.
    unique = sorted(set(gaps))
    assert not unique, (
        f"{len(unique)} advertised fields carry no description. Add `Field(description=...)` in "
        "src/media_mcp/contracts/, then run `make export-schemas`:\n  " + "\n  ".join(unique)
    )


def test_every_tool_describes_itself() -> None:
    """A tool with no description is invisible to a model choosing between them."""
    undescribed = sorted(tool.name for tool in advertised_tools() if not tool.description.strip())

    assert not undescribed, "tools advertising no description: " + ", ".join(undescribed)
