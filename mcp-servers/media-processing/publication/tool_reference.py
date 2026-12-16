# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Render the tool reference block that `docs/using/tool-api.md` carries.

Build-time code beside `registry.py`, and the same split: the registry assembles a published
document, a script writes it out. Living here rather than in `scripts/` is what lets
`tests/contract/test_generated_tool_reference.py` import the renderer and fail when the checked-in
block drifts from the code — a generated document nobody re-derives in a test is just a stale file
with a comment claiming otherwise.

The block is bounded on purpose. It teaches what each tool takes and returns one level deep; the
exhaustive per-field artifact is the kit's `tool-schemas.json`, and rendering every leaf of a result
envelope runs to a thousand lines per tool.
"""

import json
import re
import textwrap
from collections import Counter
from pathlib import Path

from publication.tool_surface import (
    NO_DEFAULT,
    AdvertisedTool,
    SchemaField,
    advertised_tools,
    flatten,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TOOL_API_PATH = REPOSITORY_ROOT / "docs" / "using" / "tool-api.md"
START_MARKER = "<!-- START GENERATED TOOL REFERENCE -->"
END_MARKER = "<!-- END GENERATED TOOL REFERENCE -->"
#: One level below the root: `source.uri` and `options.interval_ns` are what differ between tools,
#: and everything deeper is either explained once in the prose above the block or lives in the kit's
#: `tool-schemas.json`. An array item costs no level, so `data.frames[]` still reports its fields.
FIELD_DEPTH = 2
#: The width the rest of this documentation set wraps to.
WIDTH = 100
#: Shown where a contract field carries no `description`. Deliberately loud: this block is what
#: another team reads, so a gap has to look like one rather than like a field with nothing to say.
UNDESCRIBED = "*(undescribed)*"


#: A placeholder such as `<name>`, or a versioned reference such as `name@x.y.z`, that is not already
#: in code spans. Markdown reads the first as an HTML tag and the second as a bare email address;
#: a code span shows both literally.
_LITERAL = re.compile(r"(?<![`\w])((?:[a-z]+://[\w/-]*)?<[A-Za-z_]+>|[A-Za-z_]+@x\.y\.z)(?![`\w])")


def _literal(text: str) -> str:
    return _LITERAL.sub(r"`\1`", text)


def _wrapped(text: str, *, indent: str = "") -> str:
    return "\n".join(
        textwrap.wrap(
            text,
            width=WIDTH,
            subsequent_indent=indent,
            break_long_words=False,
            break_on_hyphens=False,
        )
    )


def _facts(field: SchemaField) -> str:
    """The parenthetical after a description: type, whether to send it, and its default."""
    facts = [field.type_name, "required" if field.required else "optional"]
    # A container's default is never what a caller types — its children carry the real values — so
    # printing `{'timeout_seconds': 300, ...}` beside `execution` would only add noise.
    if field.default is not NO_DEFAULT and not isinstance(field.default, dict | list):
        facts.append(f"default `{json.dumps(field.default)}`")
    return ", ".join(facts)


def _bullet(field: SchemaField) -> str:
    description = _literal(field.description.strip()) or UNDESCRIBED
    text = f"- `{field.path}`: {description} ({_facts(field)})"
    return _wrapped(text, indent="  ")


def _shared(per_tool: list[dict[str, str]]) -> dict[str, str]:
    """The fields every tool carries *identically*, to state once instead of seven times.

    Computed rather than listed, so it cannot drift: a path qualifies when every tool that has any
    field at all has it, and when its rendered line is the same everywhere. That second clause is
    load-bearing — `execution.timeout_seconds` is on every tool but defaults to 30 on the probes and
    300 elsewhere, so lifting it would publish one of those numbers as if it were both.
    """
    populated = [paths for paths in per_tool if paths]
    if not populated:
        return {}
    common = set.intersection(*(set(paths) for paths in populated))
    # Iterate the first tool's fields rather than `common`: a set has no order, and an unordered
    # shared block would rewrite itself on every run and defeat the no-op drift check.
    return {
        path: bullet
        for path, bullet in populated[0].items()
        if path in common and len({paths[path] for paths in populated}) == 1
    }


def _request_bullets(tool: AdvertisedTool) -> dict[str, str]:
    return {field.path: _bullet(field) for field in flatten(tool.input_schema, depth=FIELD_DEPTH)}


def _result_bullets(tool: AdvertisedTool) -> dict[str, str]:
    """Every result field except the per-tool payload, which is what `data` is."""
    if tool.output_schema is None:
        return {}
    return {
        field.path: _bullet(field)
        for field in flatten(tool.output_schema, depth=FIELD_DEPTH)
        if not field.path.startswith("data")
    }


def _data_bullets(tool: AdvertisedTool) -> list[str]:
    """The per-tool payload: everything under `data`, which is the answer the tool exists to give."""
    if tool.output_schema is None:
        return []
    return [_bullet(field) for field in flatten(tool.output_schema, depth=FIELD_DEPTH) if field.path.startswith("data")]


def _shared_envelope(per_tool: list[dict[str, str]]) -> dict[str, str]:
    """The result envelope: identical wherever it appears, in at least two tools.

    Looser than the request rule on purpose. `source`, `execution` and the artifact reference are
    the same everywhere they occur but are not on every tool — `list_workspace_inputs` decodes
    nothing, so it reports neither lineage nor a verified source. Requiring all seven would push the
    artifact shape back into four sections and the source into six, which is the duplication this
    block exists to remove. What the looser rule owes a reader is a statement of who omits what, and
    `_omissions` generates exactly that.
    """
    populated = [paths for paths in per_tool if paths]
    if not populated:
        return {}
    counted = Counter(path for paths in populated for path in paths)
    # The union, not the first tool's fields: `list_workspace_inputs` comes first and has neither
    # `source` nor `artifacts`, so reading one tool's keys would leave the artifact shape repeated in
    # four sections. Walking the tools in order keeps the result deterministic without sorting.
    union: dict[str, str] = {}
    for paths in populated:
        for path, bullet in paths.items():
            union.setdefault(path, bullet)
    return {
        path: bullet
        for path, bullet in union.items()
        if counted[path] > 1 and len({paths[path] for paths in populated if path in paths}) == 1
    }


def _omissions(tools: tuple[AdvertisedTool, ...], shared: dict[str, str]) -> str:
    """Which tools lack one of the lifted envelope fields, so the section above cannot overclaim."""
    top_level = [path for path in shared if "." not in path and not path.endswith("[]")]
    notes = []
    for tool in tools:
        own = set(_result_bullets(tool))
        absent = [f"`{path}`" for path in top_level if path not in own]
        if absent:
            notes.append(f"`{tool.name}` reports no {' and no '.join(absent)}")
    if not notes:
        return ""
    return _wrapped("Not every tool carries all of them: " + "; ".join(notes) + ".")


def _shared_section(heading: str, lead: str, shared: dict[str, str], footnote: str = "") -> str:
    lines = [f"### {heading}", "", _wrapped(lead), "", *shared.values()]
    if footnote:
        lines += ["", footnote]
    return "\n".join(lines)


def _section(tool: AdvertisedTool, shared_request: set[str], shared_result: set[str]) -> str:
    own_request = [bullet for path, bullet in _request_bullets(tool).items() if path not in shared_request]
    own_result = [bullet for path, bullet in _result_bullets(tool).items() if path not in shared_result]
    lines = [f"### `{tool.name}`", "", _wrapped(tool.description), "", "#### Pass", ""]
    lines += own_request or ["- Nothing beyond the shared arguments."]
    lines += ["", "#### Get back", ""]
    lines += [*_data_bullets(tool), *own_result] or ["- Nothing beyond the shared envelope."]
    return "\n".join(lines)


def render_tool_reference(tools: tuple[AdvertisedTool, ...]) -> str:
    request = _shared([_request_bullets(tool) for tool in tools])
    result = _shared_envelope([_result_bullets(tool) for tool in tools])
    sections = [
        _shared_section(
            "Arguments Every Media Tool Takes",
            "Described once here rather than repeated in every section below. A tool's own section "
            "lists only what is specific to it.",
            request,
        ),
        _shared_section(
            "The Result Envelope",
            "Every tool wraps its answer in these. A tool's own section lists what it puts in "
            "`data` — the answer itself — plus anything else only it returns.",
            result,
            _omissions(tools, result),
        ),
        *(_section(tool, set(request), set(result)) for tool in tools),
    ]
    return "\n\n".join(sections)


def replace_section(text: str, body: str) -> str:
    """Swap the body between the markers, leaving every hand-written line either side untouched."""
    start = text.find(START_MARKER)
    end = text.find(END_MARKER)
    if start < 0 or end < 0 or end < start:
        raise SystemExit(f"markers not found in {TOOL_API_PATH}: {START_MARKER} / {END_MARKER}")
    return f"{text[:start]}{START_MARKER}\n\n{body}\n\n{text[end:]}"


def rewritten(path: Path) -> str:
    """The document as it should be on disk, with its generated block current."""
    return replace_section(path.read_text(encoding="utf-8"), render_tool_reference(advertised_tools()))
