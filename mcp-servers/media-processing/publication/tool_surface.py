# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The tool surface a server advertises, and the walk that turns one schema into readable rows.

**Read from a live server, never from a checked-in copy.** The SDK derives each input schema from its
handler's signature and each output schema from its result annotation, then re-validates every reply
against it, so a file in this repository can disagree with the code and the server cannot. Both the
generated tool block in `docs/using/tool-api.md` and the kit's `tool-schemas.json` come from here,
which is what stops them describing different servers.

Build-time code, like the rest of `publication/`: runtime never imports it, and
`tests/unit/test_python_dependency_policy.py` keeps the package out of the wheel and the image.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import anyio
from mcp.client import Client

from media_mcp.composition import build_server
from media_mcp.configuration import ServerConfiguration


class _NoDefault:
    """Distinguishes "no default" from a default that is legitimately `None` or `false`."""

    def __repr__(self) -> str:
        return "NO_DEFAULT"


#: Sentinel for a field the caller must supply. `None` cannot serve: a nullable optional field
#: defaults to exactly that, and rendering the two the same way would invent a required argument.
NO_DEFAULT = _NoDefault()


@dataclass(frozen=True)
class SchemaField:
    """One row a reader sees: where the field is, what it holds, and whether they must send it."""

    path: str
    type_name: str
    required: bool
    default: object
    description: str


@dataclass(frozen=True)
class AdvertisedTool:
    """One tool exactly as a client receives it from `tools/list`."""

    name: str
    description: str
    annotations: dict | None
    input_schema: dict
    output_schema: dict | None


def _definition(root: dict, node: dict) -> dict:
    """Follow one `$ref` into `$defs`, which is the only indirection these schemas use."""
    reference = node.get("$ref")
    if not isinstance(reference, str):
        return node
    return root.get("$defs", {}).get(reference.rsplit("/", 1)[-1], {})


def _resolved(root: dict, node: dict) -> tuple[dict, dict, bool]:
    """One property as `(referring, target, nullable)`.

    `referring` keeps whatever sat beside the reference — a default, a description — because those
    describe this *use* of a shape and win over the shape's own. `target` is the shape itself, which
    is where the type and any nested properties live. The two are separate because a `$ref` node
    carries no type of its own and a nested `default` is not part of the referenced shape.

    A `anyOf: [<something>, null]` is one optional field rather than a union of two, which is the
    form the SDK emits for every `X | None` annotation in the contracts.
    """
    alternatives = node.get("anyOf", ())
    branches = [branch for branch in alternatives if branch.get("type") != "null"]
    beside = {keyword: value for keyword, value in node.items() if keyword != "anyOf"}
    referring = {**branches[0], **beside} if len(branches) == 1 else beside
    nullable = len(branches) == 1 and len(alternatives) > 1
    return referring, _definition(root, referring), nullable


def _type_name(root: dict, target: dict) -> str:
    """What to print in the type column, in the vocabulary a caller reads rather than a validator's."""
    if "const" in target:
        return json.dumps(target["const"])
    if target.get("enum"):
        return " | ".join(json.dumps(value) for value in target["enum"])
    if target.get("type") == "array":
        _, item, _ = _resolved(root, target.get("items", {}))
        return _type_name(root, item) + "[]"
    kind = target.get("type")
    if isinstance(kind, list):
        return " | ".join(kind)
    if kind:
        return str(kind)
    return "object" if "properties" in target else "any"


def _walk(root: dict, node: dict, prefix: str, remaining: int, rows: list[SchemaField]) -> None:
    required = set(node.get("required", ()))
    for name, property_schema in node.get("properties", {}).items():
        referring, target, nullable = _resolved(root, property_schema)
        path = f"{prefix}{name}"
        rows.append(
            SchemaField(
                path=path,
                type_name=_type_name(root, target) + (" | null" if nullable else ""),
                required=name in required,
                default=referring.get("default", NO_DEFAULT),
                description=referring.get("description") or target.get("description") or "",
            )
        )
        _descend(root, target, path, remaining, rows)


def _descend(root: dict, target: dict, path: str, remaining: int, rows: list[SchemaField]) -> None:
    """Expand a named object, or the item of an array of objects, one level further.

    **An array item does not consume a level.** `[]` is not a level a caller navigates — it is the
    same level repeated — and the fields read out of `data.frames` are the item's, so charging the
    array for a level would stop one short of every answer that matters. This is the difference
    between reaching `frames[].source_pts_ns` and stopping at `frames`.
    """
    if target.get("type") == "array":
        _, item, _ = _resolved(root, target.get("items", {}))
        if "properties" in item:
            _walk(root, item, f"{path}[].", remaining, rows)
        return
    if remaining > 1 and "properties" in target:
        _walk(root, target, f"{path}.", remaining - 1, rows)


def flatten(schema: dict, *, depth: int) -> tuple[SchemaField, ...]:
    """Every field of `schema` down to `depth` levels, in declaration order.

    **Declaration order is the reading order**, and Pydantic emits it, so the walk never sorts: a
    request reads `source` before `options`, and a result reads its identity before its metrics.
    The reference implementation this follows sorts because Go map iteration is random; Python's is
    not, so the free improvement is taken.

    `depth` is what keeps this readable rather than exhaustive. An unbounded walk of one result
    envelope is over a thousand lines, which is the artifact `tool-schemas.json` already is.
    """
    rows: list[SchemaField] = []
    _walk(schema, schema, "", depth, rows)
    return tuple(rows)


def _configuration(workspace_root: Path) -> ServerConfiguration:
    """The most fully configured server this repository can build, because absence is invisible.

    A tool is registered only when its dependencies are supplied, so a configuration that omits one
    does not produce a smaller reference with a note — it produces a reference that never mentions
    the tool, and an advertised-description check that silently stops covering it. Both failures look
    exactly like the tool not existing.

    The endpoint values are deliberately unreachable placeholders. Nothing here opens a connection:
    the exporter lists tools and reads their schemas, and registration needs a *configured* endpoint
    rather than a working one. **Never put a real base URL or key here** — this runs in a build step
    whose output is committed.
    """

    return ServerConfiguration.from_environment(
        {
            "MEDIA_MCP_WORKSPACE_ROOT": str(workspace_root),
            "MEDIA_MCP_PRINCIPAL_ID": "developer",
            "MEDIA_MCP_TENANT_ID": "local",
            "MEDIA_MCP_INFERENCE_BASE_URL": "https://inference.invalid/v1",
            "MEDIA_MCP_INFERENCE_VISION_MODEL": "vision-model-placeholder",
            "MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL": "transcribe-model-placeholder",
        }
    )


async def _listed(workspace_root: Path) -> tuple[AdvertisedTool, ...]:
    async with Client(build_server(_configuration(workspace_root))) as client:
        listing = await client.list_tools()
    return tuple(
        AdvertisedTool(
            name=tool.name,
            description=tool.description or "",
            annotations=(tool.annotations.model_dump(exclude_none=True) if tool.annotations else None),
            input_schema=tool.input_schema,
            output_schema=tool.output_schema,
        )
        for tool in listing.tools
    )


def advertised_tools() -> tuple[AdvertisedTool, ...]:
    """What `python -m media_mcp` serves, over a throwaway workspace.

    The tool list depends on configuration, so a tool needing a model cache or an installed analysis
    profile is absent here exactly as it is absent from that server.
    """
    with TemporaryDirectory() as workspace_root:
        (Path(workspace_root) / "inputs").mkdir()
        return anyio.run(_listed, Path(workspace_root))
