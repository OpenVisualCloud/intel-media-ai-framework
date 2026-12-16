# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Regenerate everything this repository publishes about its own contracts and tools.

Two artifacts, one command, because they answer the same question at different depths:

* the JSON Schema documents under the repository's `contracts/media-mcp/`, assembled from the models
  by `publication/registry.py`, which owns where they are written;
* the tool reference block inside `docs/using/tool-api.md`, rendered from a live server's
  advertised schemas by `publication/tool_reference.py`.

Both are checked in so a caller can read them without running Python, and both are drift-checked by
`tests/contract/`, so this script is the only sanctioned way to update either. The document keeps its
hand-written prose: only the body between its two markers is generated, and a missing marker is an
error rather than a silent no-op.
"""

import argparse
import sys
from pathlib import Path

# The registry is build-time tooling and deliberately lives outside the installed wheel, so running
# this file directly puts `scripts/` on the path but not the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from publication.registry import (  # noqa: E402  (import follows the path bootstrap above)
    PUBLISHED_CONTRACTS,
    SCHEMA_ROOT,
    published_schema_document,
    published_schema_path,
    serialize_schema_document,
)
from publication.tool_reference import TOOL_API_PATH, rewritten  # noqa: E402  (same bootstrap)


def export(*, schema_root: Path) -> list[str]:
    actions: list[str] = []
    expected: set[Path] = set()
    for contract in PUBLISHED_CONTRACTS:
        path = schema_root / published_schema_path(contract).relative_to(SCHEMA_ROOT)
        expected.add(path)
        document = serialize_schema_document(published_schema_document(contract))
        previous = path.read_text(encoding="utf-8") if path.is_file() else None
        if previous == document:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(document, encoding="utf-8")
        actions.append(f"{'updated' if previous else 'wrote'} {path}")
    for path in sorted(schema_root.rglob("*.schema.json")):
        if path not in expected:
            path.unlink()
            actions.append(f"removed {path}")
    return actions


def export_tool_reference(*, path: Path) -> list[str]:
    previous = path.read_text(encoding="utf-8")
    updated = rewritten(path)
    if updated == previous:
        return []
    path.write_text(updated, encoding="utf-8")
    return [f"updated {path}"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--schema-root",
        type=Path,
        default=SCHEMA_ROOT,
        help="destination directory for the published documents",
    )
    parser.add_argument(
        "--tool-api",
        type=Path,
        default=TOOL_API_PATH,
        help="the document whose generated tool block is rewritten",
    )
    arguments = parser.parse_args(argv)
    actions = export(schema_root=arguments.schema_root)
    actions += export_tool_reference(path=arguments.tool_api)
    for action in actions:
        print(action)
    if not actions:
        print(f"{len(PUBLISHED_CONTRACTS)} published schemas and the tool reference are current")
    return 0


if __name__ == "__main__":
    sys.exit(main())
