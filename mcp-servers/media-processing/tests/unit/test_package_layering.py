# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import ast
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).parents[2]
PRODUCTION_ROOT = REPOSITORY_ROOT / "src" / "media_mcp"

# The transport layer. It composes the layers below it, so nothing below it may name it.
TRANSPORT_PACKAGE = "media_mcp.mcp"

# The layers the transport composes: contracts, the stores and resolvers, and the pipelines and
# services that drive them. Each must stay usable — and testable — without importing a transport,
# which is what keeps runtime services transport-independent.
LOWER_LAYERS = frozenset({"artifacts", "assets", "contracts", "pipelines", "sources"})


def _imported_modules(path: Path) -> set[str]:
    """Every absolute module name this file imports, including under `TYPE_CHECKING`.

    `ast` sees a deferred or string-annotated import exactly as it sees a runtime one, which is the
    point: an import that exists only for a type checker still inverts the dependency arrow.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    package = ".".join(path.relative_to(PRODUCTION_ROOT.parent).with_suffix("").parts[:-1])
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(name.name for name in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base = node.module or ""
            else:
                # `from ..mcp.server import X` resolves against the importing package.
                ancestor = package.split(".")[: -(node.level - 1) or None]
                base = ".".join([*ancestor, *([node.module] if node.module else [])])
            modules.add(base)
            # A symbol import also reaches the submodule it names, so record both forms.
            modules.update(f"{base}.{name.name}" for name in node.names)
    return modules


def test_no_layer_below_the_transport_imports_the_transport() -> None:
    """`LocalExecutionContext` used to live in `mcp/`, which inverted this arrow everywhere.

    Six services and stores imported it from the transport package, producing three package-level
    cycles (`sources`, `artifacts` and `pipelines`, each against `mcp`). It now lives in
    `media_mcp.execution`. This test fails if any of those imports comes back.
    """
    # A layer that no longer exists cannot import anything, so the walk below would pass vacuously
    # after a rename.
    missing = sorted(layer for layer in LOWER_LAYERS if not (PRODUCTION_ROOT / layer).is_dir())
    assert not missing, missing

    offenders: list[str] = []
    inspected = 0
    for layer in sorted(LOWER_LAYERS):
        for path in sorted((PRODUCTION_ROOT / layer).rglob("*.py")):
            inspected += 1
            forbidden = sorted(
                module
                for module in _imported_modules(path)
                if module == TRANSPORT_PACKAGE or module.startswith(f"{TRANSPORT_PACKAGE}.")
            )
            offenders.extend(f"{path.relative_to(REPOSITORY_ROOT)} imports {module}" for module in forbidden)

    assert inspected, "no modules were inspected; the production layout changed"
    assert not offenders, (
        "the service layer must stay transport-independent, so nothing under "
        f"{sorted(LOWER_LAYERS)} may import {TRANSPORT_PACKAGE}: " + "; ".join(offenders)
    )
