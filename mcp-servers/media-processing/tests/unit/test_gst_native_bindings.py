# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Every GObject namespace an adapter imports is one `initialize_gst` loads under its lock.

The lock only protects a namespace it loads itself. A namespace it does not list is first imported on
some adapter's worker thread, where it can overlap another thread's import and be handed a module
PyGObject had not finished loading: the race `tests/integration/test_gst_initialization.py` proves in a
fresh process. These checks read the source, so they run on a bare host and catch the omission when the
import is written rather than when two first calls happen to overlap. The namespaces DL Streamer's
`gstgva` package imports are not in this source, so that file checks them in the image instead.
"""

import ast
from pathlib import Path
from typing import cast

from media_mcp.pipelines.gst_support import NATIVE_NAMESPACES

SOURCE_ROOT = Path(__file__).parents[2] / "src" / "media_mcp"
INITIALIZER = SOURCE_ROOT / "pipelines" / "gst_support.py"


def _trees() -> dict[Path, ast.Module]:
    return {
        path: ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for path in sorted(SOURCE_ROOT.rglob("*.py"))
    }


def _imported_namespaces(tree: ast.Module) -> set[str]:
    return {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "gi.repository"
        for alias in node.names
    }


def _required_versions(tree: ast.Module) -> set[tuple[str, str]]:
    return {
        (cast(str, cast(ast.Constant, node.args[0]).value), cast(str, cast(ast.Constant, node.args[1]).value))
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "require_version"
        and all(isinstance(argument, ast.Constant) for argument in node.args)
    }


def _gst_init_calls(tree: ast.Module) -> list[int]:
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"init", "init_check"}
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "Gst"
    ]


def test_every_imported_namespace_is_one_the_initializer_loads() -> None:
    imported = set().union(*(_imported_namespaces(tree) for tree in _trees().values()))

    assert imported, "the scan found no gi.repository import, so it is reading the wrong tree"
    assert imported - set(NATIVE_NAMESPACES) == set()


def test_every_required_version_is_the_one_the_initializer_loads() -> None:
    required = set().union(*(_required_versions(tree) for tree in _trees().values()))

    assert ("Gst", "1.0") in required
    assert required - set(NATIVE_NAMESPACES.items()) == set()


def test_only_the_initializer_initializes_gstreamer() -> None:
    callers = {
        str(path.relative_to(SOURCE_ROOT)): lines
        for path, tree in _trees().items()
        if path != INITIALIZER and (lines := _gst_init_calls(tree))
    }

    assert callers == {}
