# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""maif_bench is a library: it imports neither pytest nor maif_tests.plugin, and the benchmark files run no
programs themselves (perf and git are run by the library only)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _imports(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


@pytest.mark.parametrize("path", sorted((ROOT / "src/maif_bench").glob("*.py")), ids=lambda p: p.name)
def test_the_library_imports_neither_pytest_nor_the_plugin(path: Path) -> None:
    assert not {m for m in _imports(path) if m.split(".")[0] == "pytest" or m == "maif_tests.plugin"}


@pytest.mark.parametrize("path", sorted((ROOT / "scenarios/bench").glob("*.py")), ids=lambda p: p.name)
def test_the_benchmarks_run_no_programs(path: Path) -> None:
    assert "subprocess" not in _imports(path)
