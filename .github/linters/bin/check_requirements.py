#!/usr/bin/env python3
"""Checks that docs/requirements.md, the requirement traceability matrix, matches the test suites.

The document defines the requirements, features (F...) and security objectives (SO...), in its first section, and
lists every test module in its test index with the requirements the module verifies. This fails when:

- a test module is missing from the index, or the index lists a module that does not exist;
- the index names an ID the document does not define, or an ID is defined twice;
- a requirement has no test module;
- a module whose tests are marked `security` names no security objective.

    python3 -I .github/linters/bin/check_requirements.py                    # check (run by the pre-commit hook)
    python3 -I .github/linters/bin/check_requirements.py --csv matrix.csv   # also export the matrix

Standard library only, for the host's `python3 -I`: it reads the sources and needs no project environment.
"""

from __future__ import annotations

import argparse
import ast
import csv
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DOCUMENT = ROOT / "docs" / "requirements.md"
ID = re.compile(r"^(F|SO)\d+$")
DIRECTORY = re.compile(r"`([^`]+/)`")  # the test directory an index heading names
SUPPORTING = "Supporting"
# Every test module the index must list. The fuzzing runner's own tests test the tooling, not the product.
TEST_MODULES = (
    "mcp-servers/*/tests/**/test_*.py",
    "tests/scenarios/e2e/test_*.py",
    "plugins/*/tests/test_*.py",
    "plugins/tests/test-*.sh",
)
NOT_PRODUCT = "mcp-servers/fuzzing/"


@dataclass
class Document:
    """What docs/requirements.md declares."""

    requirements: dict[str, str] = field(default_factory=dict)  # ID -> requirement
    index: dict[str, list[str]] = field(default_factory=dict)  # test module path -> IDs
    problems: list[str] = field(default_factory=list)


def read_document(path: Path = DOCUMENT) -> Document:
    """Reads the requirement tables, and the index tables under headings that name a test directory."""
    document = Document()
    directory = ""
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.startswith("#"):
            match = DIRECTORY.search(line)
            directory = match.group(1) if match else ""
        if not line.startswith("|") or set(line) <= set("|-: "):
            continue
        first, second = [cell.strip() for cell in line.strip().strip("|").split("|")][:2]
        where = f"docs/requirements.md:{number}"
        if ID.match(first):
            if first in document.requirements:
                document.problems.append(f"{where}: {first} is defined twice")
            document.requirements[first] = second
        elif first.startswith("`") and directory:
            name = first.strip("`")
            module = directory + (name if Path(name).suffix else f"{name}.py")
            if module in document.index:
                document.problems.append(f"{where}: {module} is listed twice")
            document.index[module] = [] if second == SUPPORTING else [ident.strip() for ident in second.split(",")]
    return document


def test_modules() -> set[str]:
    """The test modules on disk that the index must list, relative to the repository root."""
    found = {path.relative_to(ROOT).as_posix() for pattern in TEST_MODULES for path in ROOT.glob(pattern)}
    return {path for path in found if not path.startswith(NOT_PRODUCT)}


def check(document: Document) -> list[str]:
    """The problems the module docstring lists."""
    problems = list(document.problems)
    problems += [
        f"{path}: not in the test index of docs/requirements.md"
        for path in sorted(test_modules() - set(document.index))
    ]
    tested: set[str] = set()
    for module, idents in sorted(document.index.items()):
        if not (ROOT / module).is_file():
            problems.append(f"docs/requirements.md: {module} is in the test index but does not exist")
            continue
        problems += [
            f"docs/requirements.md: {module} names {ident}, which is not defined"
            for ident in idents
            if ident not in document.requirements
        ]
        tested.update(idents)
        security = "pytest.mark.security" in (ROOT / module).read_text(encoding="utf-8")
        if security and not any(ident.startswith("SO") for ident in idents):
            problems.append(f"docs/requirements.md: {module} has security tests but names no security objective")
    problems += [
        f"docs/requirements.md: {ident} has no test module" for ident in document.requirements if ident not in tested
    ]
    return problems


def count_tests(module: str) -> int:
    """How many tests a module holds: test functions and test methods; a script counts as one."""
    if not module.endswith(".py"):
        return 1
    tree = ast.parse((ROOT / module).read_text(encoding="utf-8"), filename=module)
    members = [member for node in tree.body if isinstance(node, ast.ClassDef) for member in node.body]
    return sum(
        1
        for node in tree.body + members
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test")
    )


def write_csv(document: Document, destination: Path) -> None:
    """One row per requirement and test module, with the module's test count."""
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ID", "Requirement", "Test module", "Tests in module"])
        for ident, requirement in document.requirements.items():
            writer.writerows(
                [ident, requirement, module, count_tests(module)]
                for module, idents in sorted(document.index.items())
                if ident in idents
            )


def main() -> int:
    """Checks docs/requirements.md, and exports the matrix when asked."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--csv", type=Path, help="write one row per requirement and test module to this file")
    args = parser.parse_args()

    document = read_document()
    problems = check(document)
    if args.csv:
        write_csv(document, args.csv)
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
