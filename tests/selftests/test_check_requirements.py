"""The requirements check (.github/linters/bin/check_requirements.py) reports what it is meant to.

The hook proves docs/requirements.md matches the test suites; these cases prove each rule still fires, by checking
edited copies of the document against the repository's real test modules.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from maif_tests.config import REPO_ROOT

SCRIPT = REPO_ROOT / ".github" / "linters" / "bin" / "check_requirements.py"
ROW = "| `test_gst_audio` | F1, SO7 |"
SO8 = "| SO8 | Accountability and data lifecycle control |"


def _checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_requirements", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up while the class is built
    spec.loader.exec_module(module)
    return module


def _problems(tmp_path: Path, text: str) -> list[str]:
    copy = tmp_path / "requirements.md"
    copy.write_text(text, encoding="utf-8")
    checker = _checker()
    return checker.check(checker.read_document(copy))


def test_the_document_matches_the_test_suites(tmp_path: Path) -> None:
    assert _problems(tmp_path, (REPO_ROOT / "docs" / "requirements.md").read_text(encoding="utf-8")) == []


@pytest.mark.parametrize(
    ("old", "new", "reported"),
    [
        (ROW + "\n", "", "test_gst_audio.py: not in the test index"),
        (ROW, ROW + "\n| `test_missing` | F1 |", "test_missing.py is in the test index but does not exist"),
        (ROW, "| `test_gst_audio` | F1, SO99 |", "names SO99, which is not defined"),
        (ROW, "| `test_gst_audio` | F1 |", "has security tests but names no security objective"),
        ("| F2 | **One-call", "| F1 | **One-call", "F1 is defined twice"),
        (SO8, SO8 + "\n| SO9 | Unused objective |", "SO9 has no test module"),
    ],
)
def test_each_rule_reports_its_violation(tmp_path: Path, old: str, new: str, reported: str) -> None:
    text = (REPO_ROOT / "docs" / "requirements.md").read_text(encoding="utf-8")
    assert old in text
    found = _problems(tmp_path, text.replace(old, new, 1))
    assert any(reported in problem for problem in found), found
