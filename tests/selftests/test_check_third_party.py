"""The third-party check (.github/linters/bin/check_third_party.py) reports what it is meant to.

The hook proves THIRD-PARTY-PROGRAMS matches the repository's pins; these cases prove each rule still fires, by
checking edited copies of the notice against the repository's real Compose files, Dockerfiles, toolkit patch and
installer.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from maif_tests.config import REPO_ROOT

SCRIPT = REPO_ROOT / ".github" / "linters" / "bin" / "check_third_party.py"
NOTICE = REPO_ROOT / "THIRD-PARTY-PROGRAMS"


def _checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_third_party", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _problems(tmp_path: Path, text: str) -> list[str]:
    copy = tmp_path / "THIRD-PARTY-PROGRAMS"
    copy.write_text(text, encoding="utf-8")
    checker = _checker()
    return checker.check(checker.read_notice(copy))


def test_the_notice_matches_the_repository(tmp_path: Path) -> None:
    assert _problems(tmp_path, NOTICE.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize(
    ("image", "compared_as"),
    [
        ("python:3.12-slim@sha256:" + "0" * 64, "python:3.12-slim"),
        ("intel/dlstreamer@sha256:" + "0" * 64, "intel/dlstreamer@sha256:" + "0" * 64),
        ("registry:5000/team/image@sha256:" + "0" * 64, "registry:5000/team/image@sha256:" + "0" * 64),
        ("nginx:1.30-alpine", "nginx:1.30-alpine"),
    ],
)
def test_a_digest_is_dropped_only_beside_a_tag(image: str, compared_as: str) -> None:
    assert _checker().without_digest(image) == compared_as


@pytest.mark.parametrize(
    ("old", "new", "reported"),
    [
        ("Image: nginx:1.30-alpine", "Image: nginx:1.27-alpine", "lists image nginx:1.27-alpine, which the"),
        ("Image: nginx:1.30-alpine\n", "", "does not list image nginx:1.30-alpine"),
        ("Model: BAAI/bge-m3\n", "Model: BAAI/bge-m3\nModel: BAAI/bge-m4\n", "lists model BAAI/bge-m4"),
        ("Model: BAAI/bge-m3\n", "", "does not list model BAAI/bge-m3"),
        ("Offered as: microsoft/Florence-2-base", "Offered as: Florence-2-base", "microsoft/Florence-2-base"),
        ("Commit: 10823d3", "Commit: 0000000", "lists commit 0000000"),
    ],
)
def test_each_rule_reports_its_violation(tmp_path: Path, old: str, new: str, reported: str) -> None:
    text = NOTICE.read_text(encoding="utf-8")
    assert old in text
    found = _problems(tmp_path, text.replace(old, new, 1))
    assert any(reported in problem for problem in found), found
