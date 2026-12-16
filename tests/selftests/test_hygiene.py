# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""No host-specific string is committed under tests/: no user slices, home paths, or this machine's
hostname/login, and no 64-hex hashes outside lock files.
"""

from __future__ import annotations

import getpass
import re
import socket
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "results"}  # results: git-ignored runs
HASH_FILES = re.compile(r"^(uv|media)\.lock$")
GENERIC_NAMES = {"localhost", "root", "runner", "user", "docker", "ubuntu", "tests"}
HEX64 = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")


def _patterns() -> dict[str, re.Pattern[str]]:
    patterns = {
        "a user slice or uid path": re.compile(r"\buser-\d+\b|\buser@\d+\b"),
        "a home directory": re.compile(r"/home/"),
    }
    for label, name in (("this host's name", socket.gethostname().split(".")[0]), ("this login", getpass.getuser())):
        if len(name) >= 4 and name.lower() not in GENERIC_NAMES:
            patterns[label] = re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)
    return patterns


def _files() -> list[Path]:
    out = []
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in rel.parts) or not path.is_file() or path == Path(__file__).resolve():
            continue
        out.append(path)
    return out


@pytest.mark.parametrize("path", _files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_no_host_strings(path: Path) -> None:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return
    found = [
        f"{label}: {m.group(0)!r} (line {text.count(chr(10), 0, m.start()) + 1})"
        for label, pattern in _patterns().items()
        for m in pattern.finditer(text)
    ]
    if not HASH_FILES.search(path.name):
        found += [f"a 64-hex id (line {text.count(chr(10), 0, m.start()) + 1})" for m in HEX64.finditer(text)]
    assert not found, f"{path.relative_to(ROOT)}: " + "; ".join(found)


def test_hygiene_patterns_catch_violations() -> None:
    patterns = _patterns()
    sample = "user-" + "1000" + " /ho" + "me/x"
    assert patterns["a user slice or uid path"].search(sample)
    assert patterns["a home directory"].search(sample)
    assert HEX64.search("docker-" + "ab" * 32 + ".scope")
