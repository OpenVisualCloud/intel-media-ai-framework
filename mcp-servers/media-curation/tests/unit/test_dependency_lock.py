# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The image and the test environment install exactly the dependency tree recorded in uv.lock.

pyproject.toml holds the ranges; uv.lock resolves them, indirect dependencies included; and the two
requirements files are hashed exports of that lock, one for the image and one for tests. A range or
an unhashed line would let a rebuild pull code nobody tested, so every line must be an exact,
hashed pin of what the lock says, and the Dockerfile must install only those files' contents.
"""

import re
import shutil

# Runs the pinned uv with fixed arguments, to compare the lock and exports with what it writes.
import subprocess  # nosec B404
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

pytestmark = pytest.mark.security

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())
LOCK_PATH = ROOT / "uv.lock"
RUNTIME_EXPORT = ROOT / "requirements.txt"
DEV_EXPORT = ROOT / "requirements-dev.txt"
DOCKERFILE = ROOT / "deploy" / "Dockerfile"
PROJECT_NAME = canonicalize_name(PYPROJECT["project"]["name"])
SEARCH_PYPROJECT = ROOT.parent / "video-curation-search" / "pyproject.toml"

_PIN = re.compile(r"^(?P<name>[A-Za-z0-9._-]+)==(?P<version>[^\s;\\]+)")
_HASH = re.compile(r"--hash=(sha256:[0-9a-f]{64})")


def _parse_export(path: Path) -> dict[str, tuple[str, frozenset[str]]]:
    """Each requirement of a hashed export, as name -> (version, hashes). Fails on any other line."""
    text = path.read_text()
    entries: dict[str, tuple[str, frozenset[str]]] = {}
    for block in re.split(r"\n(?=\S)", text):
        logical = [line for line in block.splitlines() if not line.lstrip().startswith("#")]
        if not "".join(logical).strip():
            continue
        head = logical[0]
        match = _PIN.match(head)
        assert match, f"{path.name}: not an exact pin: {head!r}"
        hashes = frozenset(_HASH.findall(" ".join(logical)))
        assert hashes, f"{path.name}: {head!r} carries no --hash"
        name = canonicalize_name(match["name"])
        assert name not in entries, f"{path.name}: {name} appears twice"
        entries[name] = (match["version"], hashes)
    return entries


def _lock() -> dict:
    assert LOCK_PATH.exists(), "uv.lock is missing; run `uv lock`"
    return tomllib.loads(LOCK_PATH.read_text())


def _locked_packages() -> dict[str, dict]:
    return {canonicalize_name(p["name"]): p for p in _lock()["package"]}


def _locked_hashes(package: dict) -> frozenset[str]:
    artifacts = list(package.get("wheels", []))
    if "sdist" in package:
        artifacts.append(package["sdist"])
    return frozenset(a["hash"] for a in artifacts)


def _closure(roots: list[dict], packages: dict[str, dict]) -> set[str]:
    """Every package reachable from the given lock dependency entries, extras followed."""
    seen: set[str] = set()
    pending = list(roots)
    while pending:
        dependency = pending.pop()
        name = canonicalize_name(dependency["name"])
        package = packages[name]
        if name not in seen:
            seen.add(name)
            pending.extend(package.get("dependencies", []))
        for extra in dependency.get("extra", []):
            pending.extend(package.get("optional-dependencies", {}).get(extra, []))
    return seen


def _project_entry(packages: dict[str, dict]) -> dict:
    return packages[PROJECT_NAME]


def _exact_pins(pyproject: dict) -> dict[str, str]:
    return {
        canonicalize_name(Requirement(line).name): str(Requirement(line).specifier)
        for line in pyproject["project"]["dependencies"]
    }


@pytest.mark.parametrize("path", [RUNTIME_EXPORT, DEV_EXPORT], ids=lambda p: p.name)
def test_every_requirement_is_an_exact_hashed_pin(path):
    assert _parse_export(path)


@pytest.mark.parametrize("path", [RUNTIME_EXPORT, DEV_EXPORT], ids=lambda p: p.name)
def test_every_pin_carries_the_version_and_hashes_the_lock_records(path):
    packages = _locked_packages()
    for name, (version, hashes) in _parse_export(path).items():
        assert name in packages, f"{path.name}: {name} is not in uv.lock"
        assert version == packages[name]["version"], f"{path.name}: {name}"
        assert hashes == _locked_hashes(packages[name]), f"{path.name}: {name} hashes"


def test_the_runtime_export_is_exactly_the_runtime_tree():
    packages = _locked_packages()
    project = _project_entry(packages)

    expected = _closure(project.get("dependencies", []), packages)

    assert set(_parse_export(RUNTIME_EXPORT)) == expected


def test_the_dev_export_is_the_runtime_tree_plus_the_dev_group():
    packages = _locked_packages()
    project = _project_entry(packages)
    roots = project.get("dependencies", []) + project.get("dev-dependencies", {}).get("dev", [])

    expected = _closure(roots, packages)

    assert set(_parse_export(DEV_EXPORT)) == expected
    assert "testcontainers" in expected


@pytest.mark.parametrize(
    "requirements",
    [
        PYPROJECT["project"]["dependencies"],
        PYPROJECT["dependency-groups"]["dev"],
    ],
    ids=["runtime", "dev"],
)
def test_every_declared_range_is_satisfied_by_the_locked_version(requirements):
    packages = _locked_packages()
    for line in requirements:
        requirement = Requirement(line)
        name = canonicalize_name(requirement.name)
        assert name in packages, f"{name} is declared but not locked"
        assert requirement.specifier.contains(packages[name]["version"], prereleases=True), line


def test_the_mcp_pair_is_pinned_exactly_and_as_video_curation_search_pins_it():
    declared = _exact_pins(PYPROJECT)
    search = _exact_pins(tomllib.loads(SEARCH_PYPROJECT.read_text()))

    for name in ("mcp", "fastmcp"):
        assert declared[name].startswith("=="), f"{name} is not pinned exactly: {declared[name]}"
        assert declared[name] == search[name], f"{name}: {declared[name]} here, {search[name]} in search"


def test_the_image_installs_only_the_hashed_runtime_export():
    dockerfile = DOCKERFILE.read_text()
    (install,) = [line for line in dockerfile.split("RUN ")[1:] if "pip install" in line]

    assert "COPY requirements.txt ." in dockerfile
    assert "--require-hashes" in install
    assert "--no-deps" in install
    assert "-r requirements.txt" in install
    assert "pip check" in dockerfile
    assert "pip uninstall --yes --no-cache-dir pip" in dockerfile


#: The repository's one uv pin. pyproject.toml's [tool.uv] required-version is only a floor, so the uv that
#: regenerates the exports, and whose output they must match, is the one pinned here.
UV_BOOTSTRAP = ROOT.parent / "media-processing" / ".github" / "bootstrap" / "requirements-uv.txt"


def _pinned_uv() -> str | None:
    uv = shutil.which("uv")
    if uv is None:
        return None
    pin = re.search(r"^uv==(\S+) ", UV_BOOTSTRAP.read_text(), re.MULTILINE)
    assert pin, f"{UV_BOOTSTRAP} has no uv==<version> pin"
    version = subprocess.run([uv, "--version"], capture_output=True, text=True, check=False).stdout.split()
    return uv if version[1:2] == [pin.group(1)] else None


def _without_header(text: str) -> str:
    return "\n".join(text.splitlines()[2:])


def test_the_lock_is_current_and_the_exports_are_regenerated_from_it():
    uv = _pinned_uv()
    if uv is None:
        pytest.skip("needs the pinned uv on PATH to resolve pyproject.toml against uv.lock")

    check = subprocess.run(
        [uv, "lock", "--check", "--offline"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert check.returncode == 0, check.stderr

    for path, flags in ((RUNTIME_EXPORT, ["--no-dev"]), (DEV_EXPORT, [])):
        export = subprocess.run(
            [uv, "export", "--locked", "--offline", *flags, "--no-emit-project", "--format", "requirements.txt"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert export.returncode == 0, export.stderr
        assert _without_header(path.read_text()) == _without_header(export.stdout), path.name
