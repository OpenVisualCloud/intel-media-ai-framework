# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The image list of the SDL441 scans (.github/scripts/scan-images.yaml) names every image the repository uses.

A Dockerfile must be in its build list, and an image a Compose file runs without building it, one the toolkit patch
brings in, or the benchmark's relay, must be in its pull or skip list; a pulled image no file names any more is
stale. The toolkit's own images, which the patch leaves alone, appear in no file of this repository, so the skip
list cannot be checked against them. pgvector is one of those, so every file here that names it must name the
toolkit's tag. The sources are read as text, so no Docker is needed.
"""

from __future__ import annotations

import re
import subprocess  # nosec B404
from pathlib import Path
from typing import Any

import yaml

from maif_tests.config import REPO_ROOT

CATALOG = REPO_ROOT / ".github" / "scripts" / "scan-images.yaml"
PATCH = REPO_ROOT / "plugins" / "enterprise-agentic-toolkit.patch"
CONTRACTS = REPO_ROOT / "tests" / "src" / "maif_bench" / "contracts.yaml"
DOCKERFILE = re.compile(r"(^|/)(Dockerfile|Containerfile)[^/]*$")
COMPOSE = re.compile(r"(^|/)(docker-)?compose[^/]*\.ya?ml$")
#: An image a patch line adds: a Compose `image:` or the vLLM image the toolkit's generator writes.
PATCH_IMAGE = re.compile(r"^\+\s*(?:image:\s*|VLLM_IMAGE=)\"?([^\s\"$]+)\"?\s*$", re.MULTILINE)
#: The toolkit's Postgres image, which this repository follows rather than chooses.
PGVECTOR = re.compile(r"pgvector/pgvector:([\w.-]+)")


class ComposeLoader(yaml.SafeLoader):  # pylint: disable=too-many-ancestors  # PyYAML's own hierarchy
    """Reads Compose's own tags (`!reset`, `!override`) as the plain value they carry."""


def _untagged(loader: yaml.SafeLoader, _suffix: str, node: yaml.Node) -> Any:
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node)
    return loader.construct_scalar(node)  # type: ignore[arg-type]


ComposeLoader.add_multi_constructor("!", _untagged)


def load(path: Path) -> dict[str, Any]:
    """A YAML mapping, Compose's tags included."""
    document = yaml.load(path.read_text(encoding="utf-8"), Loader=ComposeLoader)  # nosec B506
    assert isinstance(document, dict), f"{path}: not a YAML mapping"
    return document


def catalog() -> dict[str, Any]:
    return load(CATALOG)


def tracked(pattern: re.Pattern[str]) -> list[str]:
    files = subprocess.run(  # nosec B603 B607
        ["git", "ls-files"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    return sorted(f for f in files if pattern.search(f))


def external_images() -> dict[str, str]:
    """Every image the repository makes the stack pull, mapped to a file that names it."""
    found: dict[str, str] = {}
    for path in tracked(COMPOSE):
        for service in (load(REPO_ROOT / path).get("services") or {}).values():
            if service and service.get("image") and "build" not in service:
                found.setdefault(service["image"], path)
    for image in PATCH_IMAGE.findall(PATCH.read_text(encoding="utf-8")):
        found.setdefault(image, PATCH.relative_to(REPO_ROOT).as_posix())
    relay = load(CONTRACTS)["relay_image"]
    found.setdefault(relay, CONTRACTS.relative_to(REPO_ROOT).as_posix())
    return found


def test_every_dockerfile_is_built() -> None:
    listed = [entry["dockerfile"] for entry in catalog()["build"]]
    assert sorted(listed) == tracked(DOCKERFILE)


def test_build_entries_are_complete() -> None:
    names = [entry["name"] for entry in catalog()["build"]]
    assert len(names) == len(set(names)), "a build name is listed twice"
    for entry in catalog()["build"]:
        context = Path(entry.get("context") or Path(entry["dockerfile"]).parent)
        assert (REPO_ROOT / context).is_dir(), f"{entry['name']}: no context {context}"
        assert (REPO_ROOT / entry["dockerfile"]).resolve().is_relative_to((REPO_ROOT / context).resolve()), (
            f"{entry['name']}: the Dockerfile is outside its context"
        )


def test_every_external_image_is_listed() -> None:
    listed = {entry["image"] for entry in catalog()["pull"] + catalog()["skip"]}
    missing = {image: path for image, path in external_images().items() if image not in listed}
    assert not missing, f"add these to {CATALOG.name}'s pull or skip list: {missing}"


def test_every_pulled_image_is_still_used() -> None:
    used = external_images()
    stale = [entry["image"] for entry in catalog()["pull"] if entry["image"] not in used]
    assert not stale, f"no file names these any more; drop them from {CATALOG.name}: {stale}"


def test_pull_and_skip_lists_are_disjoint_and_explained() -> None:
    pulled = [entry["image"] for entry in catalog()["pull"]]
    skipped = [entry["image"] for entry in catalog()["skip"]]
    assert len(pulled + skipped) == len(set(pulled + skipped)), "an image is listed twice"
    assert all(entry.get("used_by") for entry in catalog()["pull"]), "a pulled image does not say what uses it"
    assert all(entry.get("reason") for entry in catalog()["skip"]), "a skipped image gives no reason"


def test_pgvector_follows_the_toolkit() -> None:
    patch_lines = PATCH.read_text(encoding="utf-8").splitlines()
    changed = [line for line in patch_lines if line[:1] in "+-" and PGVECTOR.search(line)]
    assert not changed, f"the toolkit patch must not change the toolkit's pgvector image: {changed}"
    toolkit = {m.group(1) for line in patch_lines if line[:1] == " " for m in PGVECTOR.finditer(line)}
    assert len(toolkit) == 1, f"the patch's context shows no single toolkit pgvector tag: {toolkit}"
    others = {
        path: tags
        for path in tracked(re.compile(r"\.(ya?ml|py|sh|md|json|toml)$|(^|/)Dockerfile[^/]*$"))
        if (path_obj := REPO_ROOT / path) != PATCH
        and (tags := set(PGVECTOR.findall(path_obj.read_text(encoding="utf-8", errors="replace"))) - toolkit)
    }
    assert not others, f"these name another pgvector tag than the toolkit's {toolkit}: {others}"
