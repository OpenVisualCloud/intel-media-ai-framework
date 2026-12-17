#!/usr/bin/env python3
"""Checks that THIRD-PARTY-PROGRAMS lists the images, models and toolkit commit the repository pins.

The notice names them in `Image:`, `Model:`, `Offered as:` and `Commit:` lines. This fails when the notice lists
one the repository no longer pins (a version was bumped or a component removed), or when the repository pins
one the notice does not list. An image is compared without its digest when it has a tag (`python:3.12-slim@sha256:...`
is listed as `python:3.12-slim`), so a digest update needs no change here; an image pinned by digest alone is listed
with it. Pinned means: the image of a Compose service without `build:`, a Dockerfile
`FROM`, an image the toolkit patch adds, a model of the installer's menu or the one the Florence-2 server
downloads, and the toolkit commit. Images the patch leaves unchanged may be listed but need not be.

Standard library only, for the host's `python3 -I`; run by the pre-commit hook.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NOTICE = ROOT / "THIRD-PARTY-PROGRAMS"
NOT_OURS = {".git", ".tools", ".venv", "node_modules", "enterprise-agent-toolkit"}


def without_digest(image: str) -> str:
    """`name:tag@sha256:...` as `name:tag`; a reference without a tag keeps its digest, its only version."""
    name, _, digest = image.partition("@")
    return name if digest and ":" in name.rsplit("/", 1)[-1] else image


def read_notice(path: Path = NOTICE) -> dict[str, set[str]]:
    """What the notice lists: images, models (by either name) and the toolkit commit."""
    listed: dict[str, set[str]] = {"image": set(), "model": set(), "commit": set()}
    for kind, value in re.findall(r"^(Image|Model|Offered as|Commit): ([^\s,]+)", path.read_text(), re.MULTILINE):
        if kind == "Image":
            value = without_digest(value)
        listed["model" if kind == "Offered as" else kind.lower()].add(value)
    return listed


def _read(*patterns: str) -> list[str]:
    paths = [path for pattern in patterns for path in sorted(ROOT.glob(pattern))]
    return [path.read_text() for path in paths if not NOT_OURS.intersection(path.relative_to(ROOT).parts)]


def pinned() -> tuple[dict[str, set[str]], set[str]]:
    """(what the notice must list, images it may list too) as the repository pins them."""
    images = set()
    # Compose services that pull their image; a service with `build:` makes its own.
    for text in _read("**/docker-compose*.y*ml", "**/compose*.y*ml"):
        for service in re.split(r"^(?=  \S)", text, flags=re.MULTILINE):
            if not re.search(r"^    build:", service, re.MULTILINE):
                images.update(re.findall(r"^    image:\s*(\S+)", service, re.MULTILINE))
    # Dockerfile base images, without references to earlier stages.
    for text in _read("**/Dockerfile*"):
        stages = set(re.findall(r"^FROM\s.*\sAS\s+(\S+)", text, re.MULTILINE | re.IGNORECASE))
        images.update(set(re.findall(r"^FROM\s+(?:--\S+\s+)*(\S+)", text, re.MULTILINE)) - stages)
    # Images the toolkit patch adds or changes; the ones it leaves as they are may be listed too.
    patch = (ROOT / "plugins" / "enterprise-agentic-toolkit.patch").read_text()
    added = {a or b for a, b in re.findall(r'^\+(?:\s*image:\s*(\S+)|VLLM_IMAGE="([^"]+)")', patch, re.MULTILINE)}
    unchanged = set(re.findall(r"^ \s*image:\s*(\S+)", patch, re.MULTILINE))

    # The installer's model menu, the checkpoint the Florence-2 server downloads, and the toolkit commit.
    installer = (ROOT / "installation.sh").read_text()
    menu = re.search(r"^OPTS=\((.*?)\)$", installer, re.MULTILINE | re.DOTALL)
    models = set(" ".join(re.findall(r'"([^"]*)"', menu.group(1) if menu else "")).split())
    florence = (ROOT / "plugins" / "florence2" / "docker-compose.florence2.yml").read_text()
    models.update(re.findall(r"^\s*MODEL_ID:\s*(\S+)", florence, re.MULTILINE))
    commit = set(re.findall(r"^TK_REF=(\S+)", installer, re.MULTILINE))

    images = {without_digest(image) for image in images | added}
    unchanged = {without_digest(image) for image in unchanged}
    required = {"image": images, "model": models, "commit": commit}
    return {kind: {value for value in values if "${" not in value} for kind, values in required.items()}, unchanged


def check(listed: dict[str, set[str]]) -> list[str]:
    """One line per difference between what the notice lists and what the repository pins."""
    required, optional = pinned()
    problems = []
    for kind, values in required.items():
        allowed = values | (optional if kind == "image" else set())
        problems += [f"lists {kind} {value}, which the repository no longer pins" for value in listed[kind] - allowed]
        problems += [f"does not list {kind} {value}, which the repository pins" for value in values - listed[kind]]
    return [f"THIRD-PARTY-PROGRAMS {problem}" for problem in sorted(problems)]


if __name__ == "__main__":
    found = check(read_notice())
    print("\n".join(found), file=sys.stderr, end="\n" if found else "")
    sys.exit(1 if found else 0)
