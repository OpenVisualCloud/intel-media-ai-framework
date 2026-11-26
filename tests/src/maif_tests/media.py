"""Synthetic media fixtures from the checkout, and staging them into media-processing's workspace.

The fixtures are media-processing's own test media: each ``<name>.mp4`` has a ``<name>.json`` manifest
with its sha256, size, and known stream properties, so no network or licence question is involved.
Staging is a plain file copy into the workspace's ``inputs/`` directory, which docker-compose bind-mounts
from the host (``MEDIA_WORKSPACE_HOST_PATH``).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from maif_tests.clients import McpClient

FIXTURES_DIR = "mcp-servers/media-processing/tests/media"
INPUT_URI = "workspace://inputs/"
STAGED_PREFIX = "maif-test-"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class MediaFixture:
    """A checkout fixture verified against its manifest."""

    name: str
    path: Path
    sha256: str
    manifest: dict[str, Any]

    @property
    def content_id(self) -> str:
        """The id video-curation-search indexes this video under."""
        return f"sha256:{self.sha256}"


def load_fixture(checkout: Path, name: str) -> MediaFixture:
    """Load ``name`` from the checkout's fixture directory; fail when it is missing or differs from its manifest."""
    path = checkout / FIXTURES_DIR / name
    manifest_path = path.with_suffix(".json")
    if not path.is_file() or not manifest_path.is_file():
        raise AssertionError(f"media fixture {name} or its manifest is missing under {checkout / FIXTURES_DIR}")
    manifest = dict(json.loads(manifest_path.read_text(encoding="utf-8")))
    found = sha256_file(path)
    if found != manifest["sha256"] or path.stat().st_size != manifest["size_bytes"]:
        raise AssertionError(f"media fixture {name} does not match its manifest (sha256 {found})")
    return MediaFixture(name, path, found, manifest)


@dataclass(frozen=True)
class StagedInput:
    """A fixture copied into the workspace under a unique ``maif-test-`` name."""

    fixture: MediaFixture
    path: Path

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def uri(self) -> str:
        return f"{INPUT_URI}{self.path.name}"

    @property
    def sha256(self) -> str:
        return self.fixture.sha256


def listed_inputs(mp: McpClient) -> dict[str, str]:
    """``{uri: expected_sha256}`` for every input ``list_workspace_inputs`` reports."""
    call = mp.call("list_workspace_inputs", {})
    if call.is_error or not isinstance(call.structured, dict):
        raise AssertionError(f"list_workspace_inputs failed: {call.text}")
    sources = (call.structured.get("data") or {}).get("sources") or []
    return {str(s["uri"]): str(s["expected_sha256"]) for s in sources}


class Workspace:
    """media-processing's ``inputs/`` directory as seen from the host running the tests."""

    def __init__(self, inputs_dir: Path, run_id: str) -> None:
        self.inputs_dir = inputs_dir
        self.run_id = run_id

    def check(self) -> None:
        if not self.inputs_dir.is_dir():
            raise AssertionError(
                f"workspace inputs directory {self.inputs_dir} does not exist; fix: install the stack with "
                "./installation.sh, or set MAIF_WORKSPACE_DIR to the host path mounted at /workspace"
            )

    def sweep(self) -> list[str]:
        """Remove ``maif-test-*`` inputs left behind by earlier runs; returns their names."""
        stale = sorted(self.inputs_dir.glob(f"{STAGED_PREFIX}*"))
        for path in stale:
            path.unlink(missing_ok=True)
        return [path.name for path in stale]

    def stage(self, fixture: MediaFixture, mp: McpClient) -> StagedInput:
        """Copy ``fixture`` in and assert media-processing lists it with the right digest."""
        target = self.inputs_dir / f"{STAGED_PREFIX}{self.run_id}-{fixture.name}"
        shutil.copyfile(fixture.path, target)
        target.chmod(0o644)
        staged = StagedInput(fixture, target)
        listed = listed_inputs(mp).get(staged.uri)
        if listed != fixture.sha256:
            target.unlink(missing_ok=True)
            raise AssertionError(f"media-processing lists {staged.uri} with digest {listed!r}, want {fixture.sha256}")
        return staged

    @staticmethod
    def remove(staged: StagedInput) -> None:
        staged.path.unlink(missing_ok=True)
