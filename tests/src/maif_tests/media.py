# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Synthetic media fixtures from the checkout, and staging them into media-processing's workspace.

The fixtures are media-processing's own test media: each ``<name>.mp4`` has a ``<name>.json`` manifest
with its sha256, size, and known stream properties, so no network or licence question is involved.
Staging is a plain file copy into the workspace's ``inputs/`` directory, which docker-compose bind-mounts
from the host (``MEDIA_WORKSPACE_HOST_PATH``).

Only one test run uses a stack's workspace at a time: ``Workspace.lock`` holds an exclusive ``flock`` on
``inputs/.maif-test.lock`` for the session. media-processing ignores dotfiles and the demo UI shows only
``*.mp4``, so neither sees the lock file.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from maif_tests.clients import McpClient

FIXTURES_DIR = "mcp-servers/media-processing/tests/media"
INPUT_URI = "workspace://inputs/"
STAGED_PREFIX = "maif-test-"
LOCK_NAME = ".maif-test.lock"
MAX_LISTED = 32  # media-processing's MAX_LISTED_SOURCES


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

    @property
    def content_id(self) -> str:
        return self.fixture.content_id


@dataclass(frozen=True)
class Listing:
    """What ``list_workspace_inputs`` reports: ``{uri: expected_sha256}``, and whether it cut the list short."""

    sources: dict[str, str]
    truncated: bool


def listed_inputs(mp: McpClient) -> Listing:
    """List the workspace inputs reported by ``list_workspace_inputs``."""
    call = mp.call("list_workspace_inputs", {})
    if call.is_error or not isinstance(call.structured, dict):
        raise AssertionError(f"list_workspace_inputs failed: {call.text}")
    data = call.structured.get("data") or {}
    sources = {str(s["uri"]): str(s["expected_sha256"]) for s in data.get("sources") or []}
    return Listing(sources, bool(data.get("truncated")))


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

    @contextmanager
    def lock(
        self,
        timeout_s: float = 900.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> Iterator[None]:
        """Hold ``inputs/.maif-test.lock`` so only one run uses this stack's workspace at a time.

        The lock file stays in place: unlinking a file others may have opened would let two runs lock
        different inodes. Opening read-only lets another user lock the same file; the kernel drops the
        lock automatically if the process crashes.
        """
        lock_path = self.inputs_dir / LOCK_NAME
        fd = os.open(lock_path, os.O_RDONLY | os.O_CREAT, 0o644)
        deadline = clock() + timeout_s
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if clock() >= deadline:
                        raise AssertionError(
                            f"another run holds the stack lock {lock_path} after {timeout_s:.0f}s; fix: wait for it "
                            "to finish, or raise MAIF_TIMEOUT_SCALE"
                        ) from None
                    sleep(min(2.0, max(0.0, deadline - clock())))
            yield
        finally:
            os.close(fd)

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
        listing = listed_inputs(mp)
        listed = listing.sources.get(staged.uri)
        if listed != fixture.sha256:
            target.unlink(missing_ok=True)
            if listed is None and listing.truncated:
                raise AssertionError(
                    f"media-processing does not list {staged.uri}: it lists only the first {MAX_LISTED} inputs "
                    f"by name, and {self.inputs_dir} holds more; fix: remove unused inputs from it"
                )
            raise AssertionError(f"media-processing lists {staged.uri} with digest {listed!r}, want {fixture.sha256}")
        return staged

    @staticmethod
    def remove(staged: StagedInput) -> None:
        staged.path.unlink(missing_ok=True)
