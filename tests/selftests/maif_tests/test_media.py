# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Checkout media fixtures and workspace staging."""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from maif_tests.clients import ToolCall
from maif_tests.config import REPO_ROOT
from maif_tests.media import FIXTURES_DIR, LOCK_NAME, Workspace, load_fixture

SCENARIOS = Path(__file__).resolve().parents[2] / "scenarios"
USED = sorted({m for p in SCENARIOS.rglob("test_*.py") for m in re.findall(r'^VIDEO = "([^"]+)"', p.read_text(), re.M)})


def test_scenarios_name_their_videos() -> None:
    assert USED, "no scenario declares VIDEO = '...'"


@pytest.mark.parametrize("name", USED)
def test_every_scenario_video_matches_its_manifest(name: str) -> None:
    fixture = load_fixture(REPO_ROOT, name)
    assert fixture.content_id == f"sha256:{fixture.manifest['sha256']}"
    assert fixture.manifest["duration_ns"] > 0


def _copy_fixture(checkout: Path, name: str = "h264-aac-2s.mp4") -> Path:
    target = checkout / FIXTURES_DIR
    target.mkdir(parents=True)
    for suffix in (".mp4", ".json"):
        shutil.copy(REPO_ROOT / FIXTURES_DIR / Path(name).with_suffix(suffix).name, target)
    return target / name


def test_missing_or_tampered_fixture_fails(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="missing"):
        load_fixture(tmp_path, "h264-aac-2s.mp4")
    path = _copy_fixture(tmp_path)
    path.write_bytes(path.read_bytes()[:-1] + b"\0")
    with pytest.raises(AssertionError, match="does not match its manifest"):
        load_fixture(tmp_path, "h264-aac-2s.mp4")


class _MediaProcessing:
    """Lists the inputs directory like list_workspace_inputs: no dotfiles, digests of the bytes, sorted, capped."""

    def __init__(self, inputs: Path, digest: str | None = None, limit: int = 32) -> None:
        self.inputs = inputs
        self.digest = digest
        self.limit = limit

    def call(self, tool: str, arguments: dict[str, Any]) -> ToolCall:
        del arguments
        files = sorted(p for p in self.inputs.iterdir() if not p.name.startswith("."))
        sources = [
            {
                "uri": f"workspace://inputs/{p.name}",
                "expected_sha256": self.digest or hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            for p in files[: self.limit]
        ]
        data = {"sources": sources, "truncated": len(files) > self.limit}
        return ToolCall(tool, {"status": "ok", "data": data}, False, "")


def test_stage_sweep_and_remove(tmp_path: Path) -> None:
    inputs = tmp_path / "inputs"
    workspace = Workspace(inputs, "run1")
    with pytest.raises(AssertionError, match="MAIF_WORKSPACE_DIR"):
        workspace.check()
    inputs.mkdir()
    workspace.check()
    (inputs / "maif-test-old-x.mp4").write_bytes(b"x")
    (inputs / "users-own.mp4").write_bytes(b"y")
    (inputs / LOCK_NAME).touch()
    assert workspace.sweep() == ["maif-test-old-x.mp4"]

    fixture = load_fixture(REPO_ROOT, "h264-aac-2s.mp4")
    staged = workspace.stage(fixture, _MediaProcessing(inputs))  # type: ignore[arg-type]
    assert staged.uri == "workspace://inputs/maif-test-run1-h264-aac-2s.mp4"
    assert staged.path.read_bytes() == fixture.path.read_bytes()
    assert staged.sha256 == fixture.sha256
    assert staged.content_id == fixture.content_id
    assert staged.path.stat().st_mode & 0o777 == 0o644

    workspace.remove(staged)
    assert sorted(p.name for p in inputs.iterdir()) == [LOCK_NAME, "users-own.mp4"]


def test_stage_fails_and_removes_the_copy_when_the_digest_differs(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path, "run1")
    fixture = load_fixture(REPO_ROOT, "h264-aac-2s.mp4")
    with pytest.raises(AssertionError, match="lists workspace://inputs/maif-test-run1"):
        workspace.stage(fixture, _MediaProcessing(tmp_path, digest="0" * 64))  # type: ignore[arg-type]
    assert not list(tmp_path.iterdir())


def test_stage_explains_a_truncated_listing(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path, "run1")
    for idx in range(3):
        (tmp_path / f"a{idx}.mp4").write_bytes(b"a")
    with pytest.raises(AssertionError, match="lists only the first 32 inputs"):
        workspace.stage(load_fixture(REPO_ROOT, "h264-aac-2s.mp4"), _MediaProcessing(tmp_path, limit=3))  # type: ignore[arg-type]


def test_workspace_lock_admits_one_run_at_a_time(tmp_path: Path) -> None:
    first, second = Workspace(tmp_path, "run1"), Workspace(tmp_path, "run2")
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += max(seconds, 0.5)

    with first.lock(0):
        with pytest.raises(AssertionError, match="another run holds the stack lock"):
            with second.lock(10, clock=lambda: now[0], sleep=sleep):
                pass
    assert now[0] >= 10
    with second.lock(0):
        assert (tmp_path / LOCK_NAME).exists()
    assert (tmp_path / LOCK_NAME).exists()
