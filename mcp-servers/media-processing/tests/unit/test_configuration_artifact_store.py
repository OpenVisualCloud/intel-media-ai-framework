# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The server refuses to start on an artifact store it cannot write, rather than failing every write after."""

from pathlib import Path

import pytest

from media_mcp.configuration import ConfigurationError, ServerConfiguration


def _environment(workspace_root: Path) -> dict[str, str]:
    return {"MEDIA_MCP_WORKSPACE_ROOT": str(workspace_root)}


@pytest.mark.parametrize("folder", ["artifacts", "artifacts/frames", "artifacts/.provenance/frames"])
def test_an_artifact_store_folder_the_server_cannot_write_is_refused_at_startup(tmp_path: Path, folder: str) -> None:
    """A folder of the store that another user owns stops the server, named, instead of failing every write.

    Docker creates a missing bind-mount source owned by the daemon's user, so a demo UI that mounted
    `artifacts/frames` on a rootful daemon left root-owned `artifacts/` and `artifacts/frames/` under a
    root the server could write. The root check passed, the server reported healthy, and every frame
    failed with a retryable `ARTIFACT_WRITE_FAILED` that named no folder.
    """
    workspace = tmp_path / "workspace"
    (workspace / "inputs").mkdir(parents=True)
    (workspace / folder).mkdir(parents=True)
    (workspace / folder).chmod(0o555)
    try:
        with pytest.raises(ConfigurationError) as refused:
            ServerConfiguration.from_environment(_environment(workspace))
    finally:
        (workspace / folder).chmod(0o755)

    assert f"MEDIA_MCP_WORKSPACE_ROOT/{folder} is not writable by uid" in str(refused.value)
    assert "chown" in str(refused.value)


def test_a_workspace_whose_store_is_missing_or_its_own_starts(tmp_path: Path) -> None:
    """No store yet is a fresh workspace, and a folder deeper in the store is one this server created."""
    workspace = tmp_path / "workspace"
    (workspace / "inputs").mkdir(parents=True)
    ServerConfiguration.from_environment(_environment(workspace))
    deeper = workspace / "artifacts" / "frames" / "deeper"
    deeper.mkdir(parents=True)
    deeper.chmod(0o555)
    try:
        ServerConfiguration.from_environment(_environment(workspace))
    finally:
        deeper.chmod(0o755)
