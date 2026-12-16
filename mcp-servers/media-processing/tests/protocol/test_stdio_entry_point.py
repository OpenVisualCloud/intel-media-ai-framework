# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The stdio entry point, exercised over a real subprocess and a real transport.

This is the only layer that can prove an interactive client can reach the server at all: the
in-process tests share objects with it, so they cannot tell a working transport from an absent one.
No media runs here — listing tools touches no media, which is what lets this run on a bare host.
"""

import os
import sys
from pathlib import Path

import anyio
import pytest
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
MEDIA_TOOLS = (
    # The source inventory leads the list: it is what makes the rest callable.
    "list_workspace_inputs",
    "probe_video",
    "probe_audio",
    "extract_audio",
    "sample_frames",
    "clip_video",
    "chunk_video",
)


def _parameters(workspace_root: Path, **overrides: str) -> StdioServerParameters:
    environment = {
        "MEDIA_MCP_WORKSPACE_ROOT": str(workspace_root),
        # The subprocess needs the package importable and a private staging root it may write to.
        "PYTHONPATH": str(REPOSITORY_ROOT / "src"),
        "MEDIA_MCP_SOURCE_STAGING_ROOT": str(workspace_root / "staging"),
        "PATH": os.environ.get("PATH", ""),
    }
    environment.update(overrides)
    return StdioServerParameters(command=sys.executable, args=["-m", "media_mcp"], env=environment)


async def _connect(workspace_root: Path, **overrides: str):
    async with Client(stdio_client(_parameters(workspace_root, **overrides))) as client:
        listing = await client.list_tools()
        return listing, client.instructions


def test_stdio_entry_point_serves_the_media_tools_over_a_real_transport(
    tmp_path: Path,
) -> None:
    workspace_root = tmp_path / "workspace"
    (workspace_root / "inputs").mkdir(parents=True)
    (workspace_root / "staging").mkdir()

    listing, _ = anyio.run(_connect, workspace_root)

    assert [tool.name for tool in listing.tools] == list(MEDIA_TOOLS)


def test_stdio_entry_point_tells_a_client_which_workspace_to_address(tmp_path: Path) -> None:
    # The workspace identifier is minted per process and there is deliberately no tool that returns
    # it, so an interactive client can only learn it from the initialize instructions. Without it a
    # caller cannot address any source at all.
    workspace_root = tmp_path / "workspace"
    (workspace_root / "inputs").mkdir(parents=True)
    (workspace_root / "staging").mkdir()

    _, instructions = anyio.run(_connect, workspace_root)

    instructions = instructions or ""
    assert "workspace://inputs/" in instructions
    assert "expected_sha256" in instructions
    identifier = [line for line in instructions.splitlines() if "workspace_id" in line]
    assert identifier, instructions


def test_stdio_entry_point_refuses_to_start_without_a_workspace(tmp_path: Path) -> None:
    # A configuration failure must stop the process rather than serve a workspace-less server whose
    # every call would fail as though the caller were at fault.
    with pytest.raises(Exception):
        anyio.run(_connect, tmp_path / "absent")
