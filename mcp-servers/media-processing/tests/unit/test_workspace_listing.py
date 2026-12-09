# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The source inventory: what is listed, in what order, and with which digest.

Every claim here is about the pure function, because the ordering, the bound, the exclusions, and the
digests are the whole value of the tool: a caller copies these fields into a media tool's `source`
argument unchanged, so a wrong digest or a wrong URI form is a call that cannot succeed. The service
shell around it, its result envelope, and its failure path are proved through the client in
`tests/protocol/test_list_workspace_inputs.py`.
"""

from hashlib import sha256
from pathlib import Path

import pytest

from media_mcp.sources.listing import MAX_LISTED_SOURCES, workspace_sources


def listing(workspace_root: Path, workspace_id: str = "workspace-1"):
    return workspace_sources(workspace_root, workspace_id, check_cancelled=False)


def write_input(workspace_root: Path, name: str, payload: bytes) -> None:
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True, exist_ok=True)
    (input_root / name).write_bytes(payload)


def test_a_source_is_described_as_the_media_tools_take_it(tmp_path: Path) -> None:
    # The two fields together are a `SourceRef`. A caller that copies them through can call
    # probe_video; one that has to construct either of them cannot.
    write_input(tmp_path, "clip.mp4", b"moov")

    result = listing(tmp_path)

    assert result.workspace_id == "workspace-1"
    assert [source.uri for source in result.sources] == ["workspace://inputs/clip.mp4"]
    assert result.sources[0].expected_sha256 == sha256(b"moov").hexdigest()
    assert result.sources[0].size_bytes == 4
    assert result.truncated is False


@pytest.mark.security
def test_no_host_path_appears_in_the_listing(tmp_path: Path) -> None:
    # The URIs are the addressing scheme. A filesystem path in the reply would be a second, and
    # unverifiable, way to name the same file — and it would leak the server's own layout.
    write_input(tmp_path, "clip.mp4", b"moov")

    payload = listing(tmp_path).model_dump_json()

    assert str(tmp_path) not in payload
    assert "input_root" not in payload


def test_listing_order_is_stable_and_independent_of_directory_order(tmp_path: Path) -> None:
    for name in ("c.mp4", "a.mp4", "b.mp4"):
        write_input(tmp_path, name, name.encode())

    assert [source.uri for source in listing(tmp_path).sources] == [
        "workspace://inputs/a.mp4",
        "workspace://inputs/b.mp4",
        "workspace://inputs/c.mp4",
    ]


def test_a_name_needing_escaping_stays_addressable(tmp_path: Path) -> None:
    write_input(tmp_path, "game one.mp4", b"moov")

    assert listing(tmp_path).sources[0].uri == "workspace://inputs/game%20one.mp4"


@pytest.mark.security
def test_directories_dotfiles_and_symlinks_are_not_listed(tmp_path: Path) -> None:
    # A symlink is excluded rather than followed: the listing describes a provisioned directory, and a
    # link out of it would put another path's bytes in the reply.
    write_input(tmp_path, "clip.mp4", b"moov")
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"elsewhere")
    (tmp_path / "inputs" / "linked.mp4").symlink_to(outside)
    (tmp_path / "inputs" / ".hidden.mp4").write_bytes(b"moov")
    (tmp_path / "inputs" / "nested").mkdir()

    assert [source.uri for source in listing(tmp_path).sources] == ["workspace://inputs/clip.mp4"]


def test_an_absent_input_directory_lists_nothing_rather_than_failing(tmp_path: Path) -> None:
    # A workspace provisioned without its inputs directory is an operator mistake worth reporting as
    # an empty listing: the caller then says there is nothing to work on instead of surfacing a stack.
    result = listing(tmp_path)

    assert result.sources == []
    assert result.truncated is False


@pytest.mark.security
def test_the_listing_is_bounded_and_says_so(tmp_path: Path) -> None:
    for index in range(MAX_LISTED_SOURCES + 2):
        write_input(tmp_path, f"clip-{index:03d}.mp4", str(index).encode())

    result = listing(tmp_path)

    assert len(result.sources) == MAX_LISTED_SOURCES
    assert result.truncated is True
    assert result.sources[0].uri == "workspace://inputs/clip-000.mp4"
