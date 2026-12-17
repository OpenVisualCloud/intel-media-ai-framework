# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Docker never creates a host folder a container mounts, and up.sh creates exactly the ones Compose mounts.

Docker creates a missing bind-mount source itself, owned by the daemon's user (root on a rootful daemon), and the
containers, writing as the user, cannot write into such a folder. So every host mount in the compose files refuses to
create its source (``create_host_path: false``), and ``mcp-servers/lib/host_setup.py`` makes the workspace folders
first. Offline: the compose files are read as YAML.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from maif_tests.config import REPO_ROOT
from maif_tests.shell import MCP, load_host_setup

COMPOSE_FILES = (
    MCP / "docker-compose.yaml",
    MCP / "docker-compose.override.yaml",
    REPO_ROOT / "ui" / "demo" / "compose.yaml",
    REPO_ROOT / "ui" / "langflow" / "compose.yaml",
    REPO_ROOT / "ui" / "pgadmin" / "compose.yaml",
    REPO_ROOT / "ui" / "control-plane" / "compose.yaml",
    REPO_ROOT / "plugins" / "florence2" / "docker-compose.florence2.yml",
)
#: Compose's own YAML tags (``!reset``, ``!override``), dropped so the value they carry is read as plain YAML.
COMPOSE_TAG = re.compile(r"!(?:reset|override)\b")
#: A source below the workspace, ``${MEDIA_WORKSPACE_HOST_PATH:-default}/folder``: the folder, or none for the root.
WORKSPACE_SOURCE = re.compile(r"^\$\{MEDIA_WORKSPACE_HOST_PATH(?::-[^}]*)?\}(?:/(?P<folder>.+))?$")


def _load(path: Path) -> dict[str, Any]:
    loaded = yaml.safe_load(COMPOSE_TAG.sub("", path.read_text(encoding="utf-8")))
    assert isinstance(loaded, dict), f"{path} is not a YAML mapping"
    return loaded


def _bind_mounts() -> list[tuple[str, str, Any]]:
    """(file, service, volume) for every volume that names a host path rather than a named volume."""
    found = []
    for path in COMPOSE_FILES:
        for name, service in (_load(path).get("services") or {}).items():
            for volume in (service or {}).get("volumes") or []:
                if isinstance(volume, dict):
                    is_bind = volume.get("type") == "bind"
                else:
                    is_bind = str(volume).split(":", maxsplit=1)[0].startswith(("/", ".", "$"))
                if is_bind:
                    found.append((str(path.relative_to(REPO_ROOT)), name, volume))
    return found


def _committed_read_only(compose_file: str, volume: Any) -> bool:
    """A short-syntax, read-only mount of a path that is in this checkout: Docker has nothing to create."""
    if isinstance(volume, dict) or not str(volume).endswith(":ro"):
        return False
    source = str(volume).split(":", maxsplit=1)[0]
    return "$" not in source and ((REPO_ROOT / compose_file).parent / source).exists()


def test_compose_never_creates_a_host_folder_it_mounts() -> None:
    """Every host folder a container mounts exists first, made by up.sh as the user, or Compose refuses to start.

    A read-only mount of a path committed here is the one exception: it always exists, so Docker never creates it.
    """
    unsafe = [
        f"{compose_file}: {service}: {volume}"
        for compose_file, service, volume in _bind_mounts()
        if not _committed_read_only(compose_file, volume)
        and not (isinstance(volume, dict) and (volume.get("bind") or {}).get("create_host_path") is False)
    ]

    assert not unsafe, (
        "these host mounts let Docker create a missing folder, owned by the daemon's user (root when rootful); "
        f"use long syntax with bind: {{create_host_path: false}} and create the folder in lib/host_setup.py: {unsafe}"
    )


def test_up_sh_creates_exactly_the_workspace_folders_compose_mounts() -> None:
    mounted = set()
    for _, _, volume in _bind_mounts():
        found = WORKSPACE_SOURCE.match(str(volume["source"])) if isinstance(volume, dict) else None
        if found and found["folder"]:
            mounted.add(found["folder"])

    listed = set(load_host_setup().MOUNTED_FOLDERS)

    assert mounted == listed, f"compose mounts {sorted(mounted)}, lib/host_setup.py creates {sorted(listed)}"


def test_no_container_but_media_processing_writes_the_workspace_beyond_its_inputs() -> None:
    """The artifact store is media-processing's: its provenance records describe every artifact, so another service
    writing or deleting files there leaves records behind that describe nothing. Others may write inputs/ only."""
    writers = []
    for compose_file, service, volume in _bind_mounts():
        if service == "media-processing" or not isinstance(volume, dict) or volume.get("read_only"):
            continue
        found = WORKSPACE_SOURCE.match(str(volume["source"]))
        if found and found["folder"] not in load_host_setup().MOUNTED_FOLDERS:
            writers.append(f"{compose_file}: {service}: {volume['source']}")

    assert not writers, f"these services mount media-processing's workspace writable beyond inputs/: {writers}"
