# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Each MCP service in mcp-servers/docker-compose.yaml passes every setting its server reads.

The services name their environment (no env_file), so a secret meant for one server never reaches another. The cost
is drift: a setting added to a server and not to its Compose service is silently ignored in the container. The
sources are read as text, so no Docker or virtualenv is needed.
"""

from __future__ import annotations

import re
from typing import Any

import pytest
import yaml

from maif_tests.config import REPO_ROOT

MCP = REPO_ROOT / "mcp-servers"
COMPOSE = MCP / "docker-compose.yaml"

#: The first quoted upper-case argument of a call, e.g. ``_get("PGHOST", ...)``.
READ_NAME = re.compile(r"\(\s*\"([A-Z][A-Z0-9_]+)\"")
MEDIA_NAME = re.compile(r"\bMEDIA_MCP_[A-Z0-9_]*[A-Z0-9]\b")

#: Names a server reads that its service deliberately does not pass.
NOT_PASSED = {
    # LITELLM_MASTER_KEY would override the scoped key; PGPASSWORD is a fallback for PGVECTOR_PASSWORD.
    "video-curation-search": {"LITELLM_MASTER_KEY", "PGPASSWORD"},
    # PGPASSWORD is a fallback for CURATION_PG_PASSWORD.
    "media-curation": {"PGPASSWORD"},
    "media-processing": set(),
}


def _read_names(service: str) -> set[str]:
    if service == "media-processing":
        sources = (MCP / "media-processing" / "src").rglob("*.py")
        return {name for path in sources for name in MEDIA_NAME.findall(path.read_text(encoding="utf-8"))}
    config = {
        "video-curation-search": MCP / "video-curation-search" / "src" / "search" / "config.py",
        "media-curation": MCP / "media-curation" / "src" / "curation" / "config.py",
    }[service]
    return set(READ_NAME.findall(config.read_text(encoding="utf-8")))


@pytest.mark.parametrize("service", sorted(NOT_PASSED))
def test_service_passes_every_setting_its_server_reads(service: str) -> None:
    read = _read_names(service)
    assert len(read) > 5, f"{service}: found only {sorted(read)}; the source scan has stopped working"
    compose: Any = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    assert isinstance(compose, dict), f"{COMPOSE} is not a mapping"
    passed = set(compose["services"][service].get("environment") or {})
    missing = read - passed - NOT_PASSED[service]
    assert not missing, f"{service} reads {sorted(missing)}, which {COMPOSE.name} does not pass (add `NAME:`)"
