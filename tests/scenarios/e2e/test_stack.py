# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stack health, MCP tool contracts, and media-processing's Origin/Host guards."""

from __future__ import annotations

import pytest
from jsonschema import Draft202012Validator

from maif_tests.clients import http
from maif_tests.config import CONTROL_PLANE_ENV, REPO_ROOT, read_env_file

# The services ./installation.sh always deploys. Langflow and the demo UI are checked by the agent scenarios.
CORE_SERVICES = ("media-processing", "media-curation", "video-curation-search", "control-plane")
CONTROL_PLANE_PROXIES = ("mcp-media", "mcp-curation", "mcp-search")
REQUIRED_TOOLS = {
    "processing": ("list_workspace_inputs", "probe_video"),
    "curation": ("start_curation", "get_curation_job", "cancel_curation_job", "list_curation_plans"),
    "search": ("search", "retrieve_evidence", "get_index_state", "delete_content"),
}

pytestmark = pytest.mark.smoke


@pytest.mark.parametrize("service", CORE_SERVICES)
def test_service_healthy(stack, service: str) -> None:
    stack.require(service)


@pytest.mark.parametrize("proxy", CONTROL_PLANE_PROXIES)
def test_control_plane_proxies_mcp_health(stack, proxy: str) -> None:
    control_plane = stack.require("control-plane")
    password = read_env_file(REPO_ROOT / CONTROL_PLANE_ENV).get("IMF_CP_PASSWORD", "")
    with http(control_plane.url, 5.0) as client:
        login = client.post("/api/login", json={"username": "admin", "password": password})
        assert login.status_code == 200, f"control-plane login answered HTTP {login.status_code}"
        response = client.get(f"/proxy/{proxy}/health")
    assert response.status_code == 200, f"control-plane /proxy/{proxy}/health answered HTTP {response.status_code}"


@pytest.mark.parametrize("server", sorted(REQUIRED_TOOLS))
def test_mcp_tools_advertise_output_schemas(mcp, server: str) -> None:
    listed = getattr(mcp, server).list_tools()
    for tool in REQUIRED_TOOLS[server]:
        assert tool in listed, f"{server} does not list required tool {tool!r}"
        assert listed[tool], f"{server}.{tool} advertises no outputSchema"
        Draft202012Validator.check_schema(listed[tool])


@pytest.mark.security
def test_media_processing_rejects_origin_and_foreign_host(stack) -> None:
    base = stack.require("media-processing").url
    with http(base, 5.0) as client:
        origin = client.post("/mcp", headers={"Origin": "https://evil.example"}, json={})
        host = client.post("/mcp", headers={"Host": "evil.example:8000"}, json={})
    assert origin.status_code == 403, f"expected 403 for an Origin header, got {origin.status_code}"
    assert host.status_code == 421, f"expected 421 for a foreign Host header, got {host.status_code}"
