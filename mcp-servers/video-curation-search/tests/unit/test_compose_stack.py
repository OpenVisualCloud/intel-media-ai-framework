# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The Compose stack is the deployment: it applies the schema through its own one-shot container
before the server starts, and every container in it runs least privileged.

The schema step is sql/apply_schema.sh: it applies schema.sql to an empty database, skips one whose
recorded checksum matches, and fails for a differing checksum or a database holding the schema's
objects without one. Those branches run against a real database in
tests/integration/test_schema_baseline.py; here, the Compose file must wire that step in.
"""

from pathlib import Path

import pytest
import yaml


def _compose() -> dict:
    compose = yaml.safe_load((Path(__file__).parents[3] / "docker-compose.yaml").read_text())
    assert isinstance(compose, dict), "docker-compose.yaml is not a YAML mapping"
    return compose


def _compose_services() -> dict:
    return _compose()["services"]


@pytest.mark.security
def test_the_compose_schema_container_runs_the_apply_script():
    """The Compose stack applies the schema through its own one-shot container, and the server there
    waits only for that container to exit successfully."""
    services = _compose_services()
    service = services["video-curation-search-schema"]

    assert "./video-curation-search/sql:/schema:ro" in service["volumes"]
    assert service["entrypoint"][:3] == ["bash", "/schema/apply_schema.sh", "/schema/schema.sql"]
    server = services["video-curation-search"]
    assert server["depends_on"]["video-curation-search-schema"] == {
        "condition": "service_completed_successfully",
    }


def test_the_stack_uses_the_toolkit_database():
    """The index and the curation jobs live in the toolkit's agentdb, reached on its internal database
    network: the schema job and both database clients dial agentic-postgres, and the stack keeps no
    database or volume of its own."""
    compose = _compose()
    services = compose["services"]
    entrypoint = services["video-curation-search-schema"]["entrypoint"]
    hosts = {name: services[name]["environment"]["PGHOST"] for name in ("video-curation-search", "media-curation")}
    hosts["video-curation-search-schema"] = entrypoint[entrypoint.index("-h") + 1]

    assert set(hosts.values()) == {"agentic-postgres"}, hosts
    assert all("db-net" in services[name]["networks"] for name in hosts)
    assert compose["networks"]["db-net"] == {"name": "docker_db-net", "external": True}
    assert compose["networks"]["agentic-net"] == {"name": "docker_agentic-net", "external": True}
    assert not compose.get("volumes")


@pytest.mark.security
@pytest.mark.parametrize("name", sorted(_compose_services()))
def test_every_compose_service_runs_least_privileged(name):
    """Each container drops every capability, cannot gain more, and cannot write its root filesystem:
    what Coverity's container checkers require."""
    service = _compose_services()[name]

    assert service["cap_drop"] == ["ALL"]
    assert "cap_add" not in service
    assert "no-new-privileges:true" in service["security_opt"]
    assert service["read_only"] is True


@pytest.mark.security
@pytest.mark.parametrize("name", ("media-curation", "media-processing", "video-curation-search"))
def test_every_mcp_service_declares_its_hostname_for_the_host_guard(name):
    """Each MCP server answers its own hostname and loopback (DNS-rebinding defense); without hostname set
    to the Compose service name, sibling containers dialling that name would be answered 421."""
    service = _compose_services()[name]

    assert service["hostname"] == name
    assert service["ports"]
    assert all(str(port).startswith("127.0.0.1:") for port in service["ports"])
