# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The Compose policy (.github/linters/policies) reports what it is meant to.

The trivy hook proves the repository's Compose files pass the policy; these cases prove each rule still fires, so
a broken rule cannot pass silently.
"""

from __future__ import annotations

import json
import subprocess  # nosec B404
from pathlib import Path
from typing import Any

import pytest
import yaml

from maif_tests.config import REPO_ROOT

TRIVY = REPO_ROOT / ".tools" / "bin" / "trivy"
POLICIES = REPO_ROOT / ".github" / "linters" / "policies"

HARDENED: dict[str, Any] = {
    "image": "nginx:1.29",
    "user": "101:101",
    "cap_drop": ["ALL"],
    "security_opt": ["no-new-privileges:true"],
    "read_only": True,
    "pids_limit": 8192,
    "mem_limit": "256m",
    "tmpfs": ["/tmp:size=16m,noexec,nosuid,nodev"],
    "ports": ["127.0.0.1:8080:8080"],
}


def failures(tmp_path: Path, services: dict[str, Any], networks: dict[str, Any] | None = None) -> list[str]:
    if not TRIVY.is_file():
        pytest.skip("trivy is not installed (./check.sh --install-only)")
    doc = {"services": services, **({"networks": networks} if networks else {})}
    (tmp_path / "compose.yaml").write_text(str(yaml.safe_dump(doc)), encoding="utf-8")
    run = subprocess.run(  # nosec B603
        [str(TRIVY), "config", "--quiet", "--format", "json", "--misconfig-scanners", "yaml",
         "--check-namespaces", "user", "--config-check", str(POLICIES), "--cache-dir", str(tmp_path / "cache"),
         str(tmp_path)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    results = json.loads(run.stdout).get("Results") or []
    return [m["Message"] for r in results for m in r.get("Misconfigurations") or [] if m["Status"] == "FAIL"]


def test_a_hardened_service_passes(tmp_path: Path) -> None:
    assert failures(tmp_path, {"app": HARDENED}) == []


def test_an_overlay_that_keeps_the_baseline_passes(tmp_path: Path) -> None:
    assert failures(tmp_path, {"app": {"networks": ["default"], "restart": "always"}}) == []


@pytest.mark.parametrize(
    ("overlay", "reported"),
    [
        ({"privileged": True}, "is privileged"),
        ({"user": "root"}, "runs as root"),
        ({"ports": ["8080:8080"]}, "beyond loopback"),
        ({"read_only": False}, "writable root filesystem"),
        ({"security_opt": ["no-new-privileges:false"]}, "weakens its confinement"),
        # Compose's !reset tag, as trivy reads it: an empty list, or the string "null".
        ({"cap_drop": []}, "does not drop all capabilities"),
        ({"security_opt": []}, "can gain privileges"),
        ({"user": "null"}, "runs as root"),
        ({"pids_limit": "null"}, "no PID limit"),
        ({"mem_limit": "null"}, "no memory limit"),
        ({"network_mode": "service:litellm"}, "shares another container's network"),
    ],
)
def test_an_overlay_that_weakens_the_baseline_is_reported(
    tmp_path: Path, overlay: dict[str, Any], reported: str
) -> None:
    found = failures(tmp_path, {"app": overlay})
    assert any(reported in message for message in found), found


@pytest.mark.parametrize(
    ("change", "reported"),
    [
        ({"user": None}, "sets no user"),
        ({"user": "0:0"}, "runs as root"),
        ({"user": "${APP_UID:-0}:${APP_GID:-0}"}, "runs as root"),
        ({"cap_drop": []}, "does not drop all capabilities"),
        ({"cap_add": ["NET_ADMIN"]}, 'adds capability "NET_ADMIN"'),
        ({"cap_add": ["SYS_NICE"]}, "only a vLLM engine may"),
        ({"security_opt": []}, "can gain privileges"),
        ({"security_opt": ["no-new-privileges:true", "seccomp:unconfined"]}, "weakens its confinement"),
        ({"read_only": False}, "writable root filesystem"),
        ({"read_only": None}, "writable root filesystem"),
        ({"privileged": True}, "is privileged"),
        ({"network_mode": "host"}, "network_mode namespace"),
        ({"volumes": ["/var/run/docker.sock:/var/run/docker.sock"]}, "from the host"),
        ({"volumes": ["/var/run:/host-run"]}, "from the host"),
        ({"volumes": [{"type": "bind", "source": "/", "target": "/host"}]}, "from the host"),
        ({"volumes": ["/run/user/1000:/host-run"]}, "from the host"),
        ({"volumes": ["${XDG_RUNTIME_DIR}:/host-run"]}, "from the host"),
        ({"network_mode": "container:agentic-postgres"}, "shares another container's network"),
        ({"pids_limit": None}, "no PID limit"),
        ({"pids_limit": -1}, "no PID limit"),
        ({"pids_limit": "-1"}, "no PID limit"),
        ({"deploy": {"resources": {"limits": {"pids": -1}}}}, "no PID limit"),
        ({"mem_limit": None}, "no memory limit"),
        ({"mem_limit": 0}, "no memory limit"),
        ({"tmpfs": ["/tmp:size=16m,noexec"]}, "without nosuid"),
        ({"tmpfs": ["/tmp:size=16m,nosuid,nodev"]}, "states neither noexec nor exec"),
        ({"ports": ["8080:8080"]}, "beyond loopback"),
        ({"ports": [8080]}, "beyond loopback"),
        ({"ports": ["${BIND:-0.0.0.0}:8080:8080"]}, "beyond loopback"),
        ({"ports": [{"target": 8080, "published": 8080}]}, "beyond loopback"),
        ({"image": "nginx"}, "without a tag"),
        ({"image": "nginx:latest"}, "floating image tag"),
    ],
)
def test_each_rule_reports_its_violation(tmp_path: Path, change: dict[str, Any], reported: str) -> None:
    service = {**HARDENED, **change}
    service = {key: value for key, value in service.items() if value is not None}
    found = failures(tmp_path, {"app": service})
    assert any(reported in message for message in found), found


@pytest.mark.parametrize(
    ("services", "networks", "reported"),
    [
        ({"app": HARDENED}, {"db-net": {"name": "docker_db-net"}}, 'network "db-net" is not internal'),
        ({"app": HARDENED}, {"data": {"name": "docker_model-net"}}, 'network "data" is not internal'),
        (
            {"media-processing": {**HARDENED, "networks": ["db-net", "model-net"]}},
            {"db-net": None, "model-net": None},
            'network "db-net" is not internal',
        ),
        ({"media-processing": {**HARDENED, "networks": ["db-net"]}}, {"db-net": None}, "joins db-net"),
        ({"vllm-qwen": {**HARDENED, "networks": ["model-net", "agentic-net"]}}, None, "model-net and nothing else"),
        ({"florence2-base": {**HARDENED, "networks": {"agentic-net": {}}}}, None, "model-net and nothing else"),
        ({"vllm-qwen": HARDENED}, None, "model-net and nothing else"),
        ({"media-processing": {**HARDENED, "networks": ["agentic-net", "db-net"]}}, None, "joins db-net"),
        ({"langflow": {**HARDENED, "networks": ["model-net"]}}, None, "joins model-net"),
        ({"new-service": {**HARDENED, "networks": ["db-net"]}}, None, "joins db-net"),
        (
            {"media-processing": {**HARDENED, "networks": ["database"]}},
            {"database": {"name": "docker_db-net", "external": True}},
            "joins db-net",
        ),
    ],
)
def test_each_network_rule_reports_its_violation(
    tmp_path: Path, services: dict[str, Any], networks: dict[str, Any] | None, reported: str
) -> None:
    found = failures(tmp_path, services, networks)
    assert any(reported in message for message in found), found


def test_the_segmentation_itself_passes(tmp_path: Path) -> None:
    services = {
        "vllm-qwen": {**HARDENED, "networks": ["model-net"]},
        "media-processing": {**HARDENED, "networks": ["agentic-net"]},
        "video-curation-search": {**HARDENED, "networks": {"db-net": {}, "agentic-net": {}}},
    }
    networks = {"model-net": {"internal": True}, "db-net": {"external": True, "name": "docker_db-net"}}
    assert failures(tmp_path, services, networks) == []


@pytest.mark.parametrize(
    ("name", "service", "reported"),
    [
        ("media-processing", {**HARDENED, "env_file": ".env"}, "takes a whole env_file"),
        ("media-processing", {**HARDENED, "environment": {"PGPASSWORD": None}}, "receives PGPASSWORD"),
        ("media-processing", {**HARDENED, "environment": ["POSTGRES_PASSWORD=x"]}, "receives POSTGRES_PASSWORD"),
        ("media-curation", {**HARDENED, "environment": {"X": "${LITELLM_API_KEY}"}}, "receives LITELLM_API_KEY"),
        ("video-curation-search", {**HARDENED, "environment": ["LITELLM_MASTER_KEY"]}, "receives LITELLM_MASTER_KEY"),
    ],
)
def test_each_secret_rule_reports_its_violation(
    tmp_path: Path, name: str, service: dict[str, Any], reported: str
) -> None:
    found = failures(tmp_path, {name: service})
    assert any(reported in message for message in found), found


def test_a_server_may_receive_its_own_secret(tmp_path: Path) -> None:
    service = {**HARDENED, "environment": {"MEDIA_MCP_INFERENCE_API_KEY": None, "MEDIA_MCP_TENANT_ID": "local"}}
    assert failures(tmp_path, {"media-processing": service}) == []
