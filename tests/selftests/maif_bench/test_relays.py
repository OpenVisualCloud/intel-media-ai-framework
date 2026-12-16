# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""stack.Relays: an engine on internal networks only is reached through a loopback relay for the run."""

from __future__ import annotations

import json
from typing import Any

import httpx

from maif_bench import stack

PORT = "8000/tcp"


def engine(name: str, service: str, published: str | None) -> tuple[stack.Container, dict[str, Any]]:
    ports = {PORT: [{"HostIp": "127.0.0.1", "HostPort": published}] if published else None}
    doc = {"NetworkSettings": {"Networks": {"docker_model-net": {}}, "Ports": ports}}
    metrics = stack.published_url(doc, PORT, "/metrics")
    c = stack.Container(name, "docker", service, "llm", name, 1, "/c", "img", "id", "", 0, False, (), {}, metrics)
    return c, doc


class FakeDocker:
    """The Engine API calls the relays make, answered from memory."""

    def __init__(self, stale: list[str]) -> None:
        self.calls: list[tuple[str, str, Any]] = []
        self.names: list[str] = []
        self.stale = stale

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.calls.append((request.method, request.url.path, body))
        if request.url.path == "/containers/json":
            return httpx.Response(200, json=[{"Id": ref} for ref in self.stale])
        if request.url.path == "/containers/create":
            self.names.append(request.url.params["name"])
            return httpx.Response(201, json={"Id": "relay-1"})
        if request.url.path == "/containers/relay-1/json":
            return httpx.Response(200, json={"NetworkSettings": {"Ports": {PORT: [{"HostPort": "32801"}]}}})
        return httpx.Response(204)


def test_an_engine_without_a_published_port_gets_a_hardened_loopback_relay() -> None:
    fake = FakeDocker(stale=["left-over"])
    docker = stack.DockerApi(httpx.MockTransport(fake.handle))
    relayed, relayed_doc = engine("agentic-vllm-qwen", "vllm-qwen", None)
    published, published_doc = engine("agentic-vllm-bge", "vllm-bge", "2081")
    ui = stack.Container("imf-langflow", "imf-langflow", "langflow", "ui", "x", 1, "/u", "i", "i", "", 0, False, (), {})

    docs = {relayed.name: relayed_doc, published.name: published_doc, ui.name: {}}

    relays = stack.Relays(docker)
    found = relays.attach((relayed, published, ui), docs)
    relays.close()

    assert [c.metrics_url for c in found] == [
        "http://127.0.0.1:32801/metrics",
        "http://127.0.0.1:2081/metrics",
        None,
    ]
    assert fake.names == ["imf-bench-relay-agentic-vllm-qwen"]  # the uninstall's imf- prefix removes a left-over one
    create = next(body for method, path, body in fake.calls if path == "/containers/create")
    assert create["Cmd"] == ["tcp-listen:8000,fork,reuseaddr", "tcp:agentic-vllm-qwen:8000"]
    assert create["HostConfig"]["NetworkMode"] == "docker_model-net"
    assert create["HostConfig"]["PortBindings"] == {PORT: [{"HostIp": "127.0.0.1", "HostPort": ""}]}
    assert create["HostConfig"]["CapDrop"] == ["ALL"] and create["HostConfig"]["ReadonlyRootfs"] is True
    removed = [path for method, path, _ in fake.calls if method == "DELETE"]
    assert removed == ["/containers/left-over", "/containers/relay-1"]
    assert ("POST", "/networks/bridge/connect", {"Container": "relay-1"}) in fake.calls
