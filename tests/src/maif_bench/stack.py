# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The measured set (#14 stack.py and cases/engines.py discovery): every running, non-one-shot container of the
contracts' compose projects, its cgroup and host pid, its role and /metrics URL, its effective cpuset and
narrowed threads, and the engines' models; a restart helper. #20's ``Stack`` is used for MCP and Langflow only.
"""

from __future__ import annotations

import fnmatch
import json
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path, PurePosixPath
from typing import Any, cast
from urllib.parse import quote, urlsplit

import httpx
import yaml

from maif_bench.host import Roots, cgroup_of, online_cpus, parse_cpulist, read
from maif_tests.clients import demultiplex, docker_socket, http

CONTRACTS_PATH = Path(__file__).with_name("contracts.yaml")
#: Env keys recorded in clear in the manifest; anything naming a secret is never recorded.
ENV_ALLOWLIST = re.compile(
    r"^(VLLM_CPU_\w+|OMP_\w+|KMP_\w+|MODEL_ID|CURATION_\w+|EMBEDDING_MODEL|RERANK_MODEL|MEDIA_MCP_INFERENCE_\w+_MODEL|"
    r"\w+_PORT|\w+_CONCURRENCY|\w+_THREADS|\w+_WORKERS|IMF_DETERMINISTIC|IMF_CALL_LOG)$"
)
SECRET_WORD = re.compile(r"KEY|TOKEN|SECRET|PASS|AUTH|CRED", re.IGNORECASE)
MASKED = "<secret>"
MODEL_ENV_SERVICES = ("media-processing", "video-curation-search")


@cache
def load_contracts(path: Path = CONTRACTS_PATH) -> dict[str, Any]:
    return cast(dict[str, Any], yaml.safe_load(path.read_text(encoding="utf-8")))  # a packaged file: a mapping


def names(key: str) -> tuple[str, ...]:
    """A metric's names, current first."""
    return tuple(load_contracts()["names"][key])


class DockerApi:
    """The Engine API over the local socket (#20's ``docker_socket``): list, inspect, logs, restart."""

    def __init__(self, transport: httpx.BaseTransport | None = None) -> None:
        self._transport = transport

    def _client(self, timeout_s: float = 30.0) -> httpx.Client:
        transport = self._transport or httpx.HTTPTransport(uds=docker_socket())
        return httpx.Client(base_url="http://docker", transport=transport, timeout=timeout_s, trust_env=False)

    def containers(self, label: str = "com.docker.compose.project") -> list[dict[str, Any]]:
        with self._client() as client:
            filters = json.dumps({"label": [label]})
            return list(client.get("/containers/json", params={"all": 1, "filters": filters}).raise_for_status().json())

    def inspect(self, ref: str) -> dict[str, Any]:
        with self._client() as client:
            return dict(client.get(f"/containers/{quote(ref)}/json").raise_for_status().json())

    def logs(self, ref: str, since: float) -> str:
        params = {"stdout": 1, "stderr": 1, "since": f"{since:.3f}"}
        with self._client(60.0) as client:
            return demultiplex(client.get(f"/containers/{quote(ref)}/logs", params=params).raise_for_status().content)

    def restart(self, ref: str) -> None:
        with self._client(300.0) as client:
            client.post(f"/containers/{quote(ref)}/restart", params={"t": 30}).raise_for_status()

    def pull(self, image: str) -> None:
        with self._client(600.0) as client:
            client.post("/images/create", params={"fromImage": image}).raise_for_status()

    def create(self, name: str, body: Mapping[str, Any]) -> str:
        with self._client() as client:
            response = client.post("/containers/create", params={"name": name}, json=dict(body))
            return str(response.raise_for_status().json()["Id"])

    def connect(self, network: str, ref: str) -> None:
        with self._client() as client:
            client.post(f"/networks/{quote(network)}/connect", json={"Container": ref}).raise_for_status()

    def start(self, ref: str) -> None:
        with self._client() as client:
            client.post(f"/containers/{quote(ref)}/start").raise_for_status()

    def remove(self, ref: str) -> None:
        with self._client() as client:
            client.delete(f"/containers/{quote(ref)}", params={"force": 1}).raise_for_status()


@dataclass(frozen=True)
class Container:
    """One measured container, from ``docker inspect`` and the host's /proc."""

    name: str
    project: str
    service: str
    role: str
    container_id: str
    pid: int
    cgroup: str
    image: str
    image_id: str
    started_at: str
    restart_count: int
    oom_killed: bool
    argv: tuple[str, ...]
    env: dict[str, str]
    metrics_url: str | None = None
    cpuset: tuple[int, ...] = ()
    narrowed: dict[int, tuple[int, ...]] = field(default_factory=dict)  # tid -> CPUs, threads narrower than cpuset


def service_role(project: str, service: str) -> tuple[str, str | None]:
    """(role, metrics path) of the first contracts entry that matches; ("", None) for an unlisted service."""
    for s in load_contracts()["services"]:
        if s["project"] == project and fnmatch.fnmatchcase(service, s["service"]):
            return str(s["role"]), s.get("metrics")
    return "", None


def _one_shot(doc: Mapping[str, Any]) -> bool:
    """A finished init container (exit 0, never restarted, e.g. a schema job): not part of the running stack."""
    state, policy = doc.get("State") or {}, ((doc.get("HostConfig") or {}).get("RestartPolicy") or {}).get("Name")
    return not state.get("Running") and state.get("ExitCode") == 0 and policy in (None, "", "no")


def _env(doc: Mapping[str, Any]) -> dict[str, str]:
    return dict(e.split("=", 1) for e in (doc.get("Config") or {}).get("Env") or () if "=" in e)


def recorded_argv(doc: Mapping[str, Any]) -> tuple[str, ...]:
    """The container's real argv (Docker's ``Path`` and ``Args``: entrypoint and command), the value of every flag
    naming a secret masked, in both ``--flag value`` and ``--flag=value`` forms (as #14 did)."""
    out, hide = [], False
    for arg in (str(doc.get("Path") or ""), *map(str, doc.get("Args") or ())):
        flag, eq, _ = arg.partition("=")
        secret = flag.startswith("-") and bool(SECRET_WORD.search(flag))
        out.append(MASKED if hide and not arg.startswith("--") else f"{flag}={MASKED}" if secret and eq else arg)
        hide = secret and not eq
    return tuple(out)


def published_url(doc: Mapping[str, Any], port: str, path: str = "") -> str | None:
    """http://127.0.0.1:<host port><path> for the engine port, else the first published TCP port (#14), else None."""
    ports = (doc.get("NetworkSettings") or {}).get("Ports") or {}
    for key in (port, *sorted(p for p in ports if p.endswith("/tcp"))):
        if host_port := next((str(b["HostPort"]) for b in ports.get(key) or [] if b.get("HostPort")), None):
            return f"http://127.0.0.1:{host_port}{path}"
    return None


RELAY_LABEL = "maif.bench.relay"


class Relays:
    """Loopback ports for the engines that publish none. An engine on internal networks only (the model servers
    on model-net) has no published port, so the benchmark's requests and /metrics scrapes go through a relay: a
    socat container on the engine's network and Docker's default bridge, published on 127.0.0.1 for the run and
    removed at its end. The engine itself, and its network, are left as they are. For the length of the run, a
    container on the default bridge could reach the engine through its relay; installation.sh puts none there."""

    def __init__(self, docker: DockerApi) -> None:
        self.docker = docker
        self.started: list[str] = []
        for stale in docker.containers(RELAY_LABEL):  # left by a run that did not finish
            docker.remove(str(stale["Id"]))

    def close(self) -> None:
        for ref in self.started:
            self.docker.remove(ref)

    def attach(self, found: tuple[Container, ...], docs: Mapping[str, Mapping[str, Any]]) -> tuple[Container, ...]:
        """``found``, with each engine that has a metrics path but no published URL pointed at its relay."""
        return tuple(self._relayed(c, docs[c.name]) if self._needs_relay(c) else c for c in found)

    @staticmethod
    def _needs_relay(c: Container) -> bool:
        return not c.metrics_url and service_role(c.project, c.service)[1] is not None

    def _relayed(self, c: Container, doc: Mapping[str, Any]) -> Container:
        port, image = load_contracts()["engine_port"], load_contracts()["relay_image"]
        target = port.split("/")[0]
        if not self.started:
            self.docker.pull(image)
        ref = self.docker.create(f"imf-bench-relay-{c.name}", {
            "Image": image,
            "User": "65534:65534",
            "Cmd": [f"tcp-listen:{target},fork,reuseaddr", f"tcp:{c.name}:{target}"],
            "Labels": {RELAY_LABEL: c.name},
            "ExposedPorts": {port: {}},
            "HostConfig": {
                "NetworkMode": sorted((doc.get("NetworkSettings") or {}).get("Networks") or {})[0],
                "PortBindings": {port: [{"HostIp": "127.0.0.1", "HostPort": ""}]},
                "CapDrop": ["ALL"], "SecurityOpt": ["no-new-privileges:true"], "ReadonlyRootfs": True,
                "PidsLimit": 256, "Memory": 64 * 2**20,
            },
        })  # fmt: skip
        self.started.append(ref)
        self.docker.connect("bridge", ref)  # a network that is not internal, so Docker publishes the port
        self.docker.start(ref)
        metrics = service_role(c.project, c.service)[1]
        return replace(c, metrics_url=published_url(self.docker.inspect(ref), port, metrics or ""))


def effective_cpuset(roots: Roots, cgroup: str) -> tuple[int, ...]:
    """cpuset.cpus.effective of the cgroup or its nearest ancestor that has one; all online CPUs without cpuset."""
    path = PurePosixPath(cgroup)
    for candidate in (path, *path.parents):
        if text := read(roots.cgroup / str(candidate) / "cpuset.cpus.effective"):
            return parse_cpulist(text)
    return online_cpus(roots)


def narrowed_threads(roots: Roots, cgroup: str, cpuset: tuple[int, ...]) -> dict[int, tuple[int, ...]]:
    """Every thread of the cgroup (and its children) whose affinity differs from the cpuset."""
    out: dict[int, tuple[int, ...]] = {}
    pids = sorted({int(p) for f in (roots.cgroup / cgroup).rglob("cgroup.procs") for p in (read(f) or "").split()})
    for pid in pids:
        task_dir = roots.proc / str(pid) / "task"
        for tid in sorted(int(t.name) for t in task_dir.iterdir()) if task_dir.is_dir() else ():
            match = re.search(r"^Cpus_allowed_list:\s*(\S+)", read(task_dir / str(tid) / "status") or "", re.M)
            if (cpus := parse_cpulist(match.group(1)) if match else cpuset) != cpuset:
                out[tid] = cpus
    return out


def container(doc: Mapping[str, Any], roots: Roots) -> Container:
    labels = (doc.get("Config") or {}).get("Labels") or {}
    project, service = labels.get("com.docker.compose.project", ""), labels.get("com.docker.compose.service", "")
    role, metrics = service_role(project, service)
    state, pid = doc.get("State") or {}, int((doc.get("State") or {}).get("Pid") or 0)
    cgroup = cgroup_of(read(roots.proc / str(pid) / "cgroup")) if pid else ""
    cpuset = effective_cpuset(roots, cgroup) if cgroup else ()
    env = {k: v for k, v in _env(doc).items() if ENV_ALLOWLIST.match(k) and not SECRET_WORD.search(k)}
    return Container(
        name=str(doc.get("Name", "")).lstrip("/"),
        project=project,
        service=service,
        role=role,
        container_id=str(doc.get("Id", "")),
        pid=pid,
        cgroup=cgroup,
        image=str((doc.get("Config") or {}).get("Image", "")),
        image_id=str(doc.get("Image", "")),
        started_at=str(state.get("StartedAt", "")),
        restart_count=int(doc.get("RestartCount") or 0),
        oom_killed=bool(state.get("OOMKilled")),
        argv=recorded_argv(doc),
        env=env,
        metrics_url=published_url(doc, load_contracts()["engine_port"], metrics) if metrics else None,
        cpuset=cpuset,
        narrowed=narrowed_threads(roots, cgroup, cpuset) if cgroup else {},
    )


def discover(docker: DockerApi, roots: Roots) -> tuple[tuple[Container, ...], dict[str, dict[str, Any]]]:
    """(the measured containers by name, their inspect documents). #14's project list, one-shot jobs skipped."""
    contracts = load_contracts()
    docs = [docker.inspect(str(s["Id"])) for s in docker.containers()]
    docs = [d for d in docs if ((d.get("Config") or {}).get("Labels") or {}).get("com.docker.compose.project")
            in contracts["projects"] and (d.get("State") or {}).get("Running") and not _one_shot(d)]  # fmt: skip
    found = sorted((container(d, roots) for d in docs), key=lambda c: c.name)
    return tuple(found), {str(d.get("Name", "")).lstrip("/"): d for d in docs}


def bench_running(docker: DockerApi) -> list[str]:
    """#14's benchmark containers that are running."""
    project = load_contracts()["bench_project"]
    mine = [s for s in docker.containers() if (s.get("Labels") or {}).get("com.docker.compose.project") == project]
    return [str(s.get("Names", ["?"])[0]).lstrip("/") for s in mine if s.get("State") == "running"]


def shared_cgroups(found: tuple[Container, ...], daemons: set[str], own: str) -> list[str]:
    """Containers without a cgroup of their own: shared with another container, a daemon or this process."""
    out, seen = [], {}
    for c in found:
        if not c.cgroup:
            out.append(f"{c.name}: no cgroup")
        elif c.cgroup in seen:
            out.append(f"{c.name} and {seen[c.cgroup]} share {c.cgroup}")
        elif c.cgroup in daemons or c.cgroup == own or own.startswith(c.cgroup + "/"):
            out.append(f"{c.name} shares {c.cgroup} with {'this process' if c.cgroup == own else 'a daemon'}")
        seen.setdefault(c.cgroup, c.name)
    return out


def _origin(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def _served(base_url: str) -> list[tuple[str, int | None]]:
    try:
        with http(base_url, 10.0) as client:
            response = client.get("/v1/models")
        data = response.json().get("data") if response.status_code == 200 else None
    except (httpx.HTTPError, ValueError, AttributeError):
        return []
    return [(str(m["id"]), m.get("max_model_len")) for m in data or [] if isinstance(m, dict) and "id" in m]


@dataclass(frozen=True)
class Engine:
    role: str
    container: str
    base_url: str
    model: str
    max_model_len: int | None = None


def engines(found: tuple[Container, ...], docs: Mapping[str, Mapping[str, Any]]) -> dict[str, Engine]:
    """Role -> engine (#14 discover): the model the product's env names, served by the engine listing it (vision
    falls back to the one engine without /v1/models); the LLM is the one engine left serving an unnamed model."""
    urls = {c.name: c.metrics_url for c in found if c.metrics_url}
    served = {name: _served(_origin(url)) for name, url in urls.items()}
    named: dict[str, str] = {}
    for c in (c for c in found if c.service in MODEL_ENV_SERVICES):
        env = _env(docs[c.name])
        for role, key in load_contracts()["model_env"].items():
            if key in env and (role not in named or c.service == "media-processing"):
                named[role] = env[key]
    out: dict[str, Engine] = {}
    for role, model in named.items():
        hits = [(n, limit) for n, models in served.items() for m, limit in models if m == model]
        silent = [n for n, models in served.items() if not models]
        if not hits and role == "vision" and len(silent) == 1:
            hits = [(silent[0], None)]
        if hits:
            out[role] = Engine(role, hits[0][0], _origin(urls[hits[0][0]]), model, hits[0][1])
    rest = [(n, m, limit) for n, models in served.items() if n not in {e.container for e in out.values()}
            for m, limit in models]  # fmt: skip
    if len(rest) == 1:
        out["llm"] = Engine("llm", rest[0][0], _origin(urls[rest[0][0]]), rest[0][1], rest[0][2])
    return out


def restart(docker: DockerApi, found: tuple[Container, ...], timeout_s: float = 900.0) -> None:
    """Restart every measured container (#14's full block), then wait until each is running and healthy."""
    for c in found:
        docker.restart(c.container_id)
    deadline = time.monotonic() + timeout_s
    for c in found:
        while True:
            state = docker.inspect(c.container_id).get("State") or {}
            if state.get("Running") and (state.get("Health") or {}).get("Status", "healthy") == "healthy":
                break
            if time.monotonic() > deadline:
                raise RuntimeError(f"{c.name} is not healthy {timeout_s:.0f} s after the restart: docker logs {c.name}")
            time.sleep(2.0)
