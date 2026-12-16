# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""readings.py, host.py and stack.py on a synthetic host: cgroup and NUMA parsing, the pid scan with ppid and
reaped-child CPU, the stored harness set, compaction that keeps tree pids, daemon cgroups, the sampler, the host
facts and checks, and the measured-container enumeration from a fake Docker."""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Any

import httpx
from hosttree import SESSION, FakeHost, container_id, scope

from maif_bench import host as hostmod
from maif_bench import readings, records, stack


def test_a_cgroup_reading_has_cpu_memory_numa_and_its_inode(tmp_path: Path) -> None:
    host = FakeHost(tmp_path)
    host.cgroup(scope("a"), 7_000_000, memory=5 << 20, numa=(3, 1))
    found = readings.cgroup_reading(host.roots, scope("a"), "a", "stack")
    assert found is not None and found.usage_usec == 7_000_000 and found.memory_bytes == 5 << 20
    assert found.numa_anon == (3 << 20, 1 << 20) and found.inode > 0
    assert readings.cgroup_reading(host.roots, scope("gone"), "gone", "stack") is None


def test_the_pid_scan_reads_ppid_and_reaped_child_cpu_and_stores_the_harness_set(tmp_path: Path) -> None:
    host = FakeHost(tmp_path)
    host.cgroup(SESSION)
    host.proc(500, "pytest", SESSION, ppid=400, cpu=30, cutime=12)
    host.proc(600, "sudo", SESSION, ppid=500)
    host.proc(601, "perf", SESSION, ppid=600)
    host.proc(700, "bash", SESSION, ppid=400)
    host.busy = 1234
    host.stat()
    r = readings.read_edge(host.roots, {}, None, 500)
    me = next(p for p in r.pids if p.pid == 500)
    assert (me.ppid, me.utime, me.cutime, me.cpu) == (400, 30, 12, 42)
    assert r.harness == (500, 600, 601) and r.busy_ticks == 1234


def test_owners_are_the_deepest_stack_or_daemon_cgroup(tmp_path: Path) -> None:
    host = FakeHost(tmp_path)
    host.cgroup("docker")
    host.proc(310, "dockerd", "docker")
    host.cgroup(f"docker/{container_id('a')}")
    host.proc(5000, "python", f"docker/{container_id('a')}")
    host.cgroup("system.slice/containerd.service")
    host.proc(320, "containerd", "system.slice/containerd.service")
    r = readings.read_edge(host.roots, {"a": f"docker/{container_id('a')}"}, None, 1)
    owners = {p.pid: p.owner for p in r.pids}
    assert owners[5000] == f"docker/{container_id('a')}" and owners[310] == "docker"
    assert owners[320] == "system.slice/containerd.service"
    assert {c.path for c in r.cgroups if c.role == "daemon"} == {"docker", "system.slice/containerd.service"}


def test_a_reading_holds_the_schedstat_of_every_thread_of_the_named_containers_processes(tmp_path: Path) -> None:
    host = FakeHost(tmp_path)
    for name in ("a", "b"):
        host.cgroup(scope(name))
    host.cgroup(scope("a") + "/inner")
    host.proc(5000, "python", scope("a"))
    host.proc(5001, "worker", scope("a") + "/inner", ppid=5000)
    host.proc(6000, "other", scope("b"))
    for pid, tid, run, wait in ((5000, 5000, 70, 1), (5000, 5002, 80, 2), (5001, 5001, 90, 3), (6000, 6000, 9, 9)):
        host.thread(pid, tid, run, wait)
    r = readings.read_edge(host.roots, {"a": scope("a"), "b": scope("b")}, None, 1, ("a",))
    assert list(r.threads) == ["a"] and sorted(r.threads["a"]) == [(5000, 70, 1), (5001, 90, 3), (5002, 80, 2)]
    assert records.reading_from(records.to_json(r)).threads == r.threads  # tuples again, as cpu_wait reads them
    assert not readings.read_edge(host.roots, {"a": scope("a")}, None, 1).threads  # no counted engine: none read


def test_compaction_keeps_tree_pids_and_moved_pids_only(tmp_path: Path) -> None:
    host = FakeHost(tmp_path)
    host.cgroup(SESSION)
    host.proc(500, "pytest", SESSION)
    host.proc(610, "ffmpeg", SESSION, ppid=500, cpu=100)
    host.proc(900, "idle", SESSION)
    host.proc(901, "busy", SESSION)
    r0 = readings.read_edge(host.roots, {}, None, 500)
    host.reap(610)
    host.run(901, 500)
    r1 = dataclasses.replace(readings.read_edge(host.roots, {}, None, 500), mono_s=r0.mono_s + 10)
    c0, c1 = readings.compact(r0, r1)
    assert {p.pid for p in c0.pids} >= {500, 610} and 900 not in {p.pid for p in c0.pids}
    assert {p.pid for p in c1.pids} == {500, 901}


def test_engine_scrape_drops_buckets_and_sums_labels() -> None:
    text = (
        "# TYPE vllm:request_success_total counter\n"
        'vllm:request_success_total{finished_reason="stop",model_name="m"} 3\n'
        'vllm:request_success_total{finished_reason="length",model_name="m"} 2\n'
        "# TYPE vllm:time_to_first_token_seconds histogram\n"
        'vllm:time_to_first_token_seconds_bucket{le="0.1"} 1\n'
        "vllm:time_to_first_token_seconds_sum 0.5\nvllm:time_to_first_token_seconds_count 5\n"
    )

    def answer(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, text=text)

    original = httpx.Client.__init__

    def patched(self: httpx.Client, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **{**kwargs, "transport": httpx.MockTransport(answer)})

    httpx.Client.__init__ = patched  # type: ignore[method-assign]
    try:
        engine = readings.scrape_one("e", "http://engine/metrics")
    finally:
        httpx.Client.__init__ = original  # type: ignore[method-assign]
    assert not any("_bucket" in k for k in engine.samples)
    assert readings.value(engine, ("vllm:request_success_total",), "finished_reason") == {"stop": 3, "length": 2}
    assert readings.total(engine, "vllm:time_to_first_token_seconds_count") == 5


def test_the_sampler_writes_one_line_a_second(tmp_path: Path) -> None:
    host = FakeHost(tmp_path / "host")
    host.cgroup(scope("a"), 1000)
    sampler = readings.Sampler(tmp_path / "series.jsonl.gz", host.roots, {"a": scope("a")}, {})
    sampler.start()
    time.sleep(0.05)
    sampler.stop()
    lines = readings.load_series(tmp_path / "series.jsonl.gz")
    assert lines and lines[0]["usage"] == {"a": 1000} and lines[0]["busy"] == 0


def test_host_facts_topology_and_imc(tmp_path: Path) -> None:
    host = FakeHost(tmp_path)
    facts = hostmod.read_host(host.roots)
    assert facts.sockets == 2 and len(facts.online_cpus) == 16 and len(facts.siblings) == 8
    assert facts.imc_instances == {"S0": 2, "S1": 2} and facts.imc_events == ("cas_count_read", "cas_count_write")
    assert [n.cpus for n in facts.nodes][0] == (0, 1, 2, 3, 8, 9, 10, 11)
    assert hostmod.harness_cpus(facts.online_cpus, facts.siblings, {0, 1}) == (2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15)


def test_the_host_view_needs_cgroup2_and_the_containers_pids(tmp_path: Path) -> None:
    host = FakeHost(tmp_path)
    host.cgroup(scope("a"))
    host.proc(5000, "python", scope("a"))
    assert hostmod.cgroup_fstype((host.roots.proc / "mounts").read_text(encoding="utf-8")) == "cgroup2fs"
    assert hostmod.host_view(host.roots, {"a": (5000, container_id("a"))}, "cgroup2fs") is None
    assert "cgroup2fs" in (hostmod.host_view(host.roots, {}, "tmpfs") or "")
    assert "pid namespace" in (hostmod.host_view(host.roots, {"a": (5999, container_id("a"))}, "cgroup2fs") or "")
    assert "container id" in (hostmod.host_view(host.roots, {"a": (5000, container_id("b"))}, "cgroup2fs") or "")
    assert hostmod.hidden_pids("proc /proc proc rw,hidepid=2 0 0") and not hostmod.hidden_pids("proc /proc proc rw 0 0")


def _doc(name: str, project: str, service: str, pid: int, *, port: int | None = None, running: bool = True,
         env: tuple[str, ...] = ()) -> dict[str, Any]:  # fmt: skip
    return {
        "Id": container_id(name), "Name": f"/{name}", "Image": "sha256:img", "RestartCount": 0,
        "Config": {"Image": f"{service}:1", "Labels": {"com.docker.compose.project": project,
                   "com.docker.compose.service": service}, "Env": list(env), "Cmd": ["serve"]},
        "State": {"Running": running, "Pid": pid if running else 0, "ExitCode": 0, "StartedAt": "2026-01-01T00:00:00Z"},
        "HostConfig": {"RestartPolicy": {"Name": "unless-stopped" if running else "no"}},
        "NetworkSettings": {"Ports": {"8000/tcp": [{"HostPort": str(port)}]} if port else {}},
    }  # fmt: skip


def test_discover_takes_the_projects_containers_skips_one_shot_jobs_and_records_safe_env(tmp_path: Path) -> None:
    host = FakeHost(tmp_path)
    docs = [
        _doc("vllm-qwen", "docker", "vllm-qwen", 5000, port=9000, env=("VLLM_CPU_KVCACHE_SPACE=40", "HF_TOKEN=x")),
        _doc("media-curation", "mcp-servers", "media-curation", 5100, env=("CURATION_CALL_LOG=1",)),
        _doc("schema-init", "mcp-servers", "schema-init", 0, running=False),
        _doc("other", "someone-else", "web", 5200),
    ]
    for d in docs:
        if d["State"]["Pid"]:
            host.cgroup(scope(d["Name"][1:]))
            host.proc(d["State"]["Pid"], "x", scope(d["Name"][1:]), cpus=(0, 1) if d["Name"] == "/vllm-qwen" else None)

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/containers/json":
            return httpx.Response(200, json=[{"Id": d["Id"]} for d in docs])
        return httpx.Response(200, json=next(d for d in docs if request.url.path.split("/")[2] == d["Id"]))

    found, _ = stack.discover(stack.DockerApi(httpx.MockTransport(answer)), host.roots)
    assert [c.name for c in found] == ["media-curation", "vllm-qwen"]
    llm = found[1]
    assert llm.role == "llm" and llm.metrics_url == "http://127.0.0.1:9000/metrics" and llm.cgroup == scope("vllm-qwen")
    assert llm.env == {"VLLM_CPU_KVCACHE_SPACE": "40"} and llm.narrowed == {5000: (0, 1)}
    assert found[0].env == {"CURATION_CALL_LOG": "1"} and found[0].metrics_url is None
    assert json.dumps(stack.load_contracts()["names"]["requests-success"]).startswith('["vllm:request_success_total"')


class _Affinity:
    """A fake ``os.sched_getaffinity`` / ``os.sched_setaffinity``: one mask per task, and a cpuset it enforces."""

    def __init__(self, monkeypatch: Any, mask: set[int], cpuset: set[int] | None = None) -> None:
        self.masks, self.cpuset = {}, cpuset or mask
        self.mask = set(mask)
        monkeypatch.setattr(hostmod.os, "sched_getaffinity", self.get)
        monkeypatch.setattr(hostmod.os, "sched_setaffinity", self.set)

    def get(self, pid: int) -> set[int]:
        """Pid 0 is the calling thread: the main one, task 1 here."""
        return set(self.masks.get(pid or 1, self.mask))

    def set(self, pid: int, cpus: Any) -> None:
        if not set(cpus) & self.cpuset:
            raise OSError(22, "Invalid argument")
        self.masks[pid] = set(cpus) & self.cpuset


def _tasks(tmp_path: Path, *ids: int) -> Path:
    for i in ids:
        (tmp_path / "task" / str(i)).mkdir(parents=True)
    return tmp_path / "task"


def test_harness_pinning_stays_inside_the_processs_own_affinity(tmp_path: Path, monkeypatch: Any) -> None:
    facts = hostmod.read_host(FakeHost(tmp_path / "host").roots)  # 16 CPUs, SMT pairs (c, c + 8)
    fake = _Affinity(monkeypatch, {4, 5, 6, 7, 12, 13, 14, 15})  # started under taskset
    applied, why = hostmod.pin_harness(facts, {4}, _tasks(tmp_path, 1, 2))
    assert (applied, why) == ((5, 6, 7, 13, 14, 15), None)  # never CPUs outside the mask, nor the engine's siblings
    assert fake.masks == {1: {5, 6, 7, 13, 14, 15}, 2: {5, 6, 7, 13, 14, 15}}


def test_harness_pinning_leaves_the_mask_alone_when_no_cpu_is_left(tmp_path: Path, monkeypatch: Any) -> None:
    facts = hostmod.read_host(FakeHost(tmp_path / "host").roots)
    fake = _Affinity(monkeypatch, {0, 8})  # a cpuset of one core: the engine and its sibling
    applied, why = hostmod.pin_harness(facts, {0}, _tasks(tmp_path, 1))
    assert applied == (0, 8) and why and "not pinned" in why and not fake.masks  # nothing widened or changed


def test_harness_pinning_reports_a_refused_setaffinity(tmp_path: Path, monkeypatch: Any) -> None:
    facts = hostmod.read_host(FakeHost(tmp_path / "host").roots)
    _Affinity(monkeypatch, set(range(16)), cpuset={0, 8})  # the mask says 16 CPUs, the cpuset has two
    applied, why = hostmod.pin_harness(facts, {0}, _tasks(tmp_path, 1, 2))  # wants every other CPU: all refused
    assert applied == tuple(range(16)) and why and "not pinned" in why and "2 of 2" in why
