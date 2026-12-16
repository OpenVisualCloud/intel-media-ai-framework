# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A synthetic host (from #14's tests/hosttree.py, trimmed): /sys topology and IMC PMUs, /proc pids and /proc/stat,
and a cgroup v2 tree, all below a temporary directory and advanced between readings by the tests.

Nothing here describes a real machine: every number, id and name is made up. Login-session paths are built at run
time so no user-slice string is written in the sources.
"""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Iterable
from pathlib import Path

from maif_bench.host import Roots

UID = 4242


def format_cpulist(cpus: Iterable[int]) -> str:
    """The inverse of ``maif_bench.host.parse_cpulist``."""
    out, ordered, i = [], sorted(set(cpus)), 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1] == ordered[j] + 1:
            j += 1
        out.append(str(ordered[i]) if i == j else f"{ordered[i]}-{ordered[j]}")
        i = j + 1
    return ",".join(out)


SESSION = f"user.slice/user-{UID}.slice/session-7.scope"
USER_SERVICE = f"user.slice/user-{UID}.slice/user@{UID}.service"


def container_id(name: str) -> str:
    """A stable fake 64-hex container id (generated, so no id is written in the sources)."""
    return hashlib.sha256(f"toy:{name}".encode()).hexdigest()


def scope(name: str) -> str:
    return f"system.slice/docker-{container_id(name)}.scope"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")


class FakeHost:
    """``sockets`` × ``cores`` cores with SMT siblings, one NUMA node per socket, two IMC PMUs per socket."""

    def __init__(self, root: Path, *, sockets: int = 2, cores: int = 4, smt: bool = True, imc: bool = True) -> None:
        self.roots = Roots(sys=root / "sys", proc=root / "proc")
        self.sockets, self.cores = sockets, cores * sockets
        self.cpus = tuple(range(self.cores * (2 if smt else 1)))
        self.busy = 0
        self.pids: dict[int, dict[str, int | str]] = {}
        self._topology(smt, imc)
        _write(self.roots.proc / "mounts", "cgroup2 /sys/fs/cgroup cgroup2 rw,nosuid 0 0\nproc /proc proc rw 0 0")
        _write(self.roots.proc / "sys/kernel/perf_event_paranoid", "0")
        _write(self.roots.proc / "sys/kernel/osrelease", "6.8.0-toy")
        _write(self.roots.proc / "cpuinfo", "vendor_id\t: GenuineIntel\nmodel name\t: toy\nmicrocode\t: 0x1")
        _write(self.roots.cgroup / "cgroup.controllers", "cpuset cpu io memory pids")
        self.stat()

    def socket_of(self, cpu: int) -> int:
        return (cpu % self.cores) * self.sockets // self.cores

    def _topology(self, smt: bool, imc: bool) -> None:
        base = self.roots.sys / "devices/system/cpu"
        _write(base / "online", format_cpulist(self.cpus))
        for cpu in self.cpus:
            core = cpu % self.cores
            _write(base / f"cpu{cpu}/topology/physical_package_id", str(self.socket_of(cpu)))
            _write(
                base / f"cpu{cpu}/topology/thread_siblings_list",
                format_cpulist((core, core + self.cores) if smt else (core,)),
            )
            _write(base / f"cpu{cpu}/cpufreq/scaling_governor", "performance")
        for node in range(self.sockets):
            cpus = [c for c in self.cpus if self.socket_of(c) == node]
            _write(self.roots.sys / f"devices/system/node/node{node}/cpulist", format_cpulist(cpus))
            _write(self.roots.sys / f"devices/system/node/node{node}/meminfo", f"Node {node} MemTotal: 1048576 kB")
            for channel in range(2 if imc else 0):
                pmu = self.roots.sys / f"bus/event_source/devices/uncore_imc_{node * 2 + channel}"
                _write(pmu / "cpumask", str(cpus[0]))
                for event in ("cas_count_read", "cas_count_write"):
                    _write(pmu / "events" / event, "event=0x05")

    def stat(self) -> None:
        """/proc/stat with ``self.busy`` user ticks."""
        _write(self.roots.proc / "stat", f"cpu  {self.busy} 0 0 900000 0 0 0 0 0 0\nbtime 1700000000")

    def cgroup(self, path: str, usage_usec: int = 0, *, memory: int = 64 << 20, numa: tuple[int, ...] = (1, 0)) -> Path:
        cg = self.roots.cgroup / path
        _write(cg / "cpu.stat", f"usage_usec {usage_usec}\nuser_usec {usage_usec}\nsystem_usec 0")
        _write(cg / "memory.current", str(memory))
        anon = " ".join(f"N{n}={v << 20}" for n, v in enumerate(numa))
        _write(cg / "memory.numa_stat", f"anon {anon}\nfile {anon}")
        if not (cg / "cgroup.procs").exists():
            _write(cg / "cgroup.procs", "")
        return cg

    def add_usage(self, path: str, usec: int) -> None:
        text = (self.roots.cgroup / path / "cpu.stat").read_text(encoding="utf-8")
        self.cgroup(path, int(text.split()[1]) + usec)

    def recreate(self, path: str) -> None:
        """Remove and recreate a cgroup (a new inode: a container restart)."""
        old, new = self.roots.cgroup / path, self.roots.cgroup / (path + ".new")
        shutil.copytree(old, new)  # the copy exists while the old one does: a different inode
        shutil.rmtree(old)
        new.rename(old)

    def proc(self, pid: int, comm: str, cgroup: str, *, ppid: int = 1, cpu: int = 0, cutime: int = 0,
             start: int = 1000, cpus: tuple[int, ...] | None = None) -> None:  # fmt: skip
        """A process (or its update): ``cpu`` utime ticks, ``cutime`` reaped-children ticks."""
        old = self.pids.get(pid)
        if old is not None and old["cgroup"] != cgroup:
            self._procs(str(old["cgroup"]), remove=pid)
        self.pids[pid] = {"comm": comm, "cgroup": cgroup, "ppid": ppid, "cpu": cpu, "cutime": cutime, "start": start}
        f = ["0"] * 52
        f[0], f[1], f[2], f[3], f[13], f[15], f[21] = (
            str(pid),
            f"({comm})",
            "S",
            str(ppid),
            str(cpu),
            str(cutime),
            str(start),
        )
        d = self.roots.proc / str(pid)
        _write(d / "stat", " ".join(f))
        _write(d / "cgroup", f"0::/{cgroup}")
        allowed = format_cpulist(cpus or self.cpus)
        _write(d / "task" / str(pid) / "status", f"Name:\t{comm}\nCpus_allowed_list:\t{allowed}")
        self._procs(cgroup, add=pid)

    def thread(self, pid: int, tid: int, run_ns: int, wait_ns: int) -> None:
        """Thread ``tid`` of ``pid`` with its schedstat: ns on a CPU, ns runnable but waiting for one."""
        _write(self.roots.proc / str(pid) / "task" / str(tid) / "schedstat", f"{run_ns} {wait_ns} 7")

    def run(self, pid: int, ticks: int, *, usage: bool = True) -> None:
        """``pid`` uses ``ticks`` of CPU: its stat, /proc/stat and (``usage``) its cgroup's usage advance."""
        p = self.pids[pid]
        self.proc(pid, str(p["comm"]), str(p["cgroup"]), ppid=int(p["ppid"]), cpu=int(p["cpu"]) + ticks,
                  cutime=int(p["cutime"]), start=int(p["start"]))  # fmt: skip
        self.busy += ticks
        self.stat()
        if usage:
            for path in self._ancestors(str(p["cgroup"])):
                self.add_usage(path, ticks * 10_000)

    def reap(self, pid: int) -> None:
        """``pid`` exits and its parent waits for it: its whole CPU moves into the parent's cutime."""
        p = self.pids.pop(pid)
        parent = self.pids[int(p["ppid"])]
        parent["cutime"] = int(parent["cutime"]) + int(p["cpu"]) + int(p["cutime"])
        q = int(p["ppid"])
        self.proc(q, str(parent["comm"]), str(parent["cgroup"]), ppid=int(parent["ppid"]), cpu=int(parent["cpu"]),
                  cutime=int(parent["cutime"]), start=int(parent["start"]))  # fmt: skip
        self._procs(str(p["cgroup"]), remove=pid)
        shutil.rmtree(self.roots.proc / str(pid))

    def _ancestors(self, cgroup: str) -> list[str]:
        parts = cgroup.split("/")
        return [
            p
            for i in range(1, len(parts) + 1)
            if (self.roots.cgroup / (p := "/".join(parts[:i])) / "cpu.stat").exists()
        ]

    def _procs(self, cgroup: str, add: int | None = None, remove: int | None = None) -> None:
        path = self.roots.cgroup / cgroup / "cgroup.procs"
        pids = set((path.read_text(encoding="utf-8").split() if path.exists() else []))
        pids |= {str(add)} if add is not None else set()
        pids -= {str(remove)}
        _write(path, "\n".join(sorted(pids, key=int)))
