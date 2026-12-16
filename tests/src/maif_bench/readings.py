# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Readings (#14 window.py): cgroup v2 CPU, memory and NUMA with inodes, /proc/stat, the pid scan with ppid and
reaped-child CPU, the harness set computed at read time, the Docker daemons' cgroups, engine counters, and the
session-wide 1 Hz sampler.

A reading stores raw counters only; checks.py and formulas.py compute every delta from two of them.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path

import httpx
from prometheus_client.parser import text_string_to_metric_families

from maif_bench.host import Roots, cgroup_of, read
from maif_bench.records import Cgroup, Engine, Pid, Reading, to_json

#: Daemon cgroups W1 may subtract: one holding a dockerd or rootlesskit, or containerd.service (rootful).
DAEMON_COMMS = frozenset({"dockerd", "rootlesskit"})
DAEMON_UNITS = ("containerd.service", "system.slice/containerd.service")
#: A compacted reading keeps the pids that used at least this share of a core between its edges.
PID_FLOOR_CORES = 0.002
#: Histogram buckets are dropped before parsing (they cost time and nothing reads them).
BUCKET_LINE = re.compile(r"^[\w:]*_bucket[{ ].*\n?", re.MULTILINE)
RUNNING = "vllm:num_requests_running"
WAITING = "vllm:num_requests_waiting"
SUCCESS = ("vllm:request_success_total", "vllm:request_success")


def _small(path: Path) -> str | None:
    """A small procfs file in one system call (the hot path)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return None
    try:
        return os.read(fd, 4096).decode("utf-8", "replace")
    except OSError:
        return None
    finally:
        os.close(fd)


def _keyed(text: str | None) -> dict[str, int]:
    out = {}
    for line in (text or "").splitlines():
        key, _, text_value = line.partition(" ")
        if text_value.strip().isdigit():
            out[key] = int(text_value)
    return out


def _numa(text: str | None, key: str) -> tuple[int, ...]:
    for line in (text or "").splitlines():
        name, *pairs = line.split()
        if name == key:
            nodes = {int(k[1:]): int(v) for k, _, v in (p.partition("=") for p in pairs) if k[1:].isdigit()}
            return tuple(nodes.get(n, 0) for n in range(max(nodes, default=-1) + 1))
    return ()


def cgroup_reading(roots: Roots, path: str, name: str, role: str) -> Cgroup | None:
    """cpu.stat, memory.current, memory.numa_stat and the directory inode of one cgroup; None when it is gone."""
    base = roots.cgroup / path
    cpu = _keyed(read(base / "cpu.stat"))
    try:
        inode = os.stat(base).st_ino
    except OSError:
        return None
    if "usage_usec" not in cpu:
        return None
    numa, memory = read(base / "memory.numa_stat"), read(base / "memory.current") or ""
    return Cgroup(
        path, name, role, inode, cpu["usage_usec"], int(memory) if memory.isdigit() else 0,
        _numa(numa, "anon"), _numa(numa, "file"),
    )  # fmt: skip


def busy_ticks(roots: Roots) -> int:
    """user + nice + system + irq + softirq + steal of /proc/stat's aggregate line, in USER_HZ ticks."""
    fields = [int(v) for v in ((read(roots.proc / "stat") or "cpu").splitlines()[0].split()[1:9])]
    fields += [0] * (8 - len(fields))
    return sum(fields[i] for i in (0, 1, 2, 5, 6, 7))


def _procs(roots: Roots, path: str) -> tuple[int, ...]:
    """The pids of a cgroup and of every cgroup below it."""
    out: list[int] = []
    for base, _, files in os.walk(roots.cgroup / path):
        if "cgroup.procs" in files:
            out += [int(p) for p in (read(Path(base) / "cgroup.procs") or "").split() if p.isdigit()]
    return tuple(out)


def _stat(roots: Roots, pid: int) -> tuple[str, list[int]] | None:
    """(comm, [ppid, utime, stime, cutime, cstime, starttime]) of /proc/<pid>/stat."""
    text = _small(roots.proc / str(pid) / "stat")
    if text is None or ")" not in text:
        return None
    head, _, tail = text.rpartition(")")
    f = tail.split()
    return head.partition("(")[2], [int(f[i]) for i in (1, 11, 12, 13, 14, 19)]


def schedstat(roots: Roots, path: str) -> tuple[tuple[int, int, int], ...]:
    """(tid, run_ns, wait_ns) of every thread of every process in cgroup ``path`` and below: a container's main
    process and the worker processes it started (vLLM's EngineCore and its workers)."""
    out = []
    for pid in _procs(roots, path):
        try:
            tids = os.listdir(roots.proc / str(pid) / "task")
        except OSError:
            continue  # exited since cgroup.procs was read
        for tid in (t for t in tids if t.isdigit()):
            f = (_small(roots.proc / str(pid) / "task" / tid / "schedstat") or "").split()
            if len(f) == 3:
                out.append((int(tid), int(f[0]), int(f[1])))
    return tuple(out)


def daemon_cgroups(roots: Roots, comms: Mapping[int, str]) -> set[str]:
    """Candidate daemon cgroups: those of dockerd/rootlesskit processes, and containerd.service."""
    found = {cgroup_of(read(roots.proc / str(pid) / "cgroup")) for pid, comm in comms.items() if comm in DAEMON_COMMS}
    found |= {unit for unit in DAEMON_UNITS if (roots.cgroup / unit / "cgroup.procs").exists()}
    return found - {""}


def harness_set(pids: Mapping[int, int], root: int) -> tuple[int, ...]:
    """``root`` and its descendants by ppid (``pids``: pid -> ppid), computed from one scan."""
    children: dict[int, list[int]] = {}
    for pid, ppid in pids.items():
        children.setdefault(ppid, []).append(pid)
    out, todo = [], [root]
    while todo:
        pid = todo.pop()
        out.append(pid)
        todo += children.get(pid, [])
    return tuple(sorted(out))


def scan(roots: Roots, stack: Mapping[str, str], root_pid: int) -> tuple[tuple[Pid, ...], tuple[int, ...], set[str]]:
    """Every host pid with its owner (the deepest stack or candidate daemon cgroup it runs in), the harness set,
    and the candidate daemon cgroups."""
    stats: dict[int, tuple[str, list[int]]] = {}
    for entry in os.scandir(roots.proc):
        if entry.name.isdigit() and (stat := _stat(roots, int(entry.name))) is not None:
            stats[int(entry.name)] = stat
    daemons = daemon_cgroups(roots, {pid: s[0] for pid, s in stats.items()})
    owner: dict[int, str] = {}
    for path in sorted(set(stack.values()) | daemons, key=len):  # deeper cgroups overwrite their parents
        owner |= dict.fromkeys(_procs(roots, path), path)
    pids = tuple(Pid(pid, f[0], comm, f[5], f[1], f[2], f[3], f[4], owner.get(pid)) for pid, (comm, f) in stats.items())
    return pids, harness_set({p.pid: p.ppid for p in pids}, root_pid), daemons


def _sample_key(name: str, labels: Mapping[str, str]) -> str:
    if not labels:
        return name
    escaped = {k: v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") for k, v in labels.items()}
    return name + "{" + ",".join(f'{k}="{escaped[k]}"' for k in sorted(escaped)) + "}"


def scrape_one(name: str, url: str, timeout_s: float = 5.0) -> Engine:
    """One engine's /metrics without bucket and `_created` samples; ``error`` set when it did not answer."""
    try:
        with httpx.Client(timeout=timeout_s, trust_env=False) as client:
            response = client.get(url)
        if response.status_code != 200:
            return Engine(name, {}, f"HTTP {response.status_code}")
        samples = {
            _sample_key(s.name, s.labels): float(s.value)
            for family in text_string_to_metric_families(BUCKET_LINE.sub("", response.text))
            for s in family.samples
            if not s.name.endswith("_created")
        }
    except (httpx.HTTPError, ValueError) as error:
        return Engine(name, {}, f"{type(error).__name__}: {error}"[:200])
    return Engine(name, samples)


def scrape(engines: Mapping[str, str]) -> tuple[Engine, ...]:
    """Every engine's /metrics (``engines``: container -> metrics URL), in name order."""
    return tuple(scrape_one(name, url) for name, url in sorted(engines.items()))


def value(engine: Engine | None, names: tuple[str, ...] | str, by: str | None = None) -> dict[str, float] | None:
    """The first of ``names`` the engine exposes, summed per label ``by`` (or in one "" group)."""
    if engine is None or engine.error is not None:
        return None
    for name in (names,) if isinstance(names, str) else names:
        out: dict[str, float] = {}
        for key, v in engine.samples.items():
            series, _, labels = key.partition("{")
            if series == name:
                match = re.search(rf'{by}="((?:[^"\\]|\\.)*)"', labels) if by else None
                group = match.group(1) if match else ""
                out[group] = out.get(group, 0.0) + v
        if out:
            return out
    return None


def total(engine: Engine | None, names: tuple[str, ...] | str) -> float | None:
    found = value(engine, names)
    return None if found is None else sum(found.values())


def read_edge(
    roots: Roots, stack: Mapping[str, str], engines: Callable[[], tuple[Engine, ...]] | None, root_pid: int,
    threads: tuple[str, ...] = (),
) -> Reading:  # fmt: skip
    """One reading: the pid scan with the harness set, then the cgroups and /proc/stat back to back, the
    ``threads`` containers' thread schedstat, then the engines (``stack``: container -> cgroup path; ``engines``
    None: scraped later, after quiet)."""
    mono, wall = time.monotonic(), time.time()
    pids, harness, daemons = scan(roots, stack, root_pid)
    cgroups = [c for name, path in stack.items() if (c := cgroup_reading(roots, path, name, "stack"))]
    cgroups += [
        c for path in sorted(daemons - set(stack.values())) if (c := cgroup_reading(roots, path, path, "daemon"))
    ]
    busy = busy_ticks(roots)
    sched = {name: schedstat(roots, stack[name]) for name in threads if name in stack}
    found = engines() if engines else ()
    return Reading(
        mono, time.monotonic() - mono, wall, os.sysconf("SC_CLK_TCK"), busy, tuple(cgroups), pids, harness, found,
        sched,
    )  # fmt: skip


def compact(r0: Reading, r1: Reading) -> tuple[Reading, Reading]:
    """Both edges with only the pids that used at least PID_FLOOR_CORES, every harness tree pid at either edge
    (never dropped: W1 needs a reaped child's CPU at R0) and every pid a daemon cgroup owns (W1 qualifies it)."""
    before = {(p.pid, p.start_ticks): p for p in r0.pids}
    floor = PID_FLOOR_CORES * max(0.0, r1.mono_s - r0.mono_s) * r0.ticks_per_s
    tree = set(r0.harness) | set(r1.harness)
    daemons = {c.path for c in (*r0.cgroups, *r1.cgroups) if c.role == "daemon"}

    def keep(p: Pid, other: Mapping[tuple[int, int], Pid]) -> bool:
        was = other.get((p.pid, p.start_ticks))
        moved = abs(p.utime + p.stime - (was.utime + was.stime if was else 0))
        return p.pid in tree or p.owner in daemons or (moved > 0 and moved >= floor)

    after = {(p.pid, p.start_ticks): p for p in r1.pids}
    kept1 = {k for k, p in after.items() if keep(p, before)}
    kept0 = {k for k, p in before.items() if p.pid in tree or p.owner in daemons or k in kept1}
    return (
        Reading(**{**r0.__dict__, "pids": tuple(p for k, p in before.items() if k in kept0)}),
        Reading(**{**r1.__dict__, "pids": tuple(p for k, p in after.items() if k in kept1)}),
    )


class Sampler:
    """The session's 1 Hz sampler (series.jsonl.gz): every stack cgroup's usage, every engine's running and
    finished requests, and the host's busy ticks, on a daemon thread."""

    def __init__(self, path: Path, roots: Roots, stack: Mapping[str, str], engines: Mapping[str, str]) -> None:
        self.path, self.roots, self.stack, self.engines = path, roots, dict(stack), dict(engines)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample(self) -> dict[str, object]:
        usage = {n: c.usage_usec for n, p in self.stack.items() if (c := cgroup_reading(self.roots, p, n, "stack"))}
        engines = scrape(self.engines)
        running = {e.name: v for e in engines if (v := total(e, RUNNING)) is not None}
        success = {e.name: v for e in engines if (v := total(e, SUCCESS)) is not None}
        busy = busy_ticks(self.roots)  # the gap table: host CPU and requests between blocks
        return {"mono_s": time.monotonic(), "usage": usage, "running": running, "success": success, "busy": busy}

    def _run(self) -> None:
        with gzip.open(self.path, "at", encoding="utf-8") as out:
            while True:
                began = time.monotonic()
                out.write(json.dumps(to_json(self.sample()), sort_keys=True) + "\n")
                out.flush()
                if self._stop.wait(max(0.0, 1.0 - (time.monotonic() - began))):
                    return

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="maif-bench-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


def load_series(path: Path) -> list[dict[str, object]]:
    """The sampler's lines; a truncated last line (the run was killed) is skipped."""
    out = []
    try:
        with gzip.open(path, "rt", encoding="utf-8") as lines:
            for line in lines:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    break
    except (OSError, EOFError):
        pass
    return out
