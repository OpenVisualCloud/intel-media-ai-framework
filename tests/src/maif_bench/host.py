# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The host, from sysfs and procfs (#14 host.py): topology, IMC PMUs and events, CPU and kernel facts, and the
checks that the harness sees the host it measures (cgroup v2, the containers' pids in this /proc).

Nothing needs root. A counter the host lacks makes only its metric absent.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Roots:
    """Where /sys and /proc are; a synthetic tree in the self-tests."""

    sys: Path = Path("/sys")
    proc: Path = Path("/proc")

    @property
    def cgroup(self) -> Path:
        return self.sys / "fs" / "cgroup"


#: The IMC name sets, preferred first; one is used, never both (perf would count twice).
IMC_SETS = (
    ("cas_count_read_sch0", "cas_count_read_sch1", "cas_count_write_sch0", "cas_count_write_sch1"),
    ("cas_count_read", "cas_count_write"),
)


@dataclass(frozen=True)
class NumaNode:
    node: int
    socket: int
    cpus: tuple[int, ...]
    mem_bytes: int


@dataclass(frozen=True)
class HostFacts:
    """The host facts of the manifest and of the formulas (sockets, nodes, sibling sets)."""

    vendor: str
    model_name: str
    microcode: str
    kernel: str
    sockets: int
    online_cpus: tuple[int, ...]
    siblings: tuple[tuple[int, ...], ...]
    nodes: tuple[NumaNode, ...]
    imc_instances: dict[str, int]
    imc_events: tuple[str, ...]
    governor: str
    turbo: bool | None
    thp: str
    numa_balancing: int
    perf_event_paranoid: int
    absences: tuple[str, ...] = field(default=())
    tsc_hz: float | None = None  # cpu0's base frequency: ref-cycles / TSC is CPU time (the perf coverage mark)

    def as_json(self) -> dict[str, Any]:
        return asdict(self)


def parse_cpulist(text: str) -> tuple[int, ...]:
    """A Linux cpulist (``0-3,8``) as a sorted tuple; "" is empty."""
    cpus: set[int] = set()
    for part in text.strip().split(","):
        if part:
            lo, _, hi = part.partition("-")
            cpus.update(range(int(lo), int(hi or lo) + 1))
    return tuple(sorted(cpus))


def read(path: Path) -> str | None:
    """A sysfs or procfs file's text, stripped; None when it is missing or unreadable."""
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _int(path: Path, default: int) -> int:
    try:
        return int(read(path) or default)
    except ValueError:
        return default


def _numbered(directory: Path, prefix: str) -> list[tuple[int, Path]]:
    if not directory.is_dir():
        return []
    return sorted((int(m.group(1)), p) for p in directory.iterdir() if (m := re.fullmatch(rf"{prefix}(\d+)", p.name)))


def online_cpus(roots: Roots) -> tuple[int, ...]:
    return parse_cpulist(read(roots.sys / "devices/system/cpu/online") or "")


def package_of(roots: Roots, cpu: int) -> int:
    return _int(roots.sys / f"devices/system/cpu/cpu{cpu}/topology/physical_package_id", 0)


def topology(roots: Roots) -> tuple[tuple[NumaNode, ...], int, tuple[tuple[int, ...], ...]]:
    """(nodes with CPUs or memory, sockets, distinct SMT sibling sets)."""
    online = online_cpus(roots)
    sockets = sorted({package_of(roots, cpu) for cpu in online}) or [0]
    nodes = []
    for number, path in _numbered(roots.sys / "devices/system/node", "node"):
        cpus = tuple(c for c in parse_cpulist(read(path / "cpulist") or "") if c in online)
        match = re.search(r"MemTotal:\s+(\d+)\s*kB", read(path / "meminfo") or "")
        socket = package_of(roots, cpus[0]) if cpus else -1
        nodes.append(NumaNode(number, socket, cpus, int(match.group(1)) * 1024 if match else 0))
    siblings = {
        parse_cpulist(read(roots.sys / f"devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") or str(cpu))
        for cpu in online
    }
    return tuple(nodes), len(sockets), tuple(sorted(siblings))


def imc_instances(roots: Roots) -> dict[str, int]:
    """Socket ("S0") -> the uncore_imc PMUs perf sums into its --per-socket totals."""
    out: dict[str, int] = {}
    for _, pmu in _numbered(roots.sys / "bus/event_source/devices", "uncore_imc_"):
        for cpu in parse_cpulist(read(pmu / "cpumask") or ""):
            socket = f"S{package_of(roots, cpu)}"
            out[socket] = out.get(socket, 0) + 1
    return out


def imc_events(roots: Roots) -> tuple[str, ...]:
    """The one IMC name set every PMU has (IMC_SETS, preferred first); () when neither."""
    pmus = [p for _, p in _numbered(roots.sys / "bus/event_source/devices", "uncore_imc_")]
    have = [{e.name for e in (p / "events").glob("cas_count_*")} for p in pmus]
    return next((names for names in IMC_SETS if have and all(set(names) <= h for h in have)), ())


def _cpuinfo(roots: Roots) -> dict[str, str]:
    first = (read(roots.proc / "cpuinfo") or "").split("\n\n", 1)[0]
    return {k.strip(): v.strip() for k, _, v in (line.partition(":") for line in first.splitlines())}


def _bracketed(text: str | None) -> str:
    match = re.search(r"\[(\w+)\]", text or "")
    return match.group(1) if match else (text or "")


def _turbo(roots: Roots) -> bool | None:
    no_turbo = read(roots.sys / "devices/system/cpu/intel_pstate/no_turbo")
    if no_turbo is not None:
        return no_turbo == "0"
    boost = read(roots.sys / "devices/system/cpu/cpufreq/boost")
    return None if boost is None else boost == "1"


def hidden_pids(mounts: str) -> bool:
    """True when /proc is mounted with hidepid (other users' pids are invisible)."""
    return any(f.split()[1:2] == ["/proc"] and "hidepid=" in f and "hidepid=0" not in f for f in mounts.splitlines())


def read_host(roots: Roots) -> HostFacts:
    """Every host fact, read now; ``absences`` names what the formulas will miss."""
    nodes, sockets, siblings = topology(roots)
    online = online_cpus(roots)
    cpu0 = roots.sys / f"devices/system/cpu/cpu{online[0] if online else 0}/cpufreq"
    info, events = _cpuinfo(roots), imc_events(roots)
    absences = [] if events else ["DRAM: this CPU and kernel expose no uncore_imc CAS events"]
    if hidden_pids(read(roots.proc / "mounts") or ""):
        absences.append("pids: /proc is mounted with hidepid; NUMA placement falls back to the cpuset")
    return HostFacts(
        vendor=info.get("vendor_id", ""),
        model_name=info.get("model name", ""),
        microcode=info.get("microcode", ""),
        kernel=read(roots.proc / "sys/kernel/osrelease") or "",
        sockets=sockets,
        online_cpus=online,
        siblings=siblings,
        nodes=nodes,
        imc_instances=imc_instances(roots),
        imc_events=events,
        governor=read(cpu0 / "scaling_governor") or "",
        turbo=_turbo(roots),
        thp=_bracketed(read(roots.sys / "kernel/mm/transparent_hugepage/enabled")),
        numa_balancing=_int(roots.proc / "sys/kernel/numa_balancing", 0),
        perf_event_paranoid=_int(roots.proc / "sys/kernel/perf_event_paranoid", 2),
        absences=tuple(absences),
        tsc_hz=_int(cpu0 / "base_frequency", 0) * 1000.0 or None,
    )


def cgroup_of(text: str | None) -> str:
    """The cgroup v2 path below the root from a /proc/<pid>/cgroup text ("" when there is none)."""
    return next((line[3:].strip("/") for line in (text or "").splitlines() if line.startswith("0::")), "")


def host_view(roots: Roots, containers: Mapping[str, tuple[int, str]], fstype: str) -> str | None:
    """Why this process cannot measure the host, or None (#14's sentinel, adapted to the host): ``fstype`` of
    /sys/fs/cgroup must be cgroup2fs, and every container's Docker pid (name -> (pid, id)) must be in this /proc
    with a cgroup that names its container id."""
    if fstype != "cgroup2fs":
        return f"/sys/fs/cgroup is {fstype or 'missing'}, not cgroup2fs: the bench reads cgroup v2 only"
    for name, (pid, container_id) in sorted(containers.items()):
        text = read(roots.proc / str(pid) / "cgroup")
        if text is None:
            return f"{name}'s pid {pid} is not in {roots.proc}: this is not the host's pid namespace"
        if container_id[:12] not in cgroup_of(text):
            return f"{name}'s cgroup {cgroup_of(text)!r} does not name its container id: a private cgroup namespace"
    return None


def cgroup_fstype(mounts: str, where: str = "/sys/fs/cgroup") -> str:
    """The filesystem type mounted at ``where`` (cgroup2 reads as cgroup2fs), from /proc/mounts."""
    for line in mounts.splitlines():
        parts = line.split()
        if len(parts) > 2 and parts[1] == where:
            return "cgroup2fs" if parts[2] == "cgroup2" else parts[2]
    return ""


def harness_cpus(allowed: Iterable[int], siblings: tuple[tuple[int, ...], ...], taken: set[int]) -> tuple[int, ...]:
    """The ``allowed`` CPUs minus the engines' narrowed CPUs and their SMT siblings (#14 harness_cpus)."""
    taken = taken | {cpu for group in siblings if taken.intersection(group) for cpu in group}
    return tuple(sorted(cpu for cpu in allowed if cpu not in taken))


def pin_all_tasks(cpus: tuple[int, ...], proc: Path = Path("/proc/self/task")) -> tuple[int, int]:
    """Pin every thread of this process to ``cpus`` (children inherit); (pinned, refused)."""
    pinned = refused = 0
    for task in proc.iterdir():
        try:
            os.sched_setaffinity(int(task.name), cpus)
            pinned += 1
        except (OSError, ValueError):
            refused += 1
    return pinned, refused


def pin_harness(
    facts: HostFacts, taken: set[int], proc: Path = Path("/proc/self/task")
) -> tuple[tuple[int, ...], str | None]:
    """Keep the harness off the engines' CPUs (``taken``) and their SMT siblings, inside the CPUs this process may
    already use (taskset, a cpuset): never wider. Returns (the affinity in force afterwards, why not pinned)."""
    allowed = os.sched_getaffinity(0)
    why = None
    if taken and (cpus := harness_cpus(allowed, facts.siblings, taken)):
        pinned, refused = pin_all_tasks(cpus, proc)
        if refused:
            why = f"not pinned: sched_setaffinity refused for {refused} of {pinned + refused} tasks (cpuset?)"
    elif taken:
        why = "not pinned: no CPU of this process's affinity is left outside the engines and their siblings"
    return tuple(sorted(os.sched_getaffinity(0))), why
