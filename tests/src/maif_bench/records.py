# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What a run folder stores: block records, readings, perf totals and metrics, and their JSON form.

A record holds raw facts only. Every delta, check and formula is a pure function over them (checks.py,
formulas.py), so ``python -m maif_bench report`` re-applies a fixed rule to an old run.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

#: Bumped when a stored field changes meaning; report refuses a folder of another version.
FORMAT_VERSION = 1
#: counted: W2 is exact from m.sent/m.expect; product: may move, must be idle at both edges.
Role = Literal["counted", "product"]
#: Block statuses, best first.
STATUSES = ("valid", "unverified", "invalid", "failed")


@dataclass(frozen=True)
class Cgroup:
    """One cgroup v2 directory at a reading; ``role`` is "stack" (a container) or "daemon" (W1 subtracts it)."""

    path: str
    name: str
    role: str
    inode: int
    usage_usec: int
    memory_bytes: int
    numa_anon: tuple[int, ...] = ()
    numa_file: tuple[int, ...] = ()


@dataclass(frozen=True)
class Pid:
    """One /proc/<pid>/stat; ``owner`` is the stack or daemon cgroup path it runs in (None: foreign)."""

    pid: int
    ppid: int
    comm: str
    start_ticks: int
    utime: int
    stime: int
    cutime: int
    cstime: int
    owner: str | None = None

    @property
    def cpu(self) -> int:
        """Its CPU ticks with those of its reaped children."""
        return self.utime + self.stime + self.cutime + self.cstime


@dataclass(frozen=True)
class Engine:
    """One engine's /metrics (buckets dropped); ``error`` when it has none or did not answer."""

    name: str
    samples: dict[str, float]
    error: str | None = None


@dataclass(frozen=True)
class Reading:
    """One snapshot of every cumulative counter, at one block edge."""

    mono_s: float
    read_s: float
    wall: float
    ticks_per_s: int
    busy_ticks: int
    cgroups: tuple[Cgroup, ...]
    pids: tuple[Pid, ...]
    harness: tuple[int, ...]
    engines: tuple[Engine, ...]
    #: The counted engines' threads: container -> (tid, run_ns, wait_ns) of /proc/<pid>/task/<tid>/schedstat (W4).
    threads: dict[str, tuple[tuple[int, int, int], ...]] = dataclasses.field(default_factory=dict)


@dataclass(frozen=True)
class PerfTotals:
    """One perf session's totals: scope (cgroup path or socket) -> event -> [value, running_ns, enabled_ns]."""

    kind: str
    values: dict[str, dict[str, list[float]]]


@dataclass(frozen=True)
class Record:
    """One measured block: a "block" line of records.jsonl."""

    version: int
    seq: int
    name: str
    case: str
    started_wall: float
    t0: float
    t1: float
    acks_s: tuple[float, float]
    quiet_s: tuple[float, float]
    engines: dict[str, Role]
    counts: dict[str, dict[str, Any]]
    busy: list[tuple[float, float]]
    units: float
    unit: str
    perf: str
    data: dict[str, Any]
    error: str | None = None
    quiet: tuple[str | None, str | None] = (None, None)


@dataclass(frozen=True)
class RunFacts:
    """What the checks need of the run (manifest.json "facts"): online CPUs, every measured container's cgroup,
    the engines by role, and which containers answer /metrics."""

    online_cpus: int
    stack: dict[str, str]
    engines: dict[str, str]
    metrics: tuple[str, ...] = ()


@dataclass(frozen=True)
class Metric:
    """One number of the report, with the status of the block(s) it comes from."""

    name: str
    case: str
    block: str
    subject: str
    value: float | None
    unit: str
    status: str
    why: str | None = None


def worst(statuses: Iterable[str]) -> str:
    """The worst of ``statuses`` ("valid" for none)."""
    return max(statuses, key=STATUSES.index, default="valid")


def to_json(obj: Any) -> Any:
    """A record tree as JSON-ready values (tuples as lists)."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_json(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): to_json(v) for k, v in obj.items()}
    return obj


def reading_from(d: dict[str, Any]) -> Reading:
    return Reading(
        **{k: d[k] for k in ("mono_s", "read_s", "wall", "ticks_per_s", "busy_ticks", "harness")},
        cgroups=tuple(Cgroup(**c) for c in d["cgroups"]),
        pids=tuple(Pid(**p) for p in d["pids"]),
        engines=tuple(Engine(**e) for e in d["engines"]),
        threads={k: tuple(tuple(t) for t in v) for k, v in d.get("threads", {}).items()},
    )


def record_from(d: dict[str, Any]) -> Record:
    if d.get("version") != FORMAT_VERSION:
        raise ValueError(f"record format {d.get('version')!r}, this maif_bench reads {FORMAT_VERSION}")
    fields = {f.name for f in dataclasses.fields(Record)}
    return Record(**{k: v for k, v in d.items() if k in fields})


def perf_from(d: dict[str, Any] | None) -> dict[str, PerfTotals]:
    return {k: PerfTotals(**v) for k, v in (d or {}).items()}
