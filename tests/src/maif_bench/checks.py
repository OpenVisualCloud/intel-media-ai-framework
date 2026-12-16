# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A block's validity from its record and its two readings (pure; report re-runs it on old runs).

W1: another workload ran on the host. W2: an engine got requests the bench did not send. W4: the measured
(counted) engine's threads waited for a CPU, so another process runs on its CPUs. Restart: a stack container's
cgroup was recreated. Curate: another job's call inside the block, or a call log that misses units.
Rules and bounds are #14's judge.py ``_w1 _w2 _w4 _reason_items _w2_turn _curate _ask``.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from maif_bench.quality import turn_failure
from maif_bench.readings import RUNNING, WAITING, total, value
from maif_bench.records import Engine, Reading, Record, Role, RunFacts
from maif_bench.stack import names

W1_FLOOR_CORES = 2.0
W1_SHARE = 0.02
W1_TOP = 3
#: W4: Σ Δwait / Σ Δrun of the measured engine's busy threads (W4_BUSY_SHARE). On a 2-socket Xeon Gold 6430L, over
#: llm.decode (32 engine CPUs), embed and rerank (8 each): A/A 0.0002-0.0015 in 15 blocks; a foreign task at 40 % on
#: one engine CPU 0.012-0.038, on two 0.025-0.077. One foreign task on one of N busy engine CPUs reads about
#: 1 / (2N - 1), so an engine of 64 CPUs or more would come near the bound.
W4_BOUND = 0.005
#: W4 judges a block only when the engine's threads ran at least this long in it (1 core-second; a quiet LLM block
#: reads about 0.001 over 18 s of 64 busy threads, so the floor costs it nothing and a light block gets no verdict).
W4_FLOOR_NS = 10**9
#: W4 counts only the threads that ran at least this share of the engine's Σ Δrun in the block. A thread that barely
#: ran but often woke up waits behind the engine's own threads, not behind another process: vLLM starts 13
#: gloo_tcp_loop threads after its worker has bound itself to its first CPU, so they share that CPU with a busy
#: compute thread and wait about 80 ms per block for 10 ms of run. Spread over an LLM block that is nothing; over a
#: 1 s embedding block it read 0.016. Name-free: whatever the engine, its idle threads are dropped.
W4_BUSY_SHARE = 0.01
#: The processes a daemon cgroup may hold for W1 to subtract it (comm is cut at 15 characters).
DAEMON_OK = re.compile(r"^(dockerd|rootlesskit.*|containerd.*|slirp4netns|pasta|docker-proxy)$")


@dataclass(frozen=True)
class W1:
    foreign: float | None
    harness_cores: float
    daemon_cores: float
    top: tuple[str, ...]
    bad: str | None


@dataclass(frozen=True)
class Validity:
    status: str  # records.STATUSES
    reasons: tuple[str, ...]
    w1: W1 | None = None


def w1_bound(online: int) -> float:
    return max(W1_FLOOR_CORES, W1_SHARE * online)


def _usage(r: Reading) -> dict[str, int]:
    return {c.path: c.usage_usec for c in r.cgroups}


def _under(path: str | None, tops: set[str]) -> bool:
    return path is not None and any(path == t or path.startswith(t + "/") for t in tops)


def _qualifying(r0: Reading, r1: Reading) -> set[str]:
    """Daemon cgroups whose whole subtree is daemons or stack containers, and not the harness's."""
    harness = set(r0.harness) | set(r1.harness)
    out = set()
    for path in {c.path for c in r0.cgroups if c.role == "daemon"} & {c.path for c in r1.cgroups if c.role == "daemon"}:
        members = [p for r in (r0, r1) for p in r.pids if p.owner == path]
        kit = {p.pid for p in members if p.comm.startswith("rootlesskit")}
        # rootlesskit re-executes itself, so its child (the parent of dockerd) has the comm "exe"
        ok = all(DAEMON_OK.match(p.comm) or (p.comm == "exe" and p.ppid in kit) for p in members)
        if ok and not any(p.pid in harness for p in members):
            out.add(path)
    return out


def w1(record: Record, r0: Reading, r1: Reading, facts: RunFacts) -> W1:
    """Foreign cores = Δbusy - Δ(top-most stack and qualifying daemon cgroups) - Δharness, over the span."""
    span, tps = r1.mono_s - r0.mono_s, r0.ticks_per_s
    u0, u1 = _usage(r0), _usage(r1)
    daemons = _qualifying(r0, r1)
    s = {p for p in set(facts.stack.values()) | daemons if p in u0 and p in u1}
    tops = {p for p in s if not any(p.startswith(q + "/") for q in s)}  # the top-most, each counted once
    stack_s = sum(u1[p] - u0[p] for p in tops) / 1e6
    nested = sum(u1[p] - u0[p] for p in s - daemons if _under(p, daemons)) / 1e6
    before = {(p.pid, p.start_ticks): p for p in r0.pids}
    after = {(p.pid, p.start_ticks) for p in r1.pids}
    h0, h1 = set(r0.harness), set(r1.harness)
    harness = sum(p.cpu - (b.cpu if (b := before.get((p.pid, p.start_ticks))) else 0)
                  for p in r1.pids if p.pid in h1 and not _under(p.owner, tops))  # fmt: skip
    harness -= sum(p.cpu for k, p in before.items() if p.pid in h0 and k not in after and not _under(p.owner, tops))
    by_name: dict[str, float] = defaultdict(float)
    for p in (p for p in r1.pids if p.pid not in h1 and not _under(p.owner, tops)):
        b = before.get((p.pid, p.start_ticks))
        by_name[p.comm] += (p.utime + p.stime - (b.utime + b.stime if b else 0)) / tps / span if span > 0 else 0.0
    top = tuple(f"{n}: {c:.2f} cores" for n, c in sorted(by_name.items(), key=lambda kv: -kv[1]) if c > 0.01)[:W1_TOP]
    daemon_cores = (sum(u1[p] - u0[p] for p in daemons & tops) / 1e6 - nested) / span if span > 0 else 0.0
    if span <= 0:
        return W1(None, 0.0, 0.0, (), "no reading span")
    foreign = ((r1.busy_ticks - r0.busy_ticks) / tps - stack_s - harness / tps) / span
    inside = max(r0.mono_s + r0.read_s - record.t0, record.t1 - r1.mono_s)
    bound = w1_bound(facts.online_cpus)
    bad = (
        f"a reading lies {inside * 1e3:.0f} ms inside the block" if inside > 0
        else f"foreign load {foreign:.2f} cores, bound {bound:.2f} ({', '.join(top) or 'no foreign pid'})"
        if foreign > bound else None
    )  # fmt: skip
    return W1(foreign, harness / tps / span, max(0.0, daemon_cores), top, bad)


def _moved(a: Engine, b: Engine, key: str, by: str | None = None) -> dict[str, float] | None:
    """Δ of a counter per label; a label or series that first appears at R1 started at 0."""
    v0, v1 = value(a, names(key), by) or {}, value(b, names(key), by)
    return None if v1 is None else {k: v - v0.get(k, 0.0) for k, v in v1.items()}


def _reason_items(engine: str, moved: dict[str, float], client: Mapping[str, Any]) -> list[str]:
    by: dict[str, float] = {str(k): float(v) for k, v in (client.get("by_reason") or {}).items()}
    expect = by or {"": float(client.get("requests", 0))}
    got = moved if by else {"": sum(moved.values())}
    reasons = sorted(set(expect) | {k for k, v in got.items() if abs(v) > 0.5})
    return [f"{engine}: {got.get(r, 0.0):g} {r or 'all'} requests, the client sent {expect.get(r, 0)}"
            for r in reasons if abs(got.get(r, 0.0) - float(expect.get(r, 0))) > 0.5]  # fmt: skip


def w2(record: Record, r0: Reading, r1: Reading, facts: RunFacts) -> tuple[list[str], list[str]]:
    """(why invalid, why unverified): quiet at both edges, counted engines exact, other engines unmoved."""
    bad = [f"quiet at the {edge} gave up: {why}" for edge, why in zip(("start", "end"), record.quiet) if why]
    blind: list[str] = []
    e0, e1 = {e.name: e for e in r0.engines}, {e.name: e for e in r1.engines}
    role_of = {c: r for r, c in facts.engines.items()}
    for name in sorted(set(facts.metrics) | set(e0) | set(e1)):
        role = role_of.get(name, name)
        declared, a, b = record.engines.get(role), e0.get(name), e1.get(name)
        if a is None or b is None or a.error or b.error:
            blind += [f"{role}: no /metrics at an edge"] if declared else []
            continue
        bad += [f"{name}: busy at the {edge}" for edge, e in (("start", a), ("end", b))
                if (total(e, RUNNING) or 0) + (total(e, WAITING) or 0) > 0]  # fmt: skip
        moved = _moved(a, b, "requests-success", "finished_reason") or {}
        if declared == "product":
            continue
        if declared == "counted":
            client = record.counts.get(role)
            if not client:
                bad.append(f"{role}: a counted engine with no declared count")
                continue
            bad += _reason_items(name, moved, client)
            for key, field in (("prompt-tokens", "prompt_tokens"), ("generation-tokens", "generation_tokens")):
                if sent := client.get(field):
                    seen = _moved(a, b, key)
                    if seen is None:
                        blind.append(f"{name}: no {key} counter")
                    elif abs(sum(seen.values()) - sent) > 0.5:
                        bad.append(f"{name}: {key} {sum(seen.values()):g}, the client counted {sent}")
        elif sum(moved.values()) > 0.5:
            bad.append(f"{name}: {sum(moved.values()):g} requests from another client")
    return bad, blind


def counted(engines: Mapping[str, Role], facts: RunFacts) -> tuple[str, ...]:
    """The containers of a block's counted engines (the measured ones; product engines are not W4's)."""
    return tuple(sorted(c for role, kind in engines.items() if kind == "counted" and (c := facts.engines.get(role))))


def _run_wait(r0: Reading, r1: Reading, container: str) -> tuple[int, int] | None:
    """(Σ Δrun_ns, Σ Δwait_ns) of the container's busy threads present at both edges: those that ran at least
    W4_BUSY_SHARE of the threads' Σ Δrun. None when there are none, or a counter went backwards (a reused thread id:
    invalid data, not a value)."""
    before = {t[0]: t for t in r0.threads.get(container, ())}
    deltas = []
    for tid, run_ns, wait_ns in r1.threads.get(container, ()):
        if (b := before.get(tid)) is not None:
            if run_ns < b[1] or wait_ns < b[2]:
                return None
            deltas.append((run_ns - b[1], wait_ns - b[2]))
    least = W4_BUSY_SHARE * sum(run for run, _ in deltas)
    busy = [(run, wait) for run, wait in deltas if run >= least]
    run, wait = sum(run for run, _ in busy), sum(wait for _, wait in busy)
    return (run, wait) if run > 0 else None


def cpu_wait(r0: Reading, r1: Reading, container: str) -> float | None:
    """Σ Δwait_ns / Σ Δrun_ns over the container's busy threads present at both edges; None when it has none."""
    found = _run_wait(r0, r1, container)
    return found[1] / found[0] if found else None


def w4(record: Record, r0: Reading, r1: Reading, facts: RunFacts) -> list[str]:
    """A counted engine whose threads waited for a CPU above W4_BOUND of their run time. Absent: no verdict, also
    when the threads ran less than W4_FLOOR_NS in the block (the ratio is noise on so little)."""
    found = ((c, _run_wait(r0, r1, c)) for c in counted(record.engines, facts))
    return [
        f"{c}'s threads waited for a CPU {wait / run:.4f} of their run time, bound {W4_BOUND}: another process "
        "waits on, or runs on, the engine's CPUs; stop it or move it off them, then run again"
        for c, rw in found
        if rw is not None and (run := rw[0]) >= W4_FLOOR_NS and (wait := rw[1]) / run > W4_BOUND
    ]


def restarts(r0: Reading, r1: Reading, facts: RunFacts) -> list[str]:
    c0, c1 = {c.name: c for c in r0.cgroups}, {c.name: c for c in r1.cgroups}
    return [
        f"container restarted: {n}"
        for n in sorted(facts.stack)
        if (n in c0) != (n in c1) or (n in c0 and c0[n].inode != c1[n].inode)
    ]


def curate_problems(record: Record) -> list[str]:
    """Another job's call inside [t0, t1] (a foreign curation), or the job's units not all in the call log."""
    job, calls = record.data.get("job") or {}, record.data.get("calls") or []
    own = [c for c in calls if c.get("job") == job.get("job_id")]
    foreign = sorted({str(c.get("job")) for c in calls if c.get("job") != job.get("job_id")
                      and c["start_s"] < record.t1 and c["end_s"] > record.t0})  # fmt: skip
    out = [f"another curation job's calls inside the block: {', '.join(foreign)}"] if foreign else []
    for key, progress in sorted((job.get("progress") or {}).items()):
        units = {c.get("unit") for c in own if str(c.get("unit") or "").startswith(f"{key}:")}
        if len(units) < int(progress.get("done", 0)):
            out.append(f"call log incomplete: {len(units)} of {progress['done']} {key} units logged (log rotation?)")
    return out


def _work_failures(record: Record) -> list[str]:
    """#14's curate and ask failures: the work was not done, so it has no number."""
    data = record.data
    if record.case == "curate" and (job := data.get("job")):
        sent, returned = data.get("captions_sent", -1), data.get("captions_returned", -1)
        return (
            ([f"{job.get('error_count')} tool error(s)"] if job.get("error_count") else [])
            + ([f"{returned} of {sent} captions returned"] if sent >= 0 and returned != sent else [])
            + (["no moment indexed"] if not (job.get("counts") or {}).get("indexed") else [])
        )
    if record.case == "ask":
        why = turn_failure(data.get("answer"))
        return [f"{(data.get('answer') or {}).get('question', record.name)}: {why}"] if why else []
    return []


def validate(record: Record, r0: Reading, r1: Reading, facts: RunFacts) -> Validity:
    """failed (raised, m.fail, a restart, perf lost, the work not done), else invalid (W1, W2, W4, curate), else
    unverified (a declared engine without /metrics), else valid."""
    failed = [record.error] if record.error else []
    failed += [f"perf {record.perf}"] if record.perf.startswith("lost") else []
    failed += restarts(r0, r1, facts) + _work_failures(record)
    found = w1(record, r0, r1, facts)
    invalid = [f"W1: {found.bad}"] if found.bad else []
    bad, blind = w2(record, r0, r1, facts)
    invalid += [f"W2: {b}" for b in bad] + [f"W4: {b}" for b in w4(record, r0, r1, facts)]
    invalid += curate_problems(record) if record.case == "curate" else []
    status = "failed" if failed else "invalid" if invalid else "unverified" if blind else "valid"
    return Validity(status, tuple(failed + invalid + [f"W2 unverified: {b}" for b in blind]), found)


def assert_valid(*records: Record | None) -> None:
    """AssertionError naming each block that is not valid or unverified, and why (``Record.data["validity"]``)."""
    if any(r is None for r in records):
        raise AssertionError("a block was not recorded")
    bad = [f"{r.name}: {v['status']}: {'; '.join(v['reasons'])}" for r in records if r is not None
           if (v := r.data.get("validity") or {"status": "failed", "reasons": ["not measured"]})["status"]
           in ("failed", "invalid")]  # fmt: skip
    if bad:
        raise AssertionError("\n".join(bad))
