# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Every number of the report, computed from a run folder alone (#14 metrics.py and results.py definitions).

``load(run_dir)`` reads the folder and re-runs checks.validate on every block (so a rule fix re-applies to old
runs); ``metrics(run)`` returns the catalogue's metrics, each with the status of the block(s) it comes from.
"""

from __future__ import annotations

import gzip
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from maif_bench import checks, quality
from maif_bench.readings import load_series, total
from maif_bench.records import (
    Engine,
    Metric,
    PerfTotals,
    Reading,
    Record,
    RunFacts,
    perf_from,
    reading_from,
    record_from,
    worst,
)
from maif_bench.stack import names

MISS_EVENTS = ("cache-misses", "LLC-load-misses")
NO_CALL_LOG = "no call log"
#: family: metric unit, ... (#14's catalogue; each formula's definition is in its docstring and in CONSENSUS §4).
_CATALOGUE = """
Headline: e1_fully_searchable s, e1_first_searchable s, e1_core_s_per_video_s core-s/video-s, e2_answer_time s
Time E1: e1_stage_time s
Time E2: e2_turn_time s
Engines: llm_ttft s, llm_tpot s/token, llm_prefill_tps tokens/s, llm_decode_tps tokens/s, llm_ttft_engine s,
  llm_tpot_engine s/token, llm_check %, vision_s_per_image s/image (not the checklist block), asr_audio_s_per_s
  audio-s/s, asr_wer %, engine_p50 s, search_s s
Cores: cores_used cores, cores_working cores, memory_gib GiB, cpu_wait fraction
DRAM: dram_gbps GB/s, dram_bytes_per_unit B/unit, cross_socket_gbps GB/s
Cache: llc_misses_per_unit misses/unit, mpki MPKI
Validity: foreign_cores cores, harness_cores cores, daemon_cores cores
Context: numa_local_share fraction, cache_hits hits, index_from_another_run flag
"""
CATALOGUE: dict[str, tuple[str, str]] = {
    pair.split()[0]: (pair.split()[1], family)
    for family, _, rest in (e.partition(": ") for e in _CATALOGUE.replace("\n  ", " ").strip().splitlines())
    for pair in rest.split(", ")
}


@dataclass
class Loaded:  # pylint: disable=too-many-instance-attributes
    dir: Path
    manifest: dict[str, Any]
    facts: RunFacts
    records: list[Record]
    saved: dict[str, Any]
    edges: dict[int, tuple[Reading, Reading, dict[str, PerfTotals]]]
    series: list[dict[str, Any]]
    validity: dict[int, checks.Validity] = field(default_factory=dict)

    def status(self, seq: int) -> str:
        return self.validity[seq].status if seq in self.validity else "failed"


def load(run_dir: Path) -> Loaded:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    f = manifest["facts"]
    facts = RunFacts(f["online_cpus"], f["stack"], f["engines"], tuple(f["metrics"]))
    lines = [json.loads(x) for x in (run_dir / "records.jsonl").read_text(encoding="utf-8").splitlines() if x]
    records = [record_from({k: v for k, v in x.items() if k != "kind"}) for x in lines if x["kind"] == "block"]
    edges = {}
    with gzip.open(run_dir / "readings.jsonl.gz", "rt", encoding="utf-8") as stored:
        for line in stored:
            d = json.loads(line)
            edges[d["seq"]] = (reading_from(d["r0"]), reading_from(d["r1"]), perf_from(d["perf"]))
    run = Loaded(run_dir, manifest, facts, records, {x["name"]: x["data"] for x in lines if x["kind"] == "data"},
                 edges, load_series(run_dir / "series.jsonl.gz"))  # fmt: skip
    run.validity = {
        r.seq: checks.validate(r, edges[r.seq][0], edges[r.seq][1], facts) for r in records if r.seq in edges
    }
    return run


def p50(values: Sequence[float]) -> float | None:
    return statistics.median(values) if values else None


def cpu_s(r0: Reading, r1: Reading) -> dict[str, float]:
    """Δusage in CPU seconds per stack container present at both edges (a missing cgroup is absent, never 0)."""
    before = {c.name: c for c in r0.cgroups if c.role == "stack"}
    return {c.name: (c.usage_usec - before[c.name].usage_usec) / 1e6 for c in r1.cgroups
            if c.role == "stack" and c.name in before}  # fmt: skip


def _engine(r: Reading, name: str | None) -> Engine | None:
    return next((e for e in r.engines if e.name == name), None)


def delta(r0: Reading, r1: Reading, engine: str | None, key: str) -> float | None:
    a, b = total(_engine(r0, engine), names(key)), total(_engine(r1, engine), names(key))
    return None if b is None else b - (a or 0.0)


class _Out:
    def __init__(self, run: Loaded) -> None:
        self.run, self.items = run, list[Metric]()

    def add(  # pylint: disable=too-many-arguments
        self, name: str, record: Record | None, subject: str, value: float | None, why: str = "no data",
        *, case: str = "", status: str | None = None, note: str | None = None,
    ) -> None:  # fmt: skip
        value = value if value is None or math.isfinite(value) else None
        status = status or (self.run.status(record.seq) if record else "valid")
        case, block = case or (record.case if record else ""), record.name if record else ""
        self.items.append(
            Metric(name, case, block, subject, value, CATALOGUE[name][0], status, why if value is None else note)
        )


def _curate(out: _Out, record: Record, r0: Reading, r1: Reading) -> None:
    data, job = record.data, record.data.get("job") or {}
    submitted, finished = job.get("submitted_wall"), (job.get("times") or {}).get("finished_at")
    out.add("e1_fully_searchable", record, "", finished - submitted if finished and submitted else None,
            "the job did not finish")  # fmt: skip
    calls = [c for c in data.get("calls") or [] if c.get("job") == job.get("job_id")]
    wm = data.get("wall_minus_mono", 0.0)
    index = [c["end_s"] + wm for c in calls if c.get("stage") == "index" and c.get("status") == "ok"]
    first = min(index) - submitted if index and submitted else None
    out.add("e1_first_searchable", record, "", first, "no ok index call" if calls else NO_CALL_LOG)
    video = record.units if record.unit == "video-s" and record.units > 0 else float(data.get("asked") or 0)
    stack = cpu_s(r0, r1)
    out.add("e1_core_s_per_video_s", record, "", sum(stack.values()) / video if video and stack else None)
    idle = next((r for r in out.run.records if r.case == "idle" and r.seq in out.run.edges), None)
    if idle is not None and video:
        i0, i1 = out.run.edges[idle.seq][:2]
        rate = sum(cpu_s(i0, i1).values()) / (i1.mono_s - i0.mono_s)
        out.add("e1_core_s_per_video_s", record, "idle", rate * (r1.mono_s - r0.mono_s) / video,
                status=worst((out.run.status(idle.seq), out.run.status(record.seq))))  # fmt: skip
    if not (submitted and finished and calls):
        out.add("e1_stage_time", record, "", None, "no finished job" if calls else NO_CALL_LOG)
        return
    lo, hi = submitted, finished
    spans = [(c.get("stage") or "", c["start_s"] + wm, c["end_s"] + wm) for c in calls]
    cuts = sorted({lo, hi} | {min(max(t, lo), hi) for _, a, b in spans for t in (a, b)})
    parts = dict.fromkeys([*sorted({s for s, _, _ in spans}), "overlap", "gap"], 0.0)
    for a, b in zip(cuts, cuts[1:]):
        busy = {s for s, x, y in spans if x <= a and y >= b}
        parts[busy.pop() if len(busy) == 1 else "overlap" if busy else "gap"] += b - a
    for part, seconds in parts.items():
        out.add("e1_stage_time", record, part, seconds)


def llm_engine(r0: Reading, r1: Reading) -> str | None:
    """The engine that generated the most tokens in a block (#14 llm_engine)."""
    moved = [(delta(r0, r1, e.name, "generation-tokens") or 0.0, e.name) for e in r1.engines]
    best = max(moved, default=(0.0, None))
    return best[1] if best[0] > 0 else None


def _ask(out: _Out, records: list[Record]) -> None:
    scored = []
    for record in records:
        r0, r1, _ = out.run.edges[record.seq]
        answer = record.data.get("answer") or {}
        if "sent_s" not in answer:
            continue
        turn = answer["last_byte_s"] - answer["sent_s"]
        scored.append((turn, record))
        out.add("e2_answer_time", record, answer["question"], turn)
        engine = llm_engine(r0, r1)
        parts: dict[str, float | None] = {p: delta(r0, r1, engine, k) if engine else None for p, k in
                                          (("llm_queue", "queue-time"), ("llm_prefill", "prefill-time"),
                                           ("llm_decode", "decode-time"))}  # fmt: skip
        for span in (s for s in record.data.get("spans") or [] if s["kind"] == "tool"):
            parts[f"tool:{span['name']}"] = (
                (parts.get(f"tool:{span['name']}") or 0.0) + span["end_wall"] - span["start_wall"]
            )
        known = [v for v in parts.values() if v is not None]
        parts["rest"] = turn - sum(known) if len(known) == len(parts) else None
        for part, seconds in parts.items():
            out.add("e2_turn_time", record, f"{answer['question']}:{part}", seconds, "no LLM counters in the turn")
    if scored:
        failed = [r.name for _, r in scored if out.run.status(r.seq) == "failed"]
        times = [t for t, _ in scored]
        value = None if failed or min(times) <= 0 else math.exp(statistics.fmean(map(math.log, times)))
        out.add("e2_answer_time", None, "", value, f"turn(s) failed: {', '.join(failed)}", case="ask",
                status=worst(out.run.status(r.seq) for _, r in scored))  # fmt: skip


def _ratio(r0: Reading, r1: Reading, engine: str, num: str, den: str) -> float | None:
    a, b = delta(r0, r1, engine, num), delta(r0, r1, engine, den)
    return a / b if a is not None and b else None


def _engines(out: _Out, record: Record, r0: Reading, r1: Reading) -> None:
    role = next(iter(record.engines), record.case)
    subject = out.run.facts.engines.get(role, role)
    reqs = [r for r in record.data.get("requests") or [] if r.get("ok")]
    dt, work = record.t1 - record.t0, record.units
    if record.case == "llm":
        ttft = [r["first_byte_s"] - r["sent_s"] for r in reqs if r.get("first_byte_s") is not None]
        tpot = [(r["last_byte_s"] - r["first_byte_s"]) / (r["generation_tokens"] - 1) for r in reqs
                if r.get("first_byte_s") and r.get("last_byte_s") and r["generation_tokens"] > 1]  # fmt: skip
        out.add("llm_ttft", record, subject, p50(ttft), "no request with a first byte")
        out.add("llm_tpot", record, subject, p50(tpot), "no request generated more than one token")
        if all(r["generation_tokens"] <= 1 for r in reqs):
            prefill = [r["prompt_tokens"] / (r["first_byte_s"] - r["sent_s"]) for r in reqs
                       if r.get("first_byte_s") and r["first_byte_s"] > r["sent_s"] and r["prompt_tokens"]]  # fmt: skip
            out.add("llm_prefill_tps", record, subject, p50(prefill), "no request with a first byte")
        if tpot:
            out.add("llm_decode_tps", record, subject, p50([1 / t for t in tpot if t > 0]), "no decode")
        out.add("llm_ttft_engine", record, subject, _ratio(r0, r1, subject, "ttft-sum", "ttft-count"),
                "the engine reports no TTFT histogram")  # fmt: skip
        out.add("llm_tpot_engine", record, subject, _ratio(r0, r1, subject, "itl-sum", "itl-count"),
                "no decode, or the engine reports no inter-token histogram")  # fmt: skip
    elif record.case == "vision" and record.name == "vision":  # not the checklist: it replays the same 30 frames
        out.add("vision_s_per_image", record, subject, dt / work if work > 0 else None, "no image delivered")
    elif record.case == "asr":
        out.add("asr_audio_s_per_s", record, subject, work / dt if dt > 0 and work > 0 else None, "no audio")
    elif record.case in ("embed", "rerank", "search"):
        walls = [r["last_byte_s"] - r["sent_s"] for r in reqs if r.get("last_byte_s") is not None]
        out.add("search_s" if record.case == "search" else "engine_p50", record, subject, p50(walls), "no request")
    if record.case in ("search", "ask") and not record.data.get("index_job"):
        out.add("index_from_another_run", record, "", 1.0)
    for key in ("prefix-cache-hits", "mm-cache-hits"):
        if record.case in ("llm", "vision") and (hits := delta(r0, r1, subject, key)) is not None:
            out.add("cache_hits", record, f"{subject}:{key}", hits)


def _working(out: _Out, record: Record) -> None:
    """cores_working: the median core use per 1 Hz interval inside the busy intervals (#14 _working_metrics)."""
    busy = record.busy or [(record.t0, record.t1)]
    samples = [s for s in out.run.series if record.t0 <= s["mono_s"] <= record.t1]
    counted = [out.run.facts.engines[r] for r, kind in record.engines.items() if kind == "counted"
               and r in out.run.facts.engines]  # fmt: skip
    per: dict[str, list[float]] = defaultdict(list)
    for a, b in zip(samples, samples[1:]):
        dt = b["mono_s"] - a["mono_s"]
        if dt <= 0 or not any(lo <= a["mono_s"] and b["mono_s"] <= hi for lo, hi in busy):
            continue
        moved = {n: (b["usage"][n] - a["usage"][n]) / 1e6 / dt for n in out.run.facts.stack
                 if n in a["usage"] and n in b["usage"]}  # fmt: skip
        per["stack"].append(sum(moved.values()))
        for name in (n for n in counted if n in moved):
            per[name].append(moved[name])
    for subject in [*counted, "stack"]:
        out.add("cores_working", record, subject, p50(per.get(subject, [])), "shorter than the 1 s samples")


def _nodes(run: Loaded, container: str) -> set[int]:
    """The NUMA nodes of the container's CPUs: its narrowed threads' CPUs, else its cpuset."""
    c = next((c for c in run.manifest.get("containers", []) if c["name"] == container), None)
    cpus = set(c.get("narrowed_cpus") or c.get("cpuset") or ()) if c else set()
    return {n["node"] for n in run.manifest["host"]["nodes"] if cpus & set(n["cpus"])}


def _cores(out: _Out, record: Record, r0: Reading, r1: Reading) -> None:
    span, used = r1.mono_s - r0.mono_s, cpu_s(r0, r1)
    for name in sorted(out.run.facts.stack):
        why = "no reading span" if name in used else "the container's cgroup is missing at an edge"
        out.add("cores_used", record, name, used[name] / span if name in used and span > 0 else None, why)
    for cg in (c for c in r1.cgroups if c.role == "stack"):
        nodes, pages = _nodes(out.run, cg.name), [a + f for a, f in zip(cg.numa_anon, cg.numa_file)]
        local = sum(p for n, p in enumerate(pages) if n in nodes)
        out.add("numa_local_share", record, cg.name, local / sum(pages) if sum(pages) else None, "no memory.numa_stat")
    for name in checks.counted(record.engines, out.run.facts):  # W4's value: Σ Δwait / Σ Δrun of its threads
        out.add("cpu_wait", record, name, checks.cpu_wait(r0, r1, name), "no thread schedstat at both edges")
    if (w1 := out.run.validity[record.seq].w1) is not None:
        for name, value in (("foreign_cores", w1.foreign), ("harness_cores", w1.harness_cores),
                            ("daemon_cores", w1.daemon_cores)):  # fmt: skip
            out.add(name, record, "", value)


def _coverage(run: Loaded, record: Record, used: Mapping[str, float], core: PerfTotals | None) -> dict[str, str]:
    """#14's W5 ref-cycles rule as a mark, not a gate: cgroup -> "perf covered N % of CPU time" when its
    ref-cycles / TSC is more than 10 % off its Δusage (cgroups using at least 0.1 cores)."""
    tsc, dt, out = run.manifest["host"].get("tsc_hz"), record.t1 - record.t0, {}
    for scope, events in (core.values if core and tsc else {}).items():
        name = next((n for n, p in run.facts.stack.items() if p == scope), scope)
        if "ref-cycles" in events and used.get(name, 0.0) >= max(1e-9, 0.1 * dt):
            covered = events["ref-cycles"][0] / tsc / used[name]
            out |= {name: f"perf covered {covered:.0%} of CPU time"} if abs(covered - 1) > 0.10 else {}
    return out


def _hardware(out: _Out, record: Record, perf: Mapping[str, PerfTotals], used: Mapping[str, float]) -> None:
    why = None if record.perf == "ok" else f"perf {record.perf}"
    dt, work, moved = record.t1 - record.t0, record.units, 0.0
    marks = _coverage(out.run, record, used, perf.get("core"))
    block_mark = "; ".join(f"{n}: {m}" for n, m in sorted(marks.items())) or None
    for socket, events in sorted((perf["imc"].values if "imc" in perf else {}).items()):
        nbytes = sum(v[0] for v in events.values()) * 2**20
        moved += nbytes
        out.add("dram_gbps", record, socket, None if why or dt <= 0 else nbytes / 1e9 / dt, why or "", note=block_mark)
    if "imc" in perf and "counted" in record.engines.values():
        value = moved / work if work > 0 and not why else None
        out.add("dram_bytes_per_unit", record, "", value, why or "no unit", note=block_mark)
    by_path = {p: n for n, p in out.run.facts.stack.items()}
    for scope, events in sorted((perf["core"].values if "core" in perf else {}).items()):
        misses = next((events[e][0] for e in MISS_EVENTS if e in events), None)
        if misses is not None:
            name, instructions = by_path.get(scope, scope), events.get("instructions", [0.0])[0]
            mark = marks.get(name)
            out.add("llc_misses_per_unit", record, name, misses / work if work > 0 and not why else None, why or "",
                    note=mark)  # fmt: skip
            out.add("mpki", record, name, 1000 * misses / instructions if instructions and not why else None,
                    why or "", note=mark)  # fmt: skip
    if why:
        out.add("dram_gbps", record, "", None, why)


def _run_level(out: _Out) -> None:
    run, valid = out.run, [r for r in out.run.records if out.run.status(r.seq) in ("valid", "unverified")]
    llm = run.facts.engines.get("llm")
    for name in sorted(run.facts.stack):
        pool = [r for r in valid if r.case == "llm"] if name == llm else valid
        sizes = [
            c.memory_bytes for r in pool if r.seq in run.edges for c in run.edges[r.seq][1].cgroups if c.name == name
        ]
        out.add("memory_gib", None, name, max(sizes) / 2**30 if sizes else None, "no valid block", case="run")
    decode = next((r for r in run.records if r.case == "llm" and any(q.get("generation_tokens", 0) > 1 for q in
                   r.data.get("requests") or [])), None)  # fmt: skip
    idle = next((r for r in run.records if r.case == "idle"), None)
    nodes, host = _nodes(run, llm or ""), run.manifest["host"]
    own = {n["socket"] for n in host["nodes"] if n["node"] in nodes}
    others = sorted({f"S{n['socket']}" for n in host["nodes"] if n["socket"] not in own and n["socket"] >= 0})
    gbps = {(m.block, m.subject): m.value for m in out.items if m.name == "dram_gbps" and m.status != "invalid"}
    if decode is not None and own and others:
        moved = [(gbps.get((decode.name, s)), gbps.get((idle.name if idle else "", s), 0.0) or 0.0) for s in others]
        cross = sum(v - base for v, base in moved if v is not None) if all(v is not None for v, _ in moved) else None
        out.add("cross_socket_gbps", decode, llm or "", cross, "no DRAM numbers for the decode block")
    # Speculative decoding: vLLM's inter-token histogram times one step of several tokens, so TPOT is not comparable.
    spec = any("--speculative-config" in (c.get("argv") or []) for c in run.manifest.get("containers", [])
               if c.get("name") == llm)  # fmt: skip
    pairs = (("llm_ttft", "llm_ttft_engine"),) + (() if spec else (("llm_tpot", "llm_tpot_engine"),))
    gaps = [abs(a - b) / b for blk in {m.block for m in out.items if m.case == "llm"} for a, b in
            [(_value(out.items, c, blk), _value(out.items, e, blk)) for c, e in pairs] if a and b]  # fmt: skip
    out.add("llm_check", None, llm or "", 100 * max(gaps) if gaps else None, "vLLM's own figures are unavailable",
            case="llm", note="time to first token only: speculative decoding" if spec else None)  # fmt: skip
    asr = next((r for r in run.records if r.case == "asr"), None)
    srt = run.saved.get("curate.subtitles")
    if asr is not None:
        ref = " ".join(c.text for c in quality.parse_srt(srt)) if srt else ""
        hyp = " ".join(asr.data.get("transcripts") or [])
        out.add("asr_wer", asr, "", 100 * quality.wer(ref, hyp) if ref and hyp else None, "no subtitles or transcript")


def _value(items: Iterable[Metric], name: str, block: str) -> float | None:
    return next((m.value for m in items if m.name == name and m.block == block), None)


CASES: dict[str, Callable[..., None]] = {
    "curate": _curate, "llm": _engines, "vision": _engines, "asr": _engines, "embed": _engines,
    "rerank": _engines, "search": _engines, "idle": lambda *_: None,
}  # fmt: skip  # ask is done over all its records at once


def metrics(run: Loaded) -> list[Metric]:
    out = _Out(run)
    for record in (r for r in run.records if r.seq in run.edges):
        r0, r1, perf = run.edges[record.seq]
        if record.case in CASES:
            CASES[record.case](out, record, r0, r1)
        _working(out, record)
        _cores(out, record, r0, r1)
        _hardware(out, record, perf, cpu_s(r0, r1))
    _ask(out, [r for r in run.records if r.case == "ask" and r.seq in run.edges])
    _run_level(out)
    statuses = {seq: v.status for seq, v in run.validity.items()}
    return out.items + quality.quality_metrics(run.records, run.saved, statuses, run.saved.get("curate.subtitles"))
