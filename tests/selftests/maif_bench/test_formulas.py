# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""formulas.py on hand-built records and readings: #14's definitions (stage and turn splits, LLM latencies by
request shape, the vLLM cross-check, cores while working, DRAM, bytes per unit, the cross-socket rule, memory,
NUMA share), absent never 0, the folder round trip, and a formula for every case the scenarios measure."""

from __future__ import annotations

import ast
import dataclasses
import math
from pathlib import Path
from typing import Any

import pytest

from maif_bench import checks, formulas
from maif_bench.records import FORMAT_VERSION, Cgroup, Engine, PerfTotals, Reading, Record, RunFacts

STACK = {"vllm-llm": "s/llm", "media-curation": "s/mc"}
FACTS = RunFacts(16, STACK, {"llm": "vllm-llm"}, ("vllm-llm",))
HOST = {"tsc_hz": 1e9, "nodes": [{"node": 0, "socket": 0, "cpus": [0, 1]}, {"node": 1, "socket": 1, "cpus": [2, 3]}]}
CONTAINERS = [{"name": "vllm-llm", "cpuset": [0, 1, 2, 3], "narrowed_cpus": [0, 1]},
              {"name": "media-curation", "cpuset": [0, 1, 2, 3], "narrowed_cpus": []}]  # fmt: skip


def _reading(mono: float, usage: dict[str, int] | None = None, samples: dict[str, float] | None = None,
             memory: int = 1 << 30) -> Reading:  # fmt: skip
    cgroups = tuple(Cgroup(STACK[n], n, "stack", 1, u, memory, (3, 1), (0, 0)) for n, u in (usage or {}).items())
    return Reading(mono, 0.0, 0.0, 100, 0, cgroups, (), (), (Engine("vllm-llm", samples or {}),))


def _record(seq: int, name: str, case: str, **kw: Any) -> Record:
    base: dict[str, Any] = {"version": FORMAT_VERSION, "seq": seq, "name": name, "case": case, "started_wall": 0.0,
                            "t0": 1.0, "t1": 11.0, "acks_s": (0, 0), "quiet_s": (0, 0), "engines": {}, "counts": {},
                            "busy": [], "units": 0.0, "unit": "", "perf": "ok", "data": {}}  # fmt: skip
    return Record(**{**base, **kw})


def _run(*blocks: tuple[Record, Reading, Reading, dict[str, PerfTotals]], series: list[Any] | None = None,
         saved: dict[str, Any] | None = None, statuses: dict[int, str] | None = None) -> formulas.Loaded:  # fmt: skip
    run = formulas.Loaded(Path("."), {"host": HOST, "containers": CONTAINERS}, FACTS, [b[0] for b in blocks],
                          saved or {}, {b[0].seq: (b[1], b[2], b[3]) for b in blocks}, series or [])  # fmt: skip
    run.validity = {b[0].seq: checks.Validity((statuses or {}).get(b[0].seq, "valid"), ()) for b in blocks}
    return run


def _get(items: list[Any], name: str, subject: str | None = None, block: str | None = None) -> Any:
    return next(m for m in items if m.name == name and subject in (None, m.subject) and block in (None, m.block))


def _curate() -> tuple[Record, Reading, Reading, dict[str, PerfTotals]]:
    calls = [{"job": "j", "stage": "caption", "start_s": 10.0, "end_s": 30.0, "status": "ok"},
             {"job": "j", "stage": "transcribe", "start_s": 20.0, "end_s": 40.0, "status": "ok"},
             {"job": "j", "stage": "index", "start_s": 45.0, "end_s": 50.0, "status": "ok"},
             {"job": "other", "stage": "index", "start_s": 1.0, "end_s": 2.0, "status": "ok"}]  # fmt: skip
    job = {"job_id": "j", "submitted_wall": 1000.0, "times": {"finished_at": 1060.0}}
    data = {"job": job, "calls": calls, "wall_minus_mono": 995.0}
    record = _record(1, "curate", "curate", units=90.0, unit="video-s", data=data)
    used = {"vllm-llm": 90_000_000, "media-curation": 90_000_000}
    return record, _reading(0.0, {"vllm-llm": 0, "media-curation": 0}), _reading(60.0, used), {}


def test_curation_headline_and_the_stage_split_that_sums_to_it() -> None:
    idle = (_record(0, "idle", "idle"), _reading(0.0, {"vllm-llm": 0, "media-curation": 0}),
            _reading(10.0, {"vllm-llm": 1_000_000, "media-curation": 1_000_000}), {})  # fmt: skip
    items = formulas.metrics(_run(idle, _curate()))
    assert _get(items, "e1_fully_searchable").value == 60.0
    assert _get(items, "e1_first_searchable").value == pytest.approx(45.0)  # the index call ends at 50 + 995
    assert _get(items, "e1_core_s_per_video_s", "").value == pytest.approx(2.0)  # 180 core-s / 90 video-s
    assert _get(items, "e1_core_s_per_video_s", "idle").value == pytest.approx(0.2 * 60 / 90)
    parts = {m.subject: m.value for m in items if m.name == "e1_stage_time"}
    assert parts == pytest.approx({"caption": 10, "transcribe": 10, "index": 5, "overlap": 10, "gap": 25})
    assert sum(v or 0.0 for v in parts.values()) == pytest.approx(60.0)


def _llm(seq: int, name: str, gen: int, engine_sums: tuple[float, float, float, float]) -> Any:
    reqs = [{"role": "llm", "ok": True, "sent_s": 2.0 * i, "first_byte_s": 2.0 * i + 0.5,
             "last_byte_s": 2.0 * i + 0.5 + 0.02 * (gen - 1), "prompt_tokens": 8191, "generation_tokens": gen}
            for i in range(3)]  # fmt: skip
    keys = ("vllm:time_to_first_token_seconds_sum", "vllm:time_to_first_token_seconds_count",
            "vllm:inter_token_latency_seconds_sum", "vllm:inter_token_latency_seconds_count")  # fmt: skip
    record = _record(seq, name, "llm", engines={"llm": "counted"}, units=3.0 * gen, unit="token",
                     data={"requests": reqs})  # fmt: skip
    return (
        record,
        _reading(0.0, samples=dict.fromkeys(keys, 0.0)),
        _reading(10.0, samples=dict(zip(keys, engine_sums))),
        {},
    )


def test_llm_latencies_by_request_shape_and_the_cross_check() -> None:
    prefill = _llm(0, "llm.prefill", 1, (1.53, 3.0, 0.0, 0.0))  # vLLM: 0.51 s TTFT
    decode = _llm(1, "llm.decode", 256, (1.5, 3.0, 15.3, 765.0))  # vLLM: 0.02 s per token
    items = formulas.metrics(_run(prefill, decode))
    assert _get(items, "llm_ttft", block="llm.prefill").value == pytest.approx(0.5)
    assert _get(items, "llm_prefill_tps", block="llm.prefill").value == pytest.approx(8191 / 0.5)
    assert not [m for m in items if m.name == "llm_prefill_tps" and m.block == "llm.decode"]  # long generations
    assert _get(items, "llm_tpot", block="llm.decode").value == pytest.approx(0.02)
    assert _get(items, "llm_decode_tps", block="llm.decode").value == pytest.approx(50.0)
    assert _get(items, "llm_ttft_engine", block="llm.prefill").value == pytest.approx(0.51)
    assert _get(items, "llm_check").value == pytest.approx(100 * 0.01 / 0.51)  # the largest relative gap


def test_the_turn_split_and_the_geometric_mean() -> None:
    def turn(seq: int, q: str, seconds: float) -> Any:
        answer = {"question": q, "text": "x", "sent_s": 0.0, "last_byte_s": seconds}
        spans = [{"kind": "tool", "name": "search", "start_wall": 0.0, "end_wall": 1.0}]
        record = _record(seq, f"ask.{q}", "ask", data={"answer": answer, "spans": spans})
        keys = ("vllm:request_queue_time_seconds_sum", "vllm:request_prefill_time_seconds_sum",
                "vllm:request_decode_time_seconds_sum", "vllm:generation_tokens_total")  # fmt: skip
        after: dict[str, float] = dict(zip(keys, (0.1, 0.4, 2.0, 50.0), strict=True))
        return record, _reading(0.0, samples=dict.fromkeys(keys, 0.0)), _reading(10.0, samples=after), {}

    items = formulas.metrics(_run(turn(0, "T1", 4.0), turn(1, "T2", 9.0)))
    split = {m.subject: m.value for m in items if m.name == "e2_turn_time" and m.block == "ask.T1"}
    assert split == pytest.approx({"T1:llm_queue": 0.1, "T1:llm_prefill": 0.4, "T1:llm_decode": 2.0,
                                   "T1:tool:search": 1.0, "T1:rest": 0.5})  # fmt: skip
    assert _get(items, "e2_answer_time", "").value == pytest.approx(6.0)
    failed = formulas.metrics(_run(turn(0, "T1", 4.0), turn(1, "T2", 9.0), statuses={1: "failed"}))
    assert _get(failed, "e2_answer_time", "").value is None


def test_cores_while_working_uses_the_samples_inside_busy_intervals() -> None:
    series = [{"mono_s": t, "usage": {"vllm-llm": int(u * 1e6), "media-curation": 0}}
              for t, u in ((1.0, 0), (2.0, 4), (3.0, 8), (4.0, 9), (5.0, 10))]  # fmt: skip
    record = _record(0, "llm.decode", "llm", engines={"llm": "counted"}, busy=[(1.0, 3.0)], t0=1.0, t1=5.0)
    items = formulas.metrics(_run((record, _reading(0.0), _reading(5.0), {}), series=series))
    assert _get(items, "cores_working", "vllm-llm").value == 4.0  # the 1 core/s intervals after 3 s are outside


def test_dram_bytes_per_unit_and_llc_from_perf_totals() -> None:
    imc = PerfTotals("imc", {"S0": {"cas_count_read": [5000.0, 0, 0], "cas_count_write": [0.0, 0, 0]},
                             "S1": {"cas_count_read": [1000.0, 0, 0]}})  # fmt: skip
    core = PerfTotals("core", {"s/llm": {"cache-misses": [2e6, 0, 0], "instructions": [4e9, 0, 0]}})
    record = _record(0, "llm.decode", "llm", engines={"llm": "counted"}, units=1000.0, t0=0.0, t1=10.0)
    items = formulas.metrics(_run((record, _reading(0.0), _reading(10.0), {"imc": imc, "core": core})))
    assert _get(items, "dram_gbps", "S0").value == pytest.approx(5000 * 2**20 / 1e9 / 10)
    assert _get(items, "dram_bytes_per_unit").value == pytest.approx(6000 * 2**20 / 1000)
    assert _get(items, "mpki", "vllm-llm").value == pytest.approx(0.5)
    assert _get(items, "llc_misses_per_unit", "vllm-llm").value == pytest.approx(2000.0)
    lost = formulas.metrics(_run((_record(0, "x", "llm", perf="lost: no ack"), _reading(0.0), _reading(10.0), {})))
    assert _get(lost, "dram_gbps").value is None and "lost" in _get(lost, "dram_gbps").why


def test_dram_gbps_divides_by_t1_minus_t0_as_14_not_by_the_imc_enabled_time() -> None:
    """#14 metrics.py _hw_metrics: nbytes / 1e9 / window.duration_s (end.mark_s - start.mark_s, i.e. t1 - t0)."""
    imc = PerfTotals("imc", {"S0": {"cas_count_read": [1000.0, 9.5e9, 9.5e9]}})  # counted 9.5 s of the 10 s
    record = _record(0, "llm.decode", "llm", t0=0.0, t1=10.0)
    items = formulas.metrics(_run((record, _reading(0.0), _reading(10.0), {"imc": imc})))
    assert _get(items, "dram_gbps", "S0").value == pytest.approx(1000 * 2**20 / 1e9 / 10)


def test_perf_that_missed_cpu_time_is_marked_not_withheld() -> None:
    """#14's W5 coverage: ref-cycles / TSC 8 s against 10 s of Δusage marks that cgroup's LLC and the block's DRAM."""
    core = PerfTotals("core", {"s/llm": {"cache-misses": [1e6, 0, 0], "instructions": [1e9, 0, 0],
                                         "ref-cycles": [8e9, 0, 0]}})  # fmt: skip
    imc = PerfTotals("imc", {"S0": {"cas_count_read": [1000.0, 0, 0]}})
    record = _record(0, "llm.decode", "llm", engines={"llm": "counted"}, units=10.0, t0=0.0, t1=10.0)
    used = _reading(10.0, {"vllm-llm": 10_000_000})
    items = formulas.metrics(_run((record, _reading(0.0, {"vllm-llm": 0}), used, {"core": core, "imc": imc})))
    assert _get(items, "mpki", "vllm-llm").value == 1.0 and _get(items, "mpki").why == "perf covered 80% of CPU time"
    assert "vllm-llm: perf covered 80%" in _get(items, "dram_gbps", "S0").why


def test_cross_socket_traffic_is_the_other_sockets_decode_minus_idle() -> None:
    def imc(s0: float, s1: float) -> dict[str, PerfTotals]:
        return {"imc": PerfTotals("imc", {"S0": {"cas_count_read": [s0, 0, 0]}, "S1": {"cas_count_read": [s1, 0, 0]}})}

    idle = (_record(0, "idle", "idle", t0=0.0, t1=10.0), _reading(0.0), _reading(10.0), imc(100.0, 2000.0))
    decode = _llm(1, "llm.decode", 256, (0, 0, 0, 0))
    decode = (decode[0], decode[1], decode[2], imc(50000.0, 30000.0))
    items = formulas.metrics(_run(idle, decode))
    assert _get(items, "cross_socket_gbps").value == pytest.approx((30000 - 2000) * 2**20 / 1e9 / 10)


def test_memory_is_the_maximum_over_valid_blocks_and_numa_share_the_local_pages() -> None:
    a = (
        _record(0, "idle", "idle"),
        _reading(0.0, {"media-curation": 0}),
        _reading(10.0, {"media-curation": 1}, memory=2 << 30),
        {},
    )
    big = _reading(10.0, {"media-curation": 1}, memory=8 << 30)
    b = (_record(1, "vision", "vision"), _reading(0.0, {"media-curation": 0}), big, {})
    items = formulas.metrics(_run(a, b, statuses={1: "invalid"}))
    assert _get(items, "memory_gib", "media-curation").value == 2.0
    assert _get(items, "numa_local_share", "media-curation", "idle").value == 1.0  # its CPUs span both nodes
    llm = formulas.metrics(
        _run((_record(0, "llm.decode", "llm"), _reading(0.0, {"vllm-llm": 0}), _reading(10.0, {"vllm-llm": 1}), {}))
    )
    assert _get(llm, "numa_local_share", "vllm-llm").value == 0.75  # 3 of 4 pages on node 0, its CPUs' node


def test_a_cgroup_missing_at_an_edge_is_absent_never_zero() -> None:
    record = (_record(0, "idle", "idle"), _reading(0.0, {"media-curation": 0}), _reading(10.0, {}), {})
    found = _get(formulas.metrics(_run(record)), "cores_used", "media-curation")
    assert found.value is None and "missing" in found.why
    assert not math.isnan(_get(formulas.metrics(_run(_curate())), "e1_fully_searchable").value)


def test_cpu_wait_is_the_counted_engines_threads_run_delay_over_run_time_and_absent_without_them() -> None:
    r0 = dataclasses.replace(_reading(0.0), threads={"vllm-llm": ((1, 1000, 1), (2, 1000, 1))})
    r1 = dataclasses.replace(_reading(10.0), threads={"vllm-llm": ((1, 3000, 11), (2, 3000, 1), (3, 50, 40))})
    record = _record(0, "idle", "idle", engines={"llm": "counted"})
    found = _get(formulas.metrics(_run((record, r0, r1, {}))), "cpu_wait", "vllm-llm")
    assert found.value == pytest.approx(10 / 4000)  # thread 3 started inside the block: not at both edges
    assert (found.unit, formulas.CATALOGUE["cpu_wait"][1]) == ("fraction", "Cores")
    absent = _get(formulas.metrics(_run((record, _reading(0.0), _reading(10.0), {}))), "cpu_wait", "vllm-llm")
    assert absent.value is None and "schedstat" in absent.why
    product = _record(0, "idle", "idle", engines={"llm": "product"})
    assert not [m for m in formulas.metrics(_run((product, r0, r1, {}))) if m.name == "cpu_wait"]


def test_every_case_the_scenarios_measure_has_a_formula() -> None:
    cases = set()
    for path in (Path(__file__).resolve().parents[2] / "scenarios" / "bench").glob("test_*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.keyword) and node.arg == "case" and isinstance(node.value, ast.Constant):
                cases.add(node.value.value)
    assert cases and cases <= set(formulas.CASES) | {"ask"}


def test_the_cross_check_skips_time_per_token_when_the_llm_decodes_speculatively() -> None:
    """With speculative decoding vLLM's inter-token histogram times one step of several tokens, not one token."""
    prefill = _llm(0, "llm.prefill", 1, (1.53, 3.0, 0.0, 0.0))  # vLLM: 0.51 s TTFT, the client 0.5 s
    decode = _llm(1, "llm.decode", 256, (1.5, 3.0, 61.2, 765.0))  # vLLM: 0.08 s a step, the client 0.02 s a token
    run = _run(prefill, decode)
    assert _get(formulas.metrics(run), "llm_check").value == pytest.approx(75.0)
    run.manifest["containers"] = [dict(c, argv=["--speculative-config", "{}"]) if c["name"] == "vllm-llm" else c
                                  for c in CONTAINERS]  # fmt: skip
    check = _get(formulas.metrics(run), "llm_check")
    assert check.value == pytest.approx(100 * 0.01 / 0.51)  # time to first token only
    assert check.why and "speculative" in check.why


def test_only_the_nonce_vision_block_reports_an_engine_speed_the_checklist_replays_cached_frames() -> None:
    def block(seq: int, name: str) -> tuple[Record, Reading, Reading, dict[str, PerfTotals]]:
        return (_record(seq, name, "vision", engines={"vision": "counted"}, units=8.0, unit="image"),
                _reading(0.0), _reading(10.0), {})  # fmt: skip

    items = formulas.metrics(_run(block(0, "vision"), block(1, "vision.checklist")))
    speeds = [m for m in items if m.name == "vision_s_per_image"]
    assert [(m.block, m.value) for m in speeds] == [("vision", 1.25)]
