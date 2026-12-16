# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""report.py and ``python -m maif_bench``: report.md of a stored folder (head, absences, blocks, tables, F1/F2,
gap table), compare's manifest diff, Δ% and flags, and the exit codes."""

from __future__ import annotations

import dataclasses
import json
import xml.etree.ElementTree as ET  # nosec B405 - parses SVG this test wrote
from pathlib import Path
from typing import Any

import fakes

from maif_bench.__main__ import main
from maif_bench.records import FORMAT_VERSION, Cgroup, Engine, PerfTotals, Reading, Record
from maif_bench.report import compare, report

STACK = {"vllm-llm": "s/llm", "media-curation": "s/mc"}


def _reading(mono: float, usage: int, success: float = 0.0) -> Reading:
    cgroups = tuple(Cgroup(p, n, "stack", 1, usage, 1 << 30, (1, 1), (0, 0)) for n, p in STACK.items())
    engine = Engine("vllm-llm", {'vllm:request_success_total{finished_reason="stop"}': success})
    return Reading(mono, 0.0, 0.0, 100, 0, cgroups, (), (), (engine,))


def _record(seq: int, name: str, case: str, perf: str, **kw: Any) -> Record:
    base: dict[str, Any] = {"version": FORMAT_VERSION, "seq": seq, "name": name, "case": case, "started_wall": 0.0,
                            "t0": 10.0 * seq + 1, "t1": 10.0 * seq + 9, "acks_s": (0, 0), "quiet_s": (0, 0),
                            "engines": {}, "counts": {}, "busy": [], "units": 0.0, "unit": "",
                            "perf": perf}  # fmt: skip
    return Record(**{**base, "data": {}, **kw})


def _folder(tmp: Path, commit: str, perf: str, usage: int, wait_ns: int | None = None) -> Path:
    run = fakes.make_run(tmp / commit, {"call-log": True})
    calls = [{"job": "j", "stage": s, "tool": t, "start_s": a, "end_s": b, "status": st} for s, t, a, b, st in
             (("caption", "caption_image", 12.0, 14.0, "ok"), ("index", "index_chunk", 14.0, 15.0, "ok"),
              ("caption", "caption_image", 13.0, 14.0, "error"))]  # fmt: skip
    job = {"job_id": "j", "submitted_wall": 111.0, "times": {"finished_at": 116.0}, "status": "succeeded",
           "counts": {"indexed": 3}, "progress": {}}  # fmt: skip
    turn = {"answer": {"question": "T2.1", "text": "At 1:17.", "sent_s": 21.0, "last_byte_s": 25.0},
            "spans": [{"kind": "tool", "name": "search", "start_wall": 0.0, "end_wall": 1.0}],
            "index_job": "j"}  # fmt: skip
    imc = {"imc": PerfTotals("imc", {"S0": {"cas_count_read": [1000.0, 0, 0]}})} if perf == "ok" else {}
    blocks = [(_record(0, "idle", "idle", perf), imc),
              (_record(1, "curate", "curate", perf, units=90.0, unit="video-s",
                       data={"job": job, "calls": calls, "wall_minus_mono": 100.0}), imc),
              (_record(2, "ask.T2.1", "ask", perf, data=turn), {})]  # fmt: skip
    for record, totals in blocks:
        run.append(record, _reading(10.0 * record.seq, 0), _reading(10.0 * record.seq + 10, usage), totals)
    if wait_ns is not None:  # an LLM block whose engine thread ran 1 s and waited ``wait_ns`` for a CPU
        decode = _record(3, "llm.decode", "llm", perf, engines={"llm": "counted"}, counts={"llm": {"requests": 0}})
        r0 = dataclasses.replace(_reading(30.0, 0), threads={"vllm-llm": ((7, 10**9, 0),)})
        r1 = dataclasses.replace(_reading(40.0, usage), threads={"vllm-llm": ((7, 2 * 10**9, wait_ns),)})
        run.append(decode, r0, r1, {})
    run.facts = type(run.facts)(16, STACK, {"llm": "vllm-llm"}, ("vllm-llm",))
    manifest = {"run": commit, "checkout": {"commit": commit * 5, "dirty": False}, "bench_sha256": "b" * 12,
                "perf": "perf" if perf == "ok" else perf, "tenant": "local", "features": {"call-log": True},
                "absences": [] if perf == "ok" else [f"perf: {perf}"], "facts": run.facts, "containers": [],
                "host": {"nodes": [{"node": 0, "socket": 0, "cpus": [0, 1]}], "tsc_hz": None}}  # fmt: skip
    (run.dir / "manifest.json").write_text(json.dumps(manifest, default=lambda o: o.__dict__), encoding="utf-8")
    return run.dir


def test_the_report_has_the_head_blocks_tables_and_both_figures(tmp_path: Path) -> None:
    folder = _folder(tmp_path, "aaaaaaa", "absent: perf is not installed", 5_000_000)
    text = report(folder).read_text(encoding="utf-8")
    assert text.startswith("# Benchmark run aaaaaaa") and "**Absent in this run:** perf: absent" in text
    assert "## Blocks" in text and "| curate | curate | " in text and "## Headline" in text
    assert "| e1_fully_searchable | curate | - | 5.00 s |" in text
    assert "absent: perf absent: perf is not installed" in text  # DRAM is absent with the reason, never 0
    for svg in ("curation-timeline.svg", "answer-split.svg"):
        root = ET.parse(folder / "figures" / svg).getroot()  # nosec B314 - the test's own output
        assert root.tag.endswith("svg")
    assert "faded: failed" in (folder / "figures" / "curation-timeline.svg").read_text(encoding="utf-8")


def test_the_report_shows_the_measured_engines_cpu_wait_and_the_w4_reason(tmp_path: Path) -> None:
    text = report(_folder(tmp_path, "aaaaaaa", "ok", 5_000_000, wait_ns=18 * 10**6)).read_text(encoding="utf-8")
    assert "| cpu_wait | llm.decode | vllm-llm | *0.0180 fraction (invalid)* |" in text
    assert "W4: vllm-llm's threads waited for a CPU 0.0180 of their run time" in text


def test_compare_shows_the_manifest_diff_the_change_and_the_flags(tmp_path: Path) -> None:
    a = _folder(tmp_path, "aaaaaaa", "ok", 5_000_000)
    b = _folder(tmp_path, "bbbbbbb", "lost: no ack for enable", 10_000_000)
    text = compare(a, b)
    assert "| checkout.commit |" in text and "aaaaaaa" in text and "bbbbbbb" in text
    assert "perf present in A, lost: no ack for enable in B: idle" in text
    assert "| cores_used | idle | vllm-llm | 0.500 cores | *1.00 cores (failed)* | +100.0 % |" in text


def test_the_command_reports_compares_and_exits_2_on_an_unreadable_folder(tmp_path: Path, capsys: Any) -> None:
    a, b = _folder(tmp_path, "aaaaaaa", "ok", 1), _folder(tmp_path, "bbbbbbb", "ok", 2)
    assert main(["report", str(a)]) == 0 and (a / "report.md").exists()
    assert main(["report", str(a), str(b), "--out", str(tmp_path / "c.md")]) == 0
    assert (tmp_path / "c.md").read_text(encoding="utf-8").startswith("# aaaaaaa (A) against bbbbbbb (B)")
    assert main(["report", str(tmp_path / "missing")]) == 2 and "cannot read" in capsys.readouterr().err
