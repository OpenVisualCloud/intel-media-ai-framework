# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""measure.py: the block protocol's step order, the finally path, perf lost, quiet at both edges, and what the
body reports (requests per finished_reason, busy intervals, units, m.fail)."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from fakes import fake_perf

import maif_bench.measure  # noqa: F401  # the module; maif_bench.measure is the function
from maif_bench import checks
from maif_bench.perf import Perf, PerfLost
from maif_bench.records import Engine, PerfTotals, Reading, Record, RunFacts

measure: Any = sys.modules["maif_bench.measure"]  # the module (the package exports the function)


@pytest.fixture(autouse=True)
def _fast_quiet(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(measure, "QUIET_POLL_S", 0.0)


def _engine(success: float, running: float = 0) -> Engine:
    return Engine("vllm-llm", {'vllm:request_success_total{finished_reason="length"}': success,
                               "vllm:prompt_tokens_total": 10 * success, "vllm:generation_tokens_total": 4 * success,
                               "vllm:num_requests_running": running, "vllm:num_requests_waiting": 0.0})  # fmt: skip


class _LogPerf:
    def __init__(self, log: list[str], lose_at: str = "") -> None:
        self.log, self.lose_at = log, lose_at

    def _step(self, name: str) -> float:
        self.log.append(f"perf.{name}")
        if name == self.lose_at:
            raise PerfLost(f"no ack for {name}")
        return 0.001

    def start(self) -> None:
        self._step("start")

    def enable(self) -> float:
        return self._step("enable")

    def disable(self) -> float:
        return self._step("disable")

    def stop(self, collect: bool = True) -> dict[str, PerfTotals]:
        self._step("stop" if collect else "abandon")
        return {"imc": PerfTotals("imc", {"S0": {"cas_count_read": [1.0, 1.0, 1.0]}})} if collect else {}


@dataclass
class FakeRun:
    """A run whose engine counter advances with each scrape after ``advance`` (requests finishing)."""

    log: list[str] = field(default_factory=list)
    success: float = 0.0
    pending: list[float] = field(default_factory=list)
    perf_mode: str = "perf"
    lose_at: str = ""
    real_perf: tuple[str, ...] = ()
    facts: RunFacts = RunFacts(16, {}, {"llm": "vllm-llm"}, ("vllm-llm",))
    appended: list[tuple[Record, Reading, Reading]] = field(default_factory=list)
    threads: list[tuple[str, ...]] = field(default_factory=list)

    def reading(self, threads: tuple[str, ...] = ()) -> Reading:
        self.log.append("reading")
        self.threads.append(threads)
        return Reading(time.monotonic(), 0.0, time.time(), 100, 0, (), (), (), ())

    def scrape(self) -> tuple[Engine, ...]:
        self.log.append("scrape")
        if self.pending:
            self.success += self.pending.pop(0)
        return (_engine(self.success),)

    def perf(self) -> Any:
        if self.real_perf:
            return Perf(self.real_perf, ("cg/a",), (), {})
        return _LogPerf(self.log, self.lose_at)

    def append(self, record: Record, r0: Reading, r1: Reading, perf: Any) -> int:
        del perf
        self.log.append("append")
        self.appended.append((record, r0, r1))
        return len(self.appended) - 1


@dataclass
class _Out:
    reached: bool = True
    ok: bool = True
    finished_reason: str | None = "length"
    prompt_tokens: int = 10
    generation_tokens: int = 4
    sent_s: float = 1.0
    last_byte_s: float | None = 2.0

    def as_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _collapse(log: list[str]) -> list[str]:
    return [x for i, x in enumerate(log) if i == 0 or x != log[i - 1]]


def test_the_protocol_runs_its_steps_in_order() -> None:
    run = FakeRun()
    with measure.measure("llm.decode", run, case="llm", engines={"llm": "counted"}, unit="token") as m:
        run.log.append("work")
        m.sent("llm", _Out())
        m.deliver(4)
        run.pending = [1.0]  # the engine records the request on the next scrape
        m.stop()
        run.log.append("after stop")
    assert _collapse(run.log) == [
        "scrape", "perf.start", "reading", "scrape", "perf.enable", "work", "perf.disable", "reading", "scrape",
        "perf.stop", "after stop", "append",
    ]  # fmt: skip
    record, r0, r1 = run.appended[0]
    assert r0.mono_s + r0.read_s <= record.t0 < record.t1 <= r1.mono_s
    assert record.counts["llm"] == {"requests": 1, "by_reason": {"length": 1}, "prompt_tokens": 10,
                                    "generation_tokens": 4}  # fmt: skip
    assert record.busy == [(1.0, 2.0)] and record.units == 4 and record.perf == "ok"
    assert record.data["validity"]["status"] == "valid" and m.record is not None and m.record.seq == 0
    assert run.threads == [("vllm-llm",), ("vllm-llm",)]  # both edges read the counted engine's threads (W4)


def test_a_raising_body_is_recorded_as_failed_and_re_raised() -> None:
    run = FakeRun()
    with pytest.raises(ValueError):
        with measure.measure("vision", run, case="vision"):
            raise ValueError("engine down")
    record = run.appended[0][0]
    assert record.error == "ValueError: engine down" and record.data["validity"]["status"] == "failed"
    assert "perf.stop" in run.log  # the end steps ran in finally
    with pytest.raises(AssertionError, match="vision: failed"):
        checks.assert_valid(record)


@pytest.mark.parametrize("step", ["start", "enable", "disable"])
def test_perf_lost_at_any_step_fails_the_block(step: str) -> None:
    run = FakeRun(lose_at=step)
    with measure.measure("idle", run, case="idle") as m:
        pass
    assert m.record is not None and m.record.perf.startswith("lost: no ack for")
    assert m.record.data["validity"]["status"] == "failed"
    assert run.log.count("perf.abandon") == 1 and "perf.stop" not in run.log


def test_absent_perf_is_not_a_failure() -> None:
    run = FakeRun(perf_mode="absent: perf is not installed")
    with measure.measure("idle", run, case="idle") as m:
        pass
    assert m.record is not None and m.record.perf == "absent: perf is not installed"
    assert m.record.data["validity"]["status"] == "valid" and not any(x.startswith("perf") for x in run.log)


def test_the_block_against_the_fake_perf_program(tmp_path: Path) -> None:
    run = FakeRun(real_perf=fake_perf(tmp_path))
    with measure.measure("idle", run, case="idle") as m:
        time.sleep(0.05)
    assert m.record is not None and m.record.perf == "ok"
    assert m.record.acks_s[0] < 2.0 and m.record.acks_s[1] < 2.0


def test_t1_is_taken_before_the_disable_is_sent_as_in_14() -> None:
    sent: list[float] = []

    class _SlowDisable(_LogPerf):
        def disable(self) -> float:
            sent.append(time.monotonic())
            time.sleep(0.05)  # the disable ack of two sessions with about 20k events
            return 0.05

    class _Run(FakeRun):
        def perf(self) -> Any:
            return _SlowDisable(self.log)

    run = _Run()
    with measure.measure("idle", run, case="idle"):
        pass
    record = run.appended[0][0]
    assert record.t1 <= sent[0]  # #14 window.py _close: t1 = time.monotonic(), then perf.disable()
    assert record.acks_s[1] == 0.05


class _Tripwire(list[str]):
    """A log that raises KeyboardInterrupt (a Ctrl-C) once, the ``n``-th time ``event`` is logged."""

    def __init__(self, event: str, n: int = 1) -> None:
        super().__init__()
        self.event, self.left = event, n

    def append(self, item: str) -> None:
        super().append(item)
        self.left -= item == self.event
        if item == self.event and self.left == 0:
            raise KeyboardInterrupt


# scrape 1-2: the start quiet; perf.start: the ping; reading 1: R0; work: the body; reading 2: R1; scrape 4: the end
# quiet (long form for ask); perf.stop: the totals
@pytest.mark.parametrize(("event", "n"), [("scrape", 1), ("perf.start", 1), ("reading", 1), ("work", 1),
                                          ("reading", 2), ("scrape", 4), ("perf.stop", 1)])  # fmt: skip
def test_a_ctrl_c_at_any_step_stops_perf_and_records_the_block_as_failed(event: str, n: int) -> None:
    run = FakeRun(log=_Tripwire(event, n))
    with pytest.raises(KeyboardInterrupt):
        with measure.measure("ask.turn", run, case="ask", engines={"llm": "counted"}):
            run.log.append("work")
    assert len(run.appended) == 1, run.log
    record, r0, r1 = run.appended[0]
    assert record.error is not None and record.error.startswith("KeyboardInterrupt")
    assert record.data["validity"]["status"] == "failed" and record.t0 <= record.t1 and r0.mono_s <= r1.mono_s
    assert ("perf.start" in run.log) == ("perf.stop" in run.log or "perf.abandon" in run.log)
    assert record.perf == ("lost: interrupted while perf wrote its totals" if event == "perf.stop" else "ok")


def test_a_ctrl_c_in_the_end_quiet_leaves_no_perf_running(tmp_path: Path) -> None:
    kept: list[Any] = []

    class _Kept(Perf):
        def start(self) -> None:
            super().start()
            kept.extend(self.sessions)

    class _Run(FakeRun):
        def perf(self) -> Any:
            return _Kept(fake_perf(tmp_path), ("cg/a",), ("cas_count_read",), {})

    run = _Run(log=_Tripwire("scrape", 4))
    with pytest.raises(KeyboardInterrupt):
        with measure.measure("ask.turn", run, case="ask"):
            pass
    assert len(kept) == 2 and all(s.proc.poll() is not None and not s.tmp.exists() for s in kept)
    assert run.appended[0][0].perf == "ok"  # the totals were still collected


def test_m_fail_fails_without_raising() -> None:
    run = FakeRun()
    with measure.measure("curate", run, case="curate", engines={"llm": "product"}) as m:
        m.fail("start_curation deduplicated: no fresh curation ran")
    assert m.record is not None and m.record.error and m.record.data["validity"]["status"] == "failed"


def test_quiet_long_form_waits_for_stable_counters_and_gives_up_naming_the_busy_engine() -> None:
    clock = iter(range(1000))
    samples = iter([(_engine(1),), (_engine(2),), (_engine(2),)])
    why, waited = measure.quiet(lambda: next(samples), clock=lambda: float(next(clock)), sleep=lambda _: None)
    assert why is None and waited > 0
    busy = measure.quiet(lambda: (_engine(0, running=1),), clock=lambda: float(next(clock)) * 10, sleep=lambda _: None)
    assert busy[0] == "busy: vllm-llm"


def test_quiet_short_form_waits_while_a_counted_engine_is_behind(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(measure, "SHORT_POLL_S", 0.0)
    run = FakeRun(pending=[0.0, 0.0])  # quiet at the start sees 0; then the counter lags two scrapes
    with measure.measure("llm.prefill", run, case="llm", engines={"llm": "counted"}) as m:
        m.sent("llm", _Out(finished_reason="length"))
        run.pending = [0.0, 0.0, 1.0]
    assert m.record is not None and m.record.quiet == (None, None)
    assert run.log.count("scrape") >= 5 and m.record.data["validity"]["status"] == "valid"
