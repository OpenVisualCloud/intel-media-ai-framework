# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""``with measure(name, run, case=..., engines=...) as m:``: one measured block and its fixed protocol.

1. quiet at the start; 2. perf started disabled, ready on ``ping``; 3. reading R0; 4. t0, enable; 5. the work;
6. t1, disable; 7. reading R1; 8. quiet at the end, then the final engine scrape; 9. SIGINT perf, its totals;
10. post-stop work in the body (spans, call log, ``m.expect``), then the record and readings are written.
Steps 6-10 run in ``finally``: a block that raised anywhere, a Ctrl-C included, is recorded as failed, and perf is
always stopped.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, Protocol

from maif_bench import checks
from maif_bench.perf import PerfLost
from maif_bench.readings import RUNNING, SUCCESS, WAITING, total
from maif_bench.records import FORMAT_VERSION, Engine, PerfTotals, Reading, Record, Role, RunFacts, to_json

QUIET_POLL_S, QUIET_LIMIT_S = 0.5, 60.0  # long form: idle and request counters stable over 2 polls
SHORT_POLL_S, SHORT_LIMIT_S = 0.1, 2.0  # short form, at the end of a block without product engines


class PerfLike(Protocol):
    """perf.Perf, or a fake in the self-tests."""

    def start(self) -> None: ...
    def enable(self) -> float: ...
    def disable(self) -> float: ...
    def stop(self, collect: bool = True) -> dict[str, PerfTotals]: ...


class Bench(Protocol):
    """What a block needs of its run (results.Run; a fake in the self-tests)."""

    facts: RunFacts
    perf_mode: str

    def reading(self, threads: tuple[str, ...] = ()) -> Reading: ...
    def scrape(self) -> tuple[Engine, ...]: ...
    def perf(self) -> PerfLike | None: ...
    def append(self, record: Record, r0: Reading, r1: Reading, perf: Mapping[str, PerfTotals]) -> int: ...


def quiet(
    scrape: Callable[[], tuple[Engine, ...]], *, long_form: bool = True,
    behind: Callable[[tuple[Engine, ...]], str | None] = lambda _: None,
    clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
) -> tuple[str | None, float]:  # fmt: skip
    """Wait until no engine runs or queues a request (long form: and every request counter is unchanged over two
    polls; short form: and ``behind`` says no counted engine is short of its count). (why it gave up, waited)."""
    began, last = clock(), None
    limit, poll = (QUIET_LIMIT_S, QUIET_POLL_S) if long_form else (SHORT_LIMIT_S, SHORT_POLL_S)
    while True:
        samples = scrape()
        busy = [e.name for e in samples if (total(e, RUNNING) or 0) + (total(e, WAITING) or 0) > 0]
        why = f"busy: {', '.join(busy)}" if busy else behind(samples)
        if long_form and why is None:
            counters = tuple((e.name, total(e, SUCCESS)) for e in samples)
            why, last = (None if counters == last else "settling"), counters
        if why is None:
            return None, clock() - began
        if clock() - began >= limit:
            return why, clock() - began
        sleep(poll)


class Measurement:
    """What the body of a block reports: requests sent, busy intervals, units delivered, raw facts in ``data``."""

    def __init__(self, run: Bench, name: str, case: str, engines: Mapping[str, Role], units: float, unit: str):  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self.run, self.name, self.case, self.engines = run, name, case, dict(engines)
        self.threads = checks.counted(self.engines, run.facts)  # whose thread schedstat the readings hold (W4)
        self.units, self.unit = units, unit
        self.data: dict[str, Any] = {}
        self.record: Record | None = None
        self.counts: dict[str, dict[str, Any]] = {}
        self.busy_intervals: list[tuple[float, float]] = []
        self.delivered = 0.0
        self.error: str | None = None
        self.quiet: list[str | None] = [None, None]
        self.quiet_s = [0.0, 0.0]
        self.acks = [0.0, 0.0]
        self.perf_status = run.perf_mode if run.perf_mode.startswith("absent") else "ok"
        self.perf_totals: dict[str, PerfTotals] = {}
        self._perf: PerfLike | None = None
        self._stopped = False
        self.started_wall = time.time()
        self.r0: Reading | None = None
        self.r1: Reading | None = None
        self.t0 = self.t1 = 0.0

    def _lose(self, exc: PerfLost) -> None:
        self.perf_status = f"lost: {exc}"
        if self._perf is not None:
            perf, self._perf = self._perf, None
            try:
                perf.stop(collect=False)
            except PerfLost:
                pass

    def _start(self) -> None:
        self.quiet[0], self.quiet_s[0] = quiet(self.run.scrape)
        if self.perf_status == "ok":
            self._perf = self.run.perf()
            try:
                if self._perf is not None:
                    self._perf.start()
            except PerfLost as exc:
                self._lose(exc)
        self.r0 = replace(self.run.reading(self.threads), engines=self.run.scrape())
        self.t0 = time.monotonic()
        try:
            self.acks[0] = self._perf.enable() if self._perf else 0.0
        except PerfLost as exc:
            self._lose(exc)

    def sent(self, role: str, out: Any, *, engine_requests: int = 1) -> Any:
        """Count one client request the engine received (W2) and keep its record (``out``: clients.Outcome)."""
        if out.reached:
            c = self.counts.setdefault(
                role, {"requests": 0, "by_reason": {}, "prompt_tokens": 0, "generation_tokens": 0}
            )
            c["requests"] += engine_requests
            if out.finished_reason is not None:
                c["by_reason"][out.finished_reason] = c["by_reason"].get(out.finished_reason, 0) + engine_requests
            c["prompt_tokens"] += out.prompt_tokens
            c["generation_tokens"] += out.generation_tokens
        self.data.setdefault("requests", []).append({"role": role, **out.as_json()})
        if out.ok and out.last_byte_s is not None:
            self.busy(out.sent_s, out.last_byte_s)
        return out

    def busy(self, start: float, end: float) -> None:
        """A busy interval (monotonic) that cores-while-working slices the 1 Hz samples to."""
        self.busy_intervals.append((start, end))

    def expect(self, role: str, *, requests: int) -> None:
        """Declare a counted engine's requests the bench did not send itself (an ask turn's LLM spans)."""
        self.counts[role] = {"requests": requests}

    def deliver(self, units: float) -> None:
        self.delivered += units

    def fail(self, reason: str) -> None:
        """The work was not done: the block is failed, without raising."""
        self.error = self.error or reason

    def stop(self) -> None:
        """Protocol steps 6-9; idempotent. perf is stopped even when a step raises (a Ctrl-C in the end quiet)."""
        if self._stopped:
            return
        self._stopped = True
        try:
            self.t1 = time.monotonic()  # before the disable is sent, as #14 (window.py _close)
            try:
                self.acks[1] = self._perf.disable() if self._perf else 0.0
            except PerfLost as exc:
                self._lose(exc)
            r1 = self.run.reading(self.threads)
            long_form = self.case == "ask" or "product" in self.engines.values()
            self.quiet[1], self.quiet_s[1] = quiet(self.run.scrape, long_form=long_form, behind=self._behind)
            self.r1 = replace(r1, engines=self.run.scrape())
        finally:
            if self._perf is not None:
                perf, self._perf = self._perf, None
                status, self.perf_status = self.perf_status, "lost: interrupted while perf wrote its totals"
                try:
                    self.perf_totals, self.perf_status = perf.stop(), status
                except PerfLost as exc:
                    self.perf_status = f"lost: {exc}"

    def _behind(self, samples: tuple[Engine, ...]) -> str | None:
        """A counted engine whose request counter is short of what the bench sent (the short form's wait)."""
        before = {e.name: total(e, SUCCESS) or 0.0 for e in (self.r0.engines if self.r0 else ())}
        now = {e.name: total(e, SUCCESS) for e in samples}
        short = [f"{role}: {(now.get(name) or 0) - before.get(name, 0):g} of {c['requests']} requests"
                 for role, c in self.counts.items() if self.engines.get(role) == "counted"
                 and (name := self.run.facts.engines.get(role)) and now.get(name) is not None
                 and (now.get(name) or 0) - before.get(name, 0) < c["requests"]]  # fmt: skip
        return "; ".join(short) or None

    def _finish(self) -> None:
        try:
            self.stop()
        except BaseException as exc:
            self.fail(f"{type(exc).__name__}: {exc}"[:300])
            raise
        finally:
            self._record()

    def _record(self) -> None:
        """The record and its readings; an edge an exception prevented is a reading taken now (``missing_edges``)."""
        r1 = self.r1 or self.run.reading(self.threads)
        r0 = self.r0 or r1
        if missing := [name for name, r in (("r0", self.r0), ("r1", self.r1)) if r is None]:
            self.data["missing_edges"] = missing
        t1 = self.t1 or r1.mono_s
        self.data.setdefault("asked", self.units)
        record = Record(
            version=FORMAT_VERSION, seq=-1, name=self.name, case=self.case, started_wall=self.started_wall,
            t0=self.t0 if self.r0 else t1, t1=t1, acks_s=(self.acks[0], self.acks[1]),
            quiet_s=(self.quiet_s[0], self.quiet_s[1]),
            engines=self.engines, counts=self.counts, busy=self.busy_intervals, units=self.delivered or 0.0,
            unit=self.unit, perf=self.perf_status, data=self.data, error=self.error,
            quiet=(self.quiet[0], self.quiet[1]),
        )  # fmt: skip
        found = checks.validate(record, r0, r1, self.run.facts)
        self.data["validity"] = {"status": found.status, "reasons": list(found.reasons), "w1": to_json(found.w1)}
        seq = self.run.append(record, r0, r1, self.perf_totals)
        self.record = replace(record, seq=seq)


@contextmanager
def measure(  # pylint: disable=too-many-arguments
    name: str, run: Bench, *, case: str, engines: Mapping[str, Role] | None = None, units: float = 0.0,
            unit: str = "") -> Iterator[Measurement]:  # fmt: skip
    """One measured block. ``engines`` maps a role to "counted" or "product"; every other engine must not move.
    ``units`` is what the block asks for; ``m.deliver`` adds what was done (the record's units)."""
    m = Measurement(run, name, case, engines or {}, units, unit)
    try:
        m._start()  # pylint: disable=protected-access
        yield m
    except BaseException as exc:
        m.fail(f"{type(exc).__name__}: {exc}"[:300])
        raise
    finally:
        m._finish()  # pylint: disable=protected-access
