# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""How fast each hosted model has been on this machine, and the deadline that follows from it.

A fixed deadline is right on one machine and wrong on the next: the same model can be ten times slower on a
small CPU than on a large one, and a larger model slower again. So a hosted call's deadline is **computed**:
from how long this model has taken here, for this amount of work, times a safety margin. The only fixed numbers
are the margin and two rails (`DeadlinePolicy`), and they mean the same on every machine.

What is measured is a whole call: `units` of work (images for a caption call, seconds of audio for a
transcription) took `seconds`. A call that ran out of time is kept too, as "at least this long", so one estimate
that was too low raises the next deadline instead of failing the same way again.
"""

from __future__ import annotations

import json
import math
import os
from collections import deque
from collections.abc import Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from statistics import quantiles
from tempfile import NamedTemporaryFile
from threading import Lock

#: How many recent calls one estimate is built from. Recent rather than all, so a machine that got busier or
#: a model that was redeployed is reflected within a few dozen calls.
WINDOW = 64

#: How much longer than it ran a timed-out call is assumed to need. Above 1 so the next deadline is larger
#: than the one that failed, and not so large that one slow call makes every later deadline enormous.
TIMED_OUT_INFLATION = 1.5

#: A call with fewer units than this fraction of the largest call is a sliver: all overhead, no information
#: about the cost per unit.
SLIVER = 0.01


@dataclass(frozen=True)
class Observation:
    """One call: `units` of work took `seconds`, or ran `seconds` and did not finish."""

    units: float
    seconds: float
    finished: bool = True


@dataclass(frozen=True)
class Estimate:
    """A prediction of `overhead_seconds + units * seconds_per_unit`, already at the slow end of what ran."""

    overhead_seconds: float
    seconds_per_unit: float
    observations: int

    def seconds_for(self, units: float) -> float:
        return self.overhead_seconds + units * self.seconds_per_unit

    def units_within(self, seconds: float) -> int:
        """The most whole units predicted to fit in `seconds`, never below zero."""
        if self.seconds_per_unit <= 0:
            return 0 if seconds < self.overhead_seconds else 1_000_000
        return max(0, math.floor((seconds - self.overhead_seconds) / self.seconds_per_unit))


def estimate(observations: Iterable[Observation]) -> Estimate | None:
    """Fit `overhead + units * cost` to recent calls and move it to their slow end, or None with no data.

    A least-squares line where the calls differ in size, a plain rate (total seconds over total units) otherwise
    or when that line would have a negative slope or overhead. The line is then scaled by the 90th percentile of
    how far each finished call ran past it (slivers excepted), so the prediction is what a slow call takes
    rather than an average one. A call that timed out must then be predicted at least `TIMED_OUT_INFLATION`
    times as long as it ran, which raises the estimate when the margin was too small.
    """
    calls = [o for o in observations if 0 < o.units < math.inf and 0 < o.seconds < math.inf]
    if not calls:
        return None
    finished = [o for o in calls if o.finished]
    overhead, cost = _line(finished or [Observation(o.units, o.seconds * TIMED_OUT_INFLATION) for o in calls])
    slow = 1.0
    if finished:
        # A sliver (under 1% of the largest call) is nearly all fixed overhead, so its seconds per unit says
        # nothing about the cost of a real unit and is left out of the slow end.
        biggest = max(o.units for o in finished)
        ratios = sorted(
            o.seconds / max(overhead + o.units * cost, 1e-9) for o in finished if o.units >= SLIVER * biggest
        )
        # Inclusive, so a small sample's 90th percentile stays within what was actually measured.
        slow = max(1.0, ratios[-1] if len(ratios) < 4 else quantiles(ratios, n=10, method="inclusive")[-1])
    for timed_out in (o for o in calls if not o.finished):
        needed = timed_out.seconds * TIMED_OUT_INFLATION
        predicted = (overhead + timed_out.units * cost) * slow
        if predicted < needed:
            slow *= needed / max(predicted, 1e-9)
    return Estimate(overhead * slow, cost * slow, len(calls))


def _line(calls: list[Observation]) -> tuple[float, float]:
    """The overhead and per-unit cost of a line through the calls, neither below zero."""
    sizes = {o.units for o in calls}
    if len(sizes) < 2:
        return 0.0, _rate(calls)
    n = len(calls)
    mean_units = sum(o.units for o in calls) / n
    mean_seconds = sum(o.seconds for o in calls) / n
    spread = sum((o.units - mean_units) ** 2 for o in calls)
    cost = sum((o.units - mean_units) * (o.seconds - mean_seconds) for o in calls) / spread
    if cost <= 0:
        # Bigger calls were not slower in this window: noise, so charge everything per unit.
        return 0.0, _rate(calls)
    overhead = mean_seconds - cost * mean_units
    if overhead < 0:
        return 0.0, _rate(calls)
    return overhead, cost


def _rate(calls: list[Observation]) -> float:
    """Seconds per unit over all the calls together: total time over total units.

    Not the worst single ratio: a call with almost no units (the tail of a cut file) is nearly all overhead, so
    its seconds per unit is huge and would be charged to every real unit. The slow end is left to `estimate`.
    """
    return sum(o.seconds for o in calls) / sum(o.units for o in calls)


@dataclass(frozen=True)
class DeadlinePolicy:
    """`clamp(factor * predicted + slack, floor, ceiling)` seconds; the same rule on every machine."""

    factor: float = 3.0
    slack_seconds: float = 10.0
    floor_seconds: float = 30.0
    ceiling_seconds: float = 3600.0

    def __post_init__(self) -> None:
        if not (self.factor >= 1 and self.slack_seconds >= 0 and 1 <= self.floor_seconds <= self.ceiling_seconds):
            raise ValueError("a deadline policy needs factor >= 1, slack >= 0 and 1 <= floor <= ceiling")

    def deadline_for(self, predicted_seconds: float | None) -> float:
        """The deadline for a call predicted to take `predicted_seconds`; the ceiling when nothing is known."""
        if predicted_seconds is None:
            return self.ceiling_seconds
        return min(self.ceiling_seconds, max(self.floor_seconds, self.factor * predicted_seconds + self.slack_seconds))


class DeadlineTooShort(Exception):
    """A call refused up front: its predicted time does not fit what it may use. The message says why."""


@dataclass(frozen=True)
class Admission:
    """What a call may spend: `deadline_seconds`, or a `refusal` explaining why it cannot fit."""

    deadline_seconds: float
    predicted_seconds: float | None
    refusal: str | None = None


def admit(
    policy: DeadlinePolicy,
    known: Estimate | None,
    units: float,
    budget_seconds: float | None,
    *,
    unit_name: str,
) -> Admission:
    """Decide a call's deadline, refusing up front when its predicted time cannot fit.

    A caller that names no budget gets the computed deadline. One that names a budget gets the shorter of
    the two, and is refused before any work when even the prediction is over its budget or over the
    ceiling: the call would only run out of time and lose what it had done. The refusal says how much work
    would fit, so the caller can split it.
    """
    predicted = None if known is None else known.seconds_for(units)
    deadline = policy.deadline_for(predicted)
    limit = policy.ceiling_seconds if budget_seconds is None else min(budget_seconds, policy.ceiling_seconds)
    if predicted is not None and predicted > limit:
        fits = known.units_within(limit) if known is not None else 0
        return Admission(
            deadline,
            predicted,
            refusal=(
                f"this call is predicted to take about {math.ceil(predicted)} s on this machine with this model, "
                f"more than the {math.floor(limit)} s it may use; about {fits} {unit_name} fit"
            ),
        )
    return Admission(deadline if budget_seconds is None else min(deadline, budget_seconds), predicted)


class SpeedBook:
    """Recent calls per key, optionally kept in a JSON file so a restart does not start from nothing.

    A key names everything that changes how fast a call runs: the tool, the model, how many requests run at
    once, and the CPUs this process may use. A changed key starts a new estimate rather than mixing two
    machines' numbers. Writes replace the file whole, so a reader never sees half of one, and are made while
    the book is held, so two calls finishing at once cannot leave the older snapshot on disk.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._calls: dict[str, deque[Observation]] = {}
        self._lock = Lock()
        if path is not None and path.exists():
            self._calls = _loaded(path)

    def estimate(self, key: str) -> Estimate | None:
        with self._lock:
            return estimate(self._calls.get(key, ()))

    def record(self, key: str, observation: Observation) -> None:
        # Written so that NaN fails too: a non-finite figure would poison every estimate from this key.
        if not (0 < observation.units < math.inf and 0 < observation.seconds < math.inf):
            return
        with self._lock:
            self._calls.setdefault(key, deque(maxlen=WINDOW)).append(observation)
            if self._path is not None:
                _saved(self._path, {name: list(calls) for name, calls in self._calls.items()})


def speed_key(tool: str, model: str, *, concurrency: int = 1, cpus: str | None = None) -> str:
    """The key one estimate is kept under; `cpus` defaults to this process's CPU set."""
    return f"{tool}|{model}|concurrency={concurrency}|cpus={cpus if cpus is not None else cpu_set()}"


def cpu_set() -> str:
    """This process's CPUs as a compact list such as `0-63,128-191`, or `unknown` where it cannot be read."""
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return "unknown"
    ranges: list[str] = []
    start = previous = cpus[0]
    for cpu in [*cpus[1:], None]:
        if cpu is not None and cpu == previous + 1:
            previous = cpu
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        if cpu is not None:
            start = previous = cpu
    return ",".join(ranges)


def _loaded(path: Path) -> dict[str, deque[Observation]]:
    """What the file held, or nothing when it is unreadable: a lost history only costs one cold start."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        return {
            key: deque(
                (
                    Observation(float(u), float(s), bool(f))
                    for u, s, f in calls
                    if math.isfinite(float(u)) and math.isfinite(float(s))
                ),
                maxlen=WINDOW,
            )
            for key, calls in document.get("calls", {}).items()
        }
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def _saved(path: Path, calls: Mapping[str, list[Observation]]) -> None:
    document = {"calls": {key: [[o.units, o.seconds, o.finished] for o in rows] for key, rows in calls.items()}}
    temporary: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8", suffix=".tmp") as handle:
            temporary = Path(handle.name)
            json.dump(document, handle, sort_keys=True)
        temporary.replace(path)
    except OSError:
        # Measuring is an optimisation: a read-only or full disk must never fail the call that measured, and a
        # half-written temporary file must not be left behind for every call that tries again.
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)
