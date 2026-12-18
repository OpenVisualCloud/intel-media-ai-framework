# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The speech runs beside the frame windows: extract_audio first, then transcription and its indexing
on one side and the windows, one at a time, on the other."""

import asyncio
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest

from curation import plan as plans
from curation.jobs import LeaseLost
from curation.pipeline import CurationPipeline, JobCancelled, SourceRequest, UnitReport, run_together
from tests.fakes import GATES, SECOND, SOURCE_SHA256, SOURCE_URI, FakeMedia, FakeSearch, MemoryJob, media_error

SPEECH_60S = {"speech:0000", "speech:0001"}


async def until(condition: Callable[[], bool], timeout_s: float = 2.0) -> None:
    async with asyncio.timeout(timeout_s):
        while not condition():
            await asyncio.sleep(0.001)


@dataclass
class Paced:
    """A caller that hands over the event loop inside every call, as a network call does, and can
    hold a tool's calls, the nth call given its number, until a condition holds. A held call counts
    as in flight at its gate, as a slow upstream call would."""

    inner: Any
    holds: dict[str, Callable[[int], bool]] = field(default_factory=dict)
    started: Counter = field(default_factory=Counter)
    in_flight: Counter = field(default_factory=Counter)
    peak: Counter = field(default_factory=Counter)
    peak_total: int = 0
    order: list[str] = field(default_factory=list)
    cancelled: list[str] = field(default_factory=list)

    async def tool_names(self, timeout_s: float) -> frozenset[str] | None:
        return await self.inner.tool_names(timeout_s)

    async def call(self, tool: str, arguments: dict, timeout_s: float) -> dict:
        number = self.started[tool]
        self.started[tool] += 1
        self.order.append(tool)
        gate = GATES[tool]
        self.in_flight[gate] += 1
        self.peak[gate] = max(self.peak[gate], self.in_flight[gate])
        self.peak_total = max(self.peak_total, sum(self.in_flight.values()))
        try:
            await asyncio.sleep(0)
            hold = self.holds.get(tool)
            if hold is not None:
                await until(lambda: hold(number))
            return await self.inner.call(tool, arguments, timeout_s)
        except asyncio.CancelledError:
            self.cancelled.append(tool)
            raise
        finally:
            self.in_flight[gate] -= 1


@dataclass
class CancelWhen(MemoryJob):
    """A job whose cancel is requested once its finished units satisfy a condition."""

    when: Callable[[set[str]], bool] = lambda done: False

    async def cancelled(self) -> bool:
        return self.when(self.done)


@dataclass
class LosesLeaseAt(MemoryJob):
    """A job whose lease is lost to another worker when it records the given unit."""

    unit: str = ""

    async def finish_unit(self, unit: str, report: UnitReport) -> None:
        if unit == self.unit:
            raise LeaseLost(self.job_id)
        await super().finish_unit(unit, report)


def _pipeline(media, search, job, plan: str = "full") -> CurationPipeline:
    return CurationPipeline(media, search, job, SourceRequest(SOURCE_URI, SOURCE_SHA256), plans.resolve(plan), 60)


def _units(job: MemoryJob) -> list[str]:
    return [unit for unit, _ in job.reports if unit is not None]


async def test_speech_and_frames_are_in_flight_at_the_same_time():
    # The first caption and the first transcription are each held until the other has started, so
    # both are in flight at once. One side after the other, the first held call times out.
    media = Paced(FakeMedia())
    media.holds = {
        "caption_image": lambda n: n > 0 or media.started["transcribe_audio"] > 0,
        "transcribe_audio": lambda n: n > 0 or media.started["caption_image"] > 0,
    }
    job = MemoryJob()
    await _pipeline(media, FakeSearch(), job).run()
    assert media.peak_total == 2
    assert job.done == {"frames:0000", *SPEECH_60S}
    assert job.total("indexed") == 60 + 2 * 2


async def test_speech_is_searchable_before_the_first_frame_window_finishes():
    job = MemoryJob()
    media = Paced(FakeMedia(), holds={"caption_image": lambda n: SPEECH_60S <= job.done})
    search = FakeSearch()
    await _pipeline(media, search, job).run()
    assert _units(job) == [*sorted(SPEECH_60S), "frames:0000"]
    assert next(iter(search.moments)).startswith("segment:")


async def test_audio_is_extracted_before_the_frames_and_no_two_calls_meet_at_a_gate():
    media = Paced(FakeMedia(duration_ns=200 * SECOND))
    job = MemoryJob()
    await _pipeline(media, FakeSearch(), job).run()
    assert media.order[:3] == ["probe_video", "extract_audio", "sample_frames"]
    assert media.peak_total >= 2, "the speech never ran beside the frames"
    assert {gate: media.peak[gate] for gate in ("media", "caption", "transcribe")} == {
        "media": 1,
        "caption": 1,
        "transcribe": 1,
    }
    assert job.done == {"frames:0000", "frames:0001", *(f"speech:{n:04d}" for n in range(7))}


async def test_a_cancel_stops_each_side_at_its_next_unit_and_records_the_unit_in_flight():
    # The second transcription is in flight when the cancel is requested, and finishes first.
    job = CancelWhen(when=lambda done: "frames:0000" in done)
    media = Paced(FakeMedia(duration_ns=200 * SECOND))
    media.holds = {
        "caption_image": lambda n: media.started["transcribe_audio"] >= 2,
        "transcribe_audio": lambda n: n == 0 or "frames:0000" in job.done,
    }
    with pytest.raises(JobCancelled):
        await _pipeline(media, FakeSearch(), job).run()
    assert job.done == {"frames:0000", "speech:0000", "speech:0001"}
    assert media.started["sample_frames"] == 1
    assert media.started["transcribe_audio"] == 2
    assert not media.cancelled


async def test_a_failed_speech_unit_fails_only_itself_while_the_frames_go_on():
    media = Paced(
        FakeMedia(scripted={"transcribe_audio": [media_error("transcribe_audio", "ASR_FAILED", False)]}),
    )
    job = MemoryJob()
    await _pipeline(media, FakeSearch(), job).run()
    assert job.done == {"frames:0000", *SPEECH_60S}
    assert [(e["unit"], e["code"]) for e in job.errors()] == [("speech:0000", "ASR_FAILED")]
    assert job.total("indexed") == 60 + 2


async def test_a_failed_frame_window_fails_only_itself_while_the_speech_goes_on():
    media = Paced(
        FakeMedia(
            duration_ns=200 * SECOND,
            scripted={"sample_frames": [media_error("sample_frames", "UNSUPPORTED_MEDIA", False)]},
        )
    )
    job = MemoryJob()
    await _pipeline(media, FakeSearch(), job).run()
    assert job.done == {"frames:0000", "frames:0001", *(f"speech:{n:04d}" for n in range(7))}
    assert [(e["unit"], e["code"]) for e in job.errors()] == [("frames:0000", "UNSUPPORTED_MEDIA")]
    assert job.total("indexed") == (200 - 128) + 7 * 2


async def test_a_lost_lease_on_one_side_stops_the_other_at_once_and_is_raised_as_itself():
    job = LosesLeaseAt(unit="speech:0000")
    media = Paced(FakeMedia(), holds={"caption_image": lambda n: False})
    with pytest.raises(LeaseLost):
        await _pipeline(media, FakeSearch(), job).run()
    assert media.cancelled == ["caption_image"]
    assert job.done == set()


async def test_an_interrupted_job_resumes_each_side_from_its_last_finished_unit():
    job = MemoryJob()
    media = Paced(FakeMedia(), holds={"caption_image": lambda n: False})
    run = asyncio.ensure_future(_pipeline(media, FakeSearch(), job).run())
    await until(lambda: SPEECH_60S <= job.done)
    run.cancel()  # as the worker does when the server stops
    with pytest.raises(asyncio.CancelledError):
        await run
    assert media.cancelled == ["caption_image"]
    assert job.done == SPEECH_60S
    first = media.inner

    resumed = FakeMedia()
    await _pipeline(resumed, FakeSearch(), job).run()
    assert resumed.calls_to("transcribe_audio") == []
    assert [c["idempotency_key"] for c in resumed.calls_to("extract_audio")] == [
        c["idempotency_key"] for c in first.calls_to("extract_audio")
    ]
    assert [c["idempotency_key"] for c in resumed.calls_to("sample_frames")] == [
        c["idempotency_key"] for c in first.calls_to("sample_frames")
    ]
    assert sorted(_units(job)) == sorted(["frames:0000", *SPEECH_60S])
    assert job.total("indexed") == 60 + 2 * 2


async def test_run_together_raises_a_failure_over_a_cancel_seen_first():
    async def sees_the_cancel() -> None:
        raise JobCancelled()

    async def fails_finishing_its_unit() -> None:
        await asyncio.sleep(0)
        raise LeaseLost("cur_test")

    with pytest.raises(LeaseLost):
        await run_together(sees_the_cancel(), fails_finishing_its_unit())


@pytest.mark.parametrize("frames_first", [True, False])
async def test_run_together_raises_the_first_sides_failure_and_logs_the_other(frames_first, caplog):
    """Both sides failing in one round raise the failure of the side passed first, whatever order the
    event loop reports them in, and the other is logged rather than absorbed without a word."""

    async def frames_side() -> None:
        raise RuntimeError("the frames side failed")

    async def speech_side() -> None:
        raise LeaseLost("cur_test")

    sides = (frames_side(), speech_side()) if frames_first else (speech_side(), frames_side())
    with caplog.at_level("WARNING", logger="curation.pipeline"), pytest.raises((RuntimeError, LeaseLost)) as raised:
        await run_together(*sides)

    assert isinstance(raised.value, RuntimeError if frames_first else LeaseLost)
    other = "cur_test" if frames_first else "the frames side failed"
    assert any(other in record.getMessage() for record in caplog.records)
