# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The speed estimate behind every hosted call's deadline, and the deadline rule itself."""

import json
import math

import pytest

from media_mcp.inference import speed
from media_mcp.inference.speed import (
    DeadlinePolicy,
    Estimate,
    Observation,
    SpeedBook,
    admit,
    cpu_set,
    estimate,
    speed_key,
)


def test_nothing_measured_is_no_estimate() -> None:
    assert estimate([]) is None
    assert estimate([Observation(0, 3.0), Observation(4, 0.0)]) is None


def test_calls_of_one_size_give_a_rate() -> None:
    known = estimate([Observation(10, 20.0), Observation(10, 20.0)])

    assert known == Estimate(overhead_seconds=0.0, seconds_per_unit=2.0, observations=2)
    assert known is not None
    assert known.seconds_for(5) == 10.0


def test_calls_of_several_sizes_give_an_overhead_and_a_cost() -> None:
    known = estimate([Observation(1, 3.0), Observation(5, 7.0), Observation(9, 11.0)])

    assert known is not None
    assert known.overhead_seconds == pytest.approx(2.0)
    assert known.seconds_per_unit == pytest.approx(1.0)


def test_the_estimate_is_at_the_slow_end_of_what_ran() -> None:
    """Predicting the average would time out every slower-than-average call."""
    known = estimate([Observation(10, 10.0), Observation(10, 10.0), Observation(10, 16.0)])

    assert known is not None
    # One rate (the slowest per unit, 1.6 s) and no further scaling: every call fits under it.
    assert known.seconds_for(10) == pytest.approx(16.0)


def test_a_call_that_timed_out_raises_the_estimate_above_how_long_it_ran() -> None:
    finished = Observation(10, 10.0)
    timed_out = Observation(10, 30.0, finished=False)

    known = estimate([finished, timed_out])

    assert known is not None
    assert known.seconds_for(10) == pytest.approx(30.0 * speed.TIMED_OUT_INFLATION)


def test_only_timed_out_calls_still_give_an_estimate() -> None:
    known = estimate([Observation(4, 20.0, finished=False)])

    assert known is not None
    assert known.seconds_for(4) == pytest.approx(30.0)


@pytest.mark.parametrize(
    ("predicted", "deadline"),
    [
        (None, 3600.0),  # nothing measured yet: the ceiling
        (5.2, 30.0),  # a fast server: the floor
        (79.8, 249.4),  # a small laptop: 3 x 79.8 + 10
        (1290.0, 3600.0),  # a large model on that laptop: the ceiling
    ],
)
def test_the_deadline_is_three_times_the_prediction_plus_ten_seconds_within_the_rails(
    predicted: float | None, deadline: float
) -> None:
    assert DeadlinePolicy().deadline_for(predicted) == pytest.approx(deadline)


def test_a_policy_with_rails_that_contradict_each_other_is_refused() -> None:
    with pytest.raises(ValueError, match="floor <= ceiling"):
        DeadlinePolicy(floor_seconds=100, ceiling_seconds=50)
    with pytest.raises(ValueError, match="factor >= 1"):
        DeadlinePolicy(factor=0.5)


def test_a_call_with_no_budget_gets_the_computed_deadline() -> None:
    known = Estimate(overhead_seconds=3.0, seconds_per_unit=1.2, observations=8)

    admission = admit(DeadlinePolicy(), known, 64, None, unit_name="images")

    assert admission.refusal is None
    assert admission.predicted_seconds == pytest.approx(79.8)
    assert admission.deadline_seconds == pytest.approx(249.4)


@pytest.mark.security
def test_a_budget_shorter_than_the_prediction_is_refused_with_how_much_would_fit() -> None:
    known = Estimate(overhead_seconds=3.0, seconds_per_unit=1.2, observations=8)

    admission = admit(DeadlinePolicy(), known, 64, 60, unit_name="images")

    assert admission.refusal == (
        "this call is predicted to take about 80 s on this machine with this model, more than the 60 s it may "
        "use; about 47 images fit"
    )


def test_a_budget_longer_than_the_prediction_runs_under_the_shorter_of_the_two() -> None:
    known = Estimate(overhead_seconds=3.0, seconds_per_unit=1.2, observations=8)

    admission = admit(DeadlinePolicy(), known, 64, 120, unit_name="images")

    assert admission.refusal is None
    assert admission.deadline_seconds == 120


@pytest.mark.security
def test_a_call_predicted_past_the_ceiling_is_refused_even_without_a_budget() -> None:
    known = Estimate(overhead_seconds=0.0, seconds_per_unit=100.0, observations=3)

    admission = admit(DeadlinePolicy(ceiling_seconds=600), known, 10, None, unit_name="images")

    assert admission.refusal is not None
    assert "about 6 images fit" in admission.refusal


def test_with_nothing_measured_a_call_runs_under_the_ceiling_or_its_budget() -> None:
    assert admit(DeadlinePolicy(), None, 64, None, unit_name="images").deadline_seconds == 3600
    assert admit(DeadlinePolicy(), None, 64, 300, unit_name="images").deadline_seconds == 300


def test_the_speed_book_survives_a_restart(tmp_path) -> None:
    path = tmp_path / "state" / "inference-speed.json"
    book = SpeedBook(path)
    book.record("caption|model", Observation(10, 20.0))
    book.record("caption|model", Observation(10, 40.0, finished=False))

    reopened = SpeedBook(path)

    assert reopened.estimate("caption|model") == book.estimate("caption|model")
    assert reopened.estimate("another key") is None


def test_an_unreadable_speed_file_is_a_cold_start_not_a_failure(tmp_path) -> None:
    path = tmp_path / "inference-speed.json"
    path.write_text("{not json", encoding="utf-8")

    assert SpeedBook(path).estimate("caption|model") is None


def test_a_speed_file_that_cannot_be_written_never_fails_the_call(tmp_path) -> None:
    blocker = tmp_path / "a-file"
    blocker.write_text("", encoding="utf-8")
    book = SpeedBook(blocker / "inference-speed.json")

    book.record("caption|model", Observation(1, 1.0))

    assert book.estimate("caption|model") is not None


def test_a_write_that_fails_part_way_leaves_no_temporary_file(tmp_path, monkeypatch) -> None:
    def disk_full(*_args, **_kwargs) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(speed.json, "dump", disk_full)
    book = SpeedBook(tmp_path / "inference-speed.json")

    book.record("caption|model", Observation(1, 1.0))

    assert book.estimate("caption|model") is not None
    assert not list(tmp_path.iterdir())


def test_the_file_is_written_while_the_book_is_held(tmp_path, monkeypatch) -> None:
    """Two calls finishing at once could otherwise each take a snapshot and write them in the wrong order."""
    book = SpeedBook(tmp_path / "inference-speed.json")
    held: list[bool] = []
    write = speed._saved  # pylint: disable=protected-access  # the write is the thing under test

    def watched(path, calls) -> None:
        held.append(book._lock.locked())  # pylint: disable=protected-access
        write(path, calls)

    monkeypatch.setattr(speed, "_saved", watched)

    book.record("caption|model", Observation(1, 1.0))

    assert held == [True]


@pytest.mark.parametrize(
    "observation",
    [Observation(1, math.nan), Observation(1, math.inf), Observation(math.nan, 1.0), Observation(math.inf, 1.0)],
)
def test_a_non_finite_measurement_is_never_recorded(tmp_path, observation: Observation) -> None:
    path = tmp_path / "inference-speed.json"
    book = SpeedBook(path)

    book.record("key", observation)

    assert book.estimate("key") is None
    assert not path.exists()


def test_a_speed_book_keeps_only_recent_calls() -> None:
    book = SpeedBook()
    for _ in range(speed.WINDOW):
        book.record("key", Observation(1, 100.0))
    for _ in range(speed.WINDOW):
        book.record("key", Observation(1, 1.0))

    known = book.estimate("key")

    assert known is not None
    assert known.seconds_for(1) == pytest.approx(1.0)


def test_the_saved_file_holds_only_call_sizes_and_times(tmp_path) -> None:
    path = tmp_path / "inference-speed.json"
    SpeedBook(path).record("key", Observation(3, 4.5))

    assert json.loads(path.read_text(encoding="utf-8")) == {"calls": {"key": [[3, 4.5, True]]}}


def test_the_cpu_set_is_written_as_compact_ranges(monkeypatch) -> None:
    monkeypatch.setattr(speed.os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3, 8, 128, 129})

    assert cpu_set() == "0-3,8,128-129"
    assert speed_key("caption_image", "a-model", concurrency=4) == (
        "caption_image|a-model|concurrency=4|cpus=0-3,8,128-129"
    )


def test_a_small_samples_slow_end_never_exceeds_what_was_measured() -> None:
    calls = [Observation(10, 10.0), Observation(10, 10.0), Observation(10, 10.0), Observation(10, 20.0)]

    known = estimate(calls)

    assert known is not None
    assert known.seconds_for(10) <= 20.0


def test_a_sliver_of_a_call_does_not_make_every_unit_look_expensive() -> None:
    """A 0.000875 s-of-audio tail that took 0.39 s is overhead; it must not price 30 s of audio at hours."""
    calls = [
        Observation(10, 17.65),
        Observation(2, 0.413),
        Observation(2, 0.413),
        Observation(30, 3.38),
        Observation(30, 0.604),
        Observation(30, 0.658),
        Observation(0.000875, 0.391),
    ]

    known = estimate(calls)

    assert known is not None
    # Between the measured 30-unit calls and the slow first call, as before the sliver was recorded.
    assert 3.38 <= known.seconds_for(30) <= 60.0


def test_non_finite_numbers_in_the_speed_file_are_ignored(tmp_path) -> None:
    path = tmp_path / "inference-speed.json"
    path.write_text('{"calls": {"key": [[1, Infinity, true], [1, 2.0, true]]}}', encoding="utf-8")

    known = SpeedBook(path).estimate("key")

    assert known is not None
    assert known.seconds_for(1) == pytest.approx(2.0)


@pytest.mark.parametrize("seed", range(200))
def test_random_measurements_keep_the_estimates_promises(seed: int) -> None:
    import random  # pylint: disable=import-outside-toplevel  # only these cases draw at random

    rng = random.Random(seed)
    calls = [
        Observation(rng.choice([1, 2, 4, 8, 16, 32, 64]), rng.uniform(0.01, 300), finished=rng.random() > 0.2)
        for _ in range(rng.randint(1, 40))
    ]

    known = estimate(calls)

    assert known is not None
    assert math.isfinite(known.overhead_seconds) and known.overhead_seconds >= 0
    assert math.isfinite(known.seconds_per_unit) and known.seconds_per_unit > 0
    for call in calls:
        if not call.finished:
            assert known.seconds_for(call.units) >= call.seconds * speed.TIMED_OUT_INFLATION - 1e-6
    finished = [call for call in calls if call.finished]
    if len(finished) >= 10:
        fitting = sum(known.seconds_for(call.units) >= call.seconds - 1e-6 for call in finished)
        assert fitting >= 0.8 * len(finished), f"seed {seed}: only {fitting} of {len(finished)} predicted to fit"
    for budget in (1.0, 30.0, 600.0):
        fits = known.units_within(budget)
        assert fits == 0 or known.seconds_for(fits) <= budget + 1e-6
        admission = admit(DeadlinePolicy(), known, 16, budget, unit_name="images")
        assert (admission.refusal is not None) == (known.seconds_for(16) > budget)
