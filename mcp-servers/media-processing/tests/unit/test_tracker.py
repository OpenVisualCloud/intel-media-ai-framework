# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The tracker `track_objects` runs per analysed frame: a pure port of the PoC's T2 tracker.

Every case is synthetic and committed, and needs nothing.
"""

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

import itertools
from collections.abc import Sequence
from typing import cast

import numpy as np
import pytest

from media_mcp.pipelines.tracker import (
    FrameDetections,
    Tracker,
    TrackerParameters,
    assign_minimum_cost,
)


def _frame(
    boxes: Sequence[Sequence[float]],
    confidences: Sequence[float] | None = None,
    embeddings: Sequence[Sequence[float]] | None = None,
    groups: list[str | None] | None = None,
) -> FrameDetections:
    count = len(boxes)
    return FrameDetections(
        boxes=np.asarray(boxes, np.float32).reshape(count, 4),
        confidences=np.asarray(confidences if confidences is not None else [0.9] * count),
        embeddings=None if embeddings is None else _unit(np.asarray(embeddings, np.float32)),
        groups=tuple(groups if groups is not None else [None] * count),
    )


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _ids(result: list[tuple[int, int]], count: int) -> list[int]:
    """Track identifier per detection index, 0 for a detection no track took."""
    ids = [0] * count
    for track_id, index in result:
        ids[index] = track_id
    return ids


def _brute_force_cost(cost: np.ndarray) -> float:
    rows, cols = cost.shape
    if rows <= cols:
        return min(
            sum(cost[row, col] for row, col in zip(range(rows), chosen))
            for chosen in itertools.permutations(range(cols), rows)
        )
    return _brute_force_cost(cost.T)


def test_the_assignment_is_a_minimum_cost_matching_of_the_smaller_side() -> None:
    generator = np.random.default_rng(7)
    for _ in range(200):
        shape = tuple(generator.integers(1, 6, size=2))
        # Small integers make ties common, which is where two correct solvers can disagree.
        cost = generator.integers(0, 4, size=shape).astype(float)
        rows, cols = assign_minimum_cost(cost)

        assert len(rows) == min(shape)
        assert len(set(rows)) == len(rows) and len(set(cols)) == len(cols)
        assert list(rows) == sorted(rows)
        assert cost[rows, cols].sum() == pytest.approx(_brute_force_cost(cost))


def test_the_assignment_of_a_constant_matrix_is_the_identity() -> None:
    """The tie-break the PoC's solver documents: a constant cost assigns row i to column i."""
    rows, cols = assign_minimum_cost(np.ones((4, 5)))
    assert (list(rows), list(cols)) == ([0, 1, 2, 3], [0, 1, 2, 3])


def test_an_empty_matrix_assigns_nothing() -> None:
    assert assign_minimum_cost(np.zeros((0, 3))) == ([], [])


def test_a_walking_person_keeps_one_identity_and_a_newcomer_gets_the_next() -> None:
    tracker = Tracker()
    for frame in range(10):
        result = tracker.step(frame, _frame([[100 + 5 * frame, 200, 50, 150]]), None)
        assert _ids(result, 1) == [1]

    result = tracker.step(10, _frame([[150, 200, 50, 150], [900, 200, 50, 150]]), None)
    assert _ids(result, 2) == [1, 2]


def test_a_low_confidence_detection_never_starts_a_track() -> None:
    parameters = TrackerParameters()
    tracker = Tracker(parameters)
    below_birth = (parameters.high_confidence + parameters.birth_confidence) / 2
    result = tracker.step(0, _frame([[100, 200, 50, 150]], [below_birth]), None)
    assert result == []


def test_a_low_confidence_detection_continues_a_track_seen_last_frame() -> None:
    """ByteTrack's second stage: a weak box keeps a track alive, but only the frame after."""
    parameters = TrackerParameters()
    weak = (parameters.low_confidence + parameters.high_confidence) / 2
    tracker = Tracker(parameters)
    tracker.step(0, _frame([[100, 200, 50, 150]]), None)
    assert _ids(tracker.step(1, _frame([[102, 200, 50, 150]], [weak]), None), 1) == [1]

    tracker.step(2, _frame([]), None)
    assert tracker.step(3, _frame([[104, 200, 50, 150]], [weak]), None) == []


def test_a_track_survives_an_occlusion_up_to_max_age_and_ends_after_it() -> None:
    parameters = TrackerParameters()
    box = [[400, 300, 60, 180]]

    short = Tracker(parameters)
    short.step(0, _frame(box), None)
    for frame in range(1, parameters.max_age):
        short.step(frame, _frame([]), None)
    assert _ids(short.step(parameters.max_age, _frame(box), None), 1) == [1]

    long = Tracker(parameters)
    long.step(0, _frame(box), None)
    for frame in range(1, parameters.max_age + 1):
        long.step(frame, _frame([]), None)
    assert _ids(long.step(parameters.max_age + 1, _frame(box), None), 1) == [2]


def test_two_people_crossing_keep_their_identities_by_appearance() -> None:
    """Two people walk through each other. Where their boxes overlap, IoU alone is ambiguous; the
    appearance term is what holds each identity to its own person.
    """
    red, blue = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]
    tracker = Tracker()
    seen: dict[int, set[str]] = {}
    for frame in range(21):
        left = 100 + 20 * frame
        right = 500 - 20 * frame
        result = tracker.step(
            frame,
            _frame([[left, 200, 50, 150], [right, 200, 50, 150]], embeddings=[red, blue]),
            None,
        )
        for track_id, index in result:
            seen.setdefault(track_id, set()).add(("red", "blue")[index])
    assert seen == {1: {"red"}, 2: {"blue"}}


def test_a_group_gate_refuses_a_detection_of_the_other_group() -> None:
    parameters = TrackerParameters()
    tracker = Tracker(parameters)
    for frame in range(parameters.min_group_votes):
        tracker.step(frame, _frame([[100, 200, 50, 150]], groups=["A"]), None)

    result = tracker.step(parameters.min_group_votes, _frame([[100, 200, 50, 150]], groups=["B"]), None)
    assert _ids(result, 1) == [2]

    ungated = Tracker(TrackerParameters(group_gate=False))
    for frame in range(parameters.min_group_votes):
        ungated.step(frame, _frame([[100, 200, 50, 150]], groups=["A"]), None)
    result = ungated.step(parameters.min_group_votes, _frame([[100, 200, 50, 150]], groups=["B"]), None)
    assert _ids(result, 1) == [1]


def test_camera_motion_carries_a_track_through_a_pan() -> None:
    """The picture pans 200 pixels left in one frame; without the affine the box would not overlap."""
    pan = np.array([[1.0, 0.0, -200.0], [0.0, 1.0, 0.0]])
    tracker = Tracker()
    tracker.step(0, _frame([[600, 200, 50, 150]]), None)
    assert _ids(tracker.step(1, _frame([[400, 200, 50, 150]]), pan), 1) == [1]

    blind = Tracker(TrackerParameters(camera_motion=False))
    blind.step(0, _frame([[600, 200, 50, 150]]), None)
    assert _ids(blind.step(1, _frame([[400, 200, 50, 150]]), pan), 1) == [2]


def test_the_same_detections_give_the_same_tracks() -> None:
    generator = np.random.default_rng(11)
    frames = [
        _frame(
            cast(
                list[list[float]],
                (generator.uniform(0, 1500, size=(6, 4)) * [1, 0.5, 0.05, 0.12] + [0, 0, 40, 120]).tolist(),
            ),
            cast(list[float], generator.uniform(0.25, 1, size=6).tolist()),
            cast(list[list[float]], generator.normal(size=(6, 8)).tolist()),
        )
        for _ in range(30)
    ]

    def run() -> list[list[tuple[int, int]]]:
        tracker = Tracker()
        return [tracker.step(index, frame, None) for index, frame in enumerate(frames)]

    assert run() == run()
