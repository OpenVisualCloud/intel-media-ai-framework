# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tracking by detection: the per-frame association `track_objects` runs over a detector's boxes.

A port of the proof of concept's T2 tracker, with T2's parameters, which is
BoT-SORT and ByteTrack association reimplemented in numpy. Per analysed frame:

1. every live track's constant-velocity Kalman filter predicts, and is then moved by the camera's
   motion since the previous frame, so a pan does not read as everyone running;
2. confident detections are matched to every live track, at a cost of the smaller of IoU distance and
   appearance distance where the appearance is close, under gates on IoU or centre distance, height
   ratio, appearance rejection, and group;
3. weak detections are matched by IoU alone to the tracks the first stage left that were seen in the
   previous frame, which keeps a briefly faint person rather than starting someone new;
4. confident enough unmatched detections start tracks, and a track unseen for more than `max_age`
   frames ends.

**Pure and deterministic**: no clock, no randomness, no I/O, and the same detections in the same
order give the same identifiers. The assignment solver is ported line for line from the shortest
augmenting path solver the PoC called through `scipy.optimize.linear_sum_assignment`, because two
correct solvers can break a tie differently, and a tie broken differently is a different identity.

**Run it in pixel coordinates.** Its noise model scales every axis by the box height and its centre
gate divides a Euclidean distance by that height, so neither is invariant to scaling the axes
separately: normalized boxes on a 16:9 frame would track differently from the same boxes in pixels.

The PoC also masked the bottom-left of Bristol's picture out of its camera-motion estimate, where the
broadcast's score overlay sits. That estimate is the pipeline's, not this module's: here the affine is
an input, and the request names any regions to exclude.
"""

from dataclasses import dataclass
from math import inf
from typing import cast

import numpy as np

#: The association algorithm and its parameters as one identifier, for the result's lineage. Bump it
#: whenever a default below or the association changes, since either changes identities.
TRACKER_ID = "botsort-bytetrack-t2-v1"

#: The cost of a forbidden pairing. Finite, as the PoC's was, so the solver always completes; a pairing
#: at this cost is discarded after assignment rather than accepted.
FORBIDDEN = 1e6


@dataclass(frozen=True)
class TrackerParameters:
    """The PoC's T2 parameters, which are the defaults: tuned on Bristol's first dev window only."""

    high_confidence: float = 0.4
    low_confidence: float = 0.25
    birth_confidence: float = 0.45
    iou_gate: float = 0.2
    appearance_gate: float = 0.15
    appearance_reject: float | None = 0.25
    centre_gate: float = 0.6
    height_ratio_gate: float = 1.6
    max_age: int = 30
    min_group_votes: int = 3
    group_gate: bool = True
    appearance_momentum: float = 0.9
    camera_motion: bool = True


@dataclass(frozen=True)
class FrameDetections:
    """One analysed frame's detections, in the detector's order.

    `boxes` are (x, y, width, height) in pixels. `embeddings`, when present, are unit-length re-ID
    vectors, one row per box. `groups` is a label per box — a kit colour, say — or None where the box
    abstains; a track takes the label most of its boxes carried, and once it has one, the group gate
    refuses a box carrying another.
    """

    boxes: np.ndarray
    confidences: np.ndarray
    embeddings: np.ndarray | None
    groups: tuple[str | None, ...]


def assign_minimum_cost(cost: np.ndarray) -> tuple[list[int], list[int]]:
    """A minimum-cost matching of every row or every column, whichever side is smaller.

    The rectangular shortest augmenting path algorithm (Crouse, 2016) exactly as SciPy implements it,
    down to its tie-breaks: columns are scanned in reverse, and a tie prefers a column that ends the
    path. Returns the matched rows in ascending order and their columns.
    """
    rows, cols = cost.shape
    if rows == 0 or cols == 0:
        return [], []
    transposed = cols < rows
    matrix = cast(list[list[float]], (cost.T if transposed else cost).tolist())
    col4row = _solve(matrix)
    if not transposed:
        return list(range(len(col4row))), col4row
    pairs = sorted((row, col) for col, row in enumerate(col4row))
    return [row for row, _ in pairs], [col for _, col in pairs]


def _solve(cost: list[list[float]]) -> list[int]:
    """Assign every row of a matrix with no more rows than columns, returning each row's column."""
    rows, cols = len(cost), len(cost[0])
    u = [0.0] * rows
    v = [0.0] * cols
    col4row = [-1] * rows
    row4col = [-1] * cols
    for current in range(rows):
        path, shortest, rows_seen, cols_seen, sink, min_val = _augmenting_path(cost, u, v, row4col, current)
        u[current] += min_val
        for row in range(rows):
            if rows_seen[row] and row != current:
                u[row] += min_val - shortest[col4row[row]]
        for col in range(cols):
            if cols_seen[col]:
                v[col] -= min_val - shortest[col]
        col = sink
        while True:
            row = path[col]
            row4col[col] = row
            col4row[row], col = col, col4row[row]
            if row == current:
                break
    return col4row


def _augmenting_path(
    cost: list[list[float]], u: list[float], v: list[float], row4col: list[int], row: int
) -> tuple[list[int], list[float], list[bool], list[bool], int, float]:
    cols = len(cost[0])
    path = [-1] * cols
    shortest = [inf] * cols
    rows_seen = [False] * len(cost)
    cols_seen = [False] * cols
    remaining = [cols - offset - 1 for offset in range(cols)]
    min_val = 0.0
    sink = -1
    while sink == -1:
        rows_seen[row] = True
        index, lowest = -1, inf
        for position, col in enumerate(remaining):
            reduced = min_val + cost[row][col] - u[row] - v[col]
            if reduced < shortest[col]:
                path[col] = row
                shortest[col] = reduced
            if shortest[col] < lowest or (shortest[col] == lowest and row4col[col] == -1):
                lowest = shortest[col]
                index = position
        min_val = lowest
        col = remaining[index]
        if row4col[col] == -1:
            sink = col
        else:
            row = row4col[col]
        cols_seen[col] = True
        remaining[index] = remaining[-1]
        remaining.pop()
    return path, shortest, rows_seen, cols_seen, sink, min_val


def _box_to_state(box: np.ndarray) -> np.ndarray:
    x, y, width, height = box
    return np.array([x + width / 2, y + height / 2, width, height], np.float64)


def _state_to_box(state: np.ndarray) -> np.ndarray:
    centre_x, centre_y, width, height = state[:4]
    return np.array([centre_x - width / 2, centre_y - height / 2, width, height])


def _iou(first: list[np.ndarray], second: list[np.ndarray]) -> np.ndarray:
    if len(first) == 0 or len(second) == 0:
        return np.zeros((len(first), len(second)))
    a = np.asarray(first, float)
    b = np.asarray(second, float)
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    width = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(ax1[:, None], bx1[None]), 0, None)
    height = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(ay1[:, None], by1[None]), 0, None)
    overlap = width * height
    return overlap / (a[:, 2:3] * a[:, 3:4] + (b[:, 2] * b[:, 3])[None] - overlap + 1e-9)


class _KalmanFilter:
    """Constant velocity on (centre x, centre y, width, height), noise scaled by height (SORT's)."""

    def __init__(self, state: np.ndarray) -> None:
        # pylint: disable=invalid-name  # the filter's textbook matrix names, x, P, F and H
        self.x = np.r_[state, np.zeros(4)]
        height = state[3]
        self.P = np.diag(np.r_[[2 * 0.05 * height] * 4, [10 * 0.00625 * height] * 4] ** 2)
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)
        self.H = np.eye(4, 8)

    def predict(self) -> None:
        height = self.x[3]
        noise = np.diag(np.r_[[0.05 * height] * 4, [0.00625 * height] * 4] ** 2)
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + noise

    def warp(self, affine: np.ndarray) -> None:
        """Move position, size and velocity by a 2x3 camera affine."""
        linear, shift = affine[:, :2], affine[:, 2]
        scale = np.sqrt(abs(np.linalg.det(linear)))
        self.x[:2] = linear @ self.x[:2] + shift
        self.x[4:6] = linear @ self.x[4:6]
        self.x[2:4] *= scale
        self.x[6:8] *= scale
        motion = np.eye(8)
        motion[:2, :2] = linear
        motion[4:6, 4:6] = linear
        self.P = motion @ self.P @ motion.T

    def update(self, state: np.ndarray) -> None:
        height = self.x[3]
        noise = np.diag([0.05 * height] * 4) ** 2
        innovation = self.H @ self.P @ self.H.T + noise
        gain = self.P @ self.H.T @ np.linalg.inv(innovation)
        self.x = self.x + gain @ (state - self.H @ self.x)
        self.P = (np.eye(8) - gain @ self.H) @ self.P


class _Track:
    def __init__(
        self, track_id: int, frame: int, box: np.ndarray, embedding: np.ndarray | None, group: str | None
    ) -> None:
        self.id = track_id
        self.filter = _KalmanFilter(_box_to_state(box))
        self.embedding = None if embedding is None else embedding.copy()
        self.last = frame
        self.votes: dict[str, int] = {}
        self.vote(group)

    def vote(self, group: str | None) -> None:
        if group is not None:
            self.votes[group] = self.votes.get(group, 0) + 1

    def group(self, min_votes: int) -> str | None:
        """The group most boxes carried, once there are enough votes and it holds 60% of them."""
        total = sum(self.votes.values())
        if total < min_votes:
            return None
        leader = max(self.votes, key=self.votes.__getitem__)
        return leader if self.votes[leader] >= 0.6 * total else None


@dataclass
class _FrameState:
    """What every stage of one frame's association reads, and the matches it accumulates."""

    frame: int
    detections: FrameDetections
    boxes: list[np.ndarray]
    matches: list[tuple[int, int]]


class Tracker:
    """Identities across the frames of one call. Identifiers count from 1 per tracker."""

    def __init__(self, parameters: TrackerParameters = TrackerParameters()) -> None:
        self.parameters = parameters
        self._tracks: list[_Track] = []
        self._next_id = 1

    def step(self, frame: int, detections: FrameDetections, camera_affine: np.ndarray | None) -> list[tuple[int, int]]:
        """Associate one frame, returning (track identifier, detection index) for every kept box.

        `frame` is the analysed frame's index, counting from 0 with no gaps, and `camera_affine` the
        2x3 pixel motion from the previous analysed frame into this one, or None where there is none.
        """
        p = self.parameters
        state = _FrameState(frame, detections, [np.asarray(box, float) for box in detections.boxes], [])
        confidences = np.asarray(detections.confidences)
        live = [track for track in self._tracks if frame - track.last <= p.max_age]
        self._tracks = live
        for track in live:
            track.filter.predict()
            if camera_affine is not None and p.camera_motion:
                track.filter.warp(camera_affine)
        count = len(state.boxes)
        high = [j for j in range(count) if confidences[j] >= p.high_confidence]
        low = [j for j in range(count) if p.low_confidence <= confidences[j] < p.high_confidence]

        unmatched, unclaimed = self._match(live, high, state, use_appearance=True)
        recent = [track for track in unmatched if track.last == frame - 1]
        self._match(recent, low, state, use_appearance=False)
        for j in unclaimed:
            if confidences[j] >= p.birth_confidence:
                state.matches.append((self._birth(state, j), j))
        return state.matches

    def _match(
        self, tracks: list[_Track], indices: list[int], state: _FrameState, use_appearance: bool
    ) -> tuple[list[_Track], list[int]]:
        """Assign `indices` to `tracks`, update the matched, and return the unmatched of each side."""
        detections = state.detections
        embeddings = None
        if use_appearance and detections.embeddings is not None:
            embeddings = detections.embeddings[indices]
        groups = [detections.groups[j] for j in indices]
        cost = self._cost(tracks, [state.boxes[j] for j in indices], embeddings, groups)
        rows, cols = assign_minimum_cost(np.minimum(cost, FORBIDDEN))
        pairs = [(row, col) for row, col in zip(rows, cols) if cost[row, col] < FORBIDDEN]
        for row, col in pairs:
            self._update(tracks[row], state, indices[col])
            state.matches.append((tracks[row].id, indices[col]))
        taken_rows = {row for row, _ in pairs}
        taken_cols = {col for _, col in pairs}
        return (
            [track for row, track in enumerate(tracks) if row not in taken_rows],
            [j for col, j in enumerate(indices) if col not in taken_cols],
        )

    def _cost(
        self,
        tracks: list[_Track],
        boxes: list[np.ndarray],
        embeddings: np.ndarray | None,
        groups: list[str | None],
    ) -> np.ndarray:
        """BoT-SORT's cost: IoU distance, or the appearance distance where that is smaller and close.

        A close appearance also admits a pair IoU would not, if the centres lie within `centre_gate`
        predicted heights — which is what bridges motion fast enough to empty the IoU.
        """
        p = self.parameters
        predicted = [_state_to_box(track.filter.x) for track in tracks]
        iou_distance = 1 - _iou(predicted, boxes)
        cost = iou_distance.copy()
        near = iou_distance <= 1 - p.iou_gate
        if embeddings is not None and len(tracks) and len(boxes):
            distance, centre_distance = _appearance_distances(tracks, predicted, boxes, embeddings)
            close = distance <= p.appearance_gate
            near = near | (close & (centre_distance <= p.centre_gate))
            cost = np.where(close, np.minimum(iou_distance, distance), iou_distance)
            if p.appearance_reject is not None:
                near &= distance <= p.appearance_reject
        cost[~near] = FORBIDDEN
        predicted_height = np.array([box[3] for box in predicted])[:, None]
        box_height = np.array([box[3] for box in boxes])[None]
        ratio = np.maximum(predicted_height / box_height, box_height / predicted_height)
        cost[ratio > p.height_ratio_gate] = FORBIDDEN
        cost[self._group_conflicts(tracks, groups)] = FORBIDDEN
        return cost

    def _group_conflicts(self, tracks: list[_Track], groups: list[str | None]) -> np.ndarray:
        conflicts = np.zeros((len(tracks), len(groups)), bool)
        if not self.parameters.group_gate:
            return conflicts
        for row, track in enumerate(tracks):
            settled = track.group(self.parameters.min_group_votes)
            if settled is None:
                continue
            for col, group in enumerate(groups):
                conflicts[row, col] = group is not None and group != settled
        return conflicts

    def _update(self, track: _Track, state: _FrameState, index: int) -> None:
        detections = state.detections
        track.filter.update(_box_to_state(state.boxes[index]))
        track.last = state.frame
        track.vote(detections.groups[index])
        if detections.embeddings is None:
            return
        embedding = detections.embeddings[index]
        momentum = self.parameters.appearance_momentum
        if track.embedding is None:
            track.embedding = embedding.copy()
        else:
            track.embedding = momentum * track.embedding + (1 - momentum) * embedding
        track.embedding /= np.linalg.norm(track.embedding) + 1e-9

    def _birth(self, state: _FrameState, index: int) -> int:
        detections = state.detections
        embedding = None if detections.embeddings is None else detections.embeddings[index]
        track = _Track(self._next_id, state.frame, state.boxes[index], embedding, detections.groups[index])
        self._next_id += 1
        self._tracks.append(track)
        return track.id


def _appearance_distances(
    tracks: list[_Track], predicted: list[np.ndarray], boxes: list[np.ndarray], embeddings: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Cosine distance in [0, 1], and centre distance in units of the predicted height."""
    track_embeddings = np.array([track.embedding for track in tracks])
    distance = np.clip(1 - track_embeddings @ embeddings.T, 0, 2) / 2
    centres = np.array([[b[0] + b[2] / 2, b[1] + b[3] / 2, b[3]] for b in predicted])
    targets = np.array([[b[0] + b[2] / 2, b[1] + b[3] / 2] for b in boxes])
    offset_x = centres[:, None, 0] - targets[None, :, 0]
    offset_y = centres[:, None, 1] - targets[None, :, 1]
    return distance, np.hypot(offset_x, offset_y) / centres[:, None, 2]
