# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The pure decision: two object classes seen in one analysed frame, debounced.

This is the part a profile actually owns, and it is written the way a reducer should be written
whatever it decides:

- **Time is integer nanoseconds.** The debounce compares two `source_pts_ns` values directly. Deriving
  a float second from a nanosecond timestamp to compare durations is how a boundary case ends up
  depending on a rounding rather than on the times themselves.
- **No I/O, no model, no filesystem.** Frames in, events out, so every rule below is provable in the
  unit layer without a cache, a container, or a video.
- **The confidence it reports is a detection confidence.** It says how sure the weaker of the two
  detections was, and nothing about whether the co-occurrence *meant* anything. A profile that
  reported a likelihood here would be inventing a claim the model never made.

The observations reaching a reducer are already filtered to the labels its profile declares and are
already in pixel centre-form in the analysed frame's own coordinate space — the adapter does both, so
no reducer repeats them.
"""

from __future__ import annotations

from dataclasses import dataclass

from media_mcp.pipelines.events import DetectedEvent, Observation, ObservedFrame

NANOSECONDS_PER_SECOND = 1_000_000_000
#: Namespaced, because an event type is part of what a caller stores and branches on. A bare
#: `cooccurrence` would collide with the next profile that has the same idea.
EVENT_TYPE = "example.cooccurrence"


@dataclass(frozen=True)
class CooccurrenceRule:
    """Everything this reducer decides with, in one immutable value.

    A rule is data rather than module constants so the unit tests can vary one field at a time, and so
    a profile can carry its configuration instead of the reducer hiding it.
    """

    first_label: str
    second_label: str
    #: Applied here as well as at the detector's own threshold. The detector's floor is what the model
    #: reports at all; this is what this decision is willing to act on, and keeping them separate is
    #: what lets a profile be conservative without re-cutting the model.
    min_confidence: float
    #: The quiet period after an event during which another cannot fire. Without it a pair that stays
    #: in frame for two seconds at 5 fps reports ten events describing one situation.
    debounce_ns: int

    @classmethod
    def over(
        cls,
        first_label: str,
        second_label: str,
        *,
        min_confidence: float = 0.5,
        debounce_seconds: float = 2.0,
    ) -> "CooccurrenceRule":
        """Build a rule from the units a human states, converting to nanoseconds once, here."""
        return cls(
            first_label=first_label,
            second_label=second_label,
            min_confidence=min_confidence,
            debounce_ns=round(debounce_seconds * NANOSECONDS_PER_SECOND),
        )


def _best(frame: ObservedFrame, label: str, min_confidence: float) -> Observation | None:
    """The most confident observation of `label` in this frame that clears the floor.

    Every box is considered rather than a single tracked one, because this decision is about presence
    and has nothing to track. A reducer that cares where something *went* has to carry state between
    frames instead, which is most of the work in a real one.
    """
    candidates = [
        observation
        for observation in frame.observations
        if observation.label == label and observation.confidence >= min_confidence
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda observation: observation.confidence)


def reduce_cooccurrences(frames: tuple[ObservedFrame, ...], rule: CooccurrenceRule) -> tuple[DetectedEvent, ...]:
    """Reduce ordered observations to debounced co-occurrence events.

    `frames` arrive ordered by source presentation timestamp. This decision only ever looks at the
    frame in hand and the time of the last event, so it would also work as a streaming one — worth
    contrasting with a reducer that rejects an event on what happens *after* it, which is therefore
    a batch decision over the whole sequence. Which one you are writing decides whether a profile can
    ever be adapted to live input.
    """
    events: list[DetectedEvent] = []
    last_event_ns: int | None = None
    for frame in frames:
        first = _best(frame, rule.first_label, rule.min_confidence)
        second = _best(frame, rule.second_label, rule.min_confidence)
        if first is None or second is None:
            continue
        if last_event_ns is not None and frame.source_pts_ns - last_event_ns < rule.debounce_ns:
            continue
        events.append(
            DetectedEvent(
                event_type=EVENT_TYPE,
                source_pts_ns=frame.source_pts_ns,
                # The weaker of the two, because the pair is only as well evidenced as its worse half.
                # A mean would let a confident person carry an unconvincing bicycle.
                confidence=min(first.confidence, second.confidence),
            )
        )
        last_event_ns = frame.source_pts_ns
    return tuple(events)
