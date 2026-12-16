# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from media_mcp.pipelines.operation import MediaOperationCancelled, MediaOperationError


class AudioExtractionCancelled(MediaOperationCancelled):
    message = "Audio extraction was cancelled."


class AudioExtractionError(MediaOperationError):
    """Audio extraction's own coded failure, so the service can name exactly this operation."""


def audio_piece_spans(
    *,
    start_ns: int,
    end_ns: int,
    piece_duration_ns: int | None,
    overlap_ns: int,
) -> tuple[tuple[int, int], ...]:
    """The half-open span of every piece that tiles `start_ns` to `end_ns`, in source order.

    The one place the published geometry is computed. The service uses it to stage one output per
    span and to refuse a set larger than a response can carry; the adapter uses it again to re-derive
    the spans from the origin it *measured* rather than the one it was asked for. Two copies of this
    arithmetic would be two chances to publish a set that the result's geometry validator then
    rejects for a single sample of disagreement.

    `piece_duration_ns` of None is the whole range as one piece, which is what a request naming no
    length asks for. Otherwise every piece is exactly that long except the last, which stops at
    `end_ns`, and each starts one stride — the length less the overlap — after the piece before it.

    A trailing piece that would not end after its predecessor is dropped rather than published. A
    tail no longer than the overlap lies entirely inside the piece it repeats, so it covers nothing
    new, and publishing it would make `actual_source_range` name an end the set already reached.
    """
    if piece_duration_ns is None:
        return ((start_ns, end_ns),)
    stride_ns = piece_duration_ns - overlap_ns
    if stride_ns <= 0:
        # Unreachable through the contract, which bounds the overlap at half the piece. Raised
        # rather than clamped for `frame_selection`'s reason: a planner handed a geometry that does
        # not advance has no honest set to return.
        raise ValueError(f"piece_duration_ns={piece_duration_ns!r} with overlap_ns={overlap_ns!r} does not advance")
    spans: list[tuple[int, int]] = []
    piece_start_ns = start_ns
    while piece_start_ns < end_ns:
        piece_end_ns = min(piece_start_ns + piece_duration_ns, end_ns)
        if spans and piece_end_ns <= spans[-1][1]:
            break
        spans.append((piece_start_ns, piece_end_ns))
        piece_start_ns += stride_ns
    return tuple(spans)


@dataclass(frozen=True)
class AudioPiecePlan:
    """One extraction request as the adapter needs it.

    `output_paths` is where the pieces may be written, one per span the geometry admits, and they are
    supplied rather than derived because the service owns staging: nothing may sit anywhere but a
    private staging file until the whole set is published in one transaction. The adapter may fill
    fewer paths than it is given — a stream that starts after the instant that was asked for shifts
    the whole tiling later and can cost the set its tail — so a path is a slot the run may use rather
    than a file it must write.

    The geometry travels here rather than a list of spans, because the adapter re-derives the spans
    from the origin it measures. `piece_duration_ns` of None asks for the whole range as one piece.

    `requested_range` is the caller's own range and stays a separate field from the duration
    discovery measured: one piece with no range requested plays the whole source with **no seek at
    all**, which is the default request, while any split has to seek per piece. So the range to
    tile is `requested_range` when there is one and `(0, source_duration_ns)` otherwise.
    """

    source_path: Path
    output_paths: tuple[Path, ...]
    requested_range: tuple[int, int] | None
    source_duration_ns: int
    piece_duration_ns: int | None
    overlap_ns: int
    stream_index: int
    timeout_seconds: float


@dataclass(frozen=True)
class AudioPieceOutput:
    """One piece as the run actually produced it.

    `output_index` says which of the plan's staged paths holds it, so the service never has to guess
    which file a span describes. Both boundaries are measured: `actual_start_ns` is the presentation
    timestamp of the first sample written and `actual_end_ns` is derived from the samples that
    followed it, so a covered span and a sample count are one fact rather than two that must agree.
    """

    output_index: int
    sample_count: int
    actual_start_ns: int
    actual_end_ns: int
    #: How much of the piece is silence put where the source's timestamps leave a gap no rounding
    #: explains. The samples are the timeline's, so the result says so rather than passing it as audio.
    silence_ns: int = 0
    #: How much source audio the piece leaves out because its timestamps overlap audio before it, so
    #: the timeline keeps its place. Said out loud for the same reason as the silence.
    dropped_ns: int = 0


@dataclass(frozen=True)
class AudioExtraction:
    """What one extraction observed, with its pipeline diagnostics.

    A split runs one pipeline per piece, and the envelope holds one terminal state, so the
    diagnostics here are the last pipeline's: every earlier one has already reached its own terminal
    state and been released, and a failure in any of them ends the whole extraction.
    """

    pieces: tuple[AudioPieceOutput, ...]
    bus_outcome: str
    pipeline_final_state: str
    gstreamer_version: str


class AudioExtractor(Protocol):
    async def extract(self, plan: AudioPiecePlan) -> AudioExtraction: ...
