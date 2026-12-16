# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The one piece of arithmetic a published audio set rests on, held to the geometry it must satisfy.

`audio_piece_spans` is shared by the service, which stages one output per span it returns, and by the
adapter, which re-derives the spans from the origin its first run measured. Both are checked against
`ExtractAudioResult.validate_the_pieces_tile_the_range_as_described`, so a single sample of
disagreement here is a set that cannot be serialized at all — which is why the cases below assert
literal nanoseconds rather than recomputing the rule they are checking.
"""

import pytest

from media_mcp.pipelines.audio import audio_piece_spans

_SECOND = 1_000_000_000


def test_no_piece_length_is_the_whole_range_as_one_piece() -> None:
    """The default request: no split, whatever the length.

    A default piece length here would refuse every source longer than one piece while every
    committed fixture stayed green, which is the trap this shape exists to keep closed.
    """
    assert audio_piece_spans(start_ns=0, end_ns=900 * _SECOND, piece_duration_ns=None, overlap_ns=0) == (
        (0, 900 * _SECOND),
    )
    assert audio_piece_spans(
        start_ns=90 * _SECOND,
        end_ns=300 * _SECOND,
        piece_duration_ns=None,
        overlap_ns=3 * _SECOND,
    ) == ((90 * _SECOND, 300 * _SECOND),)


def test_every_piece_advances_by_one_stride_and_repeats_exactly_the_overlap() -> None:
    """The recommended 6 s and 3 s geometry over a range that divides by the stride evenly."""
    spans = audio_piece_spans(start_ns=0, end_ns=15 * _SECOND, piece_duration_ns=6 * _SECOND, overlap_ns=3 * _SECOND)

    assert spans == (
        (0, 6 * _SECOND),
        (3 * _SECOND, 9 * _SECOND),
        (6 * _SECOND, 12 * _SECOND),
        (9 * _SECOND, 15 * _SECOND),
    )
    assert [end - start for start, end in spans[:-1]] == [6 * _SECOND] * 3
    assert [earlier[1] - later[0] for earlier, later in zip(spans, spans[1:])] == [3 * _SECOND] * 3


def test_the_layout_starts_at_the_requested_range_and_its_last_piece_is_the_short_one() -> None:
    """The worked example from the contract proposal: 90 s to 300 s at 120 s over 60 s.

    Three pieces rather than four, the interior overlaps still exactly 60 s, and only the last piece
    is short — it stops at the end of the range and its own span says by how much.
    """
    spans = audio_piece_spans(
        start_ns=90 * _SECOND,
        end_ns=300 * _SECOND,
        piece_duration_ns=120 * _SECOND,
        overlap_ns=60 * _SECOND,
    )

    assert spans == (
        (90 * _SECOND, 210 * _SECOND),
        (150 * _SECOND, 270 * _SECOND),
        (210 * _SECOND, 300 * _SECOND),
    )
    assert spans[-1][1] - spans[-1][0] == 90 * _SECOND


def test_a_tail_that_folds_back_inside_its_predecessor_is_dropped_rather_than_published() -> None:
    """A tail no longer than the overlap covers nothing new, and it would end *before* its own
    predecessor while both endpoints still matched — which the result validator refuses.

    Here the range ends 2 s after the third piece opens, so a fourth piece would start at 9 s and
    stop at 11 s, entirely inside the 6 s to 12 s piece it repeats.
    """
    spans = audio_piece_spans(start_ns=0, end_ns=11 * _SECOND, piece_duration_ns=6 * _SECOND, overlap_ns=3 * _SECOND)

    assert spans == (
        (0, 6 * _SECOND),
        (3 * _SECOND, 9 * _SECOND),
        (6 * _SECOND, 11 * _SECOND),
    )
    assert spans[-1][1] > spans[-2][1]


def test_a_range_shorter_than_one_piece_is_one_short_piece() -> None:
    """Every committed fixture is this case, and it must not become a refusal."""
    assert audio_piece_spans(
        start_ns=0,
        end_ns=2_021_333_333,
        piece_duration_ns=6 * _SECOND,
        overlap_ns=3 * _SECOND,
    ) == ((0, 2_021_333_333),)


def test_a_geometry_that_does_not_advance_is_refused_rather_than_clamped() -> None:
    """Unreachable through the contract, which bounds the overlap at half the quantized piece.

    A planner that handed over a geometry with no stride has no honest set to return, so this raises
    where a clamp would silently publish a set whose pieces never advance.
    """
    with pytest.raises(ValueError, match="does not advance"):
        audio_piece_spans(
            start_ns=0,
            end_ns=15 * _SECOND,
            piece_duration_ns=6 * _SECOND,
            overlap_ns=6 * _SECOND,
        )
