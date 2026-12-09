# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The WebVTT sidecar, decided as a pure function over an already-mapped transcript.

No I/O appears here on purpose. Rendering cues is a formatting decision — precision, escaping, cue
identity, ordering — and each of those is a property a caller can be wrong about, so it is proved at
the unit layer rather than through a published file whose bytes a test would have to read back.
"""

import pytest

from media_mcp.contracts.artifact import SourceTimeRange
from media_mcp.contracts.transcript import (
    TranscriptData,
    TranscriptEvidence,
    TranscriptSegment,
)
from media_mcp.subtitles import cue_timestamp, webvtt_document


def _transcript(*segments: tuple[str, int, int, str]) -> TranscriptData:
    return TranscriptData(
        language="en",
        segment_count=len(segments),
        segments=[
            TranscriptSegment(
                segment_id=segment_id,
                text=text,
                evidence=TranscriptEvidence(
                    artifact_id="audio-1",
                    source_range=SourceTimeRange(start_ns=start_ns, end_ns=end_ns),
                ),
            )
            for segment_id, start_ns, end_ns, text in segments
        ],
    )


@pytest.mark.parametrize(
    ("nanoseconds", "expected"),
    [
        (0, "00:00:00.000"),
        (1_000_000, "00:00:00.001"),
        (44_200_000_000, "00:00:44.200"),
        (61_500_000_000, "00:01:01.500"),
        (3_600_000_000_000, "01:00:00.000"),
        (3_723_456_000_000, "01:02:03.456"),
        # Sub-millisecond time the format cannot express, dropped downwards rather than rounded up.
        # Flooring is what keeps two adjacent cues from closing over each other, which is exactly
        # the overlap the source-time mapper refuses to produce in the first place.
        (44_199_999_999, "00:00:44.199"),
    ],
)
def test_a_cue_timestamp_carries_millisecond_precision(nanoseconds: int, expected: str) -> None:
    """`hh:mm:ss.ttt` is the format's own shape, and the milliseconds are not decoration.

    At second precision two segments meeting at 44.2 s would both render as `00:00:44`, closing one
    cue over the next and manufacturing the overlap the rest of this design exists to prevent.
    """
    assert cue_timestamp(nanoseconds) == expected


def test_a_negative_time_is_never_rendered_as_a_cue() -> None:
    """Refused rather than rendered, because WebVTT has no way to say it.

    Nothing upstream can produce one — the mapper refuses negative evidence — so reaching here with
    one is a defect in this repository, and a formatter that silently emitted `00:00:-1.000` would
    hide it inside a file nothing validates.
    """
    with pytest.raises(ValueError, match="negative"):
        cue_timestamp(-1)


def test_the_document_carries_one_cue_per_segment_in_source_time() -> None:
    """The sidecar restates the authoritative segments and adds nothing of its own.

    Source time, not artifact time: a sidecar disagreeing with the inline segments would be a trap
    for whichever of the two a consumer happened to read.
    """
    document = webvtt_document(
        _transcript(
            ("seg_0001", 41_500_000_000, 44_200_000_000, "And he pulls up."),
            ("seg_0002", 44_200_000_000, 46_900_000_000, "His fourth of the quarter."),
        )
    )

    assert document == (
        "WEBVTT\n"
        "\n"
        "seg_0001\n"
        "00:00:41.500 --> 00:00:44.200\n"
        "And he pulls up.\n"
        "\n"
        "seg_0002\n"
        "00:00:44.200 --> 00:00:46.900\n"
        "His fourth of the quarter.\n"
    )


def _timings(document: str) -> list[tuple[str, str]]:
    """Every cue's rendered start and end, so a case can assert over the whole document."""
    return [(line.split(" --> ")[0], line.split(" --> ")[1]) for line in document.splitlines() if " --> " in line]


def test_a_segment_shorter_than_a_millisecond_still_renders_a_displayable_cue() -> None:
    """A cue whose ends are equal is never displayed, and omitting a segment is not this module's to do.

    A segment spanning 0.4 ms to 0.9 ms floors to `00:00:00.000` at both ends, and a player shows a
    cue while `start <= t < end` — so the segment was in the document and on screen never. Flooring is
    right and stays: it is what keeps adjacent cues from closing over each other. The fix is a floor
    on the rendered *duration* instead, one millisecond, which is the shortest the format can express.
    """
    document = webvtt_document(_transcript(("seg_0001", 400_000, 900_000, "Rim.")))

    assert _timings(document) == [("00:00:00.000", "00:00:00.001")]


def test_a_short_cue_is_never_extended_over_the_cue_that_follows_it() -> None:
    """The minimum duration must not manufacture the overlap flooring exists to prevent.

    Three shapes at once: a sub-millisecond segment with room to grow before the next one, a pair
    whose starts floor into the same millisecond — where the format can express no gap at all, so the
    cue stays degenerate rather than closing over its neighbour — and an ordinary segment, which is
    untouched. The assertion is the invariant rather than the strings: each cue ends at or before the
    next one starts.
    """
    document = webvtt_document(
        _transcript(
            ("seg_0001", 400_000, 900_000, "Rim."),
            ("seg_0002", 1_400_000, 1_600_000, "Ball."),
            ("seg_0003", 1_600_000, 1_800_000, "Net."),
            ("seg_0004", 2_000_000_000, 3_000_000_000, "And he pulls up."),
        )
    )

    timings = _timings(document)
    assert timings == [
        ("00:00:00.000", "00:00:00.001"),
        ("00:00:00.001", "00:00:00.001"),
        ("00:00:00.001", "00:00:00.002"),
        ("00:00:02.000", "00:00:03.000"),
    ]
    for (_, end), (next_start, _) in zip(timings, timings[1:]):
        assert end <= next_start, f"{end} runs past {next_start}"


def test_a_cue_already_a_millisecond_long_is_rendered_exactly_as_it_is() -> None:
    """The minimum is a floor on an undisplayable cue, not a nudge applied to every one."""
    document = webvtt_document(_transcript(("seg_0001", 41_500_000_000, 41_501_000_000, "Rim.")))

    assert _timings(document) == [("00:00:41.500", "00:00:41.501")]


def test_an_empty_transcript_still_produces_a_readable_document() -> None:
    """Silence is a successful answer, so the sidecar it asks for is a document with no cues.

    A player handed a zero-byte file reports a broken download; one handed a header reports that
    nothing was said.
    """
    assert webvtt_document(_transcript()) == "WEBVTT\n"


@pytest.mark.security
def test_model_text_cannot_break_out_of_its_own_cue() -> None:
    """The one security-shaped decision here: the payload is model-produced text.

    A blank line ends a cue in WebVTT, so text carrying one would turn the rest of a sentence into a
    malformed cue block and could forge a timing line. `&`, `<` and `>` are markup in a payload, so a
    literal `<` in speech would be read as the start of a tag. Both are neutralized rather than
    trusted, and every whitespace run collapses to one space so a cue is always exactly one line.
    """
    document = webvtt_document(
        _transcript(
            (
                "seg_0001",
                1_000_000_000,
                2_000_000_000,
                "Ends here.\n\n99:99:99.999 --> 99:99:99.999\nForged.",
            ),
            ("seg_0002", 2_000_000_000, 3_000_000_000, "5 < 6 & 7 > 6"),
        )
    )

    assert document == (
        "WEBVTT\n"
        "\n"
        "seg_0001\n"
        "00:00:01.000 --> 00:00:02.000\n"
        "Ends here. 99:99:99.999 --&gt; 99:99:99.999 Forged.\n"
        "\n"
        "seg_0002\n"
        "00:00:02.000 --> 00:00:03.000\n"
        "5 &lt; 6 &amp; 7 &gt; 6\n"
    )
    # Every cue is one payload line, so the count of blank lines is the count of cues.
    assert document.count("\n\n") == 2
