# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Rendering an already-mapped transcript as a WebVTT sidecar.

A sibling of `transcripts.py` for the same reason that module exists: the decision is pure, so it
belongs beside the mapping decision rather than inside the service that writes the bytes. The service
owns staging, publication, and the deadline; everything a caller could be *wrong* about — precision,
escaping, cue identity, ordering — is decided here and proved without touching a filesystem.

Three properties are contractual rather than cosmetic:

- **The cues are in source time**, taken from the same `TranscriptData` the result returns inline.
  A sidecar in artifact time would disagree with the authoritative segments, and whichever of the two
  a consumer read first would be a coin toss.
- **Times carry millisecond precision, and sub-millisecond time is floored.** `hh:mm:ss.ttt` is all
  the format can express. Flooring both ends keeps the rendering monotonic, so two segments meeting at
  44.2 s stay adjacent instead of closing over each other — the overlap
  `map_transcript_to_source_time` refuses to produce must not be reintroduced by the way it is
  printed. A cue that floors to zero length carries a one-millisecond minimum instead, bounded by the
  next cue's start; `cue_end_ns` owns that rule.
- **Payload text is escaped and folded onto one line.** It is model-produced text, and in WebVTT a
  blank line ends a cue while `<` starts a tag, so untreated text could forge a timing line or a tag.

The inline segments stay authoritative. This document is a derived convenience, regenerable from them
at any time, which is why nothing here may decide to omit a segment.
"""

from media_mcp.contracts.transcript import TranscriptData, TranscriptSegment

NANOSECONDS_PER_MILLISECOND = 1_000_000
MILLISECONDS_PER_SECOND = 1_000
SECONDS_PER_MINUTE = 60
MINUTES_PER_HOUR = 60

#: The header every WebVTT file starts with. A file without it is not WebVTT to any player.
WEBVTT_HEADER = "WEBVTT"

#: The media type a published sidecar is registered under, from RFC 8759.
WEBVTT_MEDIA_TYPE = "text/vtt"


def cue_timestamp(nanoseconds: int) -> str:
    """One instant as `hh:mm:ss.ttt`, floored to the millisecond the format can hold.

    A negative time raises rather than rendering, because WebVTT cannot express one and nothing
    upstream can produce one — the mapper refuses negative evidence — so arriving here with one is a
    defect in this repository worth surfacing instead of hiding in a file nothing validates.
    """
    if nanoseconds < 0:
        raise ValueError("a cue timestamp cannot be negative")
    milliseconds_total = nanoseconds // NANOSECONDS_PER_MILLISECOND
    milliseconds = milliseconds_total % MILLISECONDS_PER_SECOND
    seconds_total = milliseconds_total // MILLISECONDS_PER_SECOND
    seconds = seconds_total % SECONDS_PER_MINUTE
    minutes_total = seconds_total // SECONDS_PER_MINUTE
    minutes = minutes_total % MINUTES_PER_HOUR
    hours = minutes_total // MINUTES_PER_HOUR
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def cue_payload(text: str) -> str:
    """One cue's words, made unable to change the structure of the document holding them.

    The escaping is the whole point and the order of it matters: `&` first, or the ampersands this
    function introduces would themselves be escaped. Whitespace runs collapse to single spaces so a
    cue is always exactly one line, which is what stops an embedded blank line from ending the cue
    early and letting the remainder of a sentence be read as a timing line.
    """
    escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return " ".join(escaped.split())


def cue_end_ns(start_ns: int, end_ns: int, next_start_ns: int | None = None) -> int:
    """The end to render for one cue, at least a millisecond after its own rendered start.

    Flooring both ends is correct and stays — it is what keeps two adjacent cues from closing over
    each other — but a segment shorter than the millisecond the format can express floors to *equal*
    ends, and a player shows a cue while `start <= t < end`. So that cue was in the document and on
    screen never, which is a decision to omit a segment and this module makes none.

    The floor is therefore on the rendered duration rather than on the rounding direction: one
    millisecond, the shortest WebVTT can state. `next_start_ns` bounds it, because extending a cue
    past the following one's rendered start would manufacture exactly the overlap
    `map_transcript_to_source_time` refuses to produce. Where the next segment's start floors into
    this one's own millisecond the format can express no room at all, so the cue stays degenerate
    rather than overlapping — a limit of millisecond precision, reachable only by two segments inside
    one millisecond of each other, which is finer than any speech model reports.
    """
    displayable_end_ns = _floored_ns(start_ns) + NANOSECONDS_PER_MILLISECOND
    if _floored_ns(end_ns) >= displayable_end_ns:
        return end_ns
    if next_start_ns is not None and _floored_ns(next_start_ns) < displayable_end_ns:
        return end_ns
    return displayable_end_ns


def _floored_ns(nanoseconds: int) -> int:
    """The instant `cue_timestamp` will actually print, as nanoseconds."""
    return nanoseconds - nanoseconds % NANOSECONDS_PER_MILLISECOND


def _cue(segment: TranscriptSegment, next_start_ns: int | None) -> str:
    source_range = segment.evidence.source_range
    end_ns = cue_end_ns(source_range.start_ns, source_range.end_ns, next_start_ns)
    return (
        f"{cue_payload(segment.segment_id)}\n"
        f"{cue_timestamp(source_range.start_ns)} --> {cue_timestamp(end_ns)}\n"
        f"{cue_payload(segment.text)}\n"
    )


def webvtt_document(transcript: TranscriptData) -> str:
    """The whole sidecar, one cue per segment, in the order the transcript already holds.

    An empty transcript renders as the header alone rather than as nothing: silence is a successful
    answer, and a player handed a zero-byte file reports a broken download instead of reporting that
    nobody spoke.

    Each cue is rendered knowing where the next one starts, which is what lets `cue_end_ns` give an
    undisplayably short cue a duration without closing it over its neighbour.
    """
    segments = transcript.segments
    following: list[int | None] = [segment.evidence.source_range.start_ns for segment in segments[1:]]
    following.append(None)
    cues = "".join(f"\n{_cue(segment, next_start_ns)}" for segment, next_start_ns in zip(segments, following))
    return f"{WEBVTT_HEADER}\n{cues}"
