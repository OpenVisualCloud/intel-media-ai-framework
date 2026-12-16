# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`chunk_video`'s pure decisions, proved with no media at all.

`ChunkLedger` decides where every chunk really begins and ends from two observations: the first
access unit the muxer put in each fragment, and every access unit crossing the parser's source pad.
That is the whole boundary policy, so it is provable here rather than only against a real file — the
adapter does nothing but translate a native buffer into an `AccessUnit` and hand back a staged path.

Two things this layer owns that no other layer can reach cheaply:

- **The configuration that makes `splitmuxsink` split at all.** It produces exactly one segment
  unless it is told a threshold and a destination, and the sibling Intel implementation sets neither.
  A node here pins both, so a regression fails on a bare host instead of needing the media runtime.
- **A multi-chunk set with a short tail.** Both committed two-second fixtures hold exactly two
  one-second groups of pictures, so no real-media run can produce three chunks whose last is short.
"""

from pathlib import Path

import pytest

from media_mcp.pipelines.chunk import ChunkPlan, VideoChunkingError
from media_mcp.pipelines.gst_chunk import (
    _CHUNK_GRAPH,
    CHUNK_ELEMENTS,
    MUXER_FACTORY,
    ChunkLedger,
    _ChunkWriter,
)
from media_mcp.pipelines.gst_support import AccessUnit

SECOND = 1_000_000_000


# A 30 fps timeline, as every committed fixture is, with an access point every second. Timestamps
# are scaled from the frame index the way GStreamer scales them rather than by a truncated frame
# duration, so frame 30 lands on exactly 1 s as it does in the pinned runtime.
def _pts(index: int) -> int:
    return index * SECOND // 30


FRAME_NS = _pts(1)


def _unit(index: int, *, access_point_every: int = 30) -> AccessUnit:
    """One frame of a stream that arrives in presentation order, as every fixture does."""

    return AccessUnit(
        pts_ns=_pts(index),
        dts_ns=_pts(index),
        duration_ns=_pts(index + 1) - _pts(index),
        access_point=index % access_point_every == 0,
        discontinuity=index == 0,
    )


def _ledger(*, fragment_limit: int = 4) -> ChunkLedger:
    return ChunkLedger(fragment_limit=fragment_limit)


def _plan(output_count: int = 4, chunk_duration_ns: int = SECOND) -> ChunkPlan:
    return ChunkPlan(
        source_path=Path("source.mp4"),
        output_paths=tuple(Path(f"chunk-{index}.partial") for index in range(output_count)),
        requested_chunk_duration_ns=chunk_duration_ns,
        timeout_seconds=30,
    )


def _writer(output_count: int = 4, chunk_duration_ns: int = SECOND) -> _ChunkWriter:
    return _ChunkWriter(_plan(output_count, chunk_duration_ns))


def test_each_chunk_reports_the_measured_extent_of_its_own_bytes() -> None:
    """Adjacent chunks meet because the bytes do, not because the numbers were made to agree.

    Every end here is the greatest presentation extent among the access units in that chunk — the
    same rule `clip_video`'s actual range follows. Publishing the next fragment's start instead would
    make the coverage claim true by construction and therefore unable to notice a source that does
    not support it, which is what the gap node below drives.
    """

    ledger = _ledger()
    ledger.open_fragment(0, _unit(0))
    for index in range(30):
        ledger.observe(_unit(index))
    ledger.open_fragment(1, _unit(30))
    for index in range(30, 60):
        ledger.observe(_unit(index))

    chunks = ledger.chunks()

    assert [chunk.start_ns for chunk in chunks] == [0, SECOND]
    assert chunks[0].end_ns == chunks[1].start_ns == SECOND
    assert chunks[1].end_ns == 2 * SECOND
    assert [chunk.frame_count for chunk in chunks] == [30, 30]
    assert [chunk.output_index for chunk in chunks] == [0, 1]


def test_the_final_chunk_ends_at_the_measured_extent_of_its_bytes() -> None:
    """It has no successor, so its end is the greatest presentation extent observed in it.

    That is the extent of the bytes and not a nominal boundary, so it may fall past one by the final
    frame's own duration — the same rule `clip_video`'s actual range follows, and
    `docs/using/contract-semantics.md#time-semantics` owns it.
    """

    ledger = _ledger()
    ledger.open_fragment(0, _unit(0))
    for index in range(44):
        ledger.observe(_unit(index))

    chunks = ledger.chunks()

    assert len(chunks) == 1
    assert chunks[0].end_ns == _pts(44)
    assert chunks[0].end_ns > SECOND


def test_a_short_final_chunk_is_a_chunk_and_reports_its_own_length() -> None:
    """It is published, never padded and never dropped.

    Dropping it would leave the tail of the source uncovered while the envelope requires the chunks
    to cover it once. No committed fixture can reach this shape — both two-second fixtures hold two
    equal groups of pictures — so this is the layer that proves it: three fragments whose last
    covers a third of a second.
    """

    ledger = _ledger()
    for fragment, first_index in enumerate((0, 30, 60)):
        ledger.open_fragment(fragment, _unit(first_index))
    for index in range(70):
        ledger.observe(_unit(index))

    chunks = ledger.chunks()

    assert [chunk.start_ns for chunk in chunks] == [0, SECOND, 2 * SECOND]
    assert chunks[2].end_ns == _pts(70)
    final_duration_ns = chunks[2].end_ns - chunks[2].start_ns
    assert final_duration_ns < SECOND
    assert [chunk.frame_count for chunk in chunks] == [30, 30, 10]


def test_frames_are_attributed_by_presentation_time_and_not_by_arrival() -> None:
    """The signal and the pad probe run on different threads, so arrival order proves nothing.

    `splitmuxsink` announces a fragment when the muxer reaches its first buffer, with its own queues
    between that point and the probe upstream — so the probe may already have run ahead. Bucketing
    by timestamp gives the same answer whatever the interleaving, and a ledger that switched buckets
    when told would attribute the frames it raced ahead on to the wrong chunk.
    """

    interleaved = _ledger()
    interleaved.open_fragment(0, _unit(0))
    for index in range(60):
        interleaved.observe(_unit(index))
    # Announced only after every buffer has already been observed, which is the worst case.
    interleaved.open_fragment(1, _unit(30))

    in_step = _ledger()
    in_step.open_fragment(0, _unit(0))
    for index in range(30):
        in_step.observe(_unit(index))
    in_step.open_fragment(1, _unit(30))
    for index in range(30, 60):
        in_step.observe(_unit(index))

    assert interleaved.chunks() == in_step.chunks()
    assert [chunk.frame_count for chunk in interleaved.chunks()] == [30, 30]


def test_a_set_that_does_not_cover_the_source_once_is_refused() -> None:
    """A chunk set is only worth having if it covers the source once, so a hole is a refusal.

    Here the second fragment opens a second after the first one's bytes end, which is what a source
    with a timeline gap — or with open groups of pictures, where a frame after an access point
    presents before it — produces. Publishing it would either claim source time no file holds or
    hand the service a set its own contract rejects with an untyped validation error.

    The healthy set immediately below is what proves the check is the assertion doing the work.
    """

    gapped = _writer()
    gapped.ledger.open_fragment(0, _unit(0))
    for index in range(30):
        gapped.ledger.observe(_unit(index))
    gapped.ledger.open_fragment(1, _unit(60))
    for index in range(60, 90):
        gapped.ledger.observe(_unit(index))

    with pytest.raises(VideoChunkingError) as refusal:
        gapped.finish()

    assert refusal.value.code == "UNSUPPORTED_MEDIA"
    assert [chunk.end_ns for chunk in gapped.ledger.chunks()] == [SECOND, 3 * SECOND]

    meeting = _writer()
    meeting.ledger.open_fragment(0, _unit(0))
    meeting.ledger.open_fragment(1, _unit(30))
    for index in range(60):
        meeting.ledger.observe(_unit(index))

    meeting.finish()


def test_a_chunk_opening_on_a_delta_unit_is_refused() -> None:
    """The tool's whole claim is that each chunk decodes on its own.

    A fragment opened on a frame that references an earlier one cannot, and the file would still
    open and still report a plausible duration — so nothing but this check separates it from a
    healthy chunk.

    **The message is asserted, not only the code.** A mid-group start also leaves that fragment with
    no group of pictures to describe, which is refused under the same registered code for a different
    reason — so a node reading the code alone passes with this check deleted, which is exactly what
    it did before the message was pinned here.
    """

    writer = _writer()
    writer.ledger.open_fragment(0, _unit(0))
    writer.ledger.observe(_unit(0))
    writer.ledger.open_fragment(1, _unit(31))

    with pytest.raises(VideoChunkingError) as refusal:
        writer.finish()

    assert refusal.value.code == "MEDIA_CORRUPT"
    assert "not a codec access point" in str(refusal.value)


def test_a_fragment_beyond_the_staged_paths_is_refused_rather_than_written() -> None:
    """A fragment with nowhere private to go must not be written anywhere at all.

    The staged set holds one path per chunk one response can carry, so running out means the source's
    groups of pictures force more chunks than the contract admits — an actionable refusal a longer
    requested duration fixes, not a corrupt source.
    """

    ledger = _ledger(fragment_limit=2)

    assert ledger.open_fragment(0, _unit(0)) is True
    assert ledger.open_fragment(1, _unit(30)) is True
    assert ledger.open_fragment(2, _unit(60)) is False
    assert ledger.overflowed is True

    writer = _writer(output_count=2)
    writer.ledger = ledger
    ledger.observe(_unit(0))
    with pytest.raises(VideoChunkingError) as refusal:
        writer.finish()
    assert refusal.value.code == "UNSUPPORTED_MEDIA"
    assert "more chunks than one response can carry" in str(refusal.value)


def test_a_fragment_whose_first_sample_carries_no_timestamp_is_refused() -> None:
    """Where it starts would be unknown, and an unknown time is never a zero."""

    ledger = _ledger()

    assert ledger.open_fragment(0, None) is False
    assert ledger.unmeasured_fragment is True

    unstamped = _ledger()
    assert (
        unstamped.open_fragment(
            0,
            AccessUnit(
                pts_ns=None,
                dts_ns=0,
                duration_ns=FRAME_NS,
                access_point=True,
                discontinuity=True,
            ),
        )
        is False
    )
    assert unstamped.unmeasured_fragment is True


def test_a_stream_without_access_unit_durations_is_refused() -> None:
    """Where the final chunk ends would be unmeasurable, and a request is not a measurement."""

    writer = _writer()
    writer.ledger.open_fragment(0, _unit(0))
    writer.ledger.observe(
        AccessUnit(
            pts_ns=0,
            dts_ns=0,
            duration_ns=None,
            access_point=True,
            discontinuity=True,
        )
    )

    with pytest.raises(VideoChunkingError) as refusal:
        writer.finish()

    assert refusal.value.code == "UNSUPPORTED_MEDIA"
    assert writer.ledger.lost_unmeasured_frame is True


def test_no_buffer_at_all_reports_a_missing_video_stream() -> None:
    """The only missing-stream evidence available this side of the running state."""

    writer = _writer()

    with pytest.raises(VideoChunkingError) as refusal:
        writer.finish()

    assert refusal.value.code == "NO_VIDEO_STREAM"


def test_buffers_with_no_fragment_opened_report_an_incomplete_run() -> None:
    """Frames crossed the parser and the muxer opened no file, so nothing was written."""

    writer = _writer()
    writer.ledger.observe(_unit(0))

    with pytest.raises(VideoChunkingError) as refusal:
        writer.finish()

    assert refusal.value.code == "MEDIA_CORRUPT"


def test_a_discontinuity_is_reported_on_the_chunk_that_contains_it() -> None:
    """Measured from the buffer flag and from decode timestamps, never assumed.

    The first observed unit's flag is ignored, because a stream's first buffer always carries it,
    and monotonicity is judged on decode timestamps — presentation timestamps run backwards on
    every reordered stream and reordering is not a gap.
    """

    ledger = _ledger()
    ledger.open_fragment(0, _unit(0))
    ledger.open_fragment(1, _unit(30))
    for index in range(30):
        ledger.observe(_unit(index))
    flagged = _unit(30)
    ledger.observe(
        AccessUnit(
            pts_ns=flagged.pts_ns,
            dts_ns=flagged.dts_ns,
            duration_ns=flagged.duration_ns,
            access_point=True,
            discontinuity=True,
        )
    )
    for index in range(31, 60):
        ledger.observe(_unit(index))

    chunks = ledger.chunks()

    assert chunks[0].discontinuous is False
    assert chunks[1].discontinuous is True


def test_reordering_is_not_a_discontinuity() -> None:
    """Conflating the two would publish `discontinuity` on every B-frame source in existence."""

    ledger = _ledger()
    ledger.open_fragment(0, _unit(0))
    ledger.observe(_unit(0))
    ledger.observe(
        AccessUnit(
            pts_ns=_pts(3),
            dts_ns=_pts(1),
            duration_ns=FRAME_NS,
            access_point=False,
            discontinuity=False,
        )
    )
    ledger.observe(
        AccessUnit(
            pts_ns=_pts(1),
            dts_ns=_pts(2),
            duration_ns=FRAME_NS,
            access_point=False,
            discontinuity=False,
        )
    )

    assert ledger.chunks()[0].discontinuous is False


class _RecordingElement:
    """One element that remembers what was set on it, which is all `configure` does."""

    def __init__(self) -> None:
        self.properties: dict[str, object] = {}

    def set_property(self, name: str, value: object) -> None:
        self.properties[name] = value


def test_the_split_threshold_and_a_destination_are_both_configured() -> None:
    """The trap this tool exists on the far side of.

    `splitmuxsink` produces exactly **one** segment unless it is told a size to split at, and it
    needs a destination per fragment; the sibling Intel implementation sets neither and silently
    yields a single file. `location` stays unset deliberately — every path comes from
    `format-location-full`, so no fragment can be written outside the staged set.
    """

    writer = _writer(chunk_duration_ns=5 * SECOND)
    elements = {
        "source": _RecordingElement(),
        "sink": _RecordingElement(),
    }

    writer.configure(object(), elements)

    assert elements["sink"].properties["max-size-time"] == 5 * SECOND
    assert elements["sink"].properties["muxer-factory"] == MUXER_FACTORY
    assert "location" not in elements["sink"].properties
    assert elements["source"].properties["location"] == "source.mp4"


class _FakeBufferFlags:
    DELTA_UNIT = 1
    DISCONT = 2


class _FakeGst:
    """Just enough of the toolkit for the one translation a signal handler performs."""

    CLOCK_TIME_NONE = 2**64 - 1
    BufferFlags = _FakeBufferFlags


class _FakeBuffer:
    def __init__(self, pts: int, *, access_point: bool) -> None:
        self.pts = pts
        self.dts = pts
        self.duration = FRAME_NS
        self._flags = 0 if access_point else _FakeBufferFlags.DELTA_UNIT

    def has_flags(self, flags: int) -> bool:
        return bool(self._flags & flags)


class _FakeSample:
    def __init__(self, buffer: _FakeBuffer | None) -> None:
        self._buffer = buffer

    def get_buffer(self) -> _FakeBuffer | None:
        return self._buffer


def test_each_fragment_is_written_to_its_own_staged_path() -> None:
    """The muxer never chooses a filename: the staged paths are handed back in order.

    This drives the signal handler itself, because the returned string is the only thing standing
    between a fragment and a path of the muxer's own choosing outside the staging area.
    """

    writer = _writer(output_count=3)
    writer._gst = _FakeGst()

    first = writer._open_fragment(object(), 0, _FakeSample(_FakeBuffer(0, access_point=True)))
    second = writer._open_fragment(object(), 1, _FakeSample(_FakeBuffer(SECOND, access_point=True)))
    beyond = writer._open_fragment(object(), 3, _FakeSample(_FakeBuffer(3 * SECOND, access_point=True)))

    assert first == "chunk-0.partial"
    assert second == "chunk-1.partial"
    # Nowhere private left to write, so no path is offered at all.
    assert beyond is None
    assert writer.ledger.fragment_starts_ns == [0, SECOND]
    assert writer.ledger.overflowed is True


def test_the_chunking_graph_is_never_seeked() -> None:
    """The invariant with the worst failure mode in this tool, pinned where it costs nothing.

    A flushing seek in a graph that ends in a muxer returns success, reaches a clean end of stream,
    and writes a plausible file that will not open — differently at every placement, so a header or
    byte-prefix check passes broken files. Only the
    positive open in the integration layer catches a regression there, and that layer needs the
    media runtime. This node needs nothing.
    """

    writer = _writer()

    # The toolkit handle is never consulted, which is the point: there is no condition under which
    # this returns a seek.
    assert writer.seek(object()) is None

    factories = {factory for _alias, factory in _CHUNK_GRAPH.elements}
    assert "splitmuxsink" in factories
    assert _CHUNK_GRAPH.decoded is None
    # Every declared element is named in the lineage, along with the two `splitmuxsink` builds
    # itself from the properties above.
    assert factories <= set(CHUNK_ELEMENTS)
    assert set(CHUNK_ELEMENTS) - factories == {MUXER_FACTORY, "filesink"}
