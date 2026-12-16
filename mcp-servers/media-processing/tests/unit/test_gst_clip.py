# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`clip_video`'s pure decisions, proved with no media at all.

`ClipSourceSurvey` decides *where a remux may open* — the latest codec access point at or before the
requested start — and *whether the source arrives in presentation order*, which decides how the end
may close. `ClipGate` decides *which access units are copied* and what the clip's actual range
therefore is. Together they are the whole cutting policy, so they are provable here rather than only
against a real file — the adapter's pad probes do nothing but translate a native buffer into an
`AccessUnit` and translate the verdict into `OK` or `DROP`.

**The reordered path is provable only here.** Every committed fixture is I/P-only and the pinned
runtime's one H.264 encoder cannot produce a B-pyramid, so no real-media node can reach it.
"""

from pathlib import Path

import pytest

from media_mcp.pipelines.clip import ClipPlan, ClipWindow, VideoClipError
from media_mcp.pipelines.gst_clip import (
    _LOCATE_GRAPH,
    LOCATE_ELEMENTS,
    AccessUnit,
    ClipGate,
    ClipSourceSurvey,
    GstVideoClipper,
    _ClipWriter,
)
from media_mcp.pipelines.gst_graph import GraphOutcome


# A 30 fps timeline, as every committed fixture is, with an access point every second — the
# `gop-size=30` the fixture manifests record. Timestamps are scaled from the frame index the way
# GStreamer scales them rather than by a truncated frame duration, so frame 45 lands on exactly
# 1.5 s as it does in the pinned runtime; a truncated 33333333 ns step would put it 15 ns earlier
# and quietly move every boundary this file asserts.
def _pts(index: int) -> int:
    return index * 1_000_000_000 // 30


FRAME_NS = _pts(1)


def _unit(index: int) -> AccessUnit:
    """One frame of a stream that arrives in presentation order, as every fixture does."""

    return AccessUnit(
        pts_ns=_pts(index),
        dts_ns=_pts(index),
        duration_ns=_pts(index + 1) - _pts(index),
        access_point=index % 30 == 0,
        discontinuity=index == 0,
    )


def _surveyed(pts_ns: int | None, access_point: bool) -> AccessUnit:
    """One unit of a stream in presentation order, timestamped where the survey looks."""

    return AccessUnit(
        pts_ns=pts_ns,
        dts_ns=pts_ns,
        duration_ns=FRAME_NS,
        access_point=access_point,
        discontinuity=False,
    )


def test_the_survey_takes_the_latest_access_point_at_or_before_the_request() -> None:
    """The *preceding* access point, not the first one in the stream.

    This is the decision a single-pass pad gate cannot make, and getting it wrong is not a small
    error: opening at the first access point at or before the request would start every clip of a
    long source at zero.
    """

    survey = ClipSourceSurvey(requested_start_ns=1_200_000_000)

    for index in range(40):
        survey.observe(_unit(index))

    assert survey.located_ns == 1_000_000_000
    assert survey.observed_frame_count == 40


def test_the_survey_accepts_an_access_point_exactly_on_the_request() -> None:
    """`at or before` includes the boundary, so an aligned request keeps its own timestamp."""

    survey = ClipSourceSurvey(requested_start_ns=1_000_000_000)

    for index in range(31):
        survey.observe(_unit(index))

    assert survey.located_ns == 1_000_000_000


def test_the_survey_ignores_delta_units_later_access_points_and_missing_timestamps() -> None:
    survey = ClipSourceSurvey(requested_start_ns=1_000_000_000)

    survey.observe(_surveyed(500_000_000, False))  # a delta unit is not an access point
    survey.observe(_surveyed(1_500_000_000, True))  # later than the request
    survey.observe(_surveyed(None, True))  # unplaceable on the timeline
    assert survey.located_ns is None
    assert survey.observed_frame_count == 3

    # A presentation timestamp below one already seen is reordering, not a located start: the
    # sequence above ran 0.5, 1.5, then 0 seconds.
    survey.observe(_surveyed(0, True))
    assert survey.located_ns == 0
    assert survey.reordered is True

    survey.reset()
    assert survey.located_ns is None
    assert survey.reordered is False
    assert survey.observed_frame_count == 0


def _remux_gate(open_at_ns: int, stop_ns: int) -> ClipGate:
    return ClipGate(open_at_ns=open_at_ns, stop_ns=stop_ns, require_access_point=True)


def _exact_gate(open_at_ns: int, stop_ns: int) -> ClipGate:
    return ClipGate(open_at_ns=open_at_ns, stop_ns=stop_ns, require_access_point=False)


def test_a_remux_opens_on_the_located_access_point_and_reports_it() -> None:
    """A request at 0.5 s resolves to the access point at 0, and the actual start says so."""

    gate = _remux_gate(open_at_ns=0, stop_ns=1_500_000_000)

    admitted = [index for index in range(60) if gate.admit(_unit(index))]

    assert admitted[0] == 0
    assert admitted[-1] == 44
    assert gate.actual_start_ns == 0
    assert gate.frame_count == len(admitted) == 45
    assert gate.actual_end_ns == 1_500_000_000


def test_a_remux_never_opens_on_a_delta_unit() -> None:
    """A clip beginning mid-group-of-pictures cannot be decoded, whatever its timestamps say."""

    gate = _remux_gate(open_at_ns=_pts(10), stop_ns=2_000_000_000)

    # Frames 10 to 29 are delta units; the next access point is frame 30.
    admitted = [index for index in range(60) if gate.admit(_unit(index))]

    assert admitted[0] == 30
    assert gate.actual_start_ns == 1_000_000_000


def test_exact_alignment_opens_at_the_first_frame_at_or_after_the_request() -> None:
    """No access-point condition, and a request between two frames opens at the later one."""

    gate = _exact_gate(open_at_ns=510_000_000, stop_ns=600_000_000)

    admitted = [index for index in range(60) if gate.admit(_unit(index))]

    assert admitted == [16, 17]
    assert gate.actual_start_ns == _pts(16)
    assert gate.actual_end_ns == 600_000_000


def test_the_gate_is_half_open_at_the_end() -> None:
    """A frame presented exactly at the requested end is outside `[start_ns, end_ns)`."""

    gate = _exact_gate(open_at_ns=0, stop_ns=2 * FRAME_NS)

    assert gate.admit(_unit(0)) is True
    assert gate.admit(_unit(1)) is True
    assert gate.admit(_unit(2)) is False
    assert gate.frame_count == 2
    assert gate.actual_end_ns == 2 * FRAME_NS


def test_the_actual_end_reports_the_extent_of_the_copied_bytes() -> None:
    """The last frame's own duration, not the requested end — the range describes the bytes.

    A frame presenting before the requested end belongs in the clip and then occupies its duration
    past it, so the file really does run to 1.533 s. Clamping to 1.5 s published a range the
    artifact itself outlasted, and a caller comparing the two would have found the file longer than
    its own contract. `tests/integration/test_clip_video.py` reaches this boundary on real media
    with a request that ends mid-frame on `h264-vfr-2s.mp4`; the timings here are constructed, and
    no committed fixture has a frame this long.
    """

    gate = _exact_gate(open_at_ns=0, stop_ns=1_500_000_000)

    assert gate.admit(_surveyed(1_400_000_000, True)) is True
    assert gate.actual_end_ns == 1_400_000_000 + FRAME_NS

    long_frame = _exact_gate(open_at_ns=0, stop_ns=1_500_000_000)
    assert (
        long_frame.admit(
            AccessUnit(
                pts_ns=1_400_000_000,
                dts_ns=1_400_000_000,
                duration_ns=133_333_333,
                access_point=True,
                discontinuity=False,
            )
        )
        is True
    )
    assert long_frame.actual_end_ns == 1_533_333_333


def test_an_unmeasurable_final_frame_is_recorded_rather_than_echoing_the_request() -> None:
    """An unknown duration leaves the end unmeasurable, and the request is not a measurement.

    Returning the requested end here would have handed back a byte-for-byte copy of what the caller
    asked for and called it an observation. The clip is refused instead, exactly as frame sampling
    refuses a frame with no duration; `_ClipWriter.finish` raises on this flag.
    """

    gate = _exact_gate(open_at_ns=0, stop_ns=1_000_000_000)

    assert (
        gate.admit(
            AccessUnit(
                pts_ns=500_000_000,
                dts_ns=500_000_000,
                duration_ns=None,
                access_point=True,
                discontinuity=False,
            )
        )
        is True
    )

    assert gate.lost_unmeasured_frame is True
    assert gate.actual_end_ns != gate.stop_ns
    assert gate.actual_end_ns is None


def test_a_buffer_with_no_timestamp_is_dropped_and_recorded_while_the_clip_is_open() -> None:
    """An access unit that cannot be placed on the timeline cannot be silently copied.

    Before the gate opens it is simply not the frame being looked for. After it opens, dropping it
    would leave a hole in the copied stream that nothing else could report, so the adapter refuses
    the clip instead.
    """

    gate = _remux_gate(open_at_ns=0, stop_ns=1_000_000_000)

    assert gate.admit(_surveyed(None, True)) is False
    assert gate.lost_unstamped_frame is False

    assert gate.admit(_unit(0)) is True
    assert gate.admit(_surveyed(None, False)) is False
    assert gate.lost_unstamped_frame is True


def test_a_gate_that_never_opened_reports_no_range() -> None:
    """Nothing in the requested window means no clip, never a zero-length or invented range."""

    gate = _remux_gate(open_at_ns=1_000_000_000, stop_ns=1_500_000_000)

    # Only delta units arrive, so a remux finds no access point to open at.
    assert [index for index in range(1, 30) if gate.admit(_unit(index))] == []
    assert gate.frame_count == 0
    assert gate.actual_start_ns is None
    assert gate.actual_end_ns is None


def test_an_empty_clip_is_told_apart_from_a_stream_that_delivered_nothing() -> None:
    """Two different failures, and only a count of what arrived separates them.

    A buffer that arrived and fell outside the window means the media cannot serve the range; no
    buffer at all means the requested stream never delivered one. `not admitted` is true for both,
    so the adapter discriminates on the observed count rather than on the absence of output.
    """

    empty_range = _exact_gate(open_at_ns=5_000_000_000, stop_ns=6_000_000_000)
    assert [index for index in range(60) if empty_range.admit(_unit(index))] == []
    assert empty_range.frame_count == 0
    assert empty_range.observed_frame_count == 60

    nothing_arrived = _remux_gate(open_at_ns=0, stop_ns=1_000_000_000)
    assert nothing_arrived.frame_count == 0
    assert nothing_arrived.observed_frame_count == 0


def test_the_gate_resets_every_accumulator() -> None:
    """The runner resets an operation before a seek, and a stale start would report early."""

    gate = _remux_gate(open_at_ns=0, stop_ns=1_000_000_000)
    assert gate.admit(_unit(0)) is True
    assert gate.admit(_unit(30)) is False  # past the end, so the clip closed

    gate.reset()

    assert gate.frame_count == 0
    assert gate.observed_frame_count == 0
    assert gate.actual_start_ns is None
    assert gate.actual_end_ns is None
    assert gate.lost_unstamped_frame is False
    assert gate.lost_unmeasured_frame is False
    assert gate.discontinuous is False
    # A gate still holding its close from before the seek would copy nothing at all afterwards,
    # which is the failure a reset exists to prevent.
    assert gate.admit(_unit(0)) is True


# A reordered stream, in the order its buffers arrive: `I(0) P(3) B(1) B(2) P(6) B(4) B(5)` and
# then a second group opening at `I(9)`. Presentation timestamps are whole seconds so the
# arithmetic below stays readable, and decode timestamps advance one second per arriving buffer,
# which is what a B-pyramid does. **No committed fixture has B-frames and this runtime's only
# H.264 encoder cannot produce a pyramid**, so the reordered path is provable here and nowhere
# else — every assertion about it in this file is a unit claim, never a real-media one.
SECOND = 1_000_000_000
_DECODE_ORDER_PTS = (0, 3, 1, 2, 6, 4, 5, 9, 12, 10, 11)


def _reordered_units() -> list[AccessUnit]:
    return [
        AccessUnit(
            pts_ns=pts * SECOND,
            dts_ns=index * SECOND,
            duration_ns=SECOND,
            access_point=pts in {0, 9},
            discontinuity=index == 0,
        )
        for index, pts in enumerate(_DECODE_ORDER_PTS)
    ]


def test_the_survey_reports_a_reordered_stream_before_the_copying_pass_sees_one() -> None:
    """The decision the muxing pass cannot make for itself, and why it is made here.

    With `I(0) P(3) B(1) B(2)` and an end at 2.5 s, `P(3)` is already dropped for its high
    presentation timestamp by the time `B(1)` shows the timestamps running backwards — and `B(1)`
    references it. The verdict has to exist before the second pass starts.
    """

    survey = ClipSourceSurvey(requested_start_ns=0)

    for unit in _reordered_units()[:2]:
        survey.observe(unit)

    # `P(3)` is the second arriving buffer, and its decode timestamp already differs from its
    # presentation timestamp — one buffer before any timestamp has run backwards.
    assert survey.reordered is True
    assert survey.located_ns == 0


def test_the_survey_reports_a_stream_in_presentation_order_as_not_reordered() -> None:
    """The committed fixtures are this stream, so the frame-exact end must survive them."""

    survey = ClipSourceSurvey(requested_start_ns=1_200_000_000)

    for index in range(40):
        survey.observe(_unit(index))

    assert survey.reordered is False
    assert survey.located_ns == 1_000_000_000


def test_a_reordered_remux_closes_on_the_next_access_point_and_reports_the_longer_end() -> None:
    """The end moves outward on a reordered source, because a dropped reference breaks the clip.

    Comparing presentation timestamps alone drops `P(3)` and then admits `B(1)` and `B(2)`, which
    reference it: the artifact opens, reports a plausible duration, and cannot decode its trailing
    frames. A group of pictures beginning at an access point depends on nothing before it, so the
    whole straddling group is copied and the actual end says where the clip really ends.
    """

    gate = ClipGate(
        open_at_ns=0,
        stop_ns=2_500_000_000,
        require_access_point=True,
        reordered=True,
    )

    admitted = [unit.pts_ns for unit in _reordered_units() if gate.admit(unit)]

    # The whole first group, in arrival order, with no hole: the close point is `I(9)`, the first
    # access point at or after the requested end.
    assert admitted == [0, 3 * SECOND, SECOND, 2 * SECOND, 6 * SECOND, 4 * SECOND, 5 * SECOND]
    assert gate.frame_count == 7
    assert gate.actual_start_ns == 0
    # `P(6)` presents last although `B(5)` arrives last, so the end is the greatest admitted
    # extent rather than the last arriving one.
    assert gate.actual_end_ns == 7 * SECOND


def test_a_closed_clip_admits_nothing_that_arrives_after_its_close_point() -> None:
    """A copied stream is a prefix in decode order, so nothing later is a candidate again."""

    gate = ClipGate(
        open_at_ns=0,
        stop_ns=2_500_000_000,
        require_access_point=True,
        reordered=True,
    )
    units = _reordered_units()

    admitted = [unit.pts_ns for unit in units if gate.admit(unit)]

    assert 9 * SECOND not in admitted
    # `B(10)` and `B(11)` present inside the second group and arrive after it opened. Under a
    # presentation-only comparison they are simply past the end; the point here is that the clip
    # has closed, so they are refused without consulting their timestamps at all.
    assert 10 * SECOND not in admitted
    assert gate.observed_frame_count == len(units)


def test_the_gate_reports_a_discontinuity_from_the_flag_and_from_decode_order() -> None:
    """Published rather than assumed, and told apart from ordinary reordering.

    The first admitted buffer always carries the flag — it is the first buffer of a stream — so it
    is ignored exactly as `FrameTimestampTracker` ignores it. A later flagged buffer, or a decode
    timestamp that does not advance, is a real gap in the copied stream.
    """

    from_flag = _remux_gate(open_at_ns=0, stop_ns=SECOND)
    first, *_ = _reordered_units()
    assert first.discontinuity is True
    assert from_flag.admit(first) is True
    assert from_flag.discontinuous is False

    backwards = _remux_gate(open_at_ns=0, stop_ns=10 * SECOND)
    assert backwards.admit(first) is True
    assert (
        backwards.admit(
            AccessUnit(
                pts_ns=SECOND,
                dts_ns=0,
                duration_ns=SECOND,
                access_point=False,
                discontinuity=False,
            )
        )
        is True
    )
    assert backwards.discontinuous is True

    flagged = _remux_gate(open_at_ns=0, stop_ns=10 * SECOND)
    assert flagged.admit(first) is True
    assert (
        flagged.admit(
            AccessUnit(
                pts_ns=SECOND,
                dts_ns=SECOND,
                duration_ns=SECOND,
                access_point=False,
                discontinuity=True,
            )
        )
        is True
    )
    assert flagged.discontinuous is True


def test_reordering_is_not_a_discontinuity() -> None:
    """Presentation timestamps run backwards on every reordered stream, and that is not a gap.

    Monotonicity is judged on decode timestamps for exactly this reason. Conflating the two would
    publish `discontinuity` on every B-frame source in existence.
    """

    gate = ClipGate(
        open_at_ns=0,
        stop_ns=2_500_000_000,
        require_access_point=True,
        reordered=True,
    )

    for unit in _reordered_units():
        gate.admit(unit)

    assert gate.frame_count == 7
    assert gate.discontinuous is False


def _keyframe_plan(start_ns: int, stop_ns: int) -> ClipPlan:
    return ClipPlan(
        source_path=Path("source.mp4"),
        output_path=Path("clip.mp4"),
        window=ClipWindow(start_ns=start_ns, stop_ns=stop_ns, align_start_to_access_point=True),
        encoder=None,
        timeout_seconds=30,
    )


def test_no_muxing_graph_is_ever_seeked() -> None:
    """The invariant with the worst failure mode in this tool, pinned where it costs nothing.

    A flushing seek in a graph ending in `mp4mux` returns success, reaches a clean end of stream,
    and writes a plausible file that will not open — differently at every placement, so a header or
    byte-prefix check passes two of the three broken files. Only the positive open in the
    integration layer catches a regression there, and that layer needs the media runtime. This node
    needs nothing.
    """

    writer = _ClipWriter(
        _keyframe_plan(1_000_000_000, 2_000_000_000),
        gate_element="parse",
        open_at_ns=1_000_000_000,
        reordered=False,
    )

    # The toolkit handle is never consulted, which is the point: there is no condition under which
    # this returns a seek.
    assert writer.seek(object()) is None

    # The one graph that *is* seeked must have no muxer and no file sink in it, or the same seek
    # would corrupt a container again through the other phase.
    locate_factories = {factory for _alias, factory in _LOCATE_GRAPH.elements}
    assert locate_factories.isdisjoint({"mp4mux", "filesink"})
    assert locate_factories == set(LOCATE_ELEMENTS)


def test_a_clip_whose_two_phases_disagree_is_refused_as_corrupt() -> None:
    """The guard between the surveyed start and the copied one, and what lies past it.

    A remux may only ever start early. A copied clip starting *after* the request means the access
    point the survey found was not there when the copy ran, and letting that through reaches
    `ClipVideoData`, whose validator rejects a positive keyframe drift with a pydantic
    `ValidationError` — a type `ClipVideoService._execute` does not catch, so it would escape as an
    untyped error instead of a typed tool result.
    """

    plan = _keyframe_plan(1_000_000_000, 2_000_000_000)
    outcome = GraphOutcome(bus_outcome="eos", pipeline_final_state="NULL", gstreamer_version="1.28.2")
    late = _ClipWriter(plan, gate_element="parse", open_at_ns=1_500_000_000, reordered=False)
    assert late.gate.admit(_surveyed(1_500_000_000, True)) is True

    with pytest.raises(VideoClipError) as refusal:
        GstVideoClipper._observed_clip(plan, late, outcome)

    assert refusal.value.code == "MEDIA_CORRUPT"

    # The same call on an agreeing pair returns a clip, which is what proves the guard above is
    # the assertion doing the work rather than the harness.
    aligned = _ClipWriter(plan, gate_element="parse", open_at_ns=1_000_000_000, reordered=False)
    assert aligned.gate.admit(_surveyed(1_000_000_000, True)) is True

    clipped = GstVideoClipper._observed_clip(plan, aligned, outcome)

    assert clipped.actual_start_ns == 1_000_000_000
    assert clipped.actual_end_ns == 1_000_000_000 + FRAME_NS
    assert clipped.discontinuous is False
