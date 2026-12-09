# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""retrieve_evidence answers "what is at this address in the index" for two kinds of address, and the
schema cannot express "exactly one of chunk_id or from_ns/to_ns" - the handler does, so these tests
pin that down, plus the asymmetry the merge accepted: single-moment mode resolves a moment's
observations and window mode deliberately does not.

The asymmetry is carried by the observation list alone: single-moment mode sets one, window mode
leaves the key off, and the projection turns that absence into a null. There is no second flag to
read first, so these tests assert on both directions of that distinction.

Every call leaves a read_audit row naming what it exposed, written before anything is returned, and a
call whose audit cannot be written returns an error instead of evidence.

The second half covers retrieve.py's row assembly, which is what turns three query results into one
moment's evidence. Whether the SQL selects the right rows is not knowable without Postgres and is
verified against it separately; that captions and overlapping speech are merged in order, and that the
internal chunk primary key never reaches a caller, is knowable here.
"""

from contextlib import asynccontextmanager

import pytest
from fakes import FakeConnection, fake_acquire, handler, time_span

from search import retrieve, search_server
from search.trace import RecordNotWritten

retrieve_tool = handler(search_server.retrieve_evidence)

CONTENT_ID = "b" * 64

MOMENT_COLUMNS = (
    "chunk_pk",
    "content_id",
    "source_uri",
    "chunk_id",
    "source_range",
    "fused_text",
    "artifact_refs",
    "classification",
    "discontinuity",
    "source_type",
)


def _resolved(chunk_id: str, start_ns: int, *, resolved: bool) -> dict:
    """One row as retrieve.py hands it up, before the tool projects it for transport.

    `resolved` is the mode difference: single-moment mode sets an observation list, window mode leaves
    the key off entirely rather than setting an empty one.
    """
    row = {
        "content_id": CONTENT_ID,
        "chunk_id": chunk_id,
        "source_uri": "workspace://inputs/clip.mp4",
        "source_range": time_span(start_ns, start_ns + 1_000_000_000),
        "fused_text": "A framed painting hangs on the wall.",
        "artifact_refs": [
            {
                "artifact_id": "art-1",
                "kind": "frame",
                "uri": "workspace://artifacts/frames/art-1.jpg",
                "sha256": "f" * 64,
            },
        ],
        "classification": "public",
        "discontinuity": False,
        "source_type": "video_frame",
    }
    if resolved:
        row["observations"] = []
    return row


class _AuditedConnection(FakeConnection):
    """A FakeConnection that also carries the audit rows the faked log_read recorded."""

    def __init__(self) -> None:
        super().__init__()
        self.audits: list[dict] = []


@pytest.fixture
def served(monkeypatch):
    """Install a fake connection and record which resolver each call reaches."""

    def install(*, moment=None, range_rows=None, audit_error=None):
        connection = _AuditedConnection()
        calls: list[tuple[str, dict]] = []
        audits = connection.audits

        async def fake_resolve_moment(conn, **kwargs):
            calls.append(("moment", kwargs))
            return moment

        async def fake_resolve_range(conn, **kwargs):
            calls.append(("range", kwargs))
            return list(range_rows or [])

        async def fake_log_read(conn, **kwargs):
            assert conn is connection
            calls.append(("audit", kwargs))
            if audit_error is not None:
                raise audit_error
            audits.append(kwargs)

        monkeypatch.setattr(search_server.db, "acquire", fake_acquire(lambda: connection))
        monkeypatch.setattr(search_server, "resolve_moment", fake_resolve_moment)
        monkeypatch.setattr(search_server, "resolve_range", fake_resolve_range)
        monkeypatch.setattr(search_server, "log_read", fake_log_read)
        return connection, calls

    return install


# ---------------------------------------------------------------------------
# Mode selection
# ---------------------------------------------------------------------------


async def test_a_chunk_id_resolves_that_one_moment_with_its_evidence(served):
    moment = _resolved("pts_1000000000", 1_000_000_000, resolved=True)
    moment["observations"] = [
        {
            "modality": "vlm_caption",
            "content": "A framed painting hangs on the wall.",
            "confidence": 0.91,
            "start_ns": 1_000_000_000,
            "end_ns": 2_000_000_000,
        },
    ]
    _, calls = served(moment=moment)

    result = await retrieve_tool(content_id=CONTENT_ID, chunk_id="pts_1000000000")

    # A single moment still comes back as a list of one, so a caller parses one shape in both modes.
    (evidence,) = result
    assert evidence.observations is not None
    assert evidence.chunk_id == "pts_1000000000"
    assert (evidence.start_ns, evidence.end_ns) == (1_000_000_000, 2_000_000_000)
    assert evidence.timecode == "00:00:01.000-00:00:02.000"
    assert evidence.source_uri == "workspace://inputs/clip.mp4"
    assert [obs.modality for obs in evidence.observations] == ["vlm_caption"]
    assert [kind for kind, _ in calls] == ["moment", "audit"]


async def test_a_moments_frame_is_reported_once_and_its_artifact_digest_not_at_all(served):
    """The stored references carry a sha256 of the artifact's own bytes, which sits one field away from
    content_id - also a sha256 of bytes, and the one every tool here takes. Passing the wrong one
    returns an empty result with no error, so the two are never published side by side."""
    served(moment=_resolved("pts_1000000000", 1_000_000_000, resolved=True))

    result = await retrieve_tool(content_id=CONTENT_ID, chunk_id="pts_1000000000")

    (evidence,) = result
    assert evidence.frame_uri == "workspace://artifacts/frames/art-1.jpg"
    # Reported once as frame_uri and not a second time under artifacts, which for a moment whose only
    # artifact is its frame leaves that list empty.
    assert evidence.artifacts == []
    published = evidence.model_dump_json()
    assert "artifact_id" not in published
    assert "f" * 64 not in published


async def test_a_detection_observation_keeps_its_box_and_crop_on_the_wire(served):
    """resolve_moment builds a detection's box and crop uri into its observation dict, but that dict
    still has to survive Evidence.model_validate(...) - the actual wire-shaping step a caller's
    response comes from - not just retrieve.py's own return value. The frame the detection sits in is
    reported on the moment instead, because every detection in a chunk shares it."""
    moment = _resolved("pts_1000000000", 1_000_000_000, resolved=True)
    moment["observations"] = [
        {
            "modality": "detection",
            "content": "person",
            "confidence": 0.9,
            "box": {"x_min": 0.1, "y_min": 0.1, "x_max": 0.3, "y_max": 0.3},
            "crop_uri": "workspace://artifacts/crops/d1.jpg",
        },
    ]
    served(moment=moment)

    result = await retrieve_tool(content_id=CONTENT_ID, chunk_id="pts_1000000000")

    (evidence,) = result
    assert evidence.observations is not None
    (obs,) = evidence.observations
    assert obs.box == {"x_min": 0.1, "y_min": 0.1, "x_max": 0.3, "y_max": 0.3}
    assert obs.crop_uri == "workspace://artifacts/crops/d1.jpg"


async def test_a_detections_own_identifier_is_not_published(served):
    """The detector's per-box id addresses nothing here: no tool accepts one, and it cannot be
    correlated with anything outside the detect_objects call that produced it. Published, it is one
    more opaque token beside two that do address something."""
    moment = _resolved("pts_1000000000", 1_000_000_000, resolved=True)
    moment["observations"] = [
        {
            "modality": "detection",
            "content": "person",
            "confidence": 0.9,
            "box": {"x_min": 0.1, "y_min": 0.1, "x_max": 0.3, "y_max": 0.3},
            "detection_id": "det_0007",
        },
    ]
    served(moment=moment)

    result = await retrieve_tool(content_id=CONTENT_ID, chunk_id="pts_1000000000")

    (evidence,) = result
    assert "det_0007" not in evidence.model_dump_json()
    assert "detection_id" not in evidence.model_dump_json()


async def test_an_observation_publishes_only_the_keys_its_own_kind_has(served):
    """The three observation kinds share one model, so a caption carries no box and a detection no time
    span. Serializing the absent ones as nulls put roughly a third of this payload into keys that said
    nothing, and invited a reader to treat "no box recorded" as a claim about the frame."""
    moment = _resolved("pts_1000000000", 1_000_000_000, resolved=True)
    moment["observations"] = [
        {
            "modality": "vlm_caption",
            "content": "A framed painting hangs on the wall.",
            "confidence": 0.91,
            "start_ns": 1_000_000_000,
            "end_ns": 2_000_000_000,
        },
        {
            "modality": "detection",
            "content": "person",
            "confidence": 0.9,
            "box": {"x_min": 0.1, "y_min": 0.1, "x_max": 0.3, "y_max": 0.3},
        },
    ]
    served(moment=moment)

    result = await retrieve_tool(content_id=CONTENT_ID, chunk_id="pts_1000000000")

    (evidence,) = result
    assert evidence.observations is not None
    caption, detection = (obs.model_dump() for obs in evidence.observations)
    assert set(caption) == {"modality", "content", "confidence", "start_ns", "end_ns"}
    assert set(detection) == {"modality", "content", "confidence", "box"}
    # Dropped from the payload, still declared and described in the advertised schema, so a caller
    # reading the tool's contract knows what a detection can carry before it sees one.
    published = evidence.observations[0].__class__.model_json_schema()["properties"]
    assert {"box", "crop_uri", "start_ns", "end_ns"} <= set(published)


async def test_a_time_window_lists_the_moments_in_it_without_their_evidence(served):
    rows = [
        _resolved("pts_1000000000", 1_000_000_000, resolved=False),
        _resolved("segment_0", 1_500_000_000, resolved=False),
    ]
    _, calls = served(range_rows=rows)

    result = await retrieve_tool(content_id=CONTENT_ID, from_ns=0, to_ns=30_000_000_000)

    assert [evidence.chunk_id for evidence in result] == ["pts_1000000000", "segment_0"]
    # Every row is citable in this mode - that is what the source_asset join is for - but none carries
    # observations, and a null list says "not looked up" where an empty one would claim "none recorded".
    assert all(evidence.source_uri == "workspace://inputs/clip.mp4" for evidence in result)
    assert [evidence.observations for evidence in result] == [None, None]
    assert [kind for kind, _ in calls] == ["range", "audit"]


async def test_a_resolved_moment_with_nothing_recorded_is_an_empty_list_not_a_null(served):
    """The distinction the null carries only works in both directions: a silent, uncaptioned frame was
    looked up and had nothing, which is a different fact from a window-mode row that was never looked
    up, and a caller decides whether to derive more from exactly that difference."""
    served(moment=_resolved("pts_1000000000", 1_000_000_000, resolved=True))

    result = await retrieve_tool(content_id=CONTENT_ID, chunk_id="pts_1000000000")

    (evidence,) = result
    assert evidence.observations == []


async def test_a_window_rows_unlooked_up_observations_survive_as_an_explicit_null(served):
    """A moment drops its own unset fields from the payload, which would silently take this null with
    them and collapse the distinction the whole mode asymmetry rests on: absent would read as "this
    moment has no observations" rather than "call again with its chunk_id to see them"."""
    served(range_rows=[_resolved("pts_1000000000", 1_000_000_000, resolved=False)])

    result = await retrieve_tool(content_id=CONTENT_ID, from_ns=0, to_ns=30_000_000_000)

    (evidence,) = result
    published = evidence.model_dump()
    assert "observations" in published
    assert published["observations"] is None
    assert '"observations":null' in evidence.model_dump_json()


async def test_a_moments_unset_provenance_fields_are_omitted_rather_than_sent_as_nulls(served):
    """Everything except the observation list drops out when it has no value, so a transcript segment
    with no frame and no source URI does not carry keys asserting their own absence."""
    row = _resolved("pts_1000000000", 1_000_000_000, resolved=True)
    row["source_uri"] = None
    row["artifact_refs"] = []
    served(moment=row)

    result = await retrieve_tool(content_id=CONTENT_ID, chunk_id="pts_1000000000")

    (evidence,) = result
    published = evidence.model_dump()
    assert not {"source_uri", "frame_uri"} & set(published)
    assert published["access_policy"]["classification"] == "public"
    assert published["observations"] == []


async def test_each_mode_forwards_its_own_arguments(served):
    _, moment_calls = served(moment=_resolved("pts_0", 0, resolved=True))
    await retrieve_tool(
        content_id=CONTENT_ID,
        chunk_id="pts_0",
        tenant="acme",
        allowed_classifications=["public"],
    )
    assert moment_calls[0][1] == {
        "content_id": CONTENT_ID,
        "chunk_id": "pts_0",
        "tenant": "acme",
        "allowed_classifications": ["public"],
    }

    _, range_calls = served(range_rows=[])
    await retrieve_tool(
        content_id=CONTENT_ID,
        from_ns=1_000,
        to_ns=2_000,
        tenant="acme",
        allowed_classifications=["public"],
    )
    assert range_calls[0][1] == {
        "content_id": CONTENT_ID,
        "from_ns": 1_000,
        "to_ns": 2_000,
        "tenant": "acme",
        "allowed_classifications": ["public"],
        "limit": retrieve.DEFAULT_WINDOW_LIMIT,
        "offset": 0,
    }


@pytest.mark.security
async def test_an_omitted_filter_forwards_the_deployment_default_in_both_modes(served, monkeypatch):
    monkeypatch.setattr(search_server.config, "DEFAULT_ALLOWED_CLASSIFICATIONS", ("public", "internal"))
    _, moment_calls = served(moment=_resolved("pts_0", 0, resolved=True))
    await retrieve_tool(content_id=CONTENT_ID, chunk_id="pts_0")
    _, range_calls = served(range_rows=[])
    await retrieve_tool(content_id=CONTENT_ID, from_ns=1_000, to_ns=2_000)

    assert moment_calls[0][1]["allowed_classifications"] == ["public", "internal"]
    assert range_calls[0][1]["allowed_classifications"] == ["public", "internal"]


@pytest.mark.parametrize(
    ("allowed_classifications", "admitted_by"),
    [(None, "default"), (["public"], "caller")],
)
async def test_each_moment_says_which_filter_admitted_it_in_both_modes(
    served,
    allowed_classifications,
    admitted_by,
):
    served(
        moment=_resolved("pts_0", 0, resolved=True),
        range_rows=[_resolved("pts_0", 0, resolved=False)],
    )

    by_key = await retrieve_tool(
        content_id=CONTENT_ID,
        chunk_id="pts_0",
        tenant="acme",
        allowed_classifications=allowed_classifications,
    )
    by_window = await retrieve_tool(
        content_id=CONTENT_ID,
        from_ns=0,
        to_ns=1_000,
        tenant="acme",
        allowed_classifications=allowed_classifications,
    )

    for (evidence,) in (by_key, by_window):
        assert evidence.access_policy.model_dump() == {
            "tenant": "acme",
            "classification": "public",
            "admitted_by": admitted_by,
        }


@pytest.mark.parametrize("discontinuity", [True, False])
async def test_a_moments_discontinuity_is_published_in_both_modes(served, discontinuity):
    moment = _resolved("pts_0", 0, resolved=True) | {"discontinuity": discontinuity}
    window_row = _resolved("pts_0", 0, resolved=False) | {"discontinuity": discontinuity}
    served(moment=moment, range_rows=[window_row])

    (by_key,) = await retrieve_tool(content_id=CONTENT_ID, chunk_id="pts_0")
    (by_window,) = await retrieve_tool(content_id=CONTENT_ID, from_ns=0, to_ns=1_000)

    assert by_key.model_dump()["discontinuity"] is discontinuity
    assert by_window.model_dump()["discontinuity"] is discontinuity


@pytest.mark.parametrize(
    ("source_type", "modality"),
    [("video_frame", "visual"), ("video_event", "visual"), ("transcript_segment", "speech")],
)
async def test_a_moments_kind_and_modality_are_published_in_both_modes(served, source_type, modality):
    moment = _resolved("pts_0", 0, resolved=True) | {"source_type": source_type}
    window_row = _resolved("pts_0", 0, resolved=False) | {"source_type": source_type}
    served(moment=moment, range_rows=[window_row])

    (by_key,) = await retrieve_tool(content_id=CONTENT_ID, chunk_id="pts_0")
    (by_window,) = await retrieve_tool(content_id=CONTENT_ID, from_ns=0, to_ns=1_000)

    for entry in (by_key, by_window):
        assert (entry.source_type, entry.modality) == (source_type, modality)


@pytest.mark.security
async def test_a_resolved_moment_is_audited_with_what_it_exposed(served):
    connection, _ = served(moment=_resolved("pts_0", 0, resolved=True))

    await retrieve_tool(
        content_id=CONTENT_ID,
        chunk_id="pts_0",
        tenant="acme",
        job_id="job-9",
        allowed_classifications=["public"],
    )

    assert connection.audits == [
        {
            "tool": "retrieve_evidence",
            "tenant": "acme",
            "job_id": "job-9",
            "source_id": CONTENT_ID,
            "request": {"mode": "moment", "chunk_id": "pts_0"},
            "exposed": ["pts_0"],
            "found": True,
            "allowed_classifications": ["public"],
            "classification_filter_source": "caller",
        }
    ]


@pytest.mark.security
async def test_a_window_is_audited_with_its_page_and_every_moment_it_exposed(served, monkeypatch):
    monkeypatch.setattr(search_server.config, "DEFAULT_ALLOWED_CLASSIFICATIONS", ("public",))
    connection, _ = served(
        range_rows=[
            _resolved("pts_0", 0, resolved=False),
            _resolved("pts_1", 1_000, resolved=False),
        ]
    )

    await retrieve_tool(content_id=CONTENT_ID, from_ns=0, to_ns=5_000, limit=2, offset=4)

    (audit,) = connection.audits
    assert audit["request"] == {"mode": "window", "from_ns": 0, "to_ns": 5_000, "limit": 2, "offset": 4}
    assert audit["exposed"] == ["pts_0", "pts_1"]
    assert audit["found"] is True
    assert (audit["allowed_classifications"], audit["classification_filter_source"]) == (
        ["public"],
        "default",
    )


@pytest.mark.security
async def test_a_call_that_found_nothing_is_audited_as_such(served):
    connection, _ = served(moment=None)

    await retrieve_tool(content_id=CONTENT_ID, chunk_id="pts_missing")

    (audit,) = connection.audits
    assert (audit["exposed"], audit["found"]) == ([], False)


@pytest.mark.security
async def test_evidence_whose_audit_cannot_be_written_is_withheld(served):
    served(moment=_resolved("pts_0", 0, resolved=True), audit_error=OSError("connection lost"))

    with pytest.raises(RecordNotWritten, match="retrieve_evidence could not record its audit"):
        await retrieve_tool(content_id=CONTENT_ID, chunk_id="pts_0")


async def test_an_unknown_moment_is_an_empty_list_not_an_error(served):
    """An invented or mistyped identifier is the same answer as an unindexed asset, by design."""
    _, _ = served(moment=None)

    assert await retrieve_tool(content_id=CONTENT_ID, chunk_id="pts_does_not_exist") == []


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({"chunk_id": "pts_0", "from_ns": 0, "to_ns": 1}, "not both"),
        ({"chunk_id": "pts_0", "from_ns": 0}, "not both"),
        ({}, "either chunk_id"),
        ({"from_ns": 0}, "needs both from_ns and to_ns"),
        ({"to_ns": 1_000}, "needs both from_ns and to_ns"),
    ],
)
async def test_addressing_a_moment_both_ways_or_neither_is_rejected_before_connecting(monkeypatch, arguments, expected):
    """Rejected in the handler, and rejected early: an argument combination that cannot mean anything
    should not cost a database connection."""

    @asynccontextmanager
    async def must_not_connect(timeout=None):
        raise AssertionError("a rejected argument combination opened a connection")
        yield  # pragma: no cover - required so this is a generator function

    monkeypatch.setattr(search_server.db, "acquire", must_not_connect)

    with pytest.raises(ValueError, match=expected):
        await retrieve_tool(content_id=CONTENT_ID, **arguments)


# ---------------------------------------------------------------------------
# retrieve.py: assembling one moment's evidence from its query results
# ---------------------------------------------------------------------------


async def test_resolve_moment_merges_captions_with_overlapping_speech():
    """A moment's own captions come from its observation rows; the speech over it comes from the
    transcript chunks whose time span overlaps, because a spoken line is its own chunk rather than an
    observation hanging off this one."""
    connection = FakeConnection(
        (
            MOMENT_COLUMNS,
            [
                (
                    42,
                    CONTENT_ID,
                    "workspace://inputs/clip.mp4",
                    "pts_1000000000",
                    time_span(1_000_000_000, 2_000_000_000),
                    "A framed painting hangs on the wall.",
                    [{"artifact_id": "art-1", "kind": "frame"}],
                    "public",
                    False,
                    "video_frame",
                )
            ],
        ),
        (
            ("modality", "content", "confidence", "source_range"),
            [
                (
                    "scene_caption",
                    "A framed painting hangs on the wall.",
                    0.91,
                    time_span(1_000_000_000, 2_000_000_000),
                ),
            ],
        ),
        (("label", "confidence", "box", "detection_id", "crop_uri"), []),
        (
            ("fused_text", "time_span"),
            [
                ("and that's the painting we bought in Rome", time_span(1_500_000_000, 2_500_000_000)),
            ],
        ),
    )

    moment = await retrieve.resolve_moment(
        connection,
        CONTENT_ID,
        "pts_1000000000",
        "default",
        allowed_classifications=["public"],
    )
    assert moment is not None

    # A spoken line has no confidence of its own to report, so it carries no such key rather than a
    # null one: an absent key becomes an absent field on the wire, where a null would read as a
    # confidence that was measured and found empty.
    assert moment["observations"] == [
        {
            "modality": "scene_caption",
            "content": "A framed painting hangs on the wall.",
            "confidence": 0.91,
            "start_ns": 1_000_000_000,
            "end_ns": 2_000_000_000,
        },
        {
            "modality": "transcript_segment",
            "content": "and that's the painting we bought in Rome",
            "start_ns": 1_500_000_000,
            "end_ns": 2_500_000_000,
        },
    ]
    # The row's internal primary key keys the two follow-up queries and must not survive into the
    # result: chunk_id, the caller-facing key, is what gets passed back to this tool.
    assert "chunk_pk" not in moment
    assert connection.params_of(1)["chunk_pk"] == 42
    assert connection.params_of(0)["allowed_classifications"] == ["public"]


async def test_resolve_moment_on_a_transcript_segment_chunk_returns_its_own_text_as_evidence():
    """A transcript_segment chunk is its own evidence: its fused_text is the segment's own speech, it
    has no observation rows of its own (the segment's text lives directly on the chunk, not as a
    separate text_observation), and no other transcript_segment chunk should overlap it, since
    upstream guarantees segments are ordered and non-overlapping."""
    connection = FakeConnection(
        (
            MOMENT_COLUMNS,
            [
                (
                    99,
                    CONTENT_ID,
                    "workspace://inputs/clip.mp4",
                    "segment_9000000000",
                    time_span(9_000_000_000, 11_000_000_000),
                    "there's a fire on the third floor get everyone out",
                    [],
                    "public",
                    True,
                    "transcript_segment",
                )
            ],
        ),
        (("modality", "content", "confidence", "source_range"), []),
        (("label", "confidence", "box", "detection_id", "crop_uri"), []),
        (("fused_text", "time_span"), []),
    )

    moment = await retrieve.resolve_moment(
        connection,
        CONTENT_ID,
        "segment_9000000000",
        "default",
        allowed_classifications=["public"],
    )
    assert moment is not None

    assert moment["fused_text"] == "there's a fire on the third floor get everyone out"
    assert moment["discontinuity"] is True
    assert (moment["source_range"].lower, moment["source_range"].upper) == (
        9_000_000_000,
        11_000_000_000,
    )
    assert moment["observations"] == []


@pytest.mark.security
async def test_neither_mode_can_be_resolved_without_a_classification_filter():
    """The filter is required rather than defaulting to every classification, so no internal caller
    can resolve evidence unfiltered by leaving it out."""
    # The calls leave the required keyword out on purpose: the TypeError is what this test asserts.
    with pytest.raises(TypeError, match="allowed_classifications"):
        await retrieve.resolve_moment(  # pyright: ignore[reportCallIssue]  # pylint: disable=missing-kwoa
            FakeConnection(), CONTENT_ID, "pts_0", "default"
        )
    with pytest.raises(TypeError, match="allowed_classifications"):
        await retrieve.resolve_range(  # pyright: ignore[reportCallIssue]  # pylint: disable=missing-kwoa
            FakeConnection(), CONTENT_ID, 0, 1_000, "default"
        )


async def test_resolve_moment_stops_at_one_query_when_nothing_matched():
    """No moment means no observations to look up - the two follow-up queries must not run, which is
    also why the fake fails a query it was given no result for."""
    connection = FakeConnection((MOMENT_COLUMNS, []))

    assert (
        await retrieve.resolve_moment(
            connection,
            CONTENT_ID,
            "pts_nope",
            "default",
            allowed_classifications=["public"],
        )
        is None
    )
    assert len(connection.executed) == 1


async def test_resolve_range_leaves_the_observation_key_off_every_row():
    """Window mode does not run the observation queries, and says so by omitting the key rather than
    setting an empty list: the projection turns that absence into a null, which is what keeps "not
    looked up" distinguishable from "looked up and nothing was recorded"."""
    columns = MOMENT_COLUMNS[1:]  # same projection, minus the primary key window mode has no use for
    connection = FakeConnection(
        (
            columns,
            [
                (
                    CONTENT_ID,
                    "workspace://inputs/clip.mp4",
                    "pts_1000000000",
                    time_span(1_000_000_000, 2_000_000_000),
                    "A framed painting.",
                    [],
                    "public",
                    False,
                    "video_frame",
                ),
                (
                    CONTENT_ID,
                    "workspace://inputs/clip.mp4",
                    "segment_0",
                    time_span(1_500_000_000, 2_500_000_000),
                    "the painting we bought",
                    [],
                    "public",
                    True,
                    "transcript_segment",
                ),
            ],
        )
    )

    rows = await retrieve.resolve_range(
        connection,
        CONTENT_ID,
        0,
        30_000_000_000,
        "default",
        allowed_classifications=["public"],
    )

    assert [row["chunk_id"] for row in rows] == ["pts_1000000000", "segment_0"]
    assert [row["discontinuity"] for row in rows] == [False, True]
    assert all("observations" not in row for row in rows)
    assert len(connection.executed) == 1
    assert connection.params_of(0) == {
        "content_id": CONTENT_ID,
        "tenant": "default",
        "start_ns": 0,
        "end_ns": 30_000_000_000,
        "allowed_classifications": ["public"],
        "limit": retrieve.DEFAULT_WINDOW_LIMIT,
        "offset": 0,
    }


async def test_both_resolvers_select_the_moments_kind():
    moment_connection = FakeConnection(
        (
            MOMENT_COLUMNS,
            [
                (
                    7,
                    CONTENT_ID,
                    "workspace://inputs/clip.mp4",
                    "pts_0",
                    time_span(0, 1_000),
                    "t",
                    [],
                    "public",
                    False,
                    "video_event",
                )
            ],
        ),
        (("modality", "content", "confidence", "source_range"), []),
        (("label", "confidence", "box", "detection_id", "crop_uri"), []),
        (("fused_text", "time_span"), []),
    )
    range_connection = FakeConnection((MOMENT_COLUMNS[1:], []))

    moment = await retrieve.resolve_moment(
        moment_connection,
        CONTENT_ID,
        "pts_0",
        "default",
        allowed_classifications=["public"],
    )
    assert moment is not None
    await retrieve.resolve_range(
        range_connection,
        CONTENT_ID,
        0,
        1_000,
        "default",
        allowed_classifications=["public"],
    )

    assert moment["source_type"] == "video_event"
    for connection in (moment_connection, range_connection):
        projection = connection.executed[0][0].split("FROM", 1)[0]
        assert "fc.source_type" in projection


async def test_resolve_range_pages_the_window_in_sql_rather_than_after_the_fact():
    """The bound has to be in the query. A window can cover an entire asset - an hour sampled once a
    second is thousands of rows - and fetching all of them to return fifty pays the full transfer and
    row-assembly cost for rows nobody reads."""
    columns = MOMENT_COLUMNS[1:]
    connection = FakeConnection((columns, []))

    await retrieve.resolve_range(
        connection,
        CONTENT_ID,
        0,
        30_000_000_000,
        "default",
        limit=25,
        offset=50,
        allowed_classifications=["public"],
    )

    statement = connection.executed[0][0]
    assert "LIMIT %(limit)s" in statement
    assert "OFFSET %(offset)s" in statement
    assert connection.params_of(0)["limit"] == 25
    assert connection.params_of(0)["offset"] == 50


async def test_resolve_range_orders_by_a_total_order_so_pages_cannot_drop_or_repeat_a_moment():
    """Two moments can start at the same instant - a sampled frame and an event detected on it - and
    LIMIT/OFFSET over an order that does not distinguish them lets a row appear on two pages or on
    none. The chunk key breaks every remaining tie."""
    columns = MOMENT_COLUMNS[1:]
    connection = FakeConnection((columns, []))

    await retrieve.resolve_range(
        connection,
        CONTENT_ID,
        0,
        30_000_000_000,
        "default",
        allowed_classifications=["public"],
    )

    statement = connection.executed[0][0]
    order_by = statement.split("ORDER BY", 1)[1]
    assert "chunk_key" in order_by.split("LIMIT", 1)[0]


@pytest.mark.security
async def test_a_window_returns_a_bounded_page_by_default(served):
    """A window mode with no bound was one call away from a multi-megabyte response, from a tool whose
    own description invited walking a timeline with it."""
    _, range_calls = served(range_rows=[])

    await retrieve_tool(content_id=CONTENT_ID, from_ns=0, to_ns=3_600_000_000_000)

    assert range_calls[0][1]["limit"] == retrieve.DEFAULT_WINDOW_LIMIT
    assert range_calls[0][1]["offset"] == 0


async def test_a_window_forwards_an_explicit_page(served):
    _, range_calls = served(range_rows=[])

    await retrieve_tool(content_id=CONTENT_ID, from_ns=0, to_ns=3_600_000_000_000, limit=10, offset=30)

    assert range_calls[0][1]["limit"] == 10
    assert range_calls[0][1]["offset"] == 30


async def test_paging_a_single_moment_is_refused_rather_than_silently_ignored(served):
    """chunk_id resolves exactly one moment, so a limit beside it describes an intent the call cannot
    carry out. Accepting and dropping it would answer as though it had been applied."""
    served(moment=_resolved("pts_0", 0, resolved=True))

    with pytest.raises(ValueError, match="limit and offset apply to time-window mode only"):
        await retrieve_tool(content_id=CONTENT_ID, chunk_id="pts_0", limit=10)

    with pytest.raises(ValueError, match="limit and offset apply to time-window mode only"):
        await retrieve_tool(content_id=CONTENT_ID, chunk_id="pts_0", offset=10)


@pytest.mark.security
async def test_resolve_range_refuses_an_empty_tenant_without_querying():
    """An empty tenant partitions nothing, so it is answered without a round trip."""
    connection = FakeConnection()

    assert await retrieve.resolve_range(connection, CONTENT_ID, 0, 1_000, "", allowed_classifications=["public"]) == []
    assert not connection.executed
