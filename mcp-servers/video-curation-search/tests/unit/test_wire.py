# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""wire.py is the one place a storage row becomes something a calling model reads, so it is the one
place to assert what does and does not cross that boundary.

Two kinds of test here. The conversions - Postgres range and numeric types to JSON-transportable
ones, nanoseconds to a timecode - are ordinary input/output checks. The projections are the
interesting ones: they assert on the *absence* of fields, because the whole point of an allow-list is
that a column nobody described cannot reach a caller by being added to a table.
"""

from datetime import datetime, timezone
from decimal import Decimal

import pytest
from fakes import time_span

from search import wire

CONTENT_ID = "e" * 64


def _evidence(row: dict) -> dict:
    return wire.evidence_moment(
        {"classification": "public", "source_type": "video_frame", **row},
        tenant="acme",
        admitted_by="caller",
    )


def test_storage_types_become_json_transportable_ones():
    """Every read tool projects through normalize_row first: a psycopg range is two integers a caller
    can pass back as arguments, and a Decimal or a datetime left as-is is not serializable at all."""
    normalized = wire.normalize_row(
        {
            "chunk_id": "pts_0",
            "source_range": time_span(0, 1_000_000_000),
            "updated_at": datetime(2026, 9, 2, 12, 30, tzinfo=timezone.utc),
            "score": Decimal("0.5"),
            "artifact_refs": [{"artifact_id": "art-1"}],
        }
    )

    assert normalized == {
        "chunk_id": "pts_0",
        "start_ns": 0,
        "end_ns": 1_000_000_000,
        "updated_at": "2026-09-02T12:30:00+00:00",
        "score": 0.5,
        "artifact_refs": [{"artifact_id": "art-1"}],
    }


@pytest.mark.parametrize(
    ("start_ns", "end_ns", "expected"),
    [
        (41_800_000_000, 42_200_000_000, "00:00:41.800-00:00:42.200"),
        (0, 0, "00:00:00.000-00:00:00.000"),
        (3_725_500_000_000, 3_726_000_000_000, "01:02:05.500-01:02:06.000"),
        (None, 42_200_000_000, None),
        (41_800_000_000, None, None),
        (None, None, None),
    ],
)
def test_a_span_is_formatted_only_when_both_bounds_are_known(start_ns, end_ns, expected):
    """A missing bound yields no timecode rather than a half-formatted one: a caller must never read a
    timestamp that silently stands in for a boundary nobody recorded."""
    assert wire.format_timespan(start_ns, end_ns) == expected


def test_sub_millisecond_precision_rounds_rather_than_truncates():
    """A frame sampled at a non-integral millisecond should read as the millisecond it is nearest, so
    a timecode a human scrubs to lands on the frame rather than just before it."""
    assert wire.format_timestamp(1_999_600_000) == "00:00:02.000"
    assert wire.format_timestamp(1_999_400_000) == "00:00:01.999"


def test_an_artifact_reference_is_trimmed_to_what_a_caller_can_cite():
    """The stored reference is the upstream artifact object in full, including a sha256 of the
    artifact's own bytes - which sits one field away from content_id, also a sha256 of bytes, and
    passing the wrong one to any tool here returns an empty result with no error. The artifact's own
    id goes the same way: no tool here accepts one, so publishing it beside content_id only offers a
    second identifier to confuse for the one that works. Size, media type and access class are
    equally unusable, since this server serves no bytes."""
    trimmed = wire.artifact_ref(
        {
            "artifact_id": "art-1",
            "kind": "frame",
            "uri": "workspace://artifacts/frames/art-1.jpg",
            "sha256": "f" * 64,
            "media_type": "image/jpeg",
            "size_bytes": 91_233,
            "source_range": {"start_ns": 0, "end_ns": 1_000_000_000},
            "tool_contract": "sample_frames@1.0.0",
            "access_class": "internal",
        }
    )

    assert trimmed == {"kind": "frame", "uri": "workspace://artifacts/frames/art-1.jpg"}


def test_an_unprojected_column_does_not_reach_a_search_result():
    """The allow-list, not the query, decides what a caller sees: a column added to fusion_chunk and
    selected by a leg arrives here and is dropped, rather than appearing in a payload the calling model
    then has to reason about. The per-leg scores stay behind too; only the score the pool was ordered
    by crosses, as retrieval_score."""
    chunk = wire.search_chunk(
        {
            "content_id": CONTENT_ID,
            "chunk_id": "pts_1000000000",
            "source_range": time_span(1_000_000_000, 2_000_000_000),
            "fused_caption": "A framed painting hangs on the wall.",
            "source_type": "video_frame",
            "classification": "public",
            "rerank_score": 0.87,
            "duplicate_count": 2,
            "embed_status": "embedded",
            "score": Decimal("0.0325"),
            "dense_score": 0.71,
            "sparse_score": 0.42,
            "vector_namespace": "BAAI/bge-base-en-v1.5",
            "some_column_added_later": "whatever it holds",
        },
        tenant="acme",
        admitted_by="caller",
    )

    assert chunk == {
        "content_id": CONTENT_ID,
        "chunk_id": "pts_1000000000",
        "start_ns": 1_000_000_000,
        "end_ns": 2_000_000_000,
        "fused_caption": "A framed painting hangs on the wall.",
        "source_type": "video_frame",
        "modality": "visual",
        "retrieval_score": 0.0325,
        "rerank_score": 0.87,
        "duplicate_count": 2,
        "timecode": "00:00:01.000-00:00:02.000",
        "matched_by": "both",
        "access_policy": {"tenant": "acme", "classification": "public", "admitted_by": "caller"},
    }


def _retrieved_row(**overrides) -> dict:
    return {
        "content_id": CONTENT_ID,
        "chunk_id": "pts_1000000000",
        "source_range": time_span(1_000_000_000, 2_000_000_000),
        "fused_caption": "A framed painting hangs on the wall.",
        "source_type": "video_frame",
        "classification": "internal",
        "score": 0.71,
        "dense_score": 0.71,
    } | overrides


def test_a_dense_only_moment_still_names_the_leg_that_found_it():
    """retrieval_score means cosine similarity under dense and a fused rank score under hybrid, so
    which leg matched is reported on every moment for the score beside it to be read correctly."""
    assert wire.search_chunk(_retrieved_row(), tenant="acme", admitted_by="default")["matched_by"] == ("semantic")


@pytest.mark.parametrize(
    ("source_type", "expected"),
    [("video_frame", "visual"), ("video_event", "visual"), ("transcript_segment", "speech")],
)
def test_a_moments_modality_follows_its_kind(source_type, expected):
    chunk = wire.search_chunk(
        _retrieved_row(source_type=source_type),
        tenant="acme",
        admitted_by="default",
    )

    assert chunk["modality"] == expected


@pytest.mark.parametrize(
    ("source_type", "expected"),
    [("video_frame", "visual"), ("video_event", "visual"), ("transcript_segment", "speech")],
)
def test_evidence_reports_the_moments_kind_and_the_same_modality_search_does(source_type, expected):
    row = _retrieved_row(source_type=source_type)
    moment = _evidence({**row, "fused_text": "t", "artifact_refs": []})

    assert (moment["source_type"], moment["modality"]) == (source_type, expected)
    assert moment["modality"] == wire.search_chunk(row, tenant="acme", admitted_by="caller")["modality"]


@pytest.mark.parametrize("admitted_by", ["caller", "default"])
def test_the_access_policy_names_the_filter_that_admitted_the_moment(admitted_by):
    row = _retrieved_row()

    assert wire.search_chunk(row, tenant="acme", admitted_by=admitted_by)["access_policy"] == {
        "tenant": "acme",
        "classification": "internal",
        "admitted_by": admitted_by,
    }
    moment = wire.evidence_moment(
        {**row, "fused_text": "t", "artifact_refs": []},
        tenant="acme",
        admitted_by=admitted_by,
    )
    assert moment["access_policy"] == {
        "tenant": "acme",
        "classification": "internal",
        "admitted_by": admitted_by,
    }


@pytest.mark.parametrize("discontinuity", [True, False])
def test_a_moments_measured_discontinuity_reaches_its_evidence(discontinuity):
    moment = _evidence(
        {
            "content_id": CONTENT_ID,
            "chunk_id": "pts_0",
            "source_range": time_span(0, 1),
            "fused_text": "t",
            "artifact_refs": [],
            "discontinuity": discontinuity,
        }
    )

    assert moment["discontinuity"] is discontinuity


def test_a_resolved_moment_reports_its_frame_once_rather_than_per_detection():
    """A detection-heavy moment must not repeat the same frame uri on every box. Every detection in a
    chunk sits in the same frame, so it belongs to the moment; what differs per detection is its own
    crop."""
    moment = _evidence(
        {
            "content_id": CONTENT_ID,
            "chunk_id": "pts_1000000000",
            "source_uri": "workspace://inputs/clip.mp4",
            "source_range": time_span(1_000_000_000, 2_000_000_000),
            "fused_text": "A framed painting hangs on the wall.",
            "classification": "public",
            "artifact_refs": [
                {"artifact_id": "art-0", "kind": "audio", "uri": "workspace://artifacts/audio/art-0.wav"},
                {
                    "artifact_id": "art-1",
                    "kind": "frame",
                    "uri": "workspace://artifacts/frames/art-1.jpg",
                    "sha256": "f" * 64,
                },
            ],
            "observations": [
                {
                    "modality": "detection",
                    "content": "painting",
                    "confidence": 0.9,
                    "box": {"x_min": 0.1, "y_min": 0.1, "x_max": 0.3, "y_max": 0.3},
                    "detection_id": "d1",
                    "crop_uri": "workspace://artifacts/crops/d1.jpg",
                },
            ],
        }
    )

    assert moment["frame_uri"] == "workspace://artifacts/frames/art-1.jpg"
    assert moment["timecode"] == "00:00:01.000-00:00:02.000"
    # The frame is hoisted out of artifacts rather than listed twice; the audio reference has no
    # other home and stays.
    assert moment["artifacts"] == [
        {"kind": "audio", "uri": "workspace://artifacts/audio/art-0.wav"},
    ]
    (observation,) = moment["observations"]
    assert observation["crop_uri"] == "workspace://artifacts/crops/d1.jpg"


def test_a_crop_is_reported_on_its_own_detection_and_not_again_under_artifacts():
    """A crop listed under artifacts is an anonymous uri: the label it belongs to is only knowable
    from the detection carrying it, so the moment-level copy adds bytes and loses the association."""
    moment = _evidence(
        {
            "content_id": CONTENT_ID,
            "chunk_id": "pts_1000000000",
            "source_range": time_span(1_000_000_000, 2_000_000_000),
            "fused_text": "A framed painting hangs on the wall.",
            "artifact_refs": [
                {"artifact_id": "art-1", "kind": "frame", "uri": "workspace://frames/art-1.jpg"},
                {"artifact_id": "art-2", "kind": "crop", "uri": "workspace://crops/d1.jpg"},
                {"artifact_id": "art-3", "kind": "crop", "uri": "workspace://crops/d2.jpg"},
            ],
            "observations": [
                {
                    "modality": "detection",
                    "content": "painting",
                    "confidence": 0.9,
                    "crop_uri": "workspace://crops/d1.jpg",
                },
            ],
        }
    )

    assert moment["artifacts"] == []
    assert moment["frame_uri"] == "workspace://frames/art-1.jpg"
    (observation,) = moment["observations"]
    assert observation["crop_uri"] == "workspace://crops/d1.jpg"


def test_a_detections_box_is_rounded_to_a_position_a_caller_can_act_on():
    """Box edges are normalized fractions and this server serves no pixels, so a box is only ever
    read as a rough position. A raw float spends 17 significant digits saying that."""
    moment = _evidence(
        {
            "content_id": CONTENT_ID,
            "chunk_id": "pts_1000000000",
            "source_range": time_span(1_000_000_000, 2_000_000_000),
            "fused_text": "A framed painting hangs on the wall.",
            "artifact_refs": [],
            "observations": [
                {
                    "modality": "detection",
                    "content": "painting",
                    "confidence": 0.9,
                    "box": {
                        "x_min": 0.10344827586206896,
                        "y_min": 0.4166666666666667,
                        "x_max": 0.29999999999999998,
                        "y_max": 0.875,
                    },
                },
            ],
        }
    )

    (observation,) = moment["observations"]
    assert observation["box"] == {"x_min": 0.1, "y_min": 0.42, "x_max": 0.3, "y_max": 0.88}


def test_a_moment_with_no_frame_reference_reports_no_frame_rather_than_a_wrong_one():
    """A transcript segment has audio references and no frame at all. Hoisting the first reference
    regardless of kind would hand a caller an audio uri under a name that says frame."""
    moment = _evidence(
        {
            "content_id": CONTENT_ID,
            "chunk_id": "segment_9000000000",
            "source_range": time_span(9_000_000_000, 11_000_000_000),
            "fused_text": "there's a fire on the third floor get everyone out",
            "artifact_refs": [{"artifact_id": "art-0", "kind": "audio", "uri": "workspace://a.wav"}],
            "observations": [],
        }
    )

    assert moment["frame_uri"] is None
    assert moment["observations"] == []


def test_an_unresolved_moment_carries_no_observation_key_at_all():
    """Window mode does not look up observations, and says so by omission: the model's null default
    then distinguishes "not looked up" from the empty list a resolved moment with nothing recorded
    gets, without a second boolean to read first."""
    moment = _evidence(
        {
            "content_id": CONTENT_ID,
            "chunk_id": "pts_1000000000",
            "source_range": time_span(1_000_000_000, 2_000_000_000),
            "fused_text": "A framed painting hangs on the wall.",
            "artifact_refs": [],
        }
    )

    assert "observations" not in moment
    assert moment["artifacts"] == []


def test_a_malformed_artifact_reference_is_dropped_rather_than_crashing_the_moment():
    """artifact_refs is caller-supplied jsonb that upstream wrote; a non-object entry in it must not
    turn one odd moment into a failed retrieve_evidence call for the whole window."""
    moment = _evidence(
        {
            "chunk_id": "pts_0",
            "source_range": time_span(0, 1_000_000_000),
            "artifact_refs": ["workspace://artifacts/frames/art-1.jpg", None],
        }
    )

    assert moment["artifacts"] == []


def _aggregate(**overrides) -> dict:
    return {
        "content_id": CONTENT_ID,
        "moment_count": 0,
        "searchable": 0,
        "pending": 0,
        "stale": 0,
        "vector_namespaces": [],
        "index_versions": [],
        "covered_from_ns": None,
        "covered_to_ns": None,
        "source_type_counts": {},
    } | overrides


def test_the_index_summary_answers_for_an_asset_nobody_indexed():
    """The aggregate returns one row over zero rows, so a never-ingested asset is moment_count 0 with
    null bounds - not an error, and not an empty list a caller has to interpret before acting."""
    assert wire.asset_state(_aggregate(), None) == {
        "content_id": CONTENT_ID,
        "chunk_id": None,
        "moment_count": 0,
        "searchable": 0,
        "pending": 0,
        "stale": 0,
        "vector_namespaces": [],
        "index_versions": [],
        "covered_from_ns": None,
        "covered_to_ns": None,
        "coverage": None,
        "source_type_counts": {},
    }


def test_the_index_summary_reports_coverage_as_a_span_beside_its_bounds():
    """The nanoseconds stay, because a follow-up call takes them as arguments; the formatted span is
    there so the reader does not have to divide by a billion to see how much of an asset is indexed."""
    state = wire.asset_state(
        _aggregate(
            moment_count=42,
            searchable=40,
            pending=1,
            stale=1,
            vector_namespaces=["intfloat/e5-large-v2@unpinned@1024", "BAAI/bge-large-en-v1.5@unpinned@1024"],
            index_versions=[2, 1],
            covered_from_ns=0,
            covered_to_ns=125_400_000_000,
            source_type_counts={"video_frame": 30, "transcript_segment": 12},
        ),
        None,
    )

    assert state["coverage"] == "00:00:00.000-00:02:05.400"
    assert (state["covered_from_ns"], state["covered_to_ns"]) == (0, 125_400_000_000)
    # Two namespaces over one asset means a partial re-embed: ordered, because the aggregate's own
    # order is whatever the scan produced, and a set that reads differently between two identical
    # calls invites a reader to believe something changed.
    assert state["vector_namespaces"] == [
        "BAAI/bge-large-en-v1.5@unpinned@1024",
        "intfloat/e5-large-v2@unpinned@1024",
    ]
    assert state["index_versions"] == [1, 2]


def test_a_job_summary_reports_its_times_as_iso_8601():
    started = datetime(2026, 10, 4, 12, 0, tzinfo=timezone.utc)
    summary = wire.job_summary(
        {
            "calls": 2,
            "bundles": 5,
            "indexed": 3,
            "skipped": 1,
            "failed": 1,
            "reason_codes": {"no_text": 1, "write_failed": 1},
            "first_call_at": started,
            "last_update_at": started,
        },
        "job-7",
    )

    assert summary == {
        "job_id": "job-7",
        "calls": 2,
        "bundles": 5,
        "indexed": 3,
        "skipped": 1,
        "failed": 1,
        "reason_codes": {"no_text": 1, "write_failed": 1},
        "first_call_at": "2026-10-04T12:00:00+00:00",
        "last_update_at": "2026-10-04T12:00:00+00:00",
    }
