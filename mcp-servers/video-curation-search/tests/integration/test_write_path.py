# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What index_chunk records for each moment and for each call, against the real schema.

Every bundle is built from the upstream media-processing models and written through the real
index_chunk handler, so these cases show what the database actually holds rather than what the
handler reported.
"""

import hashlib
from contextlib import asynccontextmanager

import pytest
import vectors
from media_payloads import (
    audio_artifact,
    caption_of,
    captioned_frame_bundle,
    detect_objects_of,
    event_bundle,
    failed_own_caption,
    frame,
    frame_bundle,
    segment_bundle,
    source,
    transcript_segment,
    transcription_execution,
    video_event,
)

from search import config, retrieve, search_server


def _source_id(label: str) -> str:
    return "sha256:" + hashlib.sha256(label.encode()).hexdigest()


@pytest.fixture
def index_chunk(conn, monkeypatch):
    @asynccontextmanager
    async def fake_acquire(timeout=None):
        yield conn

    async def fake_embed_batch(texts, profile, is_query=False):
        return [vectors.constant() for _ in texts]

    monkeypatch.setattr(search_server.db, "acquire", fake_acquire)
    monkeypatch.setattr(search_server, "generate_embeddings_batched", fake_embed_batch)

    async def run(*bundles, tenant="default", job_id=None):
        return await search_server.index_chunk(
            bundles=list(bundles),
            classification="public",
            tenant=tenant,
            job_id=job_id,
        )

    return run


async def _rows(conn, sql: str, params: tuple) -> list[tuple]:
    cursor = await conn.execute(sql, params)
    return await cursor.fetchall()


def _segments(source_id: str, transcription: dict) -> list[dict]:
    return [
        segment_bundle(
            transcript_segment(f"segment-{i}", f"line {i}", "aud_1", i * 1_000_000_000, (i + 1) * 1_000_000_000),
            audio=audio_artifact("aud_1"),
            transcription=transcription,
            source_block=source(source_id),
        )
        for i in range(2)
    ]


# --- transcriptions -------------------------------------------------------------------------------


async def test_a_second_transcription_adds_its_own_segments_beside_the_first(conn, index_chunk):
    source_id = _source_id("two transcriptions")
    whisper_small = transcription_execution()
    whisper_large = transcription_execution(model="openai/whisper-large-v3")

    await index_chunk(*_segments(source_id, whisper_small))
    await index_chunk(*_segments(source_id, whisper_large))

    keys = await _rows(
        conn,
        "SELECT chunk_key FROM fusion_chunk WHERE source_id = %s ORDER BY chunk_key",
        (source_id,),
    )
    assert len(keys) == 4
    assert len({key.rsplit(":", 1)[0] for (key,) in keys}) == 2


async def test_replaying_the_same_transcription_replaces_its_segments(conn, index_chunk):
    source_id = _source_id("same transcription")

    await index_chunk(*_segments(source_id, transcription_execution()))
    await index_chunk(*_segments(source_id, transcription_execution()))

    (count,) = (await _rows(conn, "SELECT count(*) FROM fusion_chunk WHERE source_id = %s", (source_id,)))[0]
    assert count == 2


# --- what each moment records ---------------------------------------------------------------------


async def test_the_content_id_is_stored_exactly_as_upstream_gave_it(conn, index_chunk):
    source_id = _source_id("verbatim content id")

    result = await index_chunk(captioned_frame_bundle("frm_verbatim", 0, source_block=source(source_id)))

    assert result.content_ids == [source_id]
    assert await _rows(
        conn,
        "SELECT source_id, sha256 FROM source_asset WHERE source_id = %s",
        (source_id,),
    ) == [(source_id, source_id.removeprefix("sha256:"))]


async def test_each_moment_records_its_contracts_language_discontinuity_and_job(conn, index_chunk):
    source_id = _source_id("moment columns")
    sampled = frame("frm_columns", 0, discontinuity=True)
    segment = transcript_segment("segment-0", "hello", "aud_1", 0, 1_000_000_000, language="en-GB")

    await index_chunk(
        frame_bundle(
            sampled,
            caption_of(sampled["artifact"], "A dog."),
            detect_objects_of(sampled["artifact"], "dog"),
            source_block=source(source_id),
        ),
        segment_bundle(segment, source_block=source(source_id)),
        job_id="job-columns",
    )

    rows = await _rows(
        conn,
        "SELECT source_type, tool_contracts, language, discontinuity, job_id FROM fusion_chunk "
        "WHERE source_id = %s ORDER BY source_type",
        (source_id,),
    )
    assert rows == [
        ("transcript_segment", {"transcribe_audio": "transcribe_audio@0.1.0"}, "en-GB", False, "job-columns"),
        (
            "video_frame",
            {
                "sample_frames": "sample_frames@0.1.0",
                "caption_image": "caption_image@0.1.0",
                "detect_objects": "detect_objects@0.1.0",
            },
            None,
            True,
            "job-columns",
        ),
    ]


async def test_each_moment_records_the_embedding_configuration_of_its_vector(
    conn,
    index_chunk,
    monkeypatch,
):
    monkeypatch.setattr(config, "EMBEDDING_MODEL_REVISION", "rev-2026-10")
    source_id = _source_id("embedding configuration")

    await index_chunk(captioned_frame_bundle("frm_configuration", 0, source_block=source(source_id)))

    assert await _rows(
        conn,
        "SELECT vector_namespace, embed_model, embed_model_revision, embed_dim, embed_query_prefix, "
        "embed_document_prefix, index_version FROM fusion_chunk WHERE source_id = %s",
        (source_id,),
    ) == [
        (
            f"{config.EMBEDDING_MODEL}@rev-2026-10@{config.EMBEDDING_DIM}",
            config.EMBEDDING_MODEL,
            "rev-2026-10",
            config.EMBEDDING_DIM,
            config.embedding_query_prefix(),
            config.EMBEDDING_DOCUMENT_PREFIX,
            config.PIPELINE_VERSION,
        )
    ]


async def test_moments_built_by_a_contract_are_found_through_its_index(conn, index_chunk):
    source_id = _source_id("contract lookup")
    await index_chunk(
        captioned_frame_bundle("frm_contract", 0, source_block=source(source_id)),
        segment_bundle(
            transcript_segment("segment-0", "hello", "aud_1", 0, 1_000_000_000),
            source_block=source(source_id),
        ),
    )
    built_by = 'tool_contracts @> \'{"caption_image": "caption_image@0.1.0"}\''

    assert await _rows(
        conn,
        f"SELECT chunk_key FROM fusion_chunk WHERE source_id = %s AND {built_by}",
        (source_id,),
    ) == [("frame:frm_contract",)]

    await conn.execute("SET LOCAL enable_seqscan = off")
    plan = await _rows(conn, f"EXPLAIN SELECT chunk_key FROM fusion_chunk WHERE {built_by}", ())
    assert "fusion_chunk_tool_contracts_idx" in "\n".join(row[0] for row in plan)


async def test_an_event_detection_is_recorded_against_the_thumbnail_it_was_run_on(conn, index_chunk):
    source_id = _source_id("event detection image")
    event = video_event("evt_detection_image", 0, 2_000_000_000)

    await index_chunk(
        event_bundle(
            event,
            detect_objects=detect_objects_of(event["thumbnail"], "car"),
            source_block=source(source_id),
        )
    )

    assert await _rows(
        conn,
        "SELECT d.label, d.frame_artifact_id FROM detection d JOIN fusion_chunk fc "
        "ON fc.tenant = d.tenant AND fc.chunk_id = d.chunk_id WHERE fc.source_id = %s",
        (source_id,),
    ) == [("car", "evt_detection_image")]


# --- duration -------------------------------------------------------------------------------------


async def test_a_duration_recorded_earlier_refuses_a_later_moment_past_it(conn, index_chunk):
    source_id = _source_id("stored duration")
    await index_chunk(
        captioned_frame_bundle(
            "frm_within",
            0,
            source_block=source(source_id, duration_ns=5_000_000_000),
        )
    )

    result = await index_chunk(
        captioned_frame_bundle(
            "frm_past",
            9_000_000_000,
            source_block=source(source_id),
        )
    )

    (entry,) = result.results
    assert (entry.status, entry.reason_code) == ("failed", "range_past_duration")
    assert await _rows(
        conn,
        "SELECT chunk_key FROM fusion_chunk WHERE source_id = %s",
        (source_id,),
    ) == [("frame:frm_within",)]


async def test_the_last_segment_of_a_track_starting_after_zero_is_indexed(conn, index_chunk):
    """A source whose audio starts after zero: probe_video reports 60.084 s, while its audio timestamps start 0.46 s
    in, so the last segment ends 0.38 s past that duration."""
    source_id = _source_id("offset audio")
    await index_chunk(
        captioned_frame_bundle(
            "frm_first",
            458_333_333,
            source_block=source(source_id, duration_ns=60_084_000_000),
        )
    )
    audio = audio_artifact("aud_offset", 463_673_469, 60_464_735_969)
    segment = transcript_segment(
        "segment-15",
        "(dramatic music)",
        "aud_offset",
        59_063_673_469,
        60_464_735_969,
    )

    result = await index_chunk(segment_bundle(segment, audio, source_block=source(source_id)))

    assert [entry.status for entry in result.results] == ["indexed"]
    assert await _rows(
        conn,
        "SELECT upper(time_span) FROM fusion_chunk WHERE source_id = %s AND source_type = 'transcript_segment'",
        (source_id,),
    ) == [(60_464_735_969,)]


# --- the indexing record --------------------------------------------------------------------------


async def test_the_record_counts_every_bundle_by_outcome_and_reason(conn, index_chunk):
    source_id = _source_id("record counts")
    blank = frame("frm_blank", 1_000_000_000)
    french = transcript_segment("segment-fr", "bonjour", "aud_1", 0, 1_000_000_000, language="fr")
    past = captioned_frame_bundle("frm_after_end", 9_000_000_000, source_block=source(source_id))

    result = await index_chunk(
        captioned_frame_bundle("frm_ok", 0, source_block=source(source_id, duration_ns=5_000_000_000)),
        frame_bundle(blank, detect_objects=detect_objects_of(blank["artifact"]), source_block=source(source_id)),
        segment_bundle(french, source_block=source(source_id)),
        {"not": "a bundle"},
        past,
        tenant="record-tenant",
        job_id="job-record-counts",
    )

    assert [entry.status for entry in result.results] == [
        "indexed",
        "skipped",
        "skipped",
        "failed",
        "failed",
    ]
    assert await _rows(
        conn,
        "SELECT tenant, classification, bundle_count, indexed, skipped, failed, reason_codes "
        "FROM indexing_record WHERE job_id = %s",
        ("job-record-counts",),
    ) == [
        (
            "record-tenant",
            "public",
            5,
            1,
            2,
            2,
            {
                "no_text": 1,
                "language_not_accepted": 1,
                "malformed_bundle": 1,
                "range_past_duration": 1,
            },
        )
    ]


async def test_the_record_lists_each_bundles_outcome_as_the_call_reported_it(conn, index_chunk):
    """Outcomes are appended as they are decided - fusion's before any write, then each moment's in
    its own transaction - so each names its bundle position rather than relying on append order. The
    moment that failed after its sibling committed is listed beside it, not instead of it."""
    source_id = _source_id("record outcomes")
    blank = frame("frm_outcome_blank", 1_000_000_000)

    result = await index_chunk(
        captioned_frame_bundle("frm_outcome_ok", 0, source_block=source(source_id, duration_ns=5_000_000_000)),
        frame_bundle(blank, detect_objects=detect_objects_of(blank["artifact"]), source_block=source(source_id)),
        {"not": "a bundle"},
        captioned_frame_bundle("frm_outcome_late", 9_000_000_000, source_block=source(source_id)),
        tenant="record-outcomes",
        job_id="job-record-outcomes",
    )

    (outcomes,) = (
        await _rows(
            conn,
            "SELECT outcomes FROM indexing_record WHERE job_id = %s",
            ("job-record-outcomes",),
        )
    )[0]
    assert sorted(outcomes, key=lambda outcome: outcome["bundle"]) == [
        {
            "bundle": i,
            "status": entry.status,
            "reason_code": entry.reason_code,
            "chunk_id": entry.chunk_id,
            "content_id": source_id if entry.chunk_id else None,
        }
        for i, entry in enumerate(result.results)
    ]
    assert [entry.status for entry in result.results] == ["indexed", "skipped", "failed", "failed"]


@pytest.mark.parametrize("outcomes", ["{}", '[{"bundle": 0}, {"bundle": 1}]'])
async def test_a_record_cannot_list_outcomes_it_does_not_hold(conn, outcomes):
    with pytest.raises(Exception, match="indexing_record_outcomes_fit"):
        await conn.execute(
            "INSERT INTO indexing_record (tenant, classification, bundle_count, outcomes) "
            "VALUES ('t', 'public', 1, %s)",
            (outcomes,),
        )


async def test_a_frame_whose_caption_failed_upstream_is_indexed_whole_once_recaptioned(
    conn,
    index_chunk,
):
    """The failure writes nothing, so neither the objects alone nor an empty caption stands in for
    the moment; the recaptioned bundle then indexes it complete under the same key."""
    source_id = _source_id("caption failed upstream")
    sampled = frame("frm_recaptioned", 1_000_000_000)
    failed_caption = failed_own_caption(sampled["artifact"])
    detected = detect_objects_of(sampled["artifact"], "car")

    first = await index_chunk(
        frame_bundle(sampled, failed_caption, detected, source_block=source(source_id)),
        job_id="job-caption-failed",
    )
    assert [(entry.status, entry.reason_code) for entry in first.results] == [
        ("failed", "upstream_failed"),
    ]
    assert await _rows(
        conn,
        "SELECT failed, reason_codes FROM indexing_record WHERE job_id = %s",
        ("job-caption-failed",),
    ) == [(1, {"upstream_failed": 1})]
    assert await _rows(
        conn,
        "SELECT outcomes FROM indexing_record WHERE job_id = %s",
        ("job-caption-failed",),
    ) == [
        (
            [
                {
                    "bundle": 0,
                    "content_id": source_id,
                    "chunk_id": "frame:frm_recaptioned",
                    "status": "failed",
                    "reason_code": "upstream_failed",
                }
            ],
        )
    ]
    assert await _rows(conn, "SELECT 1 FROM fusion_chunk WHERE source_id = %s", (source_id,)) == []

    await index_chunk(
        frame_bundle(
            sampled,
            caption_of(sampled["artifact"], "A red car at a crossing."),
            detected,
            source_block=source(source_id),
        )
    )

    assert await _rows(
        conn,
        "SELECT chunk_key, fused_text FROM fusion_chunk WHERE source_id = %s",
        (source_id,),
    ) == [("frame:frm_recaptioned", "Visible: A red car at a crossing.\nObjects: 1 car.")]


async def test_the_records_of_one_job_add_up_across_its_calls(conn, index_chunk):
    source_id = _source_id("one job two calls")

    await index_chunk(captioned_frame_bundle("frm_call_1", 0, source_block=source(source_id)), job_id="job-two-calls")
    await index_chunk(
        captioned_frame_bundle("frm_call_2", 1_000_000_000, source_block=source(source_id)),
        captioned_frame_bundle("frm_call_3", 2_000_000_000, source_block=source(source_id)),
        job_id="job-two-calls",
    )

    assert await _rows(
        conn,
        "SELECT count(*), sum(bundle_count), sum(indexed) FROM indexing_record WHERE job_id = %s",
        ("job-two-calls",),
    ) == [(2, 2 + 1, 3)]
    assert await _rows(
        conn,
        "SELECT count(*) FROM fusion_chunk WHERE job_id = %s",
        ("job-two-calls",),
    ) == [(3,)]


async def test_a_call_whose_record_cannot_be_written_writes_nothing(conn, index_chunk):
    """The schema refuses a job_id over 256 characters, which the advertised argument bound would
    normally stop first; called past that bound, the record insert fails and so does the call."""
    source_id = _source_id("record refused")

    with pytest.raises(Exception, match="indexing_record_job_id_check"):
        await index_chunk(
            captioned_frame_bundle("frm_refused", 0, source_block=source(source_id)),
            job_id="j" * 257,
        )
    await conn.rollback()

    assert await _rows(conn, "SELECT count(*) FROM source_asset WHERE source_id = %s", (source_id,)) == [(0,)]


# --- evidence -------------------------------------------------------------------------------------


async def test_speech_beside_a_frame_comes_only_from_segment_moments(conn, index_chunk):
    source_id = _source_id("speech beside a frame")
    await index_chunk(
        captioned_frame_bundle("frm_speech", 10_000_000_000, "A podium.", source_block=source(source_id)),
        segment_bundle(
            transcript_segment("segment-0", "welcome everyone", "aud_1", 10_000_000_000, 11_000_000_000),
            source_block=source(source_id),
        ),
    )

    moment = await retrieve.resolve_moment(
        conn,
        source_id,
        "frame:frm_speech",
        "default",
        allowed_classifications=["public"],
    )

    assert moment is not None
    assert [(o["modality"], o["content"]) for o in moment["observations"]] == [
        ("vlm_caption", "A podium."),
        ("transcript_segment", "welcome everyone"),
    ]
