# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What delete_content removes, keeps and records, against the real schema.

Every asset is built from the upstream media-processing models and indexed through the real
index_chunk handler, then deleted through the real delete_content handler, so these cases show what
the database holds afterwards rather than what the handler reported. Handlers commit and the
database is shared by the session, so each test uses tenants and identifiers of its own.
"""

import asyncio
import hashlib
import json
from contextlib import asynccontextmanager

import psycopg
import pytest
import vectors
from media_payloads import (
    artifact,
    audio_artifact,
    caption_of,
    detect_objects_of,
    detect_objects_result,
    detected_image,
    detection,
    event_bundle,
    frame,
    frame_bundle,
    segment_bundle,
    source,
    transcript_segment,
    transcription_execution,
    video_event,
)

from search import config, delete, search_server
from search import search as search_module

pytestmark = pytest.mark.security

_TABLES = delete.DELETED_TABLES
_COUNT_NAMES = {
    "source_asset": "assets",
    "artifact": "artifacts",
    "fusion_chunk": "moments",
    "text_observation": "observations",
    "detection": "detections",
    "video_event": "events",
}


def _source_id(label: str) -> str:
    return "sha256:" + hashlib.sha256(label.encode()).hexdigest()


@pytest.fixture
def handlers(conn, monkeypatch):
    @asynccontextmanager
    async def on_test_connection(timeout=None):
        yield conn

    async def fake_embed_batch(texts, profile, is_query=False):
        return [vectors.constant() for _ in texts]

    monkeypatch.setattr(search_server.db, "acquire", on_test_connection)
    monkeypatch.setattr(search_server, "generate_embeddings_batched", fake_embed_batch)
    return search_server


async def _index(handlers, tenant, *bundles, classification="public"):
    return await handlers.index_chunk(
        bundles=list(bundles),
        classification=classification,
        tenant=tenant,
    )


async def _delete(handlers, tenant, content_id, source_type=None, job_id=None):
    return await handlers.delete_content(
        content_id=content_id,
        tenant=tenant,
        source_type=source_type,
        job_id=job_id,
    )


def _frame_with_crop(source_id: str, frame_id: str, pts_ns: int) -> dict:
    sampled = frame(frame_id, pts_ns)
    found = detection("car")
    found["crop_artifact_id"] = f"crop_{frame_id}"
    detections = detect_objects_result(detected_image(sampled["artifact"], found, detection("person", 1)))
    detections["artifacts"] = [artifact(f"crop_{frame_id}", pts_ns)]
    return frame_bundle(
        sampled,
        caption_of(sampled["artifact"], f"A red car in {frame_id}."),
        detections,
        source_block=source(source_id),
    )


def _event(source_id: str, event_id: str, start_ns: int) -> dict:
    event = video_event(event_id, start_ns, start_ns + 2_000_000_000)
    return event_bundle(
        event,
        caption_of(event["thumbnail"], "A door opens."),
        detect_objects_of(event["thumbnail"], "door"),
        source_block=source(source_id),
    )


def _segments(source_id: str, transcription: dict | None = None, audio_id: str = "aud_del") -> list:
    return [
        segment_bundle(
            transcript_segment(f"segment-{i}", f"line {i}", audio_id, i * 1_000_000_000, (i + 1) * 1_000_000_000),
            audio=audio_artifact(audio_id),
            transcription=transcription or transcription_execution(),
            source_block=source(source_id),
        )
        for i in range(2)
    ]


async def _mixed_asset(handlers, tenant: str, source_id: str, label: str) -> None:
    result = await _index(
        handlers,
        tenant,
        _frame_with_crop(source_id, f"frm_{label}", 0),
        _event(source_id, f"evt_{label}", 5_000_000_000),
        *_segments(source_id, audio_id=f"aud_{label}"),
    )
    assert result.indexed == 4, result


async def _counts(conn, tenant: str, source_id: str) -> dict[str, int]:
    counts = {}
    for table in _TABLES:
        if table == "detection":
            sql = (
                "SELECT count(*) FROM detection d JOIN fusion_chunk fc USING (tenant, chunk_id) "
                "WHERE d.tenant = %s AND fc.source_id = %s"
            )
        else:
            sql = f"SELECT count(*) FROM {table} WHERE tenant = %s AND source_id = %s"
        cursor = await conn.execute(sql, (tenant, source_id))
        counts[table] = (await cursor.fetchone())[0]
    return counts


async def _rows(conn, sql: str, params: tuple) -> list[tuple]:
    cursor = await conn.execute(sql, params)
    return await cursor.fetchall()


async def _artifact_ids(conn, tenant: str, source_id: str) -> set[str]:
    rows = await _rows(
        conn,
        "SELECT artifact_id FROM artifact WHERE tenant = %s AND source_id = %s",
        (tenant, source_id),
    )
    return {artifact_id for (artifact_id,) in rows}


async def _source_types(conn, tenant: str, source_id: str) -> dict[str, int]:
    rows = await _rows(
        conn,
        "SELECT source_type, count(*) FROM fusion_chunk WHERE tenant = %s AND source_id = %s GROUP BY source_type",
        (tenant, source_id),
    )
    return dict(rows)


def _reported(counts: dict[str, int]) -> dict[str, int]:
    return {_COUNT_NAMES[table]: n for table, n in counts.items()}


# --- whole-asset deletion -------------------------------------------------------------------------


async def test_a_whole_asset_deletion_removes_every_row_beneath_it_and_counts_each(conn, handlers):
    tenant, source_id = "del-whole", _source_id("delete whole asset")
    await _mixed_asset(handlers, tenant, source_id, "whole")
    before = await _counts(conn, tenant, source_id)
    assert all(before.values()), before

    result = await _delete(handlers, tenant, source_id)

    assert result.deleted.model_dump() == _reported(before)
    assert result.source_type is None
    assert await _counts(conn, tenant, source_id) == dict.fromkeys(_TABLES, 0)
    (orphans,) = (
        await _rows(
            conn,
            "SELECT count(*) FROM detection WHERE tenant = %s",
            (tenant,),
        )
    )[0]
    assert orphans == 0


async def test_repeating_a_deletion_returns_zero_counts_and_is_recorded_again(conn, handlers):
    tenant, source_id = "del-repeat", _source_id("delete twice")
    await _mixed_asset(handlers, tenant, source_id, "repeat")

    first = await _delete(handlers, tenant, source_id)
    second = await _delete(handlers, tenant, source_id)

    assert first.deleted.moments == 4
    assert second.deleted.model_dump() == dict.fromkeys(_COUNT_NAMES.values(), 0)
    assert first.record_id != second.record_id
    (records,) = (
        await _rows(
            conn,
            "SELECT count(*) FROM deletion_record WHERE tenant = %s AND source_id = %s",
            (tenant, source_id),
        )
    )[0]
    assert records == 2


# --- one kind of moment ---------------------------------------------------------------------------


async def test_deleting_frames_leaves_events_segments_and_the_asset(conn, handlers):
    tenant, source_id = "del-frames", _source_id("delete frames")
    await _mixed_asset(handlers, tenant, source_id, "frames")

    result = await _delete(handlers, tenant, source_id, source_type="video_frame")

    assert result.deleted.model_dump() == {
        "assets": 0,
        "moments": 1,
        "artifacts": 2,
        "observations": 1,
        "detections": 2,
        "events": 0,
    }
    assert await _source_types(conn, tenant, source_id) == {
        "video_event": 1,
        "transcript_segment": 2,
    }
    assert await _artifact_ids(conn, tenant, source_id) == {"evt_frames", "aud_frames"}
    (assets,) = (
        await _rows(
            conn,
            "SELECT count(*) FROM source_asset WHERE tenant = %s AND source_id = %s",
            (tenant, source_id),
        )
    )[0]
    assert assets == 1


async def test_deleting_events_removes_their_event_rows(conn, handlers):
    tenant, source_id = "del-events", _source_id("delete events")
    await _mixed_asset(handlers, tenant, source_id, "events")

    result = await _delete(handlers, tenant, source_id, source_type="video_event")

    assert result.deleted.model_dump() == {
        "assets": 0,
        "moments": 1,
        "artifacts": 1,
        "observations": 1,
        "detections": 1,
        "events": 1,
    }
    (events,) = (
        await _rows(
            conn,
            "SELECT count(*) FROM video_event WHERE tenant = %s AND source_id = %s",
            (tenant, source_id),
        )
    )[0]
    assert events == 0
    assert await _artifact_ids(conn, tenant, source_id) == {
        "frm_events",
        "crop_frm_events",
        "aud_events",
    }


async def test_retiring_a_transcription_leaves_only_its_replacement(conn, handlers):
    tenant, source_id = "del-retire", _source_id("retire transcription")
    await _index(handlers, tenant, _frame_with_crop(source_id, "frm_retire", 0))
    await _index(handlers, tenant, *_segments(source_id, transcription_execution()))

    retired = await _delete(handlers, tenant, source_id, source_type="transcript_segment")
    await _index(
        handlers,
        tenant,
        *_segments(source_id, transcription_execution(model="openai/whisper-large-v3")),
    )

    assert retired.deleted.moments == 2
    assert retired.deleted.artifacts == 1, "the audio nothing else cites"
    evidence = await handlers.retrieve_evidence(
        content_id=source_id,
        from_ns=0,
        to_ns=10_000_000_000,
        tenant=tenant,
    )
    segment_keys = {row.chunk_id for row in evidence if row.chunk_id.startswith("segment:")}
    replacement = await _rows(
        conn,
        "SELECT chunk_key FROM fusion_chunk WHERE tenant = %s AND source_id = %s "
        "AND source_type = 'transcript_segment'",
        (tenant, source_id),
    )
    assert segment_keys == {key for (key,) in replacement}
    assert len(segment_keys) == 2
    assert await _source_types(conn, tenant, source_id) == {
        "video_frame": 1,
        "transcript_segment": 2,
    }


async def test_a_partial_deletion_of_a_kind_the_asset_lacks_removes_nothing(conn, handlers):
    tenant, source_id = "del-absent-kind", _source_id("delete absent kind")
    await _index(handlers, tenant, *_segments(source_id))
    before = await _counts(conn, tenant, source_id)

    result = await _delete(handlers, tenant, source_id, source_type="video_event")

    assert result.deleted.model_dump() == dict.fromkeys(_COUNT_NAMES.values(), 0)
    assert await _counts(conn, tenant, source_id) == before


# --- scope ----------------------------------------------------------------------------------------


async def test_a_deletion_leaves_another_tenants_copy_and_other_assets_untouched(conn, handlers):
    source_id, neighbour = _source_id("delete scope"), _source_id("delete scope neighbour")
    await _mixed_asset(handlers, "del-scope-a", source_id, "scope")
    await _mixed_asset(handlers, "del-scope-b", source_id, "scope")
    await _mixed_asset(handlers, "del-scope-a", neighbour, "neighbour")
    other_tenant = await _counts(conn, "del-scope-b", source_id)
    other_asset = await _counts(conn, "del-scope-a", neighbour)

    await _delete(handlers, "del-scope-a", source_id)

    assert await _counts(conn, "del-scope-a", source_id) == dict.fromkeys(_TABLES, 0)
    assert await _counts(conn, "del-scope-b", source_id) == other_tenant
    assert await _counts(conn, "del-scope-a", neighbour) == other_asset


async def test_an_asset_found_only_under_another_tenant_is_recorded_as_such(conn, handlers):
    source_id = _source_id("delete other tenant")
    await _index(handlers, "del-owner", _frame_with_crop(source_id, "frm_other_tenant", 0))

    elsewhere = await _delete(handlers, "del-stranger", source_id)
    nowhere = await _delete(handlers, "del-stranger", _source_id("never indexed for deletion"))
    found = await _delete(handlers, "del-owner", source_id)

    assert elsewhere.deleted.model_dump() == dict.fromkeys(_COUNT_NAMES.values(), 0)
    assert nowhere.deleted.model_dump() == dict.fromkeys(_COUNT_NAMES.values(), 0)
    notes = dict(
        await _rows(
            conn,
            "SELECT record_id::text, exists_in_other_tenant FROM deletion_record WHERE record_id::text = ANY(%s)",
            ([elsewhere.record_id, nowhere.record_id, found.record_id],),
        )
    )
    assert notes == {elsewhere.record_id: True, nowhere.record_id: False, found.record_id: None}
    assert await _counts(conn, "del-owner", source_id) == dict.fromkeys(_TABLES, 0)


async def test_deleted_content_is_absent_from_every_read(conn, handlers):
    tenant, source_id = "del-reads", _source_id("delete then read")
    await _mixed_asset(handlers, tenant, source_id, "reads")

    await _delete(handlers, tenant, source_id)

    state = await handlers.get_index_state(content_id=source_id, tenant=tenant)
    by_window = await handlers.retrieve_evidence(
        content_id=source_id,
        from_ns=0,
        to_ns=60_000_000_000,
        tenant=tenant,
    )
    by_key = await handlers.retrieve_evidence(
        content_id=source_id,
        chunk_id="frame:frm_reads",
        tenant=tenant,
    )
    hits = await search_module.hybrid_search(
        conn,
        "red car door line",
        vectors.constant(),
        tenant,
        top_n=10,
        allowed_classifications=["public"],
        vector_namespace=config.vector_namespace(),
    )
    assert [asset.moment_count for asset in state.assets] == [0]
    assert by_window == [] and by_key == []
    assert hits == []


async def test_traces_indexing_records_and_reindex_runs_survive_a_deletion(conn, handlers):
    tenant, source_id = "del-history", _source_id("delete keeps history")
    await _mixed_asset(handlers, tenant, source_id, "history")
    await conn.execute(
        "INSERT INTO search_trace (tenant, query_text, normalized_spec, candidate_counts, results, "
        "models, policy_decisions) VALUES (%s, 'red car', '{}', '{}', '[]', '{}', '{}')",
        (tenant,),
    )
    await conn.execute(
        "INSERT INTO reindex_run (tenant, target_namespace) VALUES (%s, %s)",
        (tenant, config.vector_namespace()),
    )
    await conn.commit()

    async def history():
        return [
            (await _rows(conn, f"SELECT count(*) FROM {table} WHERE tenant = %s", (tenant,)))[0][0]
            for table in ("search_trace", "indexing_record", "reindex_run")
        ]

    before = await history()
    await _delete(handlers, tenant, source_id)

    assert before == [1, 1, 1]
    assert await history() == before


# --- the audit record -----------------------------------------------------------------------------


async def test_the_audit_record_matches_the_result(conn, handlers):
    tenant, source_id = "del-audit", _source_id("delete audit")
    await _mixed_asset(handlers, tenant, source_id, "audit")

    result = await _delete(handlers, tenant, source_id, source_type="video_frame", job_id="job-42")

    (row,) = await _rows(
        conn,
        "SELECT tenant, source_id, source_type, job_id, deleted, created_at IS NOT NULL "
        "FROM deletion_record WHERE record_id = %s",
        (result.record_id,),
    )
    assert row[:4] == (tenant, source_id, "video_frame", "job-42")
    assert _reported(row[4]) == result.deleted.model_dump()
    assert row[5] is True


_FAILURE_POINTS = {
    "the audit write": "BEFORE INSERT ON deletion_record",
    "a table part-way through": "BEFORE DELETE ON artifact",
}


@pytest.mark.parametrize("point", sorted(_FAILURE_POINTS))
async def test_a_deletion_that_fails_part_way_removes_nothing(conn, handlers, point):
    tenant, source_id = f"del-fail-{len(point)}", _source_id(f"delete fails at {point}")
    await _mixed_asset(handlers, tenant, source_id, f"fail{len(point)}")
    before = await _counts(conn, tenant, source_id)
    await conn.execute(
        "CREATE FUNCTION pg_temp.refuse() RETURNS trigger LANGUAGE plpgsql AS "
        "$$ BEGIN RAISE EXCEPTION 'refused for the test'; END $$"
    )
    await conn.execute(
        f"CREATE TRIGGER refuse_for_test {_FAILURE_POINTS[point]} FOR EACH ROW EXECUTE FUNCTION pg_temp.refuse()"
    )

    with pytest.raises(psycopg.errors.RaiseException, match="refused for the test"):
        await _delete(handlers, tenant, source_id)

    assert await _counts(conn, tenant, source_id) == before
    (records,) = (
        await _rows(
            conn,
            "SELECT count(*) FROM deletion_record WHERE tenant = %s",
            (tenant,),
        )
    )[0]
    assert records == 0
    (triggers,) = (
        await _rows(
            conn,
            "SELECT count(*) FROM pg_trigger WHERE tgname = 'refuse_for_test'",
            (),
        )
    )[0]
    assert triggers == 0, "the failed deletion's rollback also removed the test's trigger"


# --- concurrency, reclassification and replay ------------------------------------------------------


async def test_a_deletion_waits_for_a_moment_being_written_and_removes_it(conn, pooled_db, monkeypatch):
    tenant, source_id = "del-concurrent", _source_id("delete waits for a writer")

    @asynccontextmanager
    async def on_test_connection(timeout=None):
        yield conn

    async def fake_embed_batch(texts, profile, is_query=False):
        return [vectors.constant() for _ in texts]

    monkeypatch.setattr(search_server, "generate_embeddings_batched", fake_embed_batch)
    with monkeypatch.context() as patched:
        patched.setattr(search_server.db, "acquire", on_test_connection)
        await _mixed_asset(search_server, tenant, source_id, "concurrent")
    await pooled_db(max_size=2)

    # A moment write holds the asset row from its upsert until it commits.
    await conn.execute(
        "SELECT 1 FROM source_asset WHERE tenant = %s AND source_id = %s FOR UPDATE",
        (tenant, source_id),
    )
    await conn.execute(
        "INSERT INTO fusion_chunk (tenant, source_id, chunk_key, classification, source_type, "
        "time_span, fused_text) VALUES (%s, %s, 'frame:in_flight', 'public', 'video_frame', "
        "int8range(9000000000, 9500000000), 'a moment being written')",
        (tenant, source_id),
    )
    deletion = asyncio.create_task(search_server.delete_content(content_id=source_id, tenant=tenant))
    await asyncio.sleep(0.5)
    assert not deletion.done(), "the deletion ran while a moment of the asset was being written"

    await conn.commit()
    result = await deletion

    assert result.deleted.moments == 5
    assert await _counts(conn, tenant, source_id) == dict.fromkeys(_TABLES, 0)


async def test_indexing_after_a_whole_asset_deletion_writes_the_asset_again(conn, handlers):
    tenant, source_id = "del-replay", _source_id("delete then replay")
    bundles = (_frame_with_crop(source_id, "frm_replay", 0), *_segments(source_id, audio_id="aud_rp"))
    await _index(handlers, tenant, *bundles)
    before = await _counts(conn, tenant, source_id)
    old_ids = await _rows(conn, "SELECT chunk_id FROM fusion_chunk WHERE tenant = %s", (tenant,))

    await _delete(handlers, tenant, source_id)
    result = await _index(handlers, tenant, *bundles)

    assert result.indexed == 3
    assert await _counts(conn, tenant, source_id) == before
    new_ids = await _rows(conn, "SELECT chunk_id FROM fusion_chunk WHERE tenant = %s", (tenant,))
    assert not set(old_ids) & set(new_ids)


async def test_reclassifying_is_a_whole_asset_deletion_then_indexing(conn, handlers):
    tenant, source_id = "del-reclassify", _source_id("delete to reclassify")
    bundle = _frame_with_crop(source_id, "frm_reclassify", 0)
    await _index(handlers, tenant, bundle, *_segments(source_id, audio_id="aud_rc"))

    await _delete(handlers, tenant, source_id, source_type="transcript_segment")
    refused = await _index(handlers, tenant, bundle, classification="confidential")
    await _delete(handlers, tenant, source_id)
    accepted = await _index(handlers, tenant, bundle, classification="confidential")

    assert refused.results[0].reason_code == "classification_mismatch"
    assert accepted.indexed == 1
    assert await _rows(
        conn,
        "SELECT classification FROM source_asset WHERE tenant = %s AND source_id = %s",
        (tenant, source_id),
    ) == [("confidential",)]


# --- schema ---------------------------------------------------------------------------------------


async def test_removing_an_event_moment_removes_its_event_row_at_the_database(conn, handlers):
    tenant, source_id = "del-event-key", _source_id("event row cascade")
    await _index(handlers, tenant, _event(source_id, "evt_cascade", 0))

    await conn.execute(
        "DELETE FROM fusion_chunk WHERE tenant = %s AND source_id = %s",
        (tenant, source_id),
    )

    (events,) = (
        await _rows(
            conn,
            "SELECT count(*) FROM video_event WHERE tenant = %s",
            (tenant,),
        )
    )[0]
    assert events == 0


async def test_a_deletion_record_refuses_an_unknown_source_type(conn):
    with pytest.raises(psycopg.errors.CheckViolation):
        await conn.execute(
            "INSERT INTO deletion_record (tenant, scope, source_id, source_type, deleted) "
            "VALUES ('t', 'asset', 's', 'clip', %s)",
            (json.dumps({}),),
        )
