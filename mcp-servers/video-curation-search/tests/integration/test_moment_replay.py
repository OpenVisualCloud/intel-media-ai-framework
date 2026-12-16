# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Indexing a moment again replaces it, against the real schema.

Each test drives the real index_chunk handler so the per-bundle transaction, the moment upsert, and
the clearing of its derived rows all run as they do in service. The handler commits, and pg_container
is shared by the whole session, so every test indexes under a source_id and artifact ids of its own.
"""

import hashlib
from contextlib import asynccontextmanager

import pytest
import vectors
from media_payloads import (
    caption_of,
    caption_result,
    detect_objects_of,
    event_bundle,
    frame,
    frame_bundle,
    observation,
    source,
    video_event,
)

from search import search_server


@pytest.fixture
def index(conn, monkeypatch):
    @asynccontextmanager
    async def fake_acquire(timeout=None):
        yield conn

    async def fake_embed_batch(texts, profile, is_query=False):
        return [vectors.constant() for _ in texts]

    monkeypatch.setattr(search_server.db, "acquire", fake_acquire)
    monkeypatch.setattr(search_server, "generate_embeddings_batched", fake_embed_batch)

    async def run(*bundles):
        return await search_server.index_chunk(
            bundles=list(bundles),
            classification="public",
            tenant="default",
        )

    return run


def _source_id(test_name: str) -> str:
    return hashlib.sha256(test_name.encode()).hexdigest()


def _frame_bundle(source_id: str, sampled: dict, captions: tuple[str, ...] = (), labels: tuple[str, ...] = ()) -> dict:
    return frame_bundle(
        sampled,
        caption_of(sampled["artifact"], *captions) if captions else None,
        detect_objects_of(sampled["artifact"], *labels) if labels else None,
        source_block=source(source_id),
    )


def _event_bundle(source_id: str, event: dict, *captions: str) -> dict:
    return event_bundle(
        event,
        caption_of(event["thumbnail"], *captions),
        source_block=source(source_id),
    )


async def _moments(conn, source_id: str) -> dict[str, int]:
    cursor = await conn.execute(
        "SELECT chunk_key, chunk_id FROM fusion_chunk WHERE source_id = %s",
        (source_id,),
    )
    return dict(await cursor.fetchall())


async def _captions(conn, chunk_pk: int) -> list[str]:
    cursor = await conn.execute(
        "SELECT content FROM text_observation WHERE chunk_id = %s ORDER BY content",
        (chunk_pk,),
    )
    return [row[0] for row in await cursor.fetchall()]


async def _labels(conn, chunk_pk: int) -> list[str]:
    cursor = await conn.execute(
        "SELECT label FROM detection WHERE chunk_id = %s ORDER BY label",
        (chunk_pk,),
    )
    return [row[0] for row in await cursor.fetchall()]


async def _event_rows(conn, chunk_pk: int) -> int:
    cursor = await conn.execute("SELECT count(*) FROM video_event WHERE chunk_id = %s", (chunk_pk,))
    return (await cursor.fetchone())[0]


async def test_an_identical_replay_leaves_the_same_rows_under_the_same_moment(conn, index):
    source_id = _source_id("identical replay")
    sampled = frame("frm_replay_identical", 10_000_000_000)
    bundle = _frame_bundle(source_id, sampled, ("A red car", "A parked car"), ("car", "person"))

    first = await index(bundle)
    moments = await _moments(conn, source_id)
    second = await index(bundle)

    assert first.indexed == second.indexed == 1
    assert second.failed == 0
    assert await _moments(conn, source_id) == moments
    chunk_pk = moments["frame:frm_replay_identical"]
    assert await _captions(conn, chunk_pk) == ["A parked car", "A red car"]
    assert await _labels(conn, chunk_pk) == ["car", "person"]


async def test_a_replayed_event_keeps_exactly_one_event_row(conn, index):
    source_id = _source_id("event replay")
    event = video_event("evt_replay_once", 30_000_000_000, 32_000_000_000)

    await index(_event_bundle(source_id, event, "A door opens"))
    await index(_event_bundle(source_id, event, "A door opens"))

    chunk_pk = (await _moments(conn, source_id))["event:evt_replay_once"]
    assert await _event_rows(conn, chunk_pk) == 1


async def test_a_corrected_caption_replaces_the_one_it_supersedes(conn, index):
    source_id = _source_id("corrected caption")
    sampled = frame("frm_replay_corrected", 10_000_000_000)

    await index(_frame_bundle(source_id, sampled, ("A red car",)))
    await index(_frame_bundle(source_id, sampled, ("A blue van",)))

    chunk_pk = (await _moments(conn, source_id))["frame:frm_replay_corrected"]
    assert await _captions(conn, chunk_pk) == ["A blue van"]
    cursor = await conn.execute("SELECT fused_text FROM fusion_chunk WHERE chunk_id = %s", (chunk_pk,))
    fused_text = (await cursor.fetchone())[0]
    assert "blue van" in fused_text and "red car" not in fused_text


async def test_a_detection_absent_from_the_replay_is_removed(conn, index):
    source_id = _source_id("removed detection")
    sampled = frame("frm_replay_detection", 10_000_000_000)

    await index(_frame_bundle(source_id, sampled, ("A street",), ("car", "dog")))
    await index(_frame_bundle(source_id, sampled, ("A street",), ("car",)))

    chunk_pk = (await _moments(conn, source_id))["frame:frm_replay_detection"]
    assert await _labels(conn, chunk_pk) == ["car"]


async def test_a_frame_and_an_event_at_the_same_instant_are_separate_moments(conn, index):
    source_id = _source_id("same instant")
    sampled = frame("frm_same_instant", 40_000_000_000)
    event = video_event("evt_same_instant", 40_000_000_000, 40_000_000_001)

    result = await index(
        _frame_bundle(source_id, sampled, ("A frame caption",)),
        _event_bundle(source_id, event, "An event caption"),
    )

    assert (result.indexed, result.failed) == (2, 0)
    moments = await _moments(conn, source_id)
    assert set(moments) == {"frame:frm_same_instant", "event:evt_same_instant"}
    assert await _captions(conn, moments["frame:frm_same_instant"]) == ["A frame caption"]
    assert await _captions(conn, moments["event:evt_same_instant"]) == ["An event caption"]


async def test_a_replay_that_fails_after_clearing_leaves_the_earlier_derivation(conn, index):
    source_id = _source_id("failed replay")
    sampled = frame("frm_replay_atomic", 10_000_000_000)
    await index(_frame_bundle(source_id, sampled, ("A red car",), ("car",)))
    chunk_pk = (await _moments(conn, source_id))["frame:frm_replay_atomic"]

    # Two observations claiming one observation_id pass fusion and fail only on insert, after the
    # moment's earlier rows have already been cleared in the same transaction.
    image = sampled["artifact"]
    defective = _frame_bundle(source_id, sampled, labels=("truck",))
    defective["frame_caption"] = caption_result(
        observation(image, "A blue van", index=0),
        observation(image, "A grey van", index=0),
    )
    result = await index(defective)

    assert (result.indexed, result.failed) == (0, 1)
    # The constraint the insert broke is logged, not returned: database text names tables and values.
    assert (result.results[0].reason_code, result.results[0].reason) == (
        "write_failed",
        "the moment could not be written; retry",
    )
    assert await _moments(conn, source_id) == {"frame:frm_replay_atomic": chunk_pk}
    assert await _captions(conn, chunk_pk) == ["A red car"]
    assert await _labels(conn, chunk_pk) == ["car"]
