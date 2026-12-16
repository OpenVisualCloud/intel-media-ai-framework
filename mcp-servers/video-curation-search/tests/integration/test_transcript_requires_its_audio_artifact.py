# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A transcript segment cites the audio artifact it was transcribed from (evidence.artifact_id), and
the moment written for it references that artifact's row. A segment bundle must therefore carry the
very audio artifact its segment cites; one citing a different artifact, or a frame carrying a whole
transcript, is refused before it reaches Postgres, while a well-formed sibling in the same call is
written and queryable.

This exercises the real search_server.index_chunk handler end to end, not fuse.py in isolation,
because only a real database shows that the sibling was actually written rather than only reported.
"""

from contextlib import asynccontextmanager

import pytest
import vectors
from media_payloads import (
    audio_artifact,
    captioned_frame_bundle,
    segment_bundle,
    source,
    transcript_segment,
)

from search import config, search, search_server

_SOURCE_ID = "sha256:" + "f1" * 32


@pytest.fixture
def index_chunk(conn, monkeypatch):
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


def _segment(segment_id: str, audio_id: str, start_ns: int) -> dict:
    return transcript_segment(segment_id, f"line {segment_id}", audio_id, start_ns, start_ns + 1_000_000_000)


@pytest.mark.parametrize(
    "defective",
    [
        segment_bundle(
            _segment("segment-0", "aud_cited", 10_000_000_000),
            audio=audio_artifact("aud_attached"),
            source_block=source(_SOURCE_ID),
        ),
        {
            **captioned_frame_bundle("frm_with_transcript", 10_000_000_000, source_block=source(_SOURCE_ID)),
            "transcript": {"segments": [_segment("segment-0", "aud_1", 10_000_000_000)]},
        },
    ],
    ids=["segment citing another audio artifact", "frame carrying a transcript"],
)
async def test_a_bundle_whose_audio_does_not_match_is_refused_and_its_sibling_indexes(
    conn,
    index_chunk,
    defective,
):
    sibling = segment_bundle(
        _segment("segment-1", "aud_good", 20_000_000_000),
        source_block=source(_SOURCE_ID),
    )

    result = await index_chunk(defective, sibling)

    defective_entry, sibling_entry = result.results
    assert (defective_entry.status, defective_entry.reason_code) == ("failed", "malformed_bundle")
    assert "ForeignKeyViolation" not in defective_entry.reason
    assert sibling_entry.status == "indexed"
    (state,) = await search.get_index_state(
        conn,
        "default",
        [_SOURCE_ID],
        chunk_id=sibling_entry.chunk_id,
        vector_namespace=config.vector_namespace(),
    )
    assert (state["moment_count"], state["searchable"]) == (1, 1)

    cursor = await conn.execute(
        "SELECT artifact_id, kind FROM artifact WHERE tenant = 'default' AND source_id = %s",
        (_SOURCE_ID,),
    )
    assert await cursor.fetchall() == [("aud_good", "audio")]
