# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""retrieve.py's evidence-resolution SQL was written against a transcript_segment source_type before
anything ever wrote a row of that kind. This exercises the real bridge against real Postgres: a
transcript_segment chunk written through the actual fuse/ingest pipeline, then resolved through
resolve_moment's three queries, rather than through a fake connection fed hand-picked rows.
"""

import vectors
from media_payloads import segment_bundle, source, transcript_segment

from search import fuse, ingest, retrieve
from search.profiles import default_embedding_profile

_SOURCE_ID = "sha256:" + "k1" * 32
_EMBEDDING = vectors.constant()


async def test_resolve_moment_on_a_real_transcript_segment_chunk_returns_its_own_text_as_evidence(conn):
    bundle = segment_bundle(
        transcript_segment(
            "seg_1",
            "there's a fire on the third floor get everyone out",
            "audio_1",
            9_000_000_000,
            11_000_000_000,
        ),
        source_block=source(_SOURCE_ID),
    )

    descriptor = fuse.fuse_chunk(bundle)
    await ingest.ingest_chunk(
        conn,
        descriptor,
        tenant="default",
        embedding=_EMBEDDING,
        classification="public",
        profile=default_embedding_profile(),
    )

    moment = await retrieve.resolve_moment(
        conn,
        _SOURCE_ID,
        descriptor["chunk_id"],
        "default",
        allowed_classifications=["public"],
    )

    assert moment is not None
    assert moment["fused_text"] == "there's a fire on the third floor get everyone out"
    assert (moment["source_range"].lower, moment["source_range"].upper) == (
        9_000_000_000,
        11_000_000_000,
    )
    # Resolved and empty, not unresolved: a segment's speech is its own fused_text, so the three
    # observation queries ran against real rows and correctly found none to add to it.
    assert moment["observations"] == []
