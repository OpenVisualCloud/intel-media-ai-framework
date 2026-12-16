# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Guards against the sparse leg's conjunctive gate rejecting prose: contracts.py's own advertised
query style ("a player in a white jersey releases a jump shot") becomes a six-lexeme AND under
websearch_to_tsquery, and a real caption almost never contains every one of those words verbatim,
so the keyword leg contributes nothing for the exact query style it is advertised to support.

Needs a real Postgres: what websearch_to_tsquery/ts_rank_cd/fts actually do with a given query
string is server-side behavior a fake cursor cannot reproduce (it returns canned rows regardless of
the query text).
"""

import vectors

from search import config
from search import search as search_module

_SOURCE_ID = "f" * 64
_VECTOR_NAMESPACE = config.vector_namespace()
_VECTOR = vectors.constant()

_INSERT_SOURCE_SQL = """
INSERT INTO source_asset (source_id, tenant, classification) VALUES (%(source_id)s, %(tenant)s, 'public')
ON CONFLICT (tenant, source_id) DO NOTHING;
"""

# embedding/vector_namespace/embed_status are set explicitly (not left to their schema defaults of
# NULL/'default'/'pending') so this row qualifies as embedded: the sparse leg gates on them the same
# way the dense legs do, and a row that looks unembedded would be excluded before the keyword match
# this test is actually exercising ever runs.
_INSERT_CHUNK_SQL = f"""
INSERT INTO fusion_chunk
    (source_id, chunk_key, tenant, source_type, time_span, fused_text, embedding, vector_namespace,
     embed_status, classification, embed_model, {vectors.CONFIGURATION_COLUMNS})
VALUES
    (%(source_id)s, %(chunk_key)s, %(tenant)s, 'video_frame', int8range(0, 1), %(fused_text)s,
     %(embedding)s, %(vector_namespace)s, 'embedded', 'public', '{config.EMBEDDING_MODEL}',
     {vectors.CONFIGURATION_VALUES});
"""


async def test_a_prose_query_still_matches_a_caption_that_lacks_one_of_its_words(conn):
    await conn.execute(_INSERT_SOURCE_SQL, {"source_id": _SOURCE_ID, "tenant": "default"})
    # A realistic short caption: "player", "white", "jersey", "jump", "shot" all appear, but
    # "releases" does not - the query below uses contracts.py's own advertised example verbatim.
    await conn.execute(
        _INSERT_CHUNK_SQL,
        {
            "source_id": _SOURCE_ID,
            "chunk_key": "pts_0",
            "tenant": "default",
            "fused_text": "A player in a white jersey takes a jump shot from the corner.",
            "embedding": _VECTOR,
            "vector_namespace": _VECTOR_NAMESPACE,
        },
    )

    rows = await search_module.sparse_search(
        conn,
        "a player in a white jersey releases a jump shot",
        tenant="default",
        allowed_classifications=["public"],
        vector_namespace=config.vector_namespace(),
    )

    assert [row["chunk_id"] for row in rows] == ["pts_0"]


async def test_a_query_sharing_no_words_with_the_caption_still_matches_nothing(conn):
    """The OR-of-lexemes broadening must not turn the gate into "matches everything" - a query
    with no words in common with a chunk's caption should still be excluded."""
    await conn.execute(_INSERT_SOURCE_SQL, {"source_id": _SOURCE_ID, "tenant": "default"})
    await conn.execute(
        _INSERT_CHUNK_SQL,
        {
            "source_id": _SOURCE_ID,
            "chunk_key": "pts_0",
            "tenant": "default",
            "fused_text": "A player in a white jersey takes a jump shot from the corner.",
            "embedding": _VECTOR,
            "vector_namespace": _VECTOR_NAMESPACE,
        },
    )

    rows = await search_module.sparse_search(
        conn,
        "a chef plates a grilled salmon dish in a kitchen",
        tenant="default",
        allowed_classifications=["public"],
        vector_namespace=config.vector_namespace(),
    )

    assert rows == []
