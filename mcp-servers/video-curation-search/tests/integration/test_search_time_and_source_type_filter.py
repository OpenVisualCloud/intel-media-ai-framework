# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""search had no temporal predicate and no source_type filter at all - fusion_chunk.time_span
carried a GiST index (`fusion_chunk_source_time_idx`) that no query in search.py ever used.
Needs a real Postgres: the GiST `&&` overlap operator's actual behavior against a real time_span
range column is not something a fake cursor can exercise.
"""

import vectors

from search import config
from search import search as search_module

_SOURCE_ID = "a" * 64
_VECTOR_NAMESPACE = config.vector_namespace()

_INSERT_SOURCE_SQL = """
INSERT INTO source_asset (source_id, tenant, classification) VALUES (%(source_id)s, %(tenant)s, 'public')
ON CONFLICT (tenant, source_id) DO NOTHING;
"""

_INSERT_CHUNK_SQL = f"""
INSERT INTO fusion_chunk
    (source_id, chunk_key, tenant, source_type, time_span, fused_text, embedding, vector_namespace,
     embed_status, classification, embed_model, {vectors.CONFIGURATION_COLUMNS})
VALUES
    (%(source_id)s, %(chunk_key)s, %(tenant)s, %(source_type)s,
     int8range(%(start_ns)s, %(end_ns)s), %(fused_text)s, %(embedding)s, %(vector_namespace)s,
     'embedded', 'public', '{config.EMBEDDING_MODEL}', {vectors.CONFIGURATION_VALUES});
"""

_VECTOR = vectors.constant()


async def _seed(conn):
    await conn.execute(_INSERT_SOURCE_SQL, {"source_id": _SOURCE_ID, "tenant": "default"})
    await conn.execute(
        _INSERT_CHUNK_SQL,
        {
            "source_id": _SOURCE_ID,
            "chunk_key": "pts_0",
            "tenant": "default",
            "source_type": "video_frame",
            "start_ns": 0,
            "end_ns": 1_000_000_000,
            "fused_text": "a scene early in the video",
            "embedding": _VECTOR,
            "vector_namespace": _VECTOR_NAMESPACE,
        },
    )
    await conn.execute(
        _INSERT_CHUNK_SQL,
        {
            "source_id": _SOURCE_ID,
            "chunk_key": "pts_50",
            "tenant": "default",
            "source_type": "video_event",
            "start_ns": 50_000_000_000,
            "end_ns": 55_000_000_000,
            "fused_text": "a scene late in the video",
            "embedding": _VECTOR,
            "vector_namespace": _VECTOR_NAMESPACE,
        },
    )


async def test_from_ns_to_ns_excludes_a_moment_outside_the_window(conn):
    await _seed(conn)

    rows = await search_module.vector_search(
        conn,
        _VECTOR,
        tenant="default",
        top_n=10,
        content_id=_SOURCE_ID,
        from_ns=0,
        to_ns=2_000_000_000,
        allowed_classifications=["public"],
        vector_namespace=_VECTOR_NAMESPACE,
    )

    assert [r["chunk_id"] for r in rows] == ["pts_0"]


async def test_source_type_excludes_a_moment_of_the_wrong_kind(conn):
    await _seed(conn)

    rows = await search_module.vector_search(
        conn,
        _VECTOR,
        tenant="default",
        top_n=10,
        content_id=_SOURCE_ID,
        source_type="video_event",
        allowed_classifications=["public"],
        vector_namespace=_VECTOR_NAMESPACE,
    )

    assert [r["chunk_id"] for r in rows] == ["pts_50"]


async def test_both_filters_together_on_the_no_content_id_ann_path(conn):
    """The same filters on the unfiltered (content_id=None) path, which goes through _VECTOR_SQL and
    the HNSW index rather than _VECTOR_SQL_EXACT's MATERIALIZED CTE - a different query text, so
    this is not redundant with the content_id-scoped tests above."""
    await _seed(conn)

    rows = await search_module.vector_search(
        conn,
        _VECTOR,
        tenant="default",
        top_n=10,
        from_ns=0,
        to_ns=2_000_000_000,
        source_type="video_frame",
        allowed_classifications=["public"],
        vector_namespace=_VECTOR_NAMESPACE,
    )

    assert [r["chunk_id"] for r in rows] == ["pts_0"]

    rows = await search_module.vector_search(
        conn,
        _VECTOR,
        tenant="default",
        top_n=10,
        from_ns=0,
        to_ns=2_000_000_000,
        source_type="video_event",
        allowed_classifications=["public"],
        vector_namespace=_VECTOR_NAMESPACE,
    )
    assert rows == []
