# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""fusion_chunk_source_time_idx replaces a plain GIST on time_span alone with a composite
(source_id, time_span) GIST, since every real time_span overlap query in retrieve.py also filters
by source_id. Confirms the extension and index exist and that the composite predicate they serve
returns correct rows - not a planner/EXPLAIN assertion, which is unreliable on a tiny seeded table
where Postgres often prefers a seq scan regardless of what indexes exist.
"""


async def test_btree_gist_extension_and_composite_index_exist(conn):
    cursor = await conn.execute("SELECT 1 FROM pg_extension WHERE extname = 'btree_gist'")
    ext = await cursor.fetchone()
    assert ext is not None

    cursor = await conn.execute("SELECT 1 FROM pg_indexes WHERE indexname = 'fusion_chunk_source_time_idx'")
    idx = await cursor.fetchone()
    assert idx is not None

    cursor = await conn.execute("SELECT 1 FROM pg_indexes WHERE indexname = 'fusion_chunk_time_span_idx'")
    dropped = await cursor.fetchone()
    assert dropped is None


async def test_source_scoped_overlap_query_returns_only_that_sources_overlapping_rows(conn):
    source_a, source_b = "l" * 64, "m" * 64
    for source_id in (source_a, source_b):
        await conn.execute(
            "INSERT INTO source_asset (source_id, tenant, classification) VALUES (%s, %s, 'public')",
            (source_id, "default"),
        )
    await conn.execute(
        """
        INSERT INTO fusion_chunk (source_id, chunk_key, tenant, time_span, fused_text, source_type, classification)
        VALUES
            (%s, 'pts_1000', 'default', int8range(1000, 2000), 'a text', 'video_frame', 'public'),
            (%s, 'pts_1000', 'default', int8range(1000, 2000), 'b text', 'video_frame', 'public')
        """,
        (source_a, source_b),
    )
    await conn.commit()

    cursor = await conn.execute(
        """
        SELECT fused_text FROM fusion_chunk
        WHERE source_id = %s AND time_span && int8range(1500, 1600)
        """,
        (source_a,),
    )
    rows = await cursor.fetchall()

    assert [r[0] for r in rows] == ["a text"]
