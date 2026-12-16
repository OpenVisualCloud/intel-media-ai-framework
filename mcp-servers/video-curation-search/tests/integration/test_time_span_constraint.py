# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""fuse.fuse_chunk rejects an empty/negative time span in Python (tests/unit/test_fuse.py), but
that only guards the one write path that goes through fuse.py first. The CHECK constraint on
fusion_chunk.time_span is the backstop for any insert that reaches the table directly.
"""

import psycopg
import pytest


async def test_an_empty_time_span_violates_the_check_constraint(conn):
    await conn.execute(
        "INSERT INTO source_asset (source_id, tenant, classification) VALUES (%s, %s, 'public')",
        ("h" * 64, "default"),
    )

    with pytest.raises(psycopg.errors.CheckViolation):
        await conn.execute(
            """
            INSERT INTO fusion_chunk (source_id, chunk_key, tenant, time_span, fused_text, source_type, classification)
            VALUES (%s, 'pts_1000', 'default', int8range(1000, 1000), 'text', 'video_event', 'public')
            """,
            ("h" * 64,),
        )
    await conn.rollback()


async def test_a_nonempty_time_span_is_accepted(conn):
    await conn.execute(
        "INSERT INTO source_asset (source_id, tenant, classification) VALUES (%s, %s, 'public')",
        ("i" * 64, "default"),
    )
    await conn.execute(
        """
        INSERT INTO fusion_chunk (source_id, chunk_key, tenant, time_span, fused_text, source_type, classification)
        VALUES (%s, 'pts_1000', 'default', int8range(1000, 2000), 'text', 'video_event', 'public')
        """,
        ("i" * 64,),
    )
    await conn.commit()

    cursor = await conn.execute("SELECT chunk_key FROM fusion_chunk WHERE source_id = %s", ("i" * 64,))
    row = await cursor.fetchone()
    assert row is not None
