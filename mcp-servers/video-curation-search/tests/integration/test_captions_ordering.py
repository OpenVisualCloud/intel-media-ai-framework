# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Caption observations must come back in reading order: the whole-chunk caption before region
detail, and both in time order - not alphabetically by modality (entity_caption < scene_caption <
vlm_caption), which puts region detail ahead of the caption it refines.
"""

from search import retrieve


async def test_captions_come_back_in_time_and_rank_order_not_alphabetically(conn):
    source_id = "n" * 64
    chunk_key = "pts_1000000000"

    await conn.execute(
        "INSERT INTO source_asset (source_id, tenant, classification) VALUES (%s, %s, 'public')",
        (source_id, "default"),
    )
    await conn.execute(
        """
        INSERT INTO fusion_chunk (source_id, chunk_key, tenant, time_span, fused_text, source_type, classification)
        VALUES (%s, %s, 'default', int8range(1000000000, 2000000000), 'a scene', 'video_frame', 'public')
        RETURNING chunk_id
        """,
        (source_id, chunk_key),
    )
    cursor = await conn.execute("SELECT chunk_id FROM fusion_chunk WHERE chunk_key = %s", (chunk_key,))
    chunk_pk = (await cursor.fetchone())[0]

    # Inserted out of both alphabetical and temporal order: entity_caption (region detail) is
    # alphabetically first but should rank after vlm_caption (the whole-frame caption), and the two
    # entity_captions themselves are inserted out of their own time order.
    await conn.execute(
        """
        INSERT INTO text_observation (tenant, source_id, chunk_id, modality, content, source_range, local_id)
        VALUES
            ('default', %s, %s, 'entity_caption', 'second region', int8range(1500000000, 1600000000), 'region-2'),
            ('default', %s, %s, 'vlm_caption', 'the whole frame', int8range(1000000000, 2000000000), 'frame-1'),
            ('default', %s, %s, 'entity_caption', 'first region', int8range(1100000000, 1200000000), 'region-1')
        """,
        (source_id, chunk_pk, source_id, chunk_pk, source_id, chunk_pk),
    )
    await conn.commit()

    moment = await retrieve.resolve_moment(conn, source_id, chunk_key, "default", allowed_classifications=["public"])

    assert moment is not None
    contents = [obs["content"] for obs in moment["observations"] if obs["modality"] != "detection"]
    assert contents == ["the whole frame", "first region", "second region"]
