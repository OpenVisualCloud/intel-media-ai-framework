# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""text_observation.chunk_id must cascade on delete. Setting it to NULL would silently reinterpret a
chunk-scoped observation as source-scoped (chunk_id IS NULL already carries that distinct meaning
- see the partial unique index on text_observation) the moment its chunk was deleted. Deleting the
chunk deletes its observations with it.
"""


async def test_deleting_a_chunk_cascades_to_its_observations_but_not_source_scoped_ones(conn):
    source_id = "j" * 64
    await conn.execute(
        "INSERT INTO source_asset (source_id, tenant, classification) VALUES (%s, %s, 'public')",
        (source_id, "default"),
    )
    cursor = await conn.execute(
        """
        INSERT INTO fusion_chunk (source_id, chunk_key, tenant, time_span, fused_text, source_type, classification)
        VALUES (%s, 'pts_1000', 'default', int8range(1000, 2000), 'text', 'video_frame', 'public')
        RETURNING chunk_id
        """,
        (source_id,),
    )
    chunk_pk = (await cursor.fetchone())[0]

    await conn.execute(
        """
        INSERT INTO text_observation (tenant, source_id, chunk_id, modality, content, local_id)
        VALUES ('default', %s, %s, 'scene_caption', 'a caption', 'obs-1')
        """,
        (source_id, chunk_pk),
    )
    await conn.execute(
        """
        INSERT INTO text_observation (tenant, source_id, chunk_id, modality, content, local_id)
        VALUES ('default', %s, NULL, 'summary', 'a source-scoped summary', 'obs-2')
        """,
        (source_id,),
    )
    await conn.commit()

    await conn.execute("DELETE FROM fusion_chunk WHERE chunk_id = %s", (chunk_pk,))
    await conn.commit()

    cursor = await conn.execute("SELECT modality, chunk_id FROM text_observation WHERE source_id = %s", (source_id,))
    remaining = await cursor.fetchall()

    assert remaining == [("summary", None)]
