# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""artifact rows were insert-once (ON CONFLICT DO NOTHING): a re-run of sample_frames/
detect_video_events with a moved or changed uri left the stale one in the database forever, since
upstream frame_id/event_id (and so artifact_id) are deterministic across replays.
"""

from search import schema_writer as sw


async def test_re_inserting_an_artifact_updates_its_mutable_columns(conn):
    source_id = "o" * 64
    await conn.execute(
        "INSERT INTO source_asset (source_id, tenant, classification) VALUES (%s, %s, 'public')",
        (source_id, "default"),
    )
    await conn.commit()

    await sw.insert_artifact(
        conn,
        tenant="default",
        artifact_id="art-1",
        source_id=source_id,
        kind="frame",
        uri="workspace://old.jpg",
        sha256="sha256:" + "a" * 64,
    )
    await conn.commit()

    await sw.insert_artifact(
        conn,
        tenant="default",
        artifact_id="art-1",
        source_id=source_id,
        kind="frame",
        uri="workspace://new.jpg",
        sha256="sha256:" + "b" * 64,
    )
    await conn.commit()

    cursor = await conn.execute("SELECT uri, sha256 FROM artifact WHERE artifact_id = %s", ("art-1",))
    uri, sha256 = await cursor.fetchone()
    assert uri == "workspace://new.jpg"
    assert sha256 == "sha256:" + "b" * 64
