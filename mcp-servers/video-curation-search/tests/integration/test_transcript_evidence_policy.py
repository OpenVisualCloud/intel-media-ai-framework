# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A moment's overlapping speech is evidence built from other rows. Resolving a moment the caller may
see must not pull in speech the caller may not see. Within one tenant the asset's single
classification covers its speech too, which the schema enforces; across tenants that share a source,
the tenant scope is what keeps another tenant's speech out.
"""

import psycopg
import pytest

from search import retrieve

_SOURCE_ID = "p" * 64

_INSERT_SOURCE_SQL = """
INSERT INTO source_asset (source_id, tenant, classification)
VALUES (%(source_id)s, %(tenant)s, %(classification)s);
"""

_INSERT_CHUNK_SQL = """
INSERT INTO fusion_chunk
    (source_id, chunk_key, tenant, source_type, time_span, fused_text, classification)
VALUES
    (%(source_id)s, %(chunk_key)s, %(tenant)s, %(source_type)s,
     int8range(0, 2000000000), %(fused_text)s, %(classification)s);
"""


async def _seed(conn):
    for tenant in ("reader", "other"):
        await conn.execute(
            _INSERT_SOURCE_SQL,
            {"source_id": _SOURCE_ID, "tenant": tenant, "classification": "internal"},
        )
    rows = [
        ("pts_0", "reader", "video_frame", "an internal frame"),
        ("segment_reader", "reader", "transcript_segment", "the reader's speech"),
        ("segment_other_tenant", "other", "transcript_segment", "other tenant speech"),
    ]
    for chunk_key, tenant, source_type, fused_text in rows:
        await conn.execute(
            _INSERT_CHUNK_SQL,
            {
                "source_id": _SOURCE_ID,
                "chunk_key": chunk_key,
                "tenant": tenant,
                "source_type": source_type,
                "fused_text": fused_text,
                "classification": "internal",
            },
        )


def _speech(moment: dict) -> set[str]:
    return {o["content"] for o in moment["observations"] if o["modality"] == "transcript_segment"}


async def test_overlapping_speech_is_scoped_to_the_callers_tenant(conn):
    await _seed(conn)

    moment = await retrieve.resolve_moment(
        conn,
        _SOURCE_ID,
        "pts_0",
        "reader",
        allowed_classifications=["internal"],
    )

    assert moment is not None
    assert _speech(moment) == {"the reader's speech"}


async def test_speech_of_another_classification_cannot_sit_beside_a_moment(conn):
    await _seed(conn)

    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        await conn.execute(
            _INSERT_CHUNK_SQL,
            {
                "source_id": _SOURCE_ID,
                "chunk_key": "segment_restricted",
                "tenant": "reader",
                "source_type": "transcript_segment",
                "fused_text": "restricted speech",
                "classification": "restricted",
            },
        )


async def test_a_filter_excluding_the_asset_resolves_neither_the_moment_nor_its_speech(conn):
    await _seed(conn)

    moment = await retrieve.resolve_moment(
        conn,
        _SOURCE_ID,
        "pts_0",
        "reader",
        allowed_classifications=["public"],
    )

    assert moment is None
