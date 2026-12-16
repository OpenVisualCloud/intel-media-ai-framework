# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0


async def test_source_asset_roundtrip(conn):
    """Smoke test: insert and retrieve a source_asset row."""
    await conn.execute(
        """
        INSERT INTO source_asset (source_id, tenant, uri, sha256, classification)
        VALUES (%s, %s, %s, %s, 'public')
        """,
        ("test_sha256", "default", "workspace://test", "abc123"),
    )

    cursor = await conn.execute("SELECT source_id, uri FROM source_asset WHERE source_id = %s", ("test_sha256",))
    row = await cursor.fetchone()

    assert row is not None
    assert row[0] == "test_sha256"
    assert row[1] == "workspace://test"
