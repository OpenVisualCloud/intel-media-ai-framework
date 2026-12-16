# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Needs a real Postgres: the exact shape format_type(atttypid, atttypmod) returns for a pgvector
column is not something a fake cursor can exercise.
"""

import asyncio
import json
import socket
from typing import cast

import pytest

from search import config, db, search_server


async def test_a_freshly_applied_schema_matches_the_configured_dimension(conn):
    assert config.EMBEDDING_DIM == 1024

    await db.verify_embedding_dimension(conn)


async def test_a_configured_dimension_disagreeing_with_the_schema_is_detected(conn, monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_DIM", 768)

    with pytest.raises(db.EmbeddingDimensionMismatch, match="vector\\(1024\\)"):
        await db.verify_embedding_dimension(conn)


def _point_config_at(monkeypatch, *, host, port, dbname, user, password):
    for name, value in {
        "PG_HOST": host,
        "PG_PORT": port,
        "PG_DATABASE": dbname,
        "PG_USER": user,
        "PG_PASSWORD": password,
    }.items():
        monkeypatch.setattr(config, name, value)


@pytest.fixture
def probe(pg_container, monkeypatch):
    """The probe route against the real container, through its own connection rather than the pool."""
    monkeypatch.setattr(search_server, "_dimension_check_done", False)
    monkeypatch.setattr(search_server, "_dimension_check_error", None)
    _point_config_at(
        monkeypatch,
        host=pg_container.get_container_host_ip(),
        port=int(pg_container.get_exposed_port(5432)),
        dbname=pg_container.dbname,
        user=pg_container.username,
        password=pg_container.password,
    )

    async def run():
        response = await search_server.health_check(None)  # pyright: ignore[reportArgumentType]  # the probe never reads the request
        return response.status_code, json.loads(cast(bytes, response.body))

    return run


async def test_the_probe_is_ready_when_schema_and_config_agree(probe):
    status, body = await probe()

    assert (status, body["status"]) == (200, "healthy")


async def test_the_probe_fails_readiness_when_the_config_says_768(probe, monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_DIM", 768)

    status, body = await probe()

    assert (status, body["status"]) == (503, "unhealthy")
    assert "vector(1024)" in body["reason"]


async def test_the_probe_fails_readiness_when_nothing_listens_at_the_database_address(
    probe,
    monkeypatch,
):
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        closed_port = reserved.getsockname()[1]
    monkeypatch.setattr(config, "PG_HOST", "127.0.0.1")
    monkeypatch.setattr(config, "PG_PORT", closed_port)

    status, body = await asyncio.wait_for(probe(), timeout=search_server._PROBE_TIMEOUT_S + 2)

    assert (status, body["reason"]) == (503, "database unreachable")
    assert search_server._dimension_check_done is False


async def test_the_probe_fails_readiness_when_the_database_refuses_the_credentials(
    probe,
    monkeypatch,
):
    monkeypatch.setattr(config, "PG_PASSWORD", "not-the-password")

    status, body = await probe()

    assert (status, body["reason"]) == (503, "database unreachable")


async def test_the_probe_stays_ready_while_every_pooled_connection_is_checked_out(
    probe,
    pooled_db,
):
    pool = await pooled_db(max_size=1)
    async with pool.connection():
        status, _ = await probe()

    assert status == 200
