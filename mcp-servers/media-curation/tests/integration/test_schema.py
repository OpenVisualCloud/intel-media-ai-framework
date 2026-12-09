# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import psycopg
import pytest

from curation.jobs import SCHEMA_PATH, SchemaMismatch, apply_schema

pytestmark = pytest.mark.security


async def _first_value(conn, query):
    cursor = await conn.execute(query)
    row = await cursor.fetchone()
    assert row is not None
    return row[0]


async def _connect(dsn):
    return await psycopg.AsyncConnection.connect(dsn, autocommit=True)


async def test_the_baseline_applies_once_then_is_confirmed(fresh_schema):
    async with await _connect(fresh_schema) as conn:
        assert await apply_schema(conn) == "applied"
        assert await apply_schema(conn) == "unchanged"
        assert await _first_value(conn, "SELECT count(*) FROM curation.schema_baseline") == 1


async def test_a_changed_baseline_is_refused(fresh_schema, tmp_path):
    changed = tmp_path / "schema.sql"
    changed.write_text(SCHEMA_PATH.read_text() + "\n-- changed\n")
    async with await _connect(fresh_schema) as conn:
        await apply_schema(conn)
        with pytest.raises(SchemaMismatch, match="drop the curation schema"):
            await apply_schema(conn, changed)


async def test_a_schema_without_a_baseline_is_refused_and_left_alone(fresh_schema):
    async with await _connect(fresh_schema) as conn:
        await conn.execute("CREATE SCHEMA curation")
        await conn.execute("CREATE TABLE curation.unrelated (id int)")
        with pytest.raises(psycopg.errors.DuplicateSchema):
            await apply_schema(conn)
        assert await _first_value(conn, "SELECT to_regclass('curation.job') IS NULL")


async def test_it_shares_a_database_with_search_without_touching_its_tables(fresh_schema):
    async with await _connect(fresh_schema) as conn:
        await conn.execute("CREATE TABLE IF NOT EXISTS public.schema_baseline (checksum TEXT)")
        await apply_schema(conn)
        assert await _first_value(conn, "SELECT count(*) FROM public.schema_baseline") == 0
        await conn.execute("DROP TABLE public.schema_baseline")
