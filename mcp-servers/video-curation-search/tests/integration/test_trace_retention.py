# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Search traces are kept until an operator purges the ones older than SEARCH_TRACE_RETENTION_DAYS.
With no period configured nothing is purged. The purge covers every tenant, deletes in committed
batches, and leaves read audits, indexing records and deletion records as history.
"""

import json
import uuid

import psycopg
import pytest

from search import config, purge_traces

pytestmark = pytest.mark.security


@pytest.fixture
async def db_conn(pg_container):
    """A committing connection: the purge commits its own batches. Starts from no trace older than a
    day, so the counts each test reports are its own, and removes its tenants' rows afterwards."""
    connection = await psycopg.AsyncConnection.connect(pg_container.get_connection_url(driver=None))
    await purge_traces.purge(connection, retention_days=1)
    tenants: list[str] = []
    try:
        yield connection, tenants
    finally:
        await connection.rollback()
        for table in ("search_trace", "read_audit", "indexing_record", "deletion_record"):
            await connection.execute(f"DELETE FROM {table} WHERE tenant = ANY(%s)", (tenants,))
        await connection.commit()
        await connection.close()


def _tenant(tenants: list[str]) -> str:
    tenant = f"retention-{uuid.uuid4().hex[:8]}"
    tenants.append(tenant)
    return tenant


async def _trace(conn, tenant: str, *, age_days: float) -> str:
    async with conn.cursor() as cur:
        await cur.execute(
            "INSERT INTO search_trace (tenant, query_text, normalized_spec, candidate_counts, results,"
            " models, policy_decisions, created_at)"
            " VALUES (%s, 'a painting', '{}', '{}', '[]', '{}', '{}',"
            " now() - make_interval(secs => %s)) RETURNING trace_id",
            (tenant, age_days * 86400),
        )
        (trace_id,) = await cur.fetchone()
    await conn.commit()
    return str(trace_id)


async def _traces(conn, tenants: list[str]) -> set[str]:
    async with conn.cursor() as cur:
        await cur.execute("SELECT trace_id FROM search_trace WHERE tenant = ANY(%s)", (tenants,))
        rows = await cur.fetchall()
    await conn.commit()
    return {str(trace_id) for (trace_id,) in rows}


async def test_without_a_retention_period_the_purge_refuses_and_deletes_nothing(db_conn):
    conn, tenants = db_conn
    old = await _trace(conn, _tenant(tenants), age_days=4000)

    with pytest.raises(purge_traces.RetentionNotConfigured, match="SEARCH_TRACE_RETENTION_DAYS"):
        await purge_traces.purge(conn, retention_days=None)

    assert await _traces(conn, tenants) == {old}


async def test_only_traces_older_than_the_period_are_deleted_in_every_tenant(db_conn):
    conn, tenants = db_conn
    first, second = _tenant(tenants), _tenant(tenants)
    await _trace(conn, first, age_days=31)
    await _trace(conn, second, age_days=400)
    kept = {await _trace(conn, first, age_days=29), await _trace(conn, second, age_days=0)}

    report = await purge_traces.purge(conn, retention_days=30)

    assert (report.traces, report.retention_days, report.dry_run) == (2, 30, False)
    assert await _traces(conn, tenants) == kept


async def test_a_dry_run_counts_the_expired_traces_and_deletes_none(db_conn):
    conn, tenants = db_conn
    tenant = _tenant(tenants)
    traces = {await _trace(conn, tenant, age_days=age) for age in (90, 60, 1)}

    report = await purge_traces.purge(conn, retention_days=30, dry_run=True)

    assert (report.traces, report.dry_run) == (2, True)
    assert await _traces(conn, tenants) == traces


async def test_more_expired_traces_than_one_batch_are_all_deleted_and_counted(db_conn):
    conn, tenants = db_conn
    tenant = _tenant(tenants)
    for _ in range(7):
        await _trace(conn, tenant, age_days=45)
    kept = await _trace(conn, tenant, age_days=2)

    report = await purge_traces.purge(conn, retention_days=30, batch_size=3)

    assert report.traces == 7
    assert await _traces(conn, tenants) == {kept}


async def test_a_batch_that_exactly_fills_the_last_one_ends_the_purge(db_conn):
    conn, tenants = db_conn
    tenant = _tenant(tenants)
    for _ in range(6):
        await _trace(conn, tenant, age_days=45)

    report = await purge_traces.purge(conn, retention_days=30, batch_size=3)

    assert report.traces == 6
    assert await _traces(conn, tenants) == set()


async def test_a_second_purge_deletes_nothing(db_conn):
    conn, tenants = db_conn
    await _trace(conn, _tenant(tenants), age_days=45)
    await purge_traces.purge(conn, retention_days=30)

    report = await purge_traces.purge(conn, retention_days=30)

    assert report.traces == 0


async def test_audit_and_indexing_history_is_never_purged(db_conn):
    conn, tenants = db_conn
    tenant = _tenant(tenants)
    old = "now() - interval '4000 days'"
    async with conn.cursor() as cur:
        await cur.execute(
            "INSERT INTO read_audit (tool, tenant, request, exposed, created_at)"
            f" VALUES ('retrieve_evidence', %s, '{{}}', '[]', {old})",
            (tenant,),
        )
        await cur.execute(
            "INSERT INTO indexing_record (tenant, classification, bundle_count, created_at)"
            f" VALUES (%s, 'public', 1, {old})",
            (tenant,),
        )
        await cur.execute(
            "INSERT INTO deletion_record (tenant, scope, source_id, deleted, created_at)"
            f" VALUES (%s, 'asset', 'a' || repeat('0', 63), %s, {old})",
            (tenant, json.dumps({"fusion_chunk": 0})),
        )
    await conn.commit()

    await purge_traces.purge(conn, retention_days=1)

    async with conn.cursor() as cur:
        counts = []
        for table in ("read_audit", "indexing_record", "deletion_record"):
            await cur.execute(f"SELECT count(*) FROM {table} WHERE tenant = %s", (tenant,))
            counts.append((await cur.fetchone())[0])
    await conn.commit()
    assert counts == [1, 1, 1]


async def test_the_cutoff_query_can_use_the_created_at_index(db_conn):
    conn, _ = db_conn
    async with conn.cursor() as cur:
        await cur.execute("SET LOCAL enable_seqscan = off")
        await cur.execute(
            "EXPLAIN SELECT trace_id FROM search_trace WHERE created_at < now() ORDER BY created_at LIMIT 10"
        )
        plan = "\n".join(row[0] for row in await cur.fetchall())
    await conn.rollback()

    assert "search_trace_created_idx" in plan


def _point_config_at(monkeypatch, pg_container):
    for name, value in {
        "PG_HOST": pg_container.get_container_host_ip(),
        "PG_PORT": int(pg_container.get_exposed_port(5432)),
        "PG_DATABASE": pg_container.dbname,
        "PG_USER": pg_container.username,
        "PG_PASSWORD": pg_container.password,
    }.items():
        monkeypatch.setattr(config, name, value)


def test_the_command_purges_with_the_configured_period_and_reports_it(
    pg_container,
    monkeypatch,
    capsys,
):
    _point_config_at(monkeypatch, pg_container)
    monkeypatch.setattr(config, "SEARCH_TRACE_RETENTION_DAYS", 36500)

    assert purge_traces.main([]) == 0

    out = capsys.readouterr().out
    assert out.startswith("search traces older than ")
    assert "(36500 days): deleted 0" in out


def test_the_command_dry_run_reports_what_it_would_delete(pg_container, monkeypatch, capsys):
    _point_config_at(monkeypatch, pg_container)
    monkeypatch.setattr(config, "SEARCH_TRACE_RETENTION_DAYS", 36500)

    assert purge_traces.main(["--dry-run"]) == 0

    assert "(36500 days): would delete 0" in capsys.readouterr().out
