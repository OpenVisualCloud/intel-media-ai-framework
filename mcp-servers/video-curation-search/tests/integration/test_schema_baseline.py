# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""sql/schema.sql is a clean baseline for an empty database, applied through sql/apply_schema.sh.

The script applies the file and records its checksum in one transaction, skips a database whose
recorded checksum matches, and stops with a recreate instruction when it differs. A database already
holding the schema's objects without a recorded baseline is refused without leaving anything behind.
Each apply-path case runs against a database of its own in the session container, so none of them
disturbs the one the rest of the suite uses.
"""

import hashlib
import re

import psycopg
import pytest
import schema_apply
import vectors

from search import config

_SOURCE_ID = "b" * 64
_TENANT = "baseline-tenant"
_CHECKSUM = hashlib.sha256(schema_apply.SCHEMA_SQL.read_bytes()).hexdigest()

_INSERT_CHUNK_SQL = f"""
INSERT INTO fusion_chunk (tenant, source_id, chunk_key, source_type, time_span, fused_text,
                          embedding, embed_status, classification, vector_namespace, embed_model,
                          {vectors.CONFIGURATION_COLUMNS})
VALUES (%(tenant)s, %(source_id)s, %(chunk_key)s, 'video_frame', %(time_span)s::int8range, 'text',
        %(embedding)s, %(embed_status)s, 'public', '{config.vector_namespace()}',
        '{config.EMBEDDING_MODEL}', {vectors.CONFIGURATION_VALUES})
"""

_CONFIGURATION_COLUMNS = (
    "vector_namespace",
    "embed_model",
    "embed_dim",
    "embed_query_prefix",
    "embed_document_prefix",
    "embed_max_input_words",
)


@pytest.fixture
async def source(conn):
    await conn.execute(
        "INSERT INTO source_asset (tenant, source_id, classification) VALUES (%s, %s, 'public')",
        (_TENANT, _SOURCE_ID),
    )


async def _insert_chunk(conn, embedding, embed_status="embedded", time_span="[0,1)", key="pts_0"):
    await conn.execute(
        _INSERT_CHUNK_SQL,
        {
            "tenant": _TENANT,
            "source_id": _SOURCE_ID,
            "chunk_key": key,
            "time_span": time_span,
            "embedding": embedding,
            "embed_status": embed_status,
        },
    )


def _fresh_database(pg_container, name: str) -> str:
    exit_code, output = schema_apply.psql(pg_container, pg_container.dbname, f"CREATE DATABASE {name}")
    assert exit_code == 0, output
    return name


async def _scalar(conn, sql: str, params=()):
    cursor = await conn.execute(sql, params)
    row = await cursor.fetchone()
    return None if row is None else row[0]


# ---------------------------------------------------------------------------
# Vector width
# ---------------------------------------------------------------------------
async def test_a_vector_of_the_configured_width_is_accepted(conn, source):
    await _insert_chunk(conn, vectors.constant())


async def test_a_vector_of_the_previous_width_is_rejected(conn, source):
    with pytest.raises(psycopg.errors.DataException, match="expected 1024 dimensions"):
        await _insert_chunk(conn, vectors.constant(dim=768))


async def test_the_embedding_column_is_declared_1024_wide(conn):
    declared = await _scalar(
        conn,
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
        "WHERE attrelid = 'fusion_chunk'::regclass AND attname = 'embedding'",
    )
    assert declared == "vector(1024)"


# ---------------------------------------------------------------------------
# Inline constraints
# ---------------------------------------------------------------------------
async def test_an_embedded_moment_without_a_vector_is_rejected(conn, source):
    with pytest.raises(psycopg.errors.CheckViolation, match="fusion_chunk_embedded_has_vector"):
        await _insert_chunk(conn, None)


@pytest.mark.parametrize("embed_status", ["pending", "stale"])
async def test_a_moment_not_yet_embedded_may_have_no_vector(conn, source, embed_status):
    await _insert_chunk(conn, None, embed_status=embed_status)


@pytest.mark.parametrize("column", _CONFIGURATION_COLUMNS)
async def test_a_vector_without_its_embedding_configuration_is_rejected(conn, source, column):
    """A vector is comparable only to vectors built the same way, so none is stored without the
    configuration that built it."""
    await _insert_chunk(conn, vectors.constant())
    with pytest.raises(psycopg.errors.CheckViolation, match="fusion_chunk_vector_has_configuration"):
        await conn.execute(f"UPDATE fusion_chunk SET {column} = NULL WHERE source_id = %s", (_SOURCE_ID,))


async def test_a_moment_without_a_vector_needs_no_configuration(conn, source):
    await conn.execute(
        "INSERT INTO fusion_chunk (tenant, source_id, chunk_key, source_type, time_span, fused_text, "
        "classification) VALUES (%s, %s, 'pts_0', 'video_frame', '[0,1)', 'text', 'public')",
        (_TENANT, _SOURCE_ID),
    )


@pytest.mark.parametrize(
    "constraint",
    [
        "fusion_chunk_embedded_has_vector",
        "fusion_chunk_nonempty_time_span",
        "fusion_chunk_vector_has_configuration",
        "indexing_record_counts_fit",
    ],
)
async def test_each_constraint_is_declared_validated(conn, constraint):
    assert (
        await _scalar(
            conn,
            "SELECT convalidated FROM pg_constraint WHERE conname = %s",
            (constraint,),
        )
        is True
    )


_INSERT_RUN_SQL = "INSERT INTO reindex_run (tenant, target_namespace, status, job_id) VALUES (%s, 'ns', %s, %s)"


@pytest.mark.parametrize("status", ["running", "completed", "completed_with_errors", "superseded"])
async def test_a_reindex_run_accepts_each_of_its_statuses(conn, status):
    await conn.execute(_INSERT_RUN_SQL, (f"run-status-{status}", status, None))


@pytest.mark.parametrize("status", ["queued", "failed"])
async def test_a_reindex_run_refuses_a_status_nothing_sets(conn, status):
    with pytest.raises(psycopg.errors.CheckViolation):
        await conn.execute(_INSERT_RUN_SQL, ("run-status-unused", status, None))


@pytest.mark.parametrize("job_id", ["", "j" * 257])
async def test_a_reindex_run_refuses_a_job_id_outside_its_bounds(conn, job_id):
    with pytest.raises(psycopg.errors.CheckViolation):
        await conn.execute(_INSERT_RUN_SQL, ("run-job-bounds", "completed", job_id))


async def _open_run(conn, tenant: str) -> int:
    cursor = await conn.execute(
        "INSERT INTO reindex_run (tenant, target_namespace) VALUES (%s, 'ns') RETURNING run_id",
        (tenant,),
    )
    return (await cursor.fetchone())[0]


_INSERT_CALL_SQL = "INSERT INTO reindex_call (tenant, run_id, job_id, status) VALUES (%s, %s, %s, %s)"


async def test_a_reindex_call_starts_with_no_counts_and_no_outcome(conn):
    run_id = await _open_run(conn, "call-defaults")
    cursor = await conn.execute(
        "INSERT INTO reindex_call (tenant, run_id) VALUES ('call-defaults', %s) "
        "RETURNING total_chunks, processed_chunks, skipped_chunks, failed_chunks, status, finished_at",
        (run_id,),
    )
    assert await cursor.fetchone() == (0, 0, 0, 0, None, None)


@pytest.mark.security
async def test_a_reindex_call_cannot_reference_another_tenants_run(conn):
    run_id = await _open_run(conn, "call-owner")
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        await conn.execute(_INSERT_CALL_SQL, ("call-intruder", run_id, None, None))


@pytest.mark.parametrize(("job_id", "status"), [("", None), ("j" * 257, None), (None, "queued")])
async def test_a_reindex_call_refuses_a_job_id_or_status_outside_its_shape(conn, job_id, status):
    run_id = await _open_run(conn, "call-shape")
    with pytest.raises(psycopg.errors.CheckViolation):
        await conn.execute(_INSERT_CALL_SQL, ("call-shape", run_id, job_id, status))


async def test_a_new_reindex_run_starts_running_at_the_beginning(conn):
    cursor = await conn.execute(
        "INSERT INTO reindex_run (tenant, target_namespace) VALUES ('run-defaults', 'ns') "
        "RETURNING status, cursor_chunk_id, total_chunks, processed_chunks, skipped_chunks, "
        "failed_chunks"
    )
    assert await cursor.fetchone() == ("running", 0, 0, 0, 0, 0)


# ---------------------------------------------------------------------------
# Objects the schema deliberately does not define
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "table",
    ["media_chunks", "ingest_job", "relationship", "image_embedding", "reindex_jobs"],
)
async def test_a_table_outside_the_design_is_absent(conn, table):
    assert await _scalar(conn, "SELECT to_regclass(%s)", (table,)) is None


@pytest.mark.parametrize(
    ("table", "column"),
    [
        ("text_observation", "embedding"),
        ("text_observation", "embed_status"),
        ("text_observation", "embed_model"),
        ("fusion_chunk", "embedding_model"),
        ("fusion_chunk", "tool_contract"),
        ("artifact", "tool_contract"),
        ("video_event", "clip_artifact_id"),
        ("reindex_run", "job_kind"),
        ("reindex_run", "error"),
        ("reindex_run", "old_embedding_model"),
        ("reindex_run", "new_embedding_model"),
    ],
)
async def test_a_column_outside_the_design_is_absent(conn, table, column):
    assert (
        await _scalar(
            conn,
            "SELECT count(*) FROM information_schema.columns WHERE table_name = %s AND column_name = %s",
            (table, column),
        )
        == 0
    )


async def test_no_index_on_observation_embeddings_remains(conn):
    assert (
        await _scalar(
            conn,
            "SELECT count(*) FROM pg_indexes WHERE tablename = 'text_observation' AND indexname LIKE '%%embed%%'",
        )
        == 0
    )


async def test_the_clip_artifact_kind_is_rejected(conn, source):
    with pytest.raises(psycopg.errors.CheckViolation):
        await conn.execute(
            "INSERT INTO artifact (tenant, artifact_id, source_id, kind, uri) "
            "VALUES (%s, 'clip_1', %s, 'clip', 'workspace://clip.mp4')",
            (_TENANT, _SOURCE_ID),
        )


async def test_the_transcript_observation_modality_is_rejected(conn, source):
    """Speech is indexed only as standalone transcript segments, so no observation is a transcript."""
    with pytest.raises(psycopg.errors.CheckViolation, match="text_observation_modality_check"):
        await conn.execute(
            "INSERT INTO text_observation (tenant, source_id, modality, content, local_id) "
            "VALUES (%s, %s, 'transcript', 'hello', 'seg_1')",
            (_TENANT, _SOURCE_ID),
        )


def test_the_baseline_carries_no_upgrade_code():
    """No back-fill, repair or drop statements: the file describes an empty database's end state.
    Extensions keep IF NOT EXISTS because they belong to the database, which may already have them."""
    sql = re.sub(r"--[^\n]*", "", schema_apply.SCHEMA_SQL.read_text())
    statements = [s.strip() for s in sql.split(";") if s.strip()]

    for statement in statements:
        upper = statement.upper()
        assert not upper.startswith(("ALTER ", "DROP ", "DO ")), statement
        assert "NOT VALID" not in upper, statement
        if "IF NOT EXISTS" in upper:
            assert upper.startswith("CREATE EXTENSION IF NOT EXISTS "), statement


# ---------------------------------------------------------------------------
# The apply path
# ---------------------------------------------------------------------------
@pytest.mark.security
async def test_the_recorded_checksum_is_the_files_own(conn):
    cursor = await conn.execute("SELECT checksum FROM schema_baseline")
    assert await cursor.fetchall() == [(_CHECKSUM,)]


@pytest.mark.security
def test_an_empty_database_gets_the_schema_and_its_checksum(pg_container):
    database = _fresh_database(pg_container, "baseline_empty")

    exit_code, output = schema_apply.apply(pg_container, database)

    assert exit_code == 0, output
    assert schema_apply.psql(pg_container, database, "SELECT checksum FROM schema_baseline") == (
        0,
        f"{_CHECKSUM}\n",
    )


@pytest.mark.security
def test_a_matching_checksum_skips_the_schema(pg_container):
    database = _fresh_database(pg_container, "baseline_matching")
    assert schema_apply.apply(pg_container, database)[0] == 0

    exit_code, output = schema_apply.apply(pg_container, database)

    assert exit_code == 0, output
    assert "already applied" in output
    assert schema_apply.psql(pg_container, database, "SELECT count(*) FROM schema_baseline") == (0, "1\n")


@pytest.mark.security
def test_a_differing_checksum_stops_with_a_recreate_instruction(pg_container):
    database = _fresh_database(pg_container, "baseline_differing")
    assert schema_apply.apply(pg_container, database)[0] == 0
    changed = schema_apply.SCHEMA_SQL.read_bytes() + b"\nCREATE TABLE baseline_extra (id INT);\n"
    schema_apply.install(pg_container, {"schema_changed.sql": changed})

    exit_code, output = schema_apply.apply(pg_container, database, schema_name="schema_changed.sql")

    assert exit_code != 0
    assert "recreate the database" in output
    assert schema_apply.psql(pg_container, database, "SELECT to_regclass('baseline_extra')") == (0, "\n")
    assert schema_apply.psql(pg_container, database, "SELECT checksum FROM schema_baseline") == (
        0,
        f"{_CHECKSUM}\n",
    )


@pytest.mark.security
def test_a_database_holding_schema_objects_without_a_baseline_is_refused_atomically(pg_container):
    database = _fresh_database(pg_container, "baseline_nonempty")
    assert schema_apply.psql(pg_container, database, "CREATE TABLE source_asset (id INT)")[0] == 0

    exit_code, output = schema_apply.apply(pg_container, database)

    assert exit_code != 0
    assert "recreate the database" in output
    for leftover in ("schema_baseline", "fusion_chunk", "reindex_run"):
        assert schema_apply.psql(pg_container, database, f"SELECT to_regclass('{leftover}')") == (0, "\n")
