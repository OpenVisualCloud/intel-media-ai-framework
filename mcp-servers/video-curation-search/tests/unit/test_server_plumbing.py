# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The things around the tools: the connection pool, the probe route the deployment's readiness
check calls, and the records the read tools leave behind.

The probe reports whether Postgres is reachable and the schema fits the configured dimension, and
never raises: a failure is a 503 with a reason that names no host or user. The records are the
opposite: a search trace or read audit that cannot be written is raised, rolled back, so the tool
withholds a result nobody could later account for.
"""

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import Any, cast

import psycopg
import pytest
from fakes import FakeConnection
from psycopg.conninfo import conninfo_to_dict

from search import config, db, search_server, trace
from search.search_server import health_check


class _ProbeConnection:
    def __init__(self):
        self.statements = []

    async def execute(self, statement):
        self.statements.append(statement)


@pytest.fixture
def probe(monkeypatch):
    """The probe route with a fresh process-level dimension result and a stand-in for its own
    connection. `state["fail"]` makes the next connection attempt fail as an unreachable host does."""
    monkeypatch.setattr(search_server, "_dimension_check_done", False)
    monkeypatch.setattr(search_server, "_dimension_check_error", None)
    monkeypatch.setattr(search_server, "_probe_failure", None)
    monkeypatch.setattr(search_server, "_probe_failures", 0)
    state = {"fail": None, "connections": 0, "verify": None}

    @asynccontextmanager
    async def probe_connection():
        if state["fail"] is not None:
            raise state["fail"]  # pylint: disable=raising-bad-type
        state["connections"] += 1
        yield _ProbeConnection()

    async def verify(conn):
        if state["verify"] is not None:
            raise state["verify"]  # pylint: disable=raising-bad-type

    monkeypatch.setattr(search_server.db, "probe_connection", probe_connection)
    monkeypatch.setattr(search_server.db, "verify_embedding_dimension", verify)

    async def run():
        response = await health_check(cast(Any, None))
        return response.status_code, json.loads(bytes(response.body))

    state["run"] = run
    return state


async def test_the_probe_route_names_the_service_it_answers_for(probe):
    status, body = await probe["run"]()

    assert status == 200
    assert body == {"status": "healthy", "service": "Video Curation MCP Server"}


async def test_the_probe_route_fails_readiness_once_a_dimension_mismatch_is_confirmed(probe):
    probe["verify"] = search_server.db.EmbeddingDimensionMismatch(
        "fusion_chunk.embedding is declared vector(768) but config.EMBEDDING_DIM is 1024"
    )

    status, body = await probe["run"]()

    assert status == 503
    assert body["status"] == "unhealthy"
    assert "vector(768)" in body["reason"]


async def test_a_confirmed_dimension_mismatch_stays_unhealthy_without_reconnecting(probe):
    probe["verify"] = search_server.db.EmbeddingDimensionMismatch("declared vector(768)")
    await probe["run"]()
    probe["verify"] = None

    status, body = await probe["run"]()

    assert status == 503
    assert "vector(768)" in body["reason"]
    assert probe["connections"] == 1


async def test_the_dimension_is_checked_only_once_per_process(probe, monkeypatch):
    checks = []

    async def counting_verify(conn):
        checks.append(conn)

    monkeypatch.setattr(search_server.db, "verify_embedding_dimension", counting_verify)

    for _ in range(3):
        await probe["run"]()

    assert len(checks) == 1
    assert probe["connections"] == 3


@pytest.mark.security
@pytest.mark.parametrize(
    "failure",
    [OSError("connection refused"), psycopg.OperationalError("could not connect to server"), TimeoutError()],
)
async def test_an_unreachable_database_fails_readiness(probe, failure):
    probe["fail"] = failure

    status, body = await probe["run"]()

    assert status == 503
    assert body == {
        "status": "unhealthy",
        "service": "Video Curation MCP Server",
        "reason": "database unreachable",
    }
    assert search_server._dimension_check_done is False


@pytest.mark.security
async def test_the_unhealthy_reason_does_not_carry_connection_details(probe):
    probe["fail"] = psycopg.OperationalError(
        'connection to server at "10.0.0.7", port 5432 failed: password authentication failed for user "agentuser"'
    )

    _, body = await probe["run"]()

    assert "10.0.0.7" not in json.dumps(body)
    assert "agentuser" not in json.dumps(body)


async def test_readiness_returns_on_the_next_probe_once_the_database_is_back(probe):
    probe["fail"] = OSError("connection refused")
    assert (await probe["run"]())[0] == 503
    assert (await probe["run"]())[0] == 503

    probe["fail"] = None

    assert (await probe["run"]())[0] == 200
    assert search_server._dimension_check_done is True


@pytest.mark.security
async def test_a_database_that_never_answers_fails_within_the_probe_timeout(probe, monkeypatch):
    monkeypatch.setattr(search_server, "_PROBE_TIMEOUT_S", 0.05)

    @asynccontextmanager
    async def hanging_connection():
        await asyncio.sleep(10)
        yield _ProbeConnection()  # pragma: no cover

    monkeypatch.setattr(search_server.db, "probe_connection", hanging_connection)

    status, body = await asyncio.wait_for(probe["run"](), timeout=2)

    assert (status, body["reason"]) == (503, "database unreachable")


def _probe_logs(caplog) -> list[tuple[int, str, bool]]:
    return [
        (r.levelno, r.getMessage(), r.exc_info is not None) for r in caplog.records if r.name == "search.search_server"
    ]


async def test_the_first_failed_probe_logs_one_line_without_a_traceback(probe, caplog):
    caplog.set_level(logging.DEBUG, logger="search.search_server")
    probe["fail"] = psycopg.OperationalError("could not connect to server")

    await probe["run"]()

    assert _probe_logs(caplog) == [
        (
            logging.WARNING,
            "readiness probe could not reach the database: OperationalError: could not connect to server",
            False,
        )
    ]


async def test_a_probe_timeout_is_logged_with_the_wait_it_gave_up_after(probe, caplog):
    caplog.set_level(logging.WARNING, logger="search.search_server")
    probe["fail"] = TimeoutError()

    await probe["run"]()

    ((_, message, _),) = _probe_logs(caplog)
    assert message == (
        f"readiness probe could not reach the database: TimeoutError: no answer within "
        f"{search_server._PROBE_TIMEOUT_S} s"
    )


async def test_repeated_identical_failures_warn_once_and_keep_the_traceback_at_debug(probe, caplog):
    caplog.set_level(logging.DEBUG, logger="search.search_server")
    probe["fail"] = OSError("connection refused")

    for _ in range(3):
        await probe["run"]()

    logs = _probe_logs(caplog)
    assert [level for level, _, _ in logs] == [logging.WARNING, logging.DEBUG, logging.DEBUG]
    assert [traceback for _, _, traceback in logs] == [False, True, True]


async def test_a_failure_that_changes_is_warned_about_again(probe, caplog):
    caplog.set_level(logging.WARNING, logger="search.search_server")
    probe["fail"] = OSError("connection refused")
    await probe["run"]()
    await probe["run"]()

    probe["fail"] = psycopg.OperationalError("password authentication failed")
    await probe["run"]()

    assert [message for _, message, _ in _probe_logs(caplog)] == [
        "readiness probe could not reach the database: OSError: connection refused",
        "readiness probe could not reach the database: OperationalError: password authentication failed",
    ]


async def test_recovery_is_logged_once_and_the_next_outage_warns_again(probe, caplog):
    caplog.set_level(logging.WARNING, logger="search.search_server")
    probe["fail"] = OSError("connection refused")
    for _ in range(3):
        await probe["run"]()

    probe["fail"] = None
    await probe["run"]()
    await probe["run"]()
    probe["fail"] = OSError("connection refused")
    await probe["run"]()

    assert _probe_logs(caplog) == [
        (logging.WARNING, "readiness probe could not reach the database: OSError: connection refused", False),
        (logging.WARNING, "readiness probe reached the database again after 3 failed probes", False),
        (logging.WARNING, "readiness probe could not reach the database: OSError: connection refused", False),
    ]


async def test_a_healthy_probe_logs_nothing(probe, caplog):
    caplog.set_level(logging.DEBUG, logger="search.search_server")

    for _ in range(3):
        await probe["run"]()

    assert _probe_logs(caplog) == []


async def test_the_probe_does_not_wait_for_the_connection_pool(probe, monkeypatch):
    """A saturated pool is a busy server, not an unready one: the probe never checks one out."""

    @asynccontextmanager
    async def saturated_pool(timeout=None):
        raise AssertionError("the probe must not use the pool")
        yield  # pragma: no cover

    monkeypatch.setattr(search_server.db, "acquire", saturated_pool)

    status, _ = await probe["run"]()

    assert status == 200


def _log_search(connection, **overrides):
    fields = {
        "tenant": "default",
        "query_text": "a painting",
        "normalized_spec": {},
        "candidate_counts": {},
        "results": [],
        "models": {},
        "policy_decisions": {},
    }
    return trace.log_search(connection, **{**fields, **overrides})


def test_the_servers_pool_is_the_one_its_restart_tests_exercise_sized_from_config():
    """The integration tests prove how a SearchConnectionPool recovers from a database restart; this
    holds the server's own pool to that class and to its configured bounds."""
    # The exact class, not a subclass.
    assert type(db.pool) is db.SearchConnectionPool  # pylint: disable=unidiomatic-typecheck
    assert db.pool.conninfo == config.pg_dsn()
    assert (db.pool.min_size, db.pool.max_size) == (config.PG_POOL_MIN_SIZE, config.PG_POOL_MAX_SIZE)


@pytest.mark.security
def test_the_connection_string_quotes_every_value_so_none_can_inject_parameters(monkeypatch):
    """A password with spaces, quotes or backslashes stays one value instead of adding libpq parameters."""
    password = "a b' sslmode=disable \\ host=evil"
    monkeypatch.setattr(config, "PG_PASSWORD", password)
    monkeypatch.setattr(config, "PG_HOST", "db host")
    parsed = conninfo_to_dict(config.pg_dsn())
    assert parsed["password"] == password
    assert parsed["host"] == "db host"
    assert parsed["application_name"] == "video-curation-search"
    assert "sslmode" not in parsed


@pytest.mark.security
async def test_a_trace_row_records_the_query_and_returns_its_id():
    connection = FakeConnection((("trace_id",), [(42,)]))
    entry = {"content_id": "c", "chunk_id": "pts_0", "retrieval_score": 0.03, "rerank_score": 0.9}

    trace_id = await _log_search(
        connection,
        tenant="acme",
        normalized_spec={"mode": "hybrid", "content_id": None, "top_n": 10},
        candidate_counts={"pool_size": 30, "returned": 1},
        results=[entry],
        models={"embedding": {"model": "e"}, "reranker": {"model": "r"}},
        policy_decisions={"allowed_classifications": ["public"]},
    )

    assert trace_id == "42"
    assert connection.commits == 1
    assert len(connection.executed) == 1
    parameters = connection.params_of(0)
    assert parameters["tenant"] == "acme"
    assert parameters["exists_in_other_tenant"] is None
    # The JSON columns are serialised here rather than relying on psycopg's adaptation, so what lands
    # in the row is what a later reader parses back.
    assert json.loads(parameters["results"]) == [entry]
    assert json.loads(parameters["candidate_counts"]) == {"pool_size": 30, "returned": 1}
    assert json.loads(parameters["models"]) == {"embedding": {"model": "e"}, "reranker": {"model": "r"}}
    assert json.loads(parameters["policy_decisions"]) == {"allowed_classifications": ["public"]}


async def test_an_asset_search_that_found_nothing_records_whether_another_tenant_holds_it():
    """Asked about the content only, never the job: a search does not filter by job_id."""
    connection = FakeConnection((("exists",), [(True,)]), (("trace_id",), [(7,)]))

    await _log_search(connection, tenant="acme", job_id="job-1", missing_content_id="c")

    assert connection.params_of(0) == {"tenant": "acme", "source_id": "c", "job_id": None}
    assert connection.params_of(1)["exists_in_other_tenant"] is True
    assert connection.commits == 1


@pytest.mark.security
async def test_a_failed_trace_write_is_raised_and_rolled_back():
    """Fail-closed: the handler turns this into an error instead of results. Rolled back, so the
    connection returns to the pool usable."""
    connection = FakeConnection(fail_on_execute=RuntimeError("search_trace is not writable"))

    with pytest.raises(RuntimeError, match="not writable"):
        await _log_search(connection)

    assert (connection.rollbacks, connection.commits) == (1, 0)


@pytest.mark.security
async def test_the_trace_records_the_callers_job():
    connection = FakeConnection((("trace_id",), [(1,)]))

    await _log_search(connection, job_id="job-3")

    assert connection.params_of(0)["job_id"] == "job-3"


@pytest.mark.security
async def test_a_read_that_found_something_is_audited_without_asking_other_tenants():
    connection = FakeConnection((("audit_id",), [("a-1",)]))

    audit_id = await trace.log_read(
        connection,
        tool="retrieve_evidence",
        tenant="acme",
        job_id=None,
        source_id="s",
        request={"mode": "moment", "chunk_id": "k"},
        exposed=["k"],
        found=True,
        allowed_classifications=["public"],
        classification_filter_source="caller",
    )

    assert audit_id == "a-1"
    assert len(connection.executed) == 1
    parameters = connection.params_of(0)
    assert parameters["exists_in_other_tenant"] is None
    assert json.loads(parameters["exposed"]) == ["k"]
    assert json.loads(parameters["request"]) == {"mode": "moment", "chunk_id": "k"}
    # Left to the connection's own commit, so the audit and the read it describes land together.
    assert connection.commits == 0


@pytest.mark.security
async def test_a_read_that_found_nothing_records_whether_another_tenant_holds_it():
    connection = FakeConnection((("exists",), [(True,)]), (("audit_id",), [("a-2",)]))

    await trace.log_read(
        connection,
        tool="get_index_state",
        tenant="acme",
        job_id="job-1",
        source_id=None,
        request={"chunk_id": None},
        exposed=[],
        found=False,
    )

    assert connection.params_of(0) == {"tenant": "acme", "source_id": None, "job_id": "job-1"}
    assert connection.params_of(1)["exists_in_other_tenant"] is True


@pytest.mark.security
async def test_a_failed_audit_write_is_raised_without_committing():
    connection = FakeConnection(fail_on_execute=RuntimeError("read_audit is not writable"))

    with pytest.raises(RuntimeError, match="not writable"):
        await trace.log_read(
            connection,
            tool="retrieve_evidence",
            tenant="acme",
            job_id=None,
            source_id="s",
            request={},
            exposed=["k"],
            found=True,
        )

    assert connection.commits == 0


async def test_unserialisable_values_do_not_break_the_trace_write():
    """Scores arrive as whatever psycopg produced - Decimal among them - so the JSON dump is lenient
    rather than failing a search over a number's type."""
    connection = FakeConnection((("trace_id",), [(1,)]))

    await _log_search(connection, results=[{"chunk_id": "pts_0", "retrieval_score": Decimal("0.03")}])

    assert json.loads(connection.params_of(0)["results"]) == [{"chunk_id": "pts_0", "retrieval_score": "0.03"}]
