# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""reindex reports on work measured in embedding calls, so its numbers are the only way a caller knows
whether to call again. The report is checked for the values it forwards, not only for being present,
because a mapping that drops a field degrades silently into zeros.
"""

import pytest
from fakes import ConnectionLedger, FakeConnection, handler

from search import config, profiles, search_server

reindex_tool = handler(search_server.reindex)


@pytest.fixture
def served(monkeypatch):
    """Replace the re-embedding pass; record its arguments, and return whatever a test wants."""

    def install(*, report=None):
        ledger = ConnectionLedger()
        calls: list[dict] = []

        async def fake_queue_reindex(**kwargs):
            ledger.record("pass")
            calls.append({key: value for key, value in kwargs.items() if key != "profile"})
            assert kwargs["profile"] == profiles.default_embedding_profile()
            return report

        monkeypatch.setattr(search_server.db, "acquire", ledger.acquire(FakeConnection()))
        monkeypatch.setattr(search_server, "queue_reindex", fake_queue_reindex)
        return ledger, calls

    return install


def _report(**overrides) -> dict:
    report = {
        "run_id": 7,
        "job_id": "job-42",
        "status": "completed_with_errors",
        "total": 500,
        "processed": 496,
        "skipped": 2,
        "failed": 2,
    }
    return {**report, **overrides}


async def test_the_pass_is_published_as_the_run_the_job_and_this_calls_counts(served):
    served(report=_report())

    result = await reindex_tool(tenant="acme")

    report = result.chunks
    assert (report.run_id, report.job_id, report.status) == (7, "job-42", "completed_with_errors")
    assert (report.total, report.processed, report.skipped, report.failed) == (500, 496, 2, 2)


async def test_the_report_carries_no_observation_scope(served):
    served(report=_report())

    result = await reindex_tool()

    assert set(result.model_dump()) == {"chunks"}


async def test_a_run_left_running_is_the_signal_to_call_again(served):
    served(report=_report(status="running", total=500, processed=500, skipped=0, failed=0))

    result = await reindex_tool(limit=500)

    assert (result.chunks.status, result.chunks.total) == ("running", 500)


async def test_a_pass_that_returns_no_report_reports_zeros_rather_than_failing(served):
    """The tool owes the caller a well-formed report even when the pass has nothing to say, because a
    validation error here would look like a tool crash."""
    served(report=None)

    result = await reindex_tool()

    assert result.chunks.run_id is None and result.chunks.status is None
    assert (
        result.chunks.total,
        result.chunks.processed,
        result.chunks.skipped,
        result.chunks.failed,
    ) == (0, 0, 0, 0)


async def test_the_callers_job_id_is_passed_through_unchanged(served):
    _, calls = served(report=_report())

    await reindex_tool(tenant="acme", job_id="  Job/With Spaces  ", limit=50)

    assert calls == [{"tenant": "acme", "job_id": "  Job/With Spaces  ", "limit": 50}]


async def test_an_omitted_job_id_stays_null_and_is_never_generated(served):
    _, calls = served(report=_report(job_id=None))

    result = await reindex_tool()

    assert calls[0]["job_id"] is None
    assert result.chunks.job_id is None


async def test_naming_the_configured_model_explicitly_runs_the_same_pass(served):
    _, calls = served(report=_report())

    await reindex_tool(model=config.EMBEDDING_MODEL, tenant="acme", limit=50)

    assert calls == [{"tenant": "acme", "job_id": None, "limit": 50}]


async def test_an_omitted_tenant_is_the_deployments_default_tenant(served, monkeypatch):
    monkeypatch.setattr(config, "DEFAULT_TENANT", "single-tenant-demo")
    _, calls = served(report=_report())

    await reindex_tool()

    assert calls[0]["tenant"] == "single-tenant-demo"


async def test_a_target_model_other_than_the_configured_one_is_rejected_before_the_pass_runs(
    served,
    monkeypatch,
):
    """Embedding always calls the tenant's model, so accepting another name would store vectors
    under a namespace and lineage naming a model that never produced them."""
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
    ledger, calls = served(report=_report())

    with pytest.raises(ValueError, match="BAAI/bge-small-en-v1.5"):
        await reindex_tool(model="BAAI/bge-small-en-v1.5")

    assert calls == []
    assert ledger.checkouts == 1


async def test_the_tool_holds_no_connection_across_a_re_embedding_pass(served):
    """The pass is many short transactions - claim a group of rows, embed them with nothing checked
    out, write them - so there is nothing for a handler-level checkout to cover, and one held here
    would span every gateway call a whole run makes."""
    ledger, _ = served(report=_report())

    await reindex_tool()

    assert ledger.checkouts == 1
    assert ledger.held_during("pass") == 0
