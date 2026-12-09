# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""get_index_state is the gate in front of deriving anything with the media-processing tools, so what
it publishes has to be unambiguous and has to stay small: an asset of 600 moments answers essentially
one question, and answering it with 600 rows of bookkeeping buried the answer in the payload.

One summary per asset is the answer instead, plus the job's added-up indexing records when a job_id is
asked about. The counts are what make it unambiguous - "indexed" was a boolean that said true for an
asset whose moments were all stale, so searchable, pending and stale are reported separately and
searchable is the only one that means findable. These tests hold the tool to the aggregates the
queries return, check the column aliases those aggregates depend on, and check that every call is
audited before it reports.
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone

import pytest
from fakes import FakeConnection, fake_acquire, handler
from fastmcp.exceptions import ToolError

from search import config, contracts, search_server
from search import search as search_module
from search.contracts import MAX_INDEX_STATE_ASSETS
from search.trace import RecordNotWritten

index_state = handler(search_server.get_index_state)

CONTENT_ID = "c" * 64
OTHER_CONTENT_ID = "d" * 64

AGGREGATE_COLUMNS = (
    "content_id",
    "moment_count",
    "searchable",
    "pending",
    "stale",
    "vector_namespaces",
    "index_versions",
    "covered_from_ns",
    "covered_to_ns",
    "source_type_counts",
)

STARTED = datetime(2026, 10, 4, 9, 30, tzinfo=timezone.utc)


def _aggregate(content_id: str = CONTENT_ID, **overrides) -> dict:
    """One row as the counting query hands it up. An aggregate over zero rows still returns a row, so
    this shape is what an unindexed asset comes back as too, with zeros and null bounds."""
    return {
        "content_id": content_id,
        "moment_count": 0,
        "searchable": 0,
        "pending": 0,
        "stale": 0,
        "vector_namespaces": [],
        "index_versions": [],
        "covered_from_ns": None,
        "covered_to_ns": None,
        "source_type_counts": {},
    } | overrides


def _job(**overrides) -> dict:
    return {
        "calls": 0,
        "bundles": 0,
        "indexed": 0,
        "skipped": 0,
        "failed": 0,
        "reason_codes": {},
        "first_call_at": None,
        "last_update_at": None,
    } | overrides


@pytest.fixture
def served(monkeypatch):
    def install(rows, *, job=None, job_assets=(), truncated=False, audit_error=None, tenant_moments=0):
        connection = FakeConnection()
        calls: list[tuple] = []
        audits: list[dict] = []

        async def fake_index_state(conn, tenant, content_ids, chunk_id, *, vector_namespace):
            calls.append(("assets", tenant, list(content_ids), chunk_id))
            return [dict(row) for row in rows]

        async def fake_tenant_moment_count(conn, tenant):
            return tenant_moments

        async def fake_job_summary(conn, tenant, job_id):
            calls.append(("job", tenant, job_id))
            return dict(job or _job())

        async def fake_job_assets(conn, tenant, job_id, limit):
            calls.append(("job_assets", tenant, job_id, limit))
            return list(job_assets), truncated

        async def fake_log_read(conn, **kwargs):
            calls.append(("audit",))
            if audit_error is not None:
                raise audit_error
            audits.append(kwargs)

        monkeypatch.setattr(search_server.db, "acquire", fake_acquire(lambda: connection))
        monkeypatch.setattr(search_server, "_get_index_state", fake_index_state)
        monkeypatch.setattr(search_server, "job_summary", fake_job_summary)
        monkeypatch.setattr(search_server, "tenant_moment_count", fake_tenant_moment_count)
        monkeypatch.setattr(search_server, "job_assets", fake_job_assets)
        monkeypatch.setattr(search_server, "log_read", fake_log_read)
        return calls, audits

    return install


async def test_index_state_summarizes_an_asset_rather_than_listing_its_moments(served):
    served(
        [
            _aggregate(
                moment_count=42,
                searchable=40,
                pending=1,
                stale=1,
                vector_namespaces=[config.vector_namespace()],
                index_versions=[1],
                covered_from_ns=0,
                covered_to_ns=125_400_000_000,
                source_type_counts={"video_frame": 30, "transcript_segment": 12},
            )
        ]
    )

    state = await index_state(content_id=CONTENT_ID)

    assert state.tenant == config.DEFAULT_TENANT
    assert state.current_vector_namespace == config.vector_namespace()
    assert state.job is None
    assert state.assets_truncated is False
    (asset,) = state.assets
    assert (asset.content_id, asset.chunk_id) == (CONTENT_ID, None)
    assert asset.moment_count == 42
    assert asset.source_type_counts == {"video_frame": 30, "transcript_segment": 12}
    assert asset.coverage == "00:00:00.000-00:02:05.400"
    assert asset.vector_namespaces == [config.vector_namespace()]
    assert asset.index_versions == [1]


async def test_searchable_below_moment_count_is_how_an_indexed_asset_reports_being_unfindable(served):
    """An asset can be fully present here and still invisible to search, and a single boolean could
    not say that. Only a moment whose embedding is built is returned by either retrieval leg, so
    searchable is the count that answers "will search find this", while pending and stale say which
    way the rest of it is not ready."""
    served([_aggregate(moment_count=10, searchable=6, pending=3, stale=1)])

    (asset,) = (await index_state(content_id=CONTENT_ID)).assets

    assert (asset.moment_count, asset.searchable) == (10, 6)
    assert (asset.pending, asset.stale) == (3, 1)


async def test_a_stale_moment_is_not_counted_as_searchable(served):
    """A stale moment is queued for re-embedding. Whether its vector is a superseded model's, which
    search does not query, or the current one's after a reverted model change, it is not settled as
    findable, so counting it as searchable would report an asset as ready before reindex finishes."""
    served(
        [
            _aggregate(
                moment_count=5,
                searchable=0,
                stale=5,
                vector_namespaces=["BAAI/bge-base-en-v1.5@unpinned@768"],
            )
        ]
    )

    (asset,) = (await index_state(content_id=CONTENT_ID)).assets

    assert asset.searchable == 0 and asset.stale == 5
    assert asset.moment_count == 5


async def test_index_state_passes_the_asset_tenant_and_optional_moment_through(served):
    calls, _ = served([_aggregate()])

    await index_state(content_id=CONTENT_ID, tenant="acme", chunk_id="pts_0")

    assert calls == [("assets", "acme", [CONTENT_ID], "pts_0"), ("audit",)]


async def test_naming_a_moment_narrows_the_same_summary_to_that_one_moment(served):
    """The chunk_id path is the same shape, not a second one: a caller parses one result whether it
    asked about an asset or about one of its moments, and the echoed chunk_id says which it got."""
    served(
        [
            _aggregate(
                moment_count=1,
                searchable=1,
                vector_namespaces=[config.vector_namespace()],
                covered_from_ns=1_000_000_000,
                covered_to_ns=2_000_000_000,
                source_type_counts={"video_frame": 1},
            )
        ]
    )

    (asset,) = (await index_state(content_id=CONTENT_ID, chunk_id="pts_1000000000")).assets

    assert asset.chunk_id == "pts_1000000000"
    assert (asset.moment_count, asset.searchable) == (1, 1)
    assert asset.coverage == "00:00:01.000-00:00:02.000"


async def test_an_unindexed_asset_is_a_zero_count_not_an_error(served):
    """The same answer for a never-ingested asset, a wrong tenant, and an identifier that was
    constructed instead of copied - which is why the description tells a caller to search instead.
    moment_count zero says it once, where an empty list left the caller to infer it."""
    served([_aggregate()])

    (asset,) = (await index_state(content_id=CONTENT_ID)).assets

    assert asset.moment_count == 0
    assert (asset.covered_from_ns, asset.covered_to_ns, asset.coverage) == (None, None, None)
    assert asset.vector_namespaces == [] and asset.source_type_counts == {}


async def test_the_state_summary_publishes_nothing_beyond_what_it_describes(served):
    """The summary is a closed allow-list: the internal primary key and the embedding bookkeeping
    columns the aggregate reads are not fields a caller can act on."""
    served([_aggregate(moment_count=1, searchable=1)])

    state = await index_state(content_id=CONTENT_ID)

    published = state.model_dump()
    assert set(published) == {
        "tenant",
        "current_vector_namespace",
        "embedding_model",
        "tenant_moment_count",
        "job",
        "assets",
        "assets_truncated",
    }
    assert set(published["assets"][0]) == set(contracts.AssetIndexState.model_fields)


# ---------------------------------------------------------------------------
# Asking by job
# ---------------------------------------------------------------------------


async def test_a_job_alone_reports_its_records_and_every_asset_it_wrote(served):
    calls, _ = served(
        [_aggregate(CONTENT_ID, moment_count=3), _aggregate(OTHER_CONTENT_ID, moment_count=1)],
        job=_job(
            calls=2,
            bundles=5,
            indexed=4,
            skipped=1,
            reason_codes={"no_text": 1},
            first_call_at=STARTED,
            last_update_at=STARTED,
        ),
        job_assets=[CONTENT_ID, OTHER_CONTENT_ID],
    )

    state = await index_state(job_id="job-1", tenant="acme")

    assert state.job is not None
    assert state.job.model_dump() == {
        "job_id": "job-1",
        "calls": 2,
        "bundles": 5,
        "indexed": 4,
        "skipped": 1,
        "failed": 0,
        "reason_codes": {"no_text": 1},
        "first_call_at": STARTED.isoformat(),
        "last_update_at": STARTED.isoformat(),
    }
    assert [asset.content_id for asset in state.assets] == [CONTENT_ID, OTHER_CONTENT_ID]
    assert calls[:3] == [
        ("job", "acme", "job-1"),
        ("job_assets", "acme", "job-1", MAX_INDEX_STATE_ASSETS),
        ("assets", "acme", [CONTENT_ID, OTHER_CONTENT_ID], None),
    ]


@pytest.mark.security
async def test_a_job_that_wrote_more_assets_than_the_bound_says_its_list_was_cut(served):
    served([_aggregate()], job=_job(calls=1), job_assets=[CONTENT_ID], truncated=True)

    state = await index_state(job_id="job-1")

    assert state.assets_truncated is True


async def test_a_job_and_an_asset_together_report_the_whole_asset_and_the_job(served):
    """The asset's summary is about whether search can see it, which does not depend on which job
    wrote which moment, so naming a job beside it does not narrow it."""
    calls, _ = served([_aggregate(moment_count=7)], job=_job(calls=1))

    state = await index_state(content_id=CONTENT_ID, job_id="job-1")

    assert state.job is not None
    assert state.job.calls == 1
    assert [asset.moment_count for asset in state.assets] == [7]
    assert ("job_assets", config.DEFAULT_TENANT, "job-1", MAX_INDEX_STATE_ASSETS) not in calls


async def test_an_unknown_job_is_zero_calls_not_an_error(served):
    served([], job=_job())

    state = await index_state(job_id="job-never-ran")

    assert state.job is not None
    assert state.job.calls == 0
    assert state.job.first_call_at is None
    assert state.assets == []


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [({"job_id": "job-1", "chunk_id": "pts_0"}, "needs a content_id")],
)
async def test_an_address_that_cannot_mean_anything_is_rejected_before_connecting(
    monkeypatch,
    arguments,
    expected,
):
    @asynccontextmanager
    async def must_not_connect(timeout=None):
        raise AssertionError("a rejected argument combination opened a connection")
        yield  # pragma: no cover - required so this is a generator function

    monkeypatch.setattr(search_server.db, "acquire", must_not_connect)

    with pytest.raises(ToolError, match=expected):
        await index_state(**arguments)


async def test_neither_asset_nor_job_reports_the_tenant_as_a_whole(served):
    """What a pipeline checks before choosing an embedding model: which model the tenant is on and
    whether its index is empty."""
    calls, audits = served([], tenant_moments=7)

    state = await index_state(tenant="acme")

    assert (state.job, state.assets, state.assets_truncated) == (None, [], False)
    assert state.embedding_model == config.EMBEDDING_MODEL
    assert state.current_vector_namespace == config.vector_namespace()
    assert state.tenant_moment_count == 7
    assert calls == [("assets", "acme", [], None), ("audit",)]
    assert audits[0]["found"] is True


async def test_an_empty_tenant_reports_zero_moments(served):
    _, audits = served([], tenant_moments=0)

    state = await index_state()

    assert state.tenant_moment_count == 0
    assert audits[0]["found"] is False


async def test_the_tenant_moment_count_reads_the_whole_tenant():
    connection = FakeConnection((("moments",), [(12,)]))

    assert await search_module.tenant_moment_count(connection, "acme") == 12
    assert "WHERE tenant = %(tenant)s" in connection.executed[0][0]
    assert connection.params_of(0) == {"tenant": "acme"}


# ---------------------------------------------------------------------------
# The audit
# ---------------------------------------------------------------------------


@pytest.mark.security
async def test_every_call_is_audited_with_the_assets_it_reported_moments_for(served):
    _, audits = served(
        [_aggregate(CONTENT_ID, moment_count=2), _aggregate(OTHER_CONTENT_ID)],
        job=_job(calls=1),
        job_assets=[CONTENT_ID, OTHER_CONTENT_ID],
    )

    await index_state(job_id="job-1", tenant="acme")

    assert audits == [
        {
            "tool": "get_index_state",
            "tenant": "acme",
            "job_id": "job-1",
            "source_id": None,
            "request": {"chunk_id": None},
            "exposed": [CONTENT_ID],
            "found": True,
        }
    ]


@pytest.mark.security
@pytest.mark.parametrize(
    ("arguments", "job", "found"),
    [
        ({"content_id": CONTENT_ID}, None, False),
        ({"job_id": "job-1"}, _job(), False),
        ({"job_id": "job-1"}, _job(calls=1), True),
    ],
)
async def test_a_call_that_found_nothing_is_audited_as_such(served, arguments, job, found):
    """A job whose calls indexed nothing still found the job; only nothing at all counts as not found,
    which is what has the audit check for the content under another tenant."""
    _, audits = served([_aggregate()] if "content_id" in arguments else [], job=job)

    await index_state(**arguments)

    (audit,) = audits
    assert (audit["exposed"], audit["found"]) == ([], found)


@pytest.mark.security
async def test_a_report_whose_audit_cannot_be_written_is_withheld(served):
    served([_aggregate(moment_count=1)], audit_error=OSError("connection lost"))

    with pytest.raises(RecordNotWritten, match="get_index_state could not record its audit"):
        await index_state(content_id=CONTENT_ID)


# ---------------------------------------------------------------------------
# search.py: the queries behind the summary
# ---------------------------------------------------------------------------


async def test_the_assets_are_counted_in_one_query_rather_than_one_row_per_moment():
    """The aggregate runs in Postgres, not here: pulling 600 rows back to count them would put the
    whole payload on the wire to answer a question about its size. The column aliases are what the
    summary is built from, so this also pins the mapping onto them rather than onto column order."""
    connection = FakeConnection(
        (
            AGGREGATE_COLUMNS,
            [
                (CONTENT_ID, 42, 40, 1, 1, [config.vector_namespace()], [1], 0, 125_400_000_000, {"video_frame": 42}),
            ],
        )
    )

    rows = await search_module.get_index_state(
        connection,
        "default",
        [CONTENT_ID],
        "pts_0",
        vector_namespace=config.vector_namespace(),
    )

    assert rows == [
        {
            "content_id": CONTENT_ID,
            "moment_count": 42,
            "searchable": 40,
            "pending": 1,
            "stale": 1,
            "vector_namespaces": [config.vector_namespace()],
            "index_versions": [1],
            "covered_from_ns": 0,
            "covered_to_ns": 125_400_000_000,
            "source_type_counts": {"video_frame": 42},
        }
    ]
    assert len(connection.executed) == 1
    assert connection.params_of(0) == {
        "content_ids": [CONTENT_ID],
        "tenant": "default",
        "chunk_id": "pts_0",
        "vector_namespace": config.vector_namespace(),
    }


async def test_no_assets_to_report_costs_no_query():
    connection = FakeConnection()

    assert (
        await search_module.get_index_state(
            connection,
            "default",
            [],
            vector_namespace=config.vector_namespace(),
        )
        == []
    )
    assert not connection.executed


async def test_a_jobs_assets_are_asked_for_one_past_the_bound():
    connection = FakeConnection((("source_id",), [(CONTENT_ID,), (OTHER_CONTENT_ID,)]))

    content_ids, truncated = await search_module.job_assets(connection, "acme", "job-1", 1)

    assert (content_ids, truncated) == ([CONTENT_ID], True)
    assert connection.params_of(0) == {"tenant": "acme", "job_id": "job-1", "limit": 2}
