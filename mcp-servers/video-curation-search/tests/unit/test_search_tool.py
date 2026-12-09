# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The search tool's own job, separate from retrieval and reranking (test_ranking.py covers those):
sequence the query's four phases, project storage rows into the advertised wire shape, record the
query in the trace, and stay inside its budget.

The trace assertions matter more than they look, in three ways. Every returned moment gets one trace
entry whether or not it was reranked, so an entry with a null rerank_score is the recorded trace of a
query the reranker was down for. The per-leg retrieval scores never reach a caller, so the trace is the
only record of them: it has to be written from the retrieved rows, before the projection drops those
numbers. And the trace fails closed: a search whose trace cannot be written returns an error, not
results.

Which phase holds a pooled connection is asserted here too. It is not a style question: a connection
held across a call to the model gateway is a connection concurrent queries cannot have, and this
handler is the only place the ordering that avoids that is expressed.
"""

import asyncio
from contextlib import asynccontextmanager
from decimal import Decimal

import pytest
import vectors
from fakes import ConnectionLedger, FakeConnection, handler, time_span
from fastmcp.exceptions import ToolError
from psycopg_pool import PoolTimeout

from search import search_server
from search.contracts import RankedChunk
from search.trace import RecordNotWritten

# The search tool's handler, bound once and named as the module constant it is.
# pylint: disable-next=invalid-name
SEARCH = handler(search_server.search)

CONTENT_ID = "a" * 64

QUERY_VECTOR = vectors.constant()


def _retrieved(
    chunk_id: str,
    *,
    rerank_score: float | None = 0.9,
    dense_score: float | None = 0.71,
    sparse_score: float | None = None,
) -> dict:
    """One row as search.py hands it up: a psycopg range, a Decimal score straight out of Postgres,
    the per-leg scores the fusion left on it, and the storage-side field names."""
    row = {
        "content_id": CONTENT_ID,
        "chunk_id": chunk_id,
        "source_range": time_span(1_000_000_000, 2_000_000_000),
        "fused_caption": "A framed painting hangs on the wall.",
        "source_type": "video_frame",
        "classification": "public",
        "embed_status": "embedded",
        "score": Decimal("0.0325"),
        "dense_score": dense_score,
        "sparse_score": sparse_score,
    }
    if rerank_score is not None:
        row["rerank_score"] = rerank_score
    return row


@pytest.fixture
def served(monkeypatch):
    """Stub the query's four phases and record what each was given.

    Both gateway calls and both retrieval halves are replaced, so what remains under test is the
    handler itself: the order it runs them in, which of them hold a connection, what it projects, and
    what it records. `trace` is what the two halves would have populated - the caller supplies it
    rather than the stubs inventing one, since the trace's contents are exactly what the tool has to
    read back out.
    """

    def install(
        chunks: list[dict],
        *,
        trace: dict | None = None,
        retrieval_error: Exception | None = None,
        ranking_error: Exception | None = None,
    ):
        ledger = ConnectionLedger()
        traces: list[dict] = []
        calls: list[dict] = []

        async def fake_generate_embedding(text, profile, is_query=False):
            ledger.record("embedding")
            return QUERY_VECTOR

        async def fake_retrieve_candidates(conn, query_trace, **kwargs):
            ledger.record("retrieval")
            calls.append(kwargs)
            query_trace.update(trace or {})
            if retrieval_error is not None:
                raise retrieval_error
            return list(chunks)

        async def fake_rank_candidates(query_text, candidates, top_n, trace, reranker=None):
            ledger.record("ranking")
            if ranking_error is not None:
                raise ranking_error
            return candidates[:top_n]

        async def fake_log_search(conn, **kwargs):
            ledger.record("trace_write")
            traces.append(kwargs)

        monkeypatch.setattr(search_server.db, "acquire", ledger.acquire(FakeConnection()))
        monkeypatch.setattr(search_server, "generate_embedding", fake_generate_embedding)
        monkeypatch.setattr(search_server, "retrieve_candidates", fake_retrieve_candidates)
        monkeypatch.setattr(search_server, "rank_candidates", fake_rank_candidates)
        monkeypatch.setattr(search_server, "log_search", fake_log_search)
        return ledger, calls, traces

    return install


async def test_search_returns_reranked_moments_in_the_advertised_shape(served):
    served([_retrieved("pts_1000000000")], trace={"reranker_model": "BAAI/bge-reranker-base"})

    result = await SEARCH(query="a painting on a wall")

    # reranker_model is reported once per response, not per chunk.
    assert result.reranker_model == "BAAI/bge-reranker-base"
    (chunk,) = result.chunks
    # The range column becomes two plain integers plus the timecode a caller would otherwise format.
    assert (chunk.start_ns, chunk.end_ns) == (1_000_000_000, 2_000_000_000)
    assert chunk.timecode == "00:00:01.000-00:00:02.000"
    assert chunk.rerank_score == 0.9
    assert chunk.retrieval_score == 0.0325
    assert chunk.matched_by == "semantic"
    assert chunk.modality == "visual"
    assert chunk.fused_caption == "A framed painting hangs on the wall."


async def test_only_the_score_retrieval_ordered_by_reaches_the_caller(served):
    """The pool's own order is reported as retrieval_score beside rerank_score. The two per-leg scores
    stay behind: they are incomparable between legs and neither is the order of anything returned -
    and extra="forbid" is what keeps a new storage column from arriving beside them."""
    served([_retrieved("pts_1000000000")])

    result = await SEARCH(query="a painting on a wall")

    (chunk,) = result.chunks
    published = chunk.model_dump()
    assert not {"score", "dense_score", "sparse_score", "embed_status", "classification"} & set(published)
    assert set(published) == {
        "content_id",
        "chunk_id",
        "timecode",
        "start_ns",
        "end_ns",
        "fused_caption",
        "source_type",
        "modality",
        "matched_by",
        "access_policy",
        "retrieval_score",
        "rerank_score",
        "duplicate_count",
    }

    with pytest.raises(ValueError, match="dense_score"):
        RankedChunk.model_validate(
            {
                **published,
                "dense_score": 0.71,
            }
        )


@pytest.mark.parametrize(
    ("dense_score", "sparse_score", "expected"),
    [
        (0.71, 0.42, "both"),
        (0.71, None, "semantic"),
        (None, 0.42, "keyword"),
        (None, None, "semantic"),
    ],
)
async def test_matched_by_names_the_leg_that_found_each_moment(served, dense_score, sparse_score, expected):
    """Which leg matched replaces the three floats. A moment both legs found is the strongest signal
    it is genuinely on topic; a keyword-only hit is the shape a wrong-sense word match takes. Neither
    score set is the dense-only strategy, which never runs the keyword leg at all."""
    served([_retrieved("pts_1000000000", dense_score=dense_score, sparse_score=sparse_score)])

    result = await SEARCH(query="a painting on a wall")

    (chunk,) = result.chunks
    assert chunk.matched_by == expected


async def test_the_matching_leg_is_reported_under_the_dense_strategy_too(served):
    """retrieval_score is cosine similarity under dense and a fused rank score under hybrid, so the
    leg that found a moment is what tells a caller which of the two the number beside it is."""
    served(
        [
            _retrieved("pts_1000000000", sparse_score=None),
            _retrieved("pts_2000000000", sparse_score=None),
        ]
    )

    result = await SEARCH(query="a painting on a wall", strategy="dense")

    assert [chunk.model_dump()["matched_by"] for chunk in result.chunks] == ["semantic", "semantic"]


@pytest.mark.parametrize(
    ("allowed_classifications", "admitted_by"),
    [(None, "default"), (["public"], "caller")],
)
async def test_each_moment_says_which_filter_admitted_it(
    served,
    monkeypatch,
    allowed_classifications,
    admitted_by,
):
    monkeypatch.setattr(search_server.config, "DEFAULT_TENANT", "acme")
    served([_retrieved("pts_1000000000")])

    result = await SEARCH(query="a painting", allowed_classifications=allowed_classifications)

    (chunk,) = result.chunks
    assert chunk.access_policy.model_dump() == {
        "tenant": "acme",
        "classification": "public",
        "admitted_by": admitted_by,
    }


async def test_a_transcript_segment_is_a_speech_moment(served):
    row = _retrieved("segment_0")
    row["source_type"] = "transcript_segment"
    served([row])

    result = await SEARCH(query="the discount code")

    assert result.chunks[0].modality == "speech"


async def test_the_matching_leg_is_still_reported_under_the_hybrid_strategy(served):
    """Hybrid runs both legs, so which one matched varies between moments and is worth the bytes."""
    served([_retrieved("pts_1000000000", sparse_score=0.42)])

    result = await SEARCH(query="a painting on a wall", strategy="hybrid")

    (chunk,) = result.chunks
    assert chunk.model_dump()["matched_by"] == "both"


async def test_a_moments_unset_fields_are_omitted_rather_than_sent_as_nulls(served):
    """A moment with no recorded span carries no key saying so. A null there is not an answer to
    anything, and a list of them is something a reading model has to explain."""
    row = _retrieved("pts_1000000000")
    row["source_range"] = None
    served([row])

    result = await SEARCH(query="a painting on a wall")

    (chunk,) = result.chunks
    published = chunk.model_dump()
    assert not {"timecode", "start_ns", "end_ns"} & set(published)
    assert published["fused_caption"] == "A framed painting hangs on the wall."


async def test_an_unreranked_moment_still_says_so_with_an_explicit_null(served):
    """The one null a chunk keeps. Omitting rerank_score would make "the reranker was down, this is
    retrieval order" indistinguishable from a field the reader simply did not look for, and the whole
    point of publishing it is that a caller must not describe these results as reranked."""
    served([_retrieved("pts_1000000000", rerank_score=None)], trace={"reranker_model": None})

    result = await SEARCH(query="a painting on a wall")

    (chunk,) = result.chunks
    published = chunk.model_dump()
    assert "rerank_score" in published
    assert published["rerank_score"] is None
    assert '"rerank_score":null' in chunk.model_dump_json()


async def test_search_rejects_from_ns_without_to_ns(served):
    served([])

    with pytest.raises(ToolError, match="from_ns and to_ns"):
        await SEARCH(query="a painting", from_ns=1_000_000_000)


async def test_search_rejects_to_ns_without_from_ns(served):
    served([])

    with pytest.raises(ToolError, match="from_ns and to_ns"):
        await SEARCH(query="a painting", to_ns=2_000_000_000)


async def test_search_forwards_a_time_window_and_source_type_to_retrieval(served):
    _, calls, _ = served([])

    await SEARCH(
        query="a painting",
        from_ns=1_000_000_000,
        to_ns=2_000_000_000,
        source_type="video_event",
    )

    (call,) = calls
    assert (call["from_ns"], call["to_ns"], call["source_type"]) == (
        1_000_000_000,
        2_000_000_000,
        "video_event",
    )


async def test_search_forwards_every_argument_to_retrieval(served):
    _, calls, _ = served([])

    await SEARCH(
        query="the discount code",
        tenant="acme",
        top_n=3,
        content_id=CONTENT_ID,
        strategy="dense",
        allowed_classifications=["public"],
    )

    # top_n is not among them: it decides how wide a pool to retrieve and how far to cut the ranked
    # list, both of which the trace carries, so retrieval is asked for the pool rather than top_n.
    assert calls == [
        {
            "tenant": "acme",
            "query_text": "the discount code",
            "embedding": QUERY_VECTOR,
            "strategy": "dense",
            "content_id": CONTENT_ID,
            "allowed_classifications": ["public"],
            "from_ns": None,
            "to_ns": None,
            "source_type": None,
            "vector_namespace": search_server.config.vector_namespace(),
        }
    ]


@pytest.mark.security
async def test_an_omitted_filter_searches_the_deployment_default(served, monkeypatch):
    monkeypatch.setattr(search_server.config, "DEFAULT_ALLOWED_CLASSIFICATIONS", ("public", "internal"))
    _, calls, traces = served([])

    await SEARCH(query="the discount code")

    assert calls[0]["allowed_classifications"] == ["public", "internal"]
    assert traces[0]["policy_decisions"]["allowed_classifications"] == ["public", "internal"]
    assert traces[0]["policy_decisions"]["admitted_by"] == "default"


@pytest.mark.security
async def test_search_records_one_trace_entry_per_returned_moment(served):
    chunks = [_retrieved("pts_1000000000", rerank_score=0.9), _retrieved("segment_0", rerank_score=0.4)]
    chunks[1]["classification"] = "internal"
    chunks[1]["duplicate_count"] = 3
    _, _, traces = served(chunks)

    await SEARCH(
        query="a painting",
        tenant="acme",
        top_n=2,
        allowed_classifications=["public", "internal"],
    )

    (trace,) = traces
    assert trace["tenant"] == "acme"
    assert trace["job_id"] is None
    assert trace["query_text"] == "a painting"
    assert trace["results"] == [
        {
            "content_id": CONTENT_ID,
            "chunk_id": "pts_1000000000",
            "retrieval_score": 0.0325,
            "dense_score": 0.71,
            "sparse_score": None,
            "rerank_score": 0.9,
            "classification": "public",
            "duplicate_count": 1,
        },
        {
            "content_id": CONTENT_ID,
            "chunk_id": "segment_0",
            "retrieval_score": 0.0325,
            "dense_score": 0.71,
            "sparse_score": None,
            "rerank_score": 0.4,
            "classification": "internal",
            "duplicate_count": 3,
        },
    ]


async def test_the_normalized_spec_holds_only_what_the_caller_asked_for(served):
    _, _, traces = served([], trace={"dense_leg_count": 12, "effective_ef_search": 150})

    await SEARCH(
        query="a painting",
        top_n=2,
        content_id=CONTENT_ID,
        strategy="dense",
        from_ns=1_000_000_000,
        to_ns=2_000_000_000,
        source_type="video_frame",
    )

    assert traces[0]["normalized_spec"] == {
        "mode": "dense",
        "content_id": CONTENT_ID,
        "top_n": 2,
        "from_ns": 1_000_000_000,
        "to_ns": 2_000_000_000,
        "source_type": "video_frame",
        "model_id": None,
    }


@pytest.mark.security
async def test_the_policy_decision_is_the_one_every_result_carries(served):
    _, _, traces = served([_retrieved("pts_1000000000")], trace={"reranker_outcome": "answered"})

    result = await SEARCH(query="a painting", tenant="acme", allowed_classifications=["public"])

    (chunk,) = result.chunks
    policy = traces[0]["policy_decisions"]
    assert policy == {
        "tenant": "acme",
        "allowed_classifications": ["public"],
        "admitted_by": "caller",
        "reranker_outcome": "answered",
    }
    assert chunk.access_policy.tenant == policy["tenant"]
    assert chunk.access_policy.admitted_by == policy["admitted_by"]
    assert traces[0]["results"][0]["classification"] == chunk.access_policy.classification


async def test_the_callers_job_is_recorded_on_the_trace(served):
    _, _, traces = served([])

    await SEARCH(query="a painting", job_id="job-42")

    assert traces[0]["job_id"] == "job-42"


async def test_the_trace_still_records_the_per_leg_scores_the_caller_never_sees(served):
    """The per-leg scores left the advertised result but not the recorded query: they are what makes a
    "why did this rank there" question answerable weeks later. The trace is therefore written from the
    retrieved rows, before the projection drops those numbers - swap the two and the trace records
    nulls and silently misreports every query."""
    _, _, traces = served([_retrieved("pts_1000000000", dense_score=0.71, sparse_score=0.42)])

    result = await SEARCH(query="a painting")

    (chunk,) = result.chunks
    assert "dense_score" not in chunk.model_dump()
    (entry,) = traces[0]["results"]
    assert (entry["retrieval_score"], entry["dense_score"], entry["sparse_score"]) == (
        0.0325,
        0.71,
        0.42,
    )


async def test_the_searches_own_candidate_counts_reach_the_logged_row(served):
    """search() computes the pool it asked for, what each leg returned, what fusion and collapsing
    left, and the effective ef_search for its own diagnostics, not for the advertised result - the
    tool has to read that back out and fold it into what search_trace records."""
    chunks = [_retrieved("pts_1000000000")]
    _, _, traces = served(
        chunks,
        trace={
            "pool_size": 30,
            "per_leg_requested": 150,
            "dense_leg_count": 12,
            "sparse_leg_count": 4,
            "fused_count": 14,
            "after_collapse": 9,
            "effective_ef_search": 150,
        },
    )

    await SEARCH(query="a painting")

    assert traces[0]["candidate_counts"] == {
        "pool_size": 30,
        "per_leg_requested": 150,
        "dense": 12,
        "sparse": 4,
        "fused": 14,
        "after_collapse": 9,
        "returned": 1,
        "effective_ef_search": 150,
    }


async def test_a_count_no_phase_reported_is_recorded_as_null(served):
    """pool_size is decided before retrieval runs, so it is recorded even for a query whose legs
    reported nothing back; what no phase reported stays null rather than reading as zero."""
    _, _, traces = served([])

    await SEARCH(query="a painting", strategy="dense")

    assert traces[0]["candidate_counts"] == {
        "pool_size": 30,
        "per_leg_requested": None,
        "dense": None,
        "sparse": None,
        "fused": None,
        "after_collapse": None,
        "returned": 0,
        "effective_ef_search": None,
    }


@pytest.mark.parametrize("outcome", ["answered", "degraded", "malformed"])
async def test_the_trace_names_the_models_behind_the_query_whatever_the_reranker_did(
    served,
    monkeypatch,
    outcome,
):
    """The result names a reranker only when it scored the pool; the trace always names the one the
    query was sent to, because a degraded query is exactly the one someone asks about later."""
    monkeypatch.setattr(search_server.config, "EMBEDDING_MODEL_REVISION", "rev-e")
    monkeypatch.setattr(search_server.config, "RERANK_MODEL_REVISION", "rev-r")
    _, _, traces = served([], trace={"reranker_outcome": outcome})

    await SEARCH(query="a painting")

    assert traces[0]["models"] == {
        "embedding": {
            "model": search_server.config.EMBEDDING_MODEL,
            "revision": "rev-e",
            "vector_namespace": search_server.config.vector_namespace(),
        },
        "reranker": {"model": search_server.config.RERANK_MODEL, "revision": "rev-r"},
    }
    assert traces[0]["policy_decisions"]["reranker_outcome"] == outcome


async def test_an_unpinned_model_revision_is_recorded_as_null(served, monkeypatch):
    monkeypatch.setattr(search_server.config, "EMBEDDING_MODEL_REVISION", "")
    monkeypatch.setattr(search_server.config, "RERANK_MODEL_REVISION", "")
    _, _, traces = served([])

    await SEARCH(query="a painting")

    assert traces[0]["models"]["embedding"]["revision"] is None
    assert traces[0]["models"]["reranker"]["revision"] is None


async def test_a_query_the_reranker_was_down_for_is_recorded_as_unreranked(served):
    """rerank.py passes candidates through with no rerank_score when the reranker is unreachable. The
    tool must publish and record that as null rather than dropping the field, because the advertised
    contract tells a caller a null rerank_score means "these were not reranked"."""
    unreranked = _retrieved("pts_1000000000", rerank_score=None)
    _, _, traces = served([unreranked])

    result = await SEARCH(query="a painting")

    (chunk,) = result.chunks
    assert chunk.rerank_score is None
    assert chunk.retrieval_score == 0.0325
    assert result.reranker_model is None
    assert traces[0]["results"][0]["rerank_score"] is None


@pytest.mark.security
async def test_an_empty_result_is_not_an_error_and_is_still_traced(served):
    _, _, traces = served([])

    result = await SEARCH(query="nothing matches this")

    assert result.chunks == []
    assert traces[0]["results"] == []
    assert traces[0]["candidate_counts"]["returned"] == 0


async def test_an_asset_search_that_found_nothing_asks_the_trace_to_look_elsewhere(served):
    """Only a search narrowed to one asset that came back empty can be a cross-tenant attempt worth
    recording; any other search names no content to look for."""
    _, _, traces = served([])

    await SEARCH(query="a painting", content_id=CONTENT_ID)
    await SEARCH(query="a painting")

    assert [trace["missing_content_id"] for trace in traces] == [CONTENT_ID, None]


async def test_an_asset_search_that_found_something_does_not_look_elsewhere(served):
    _, _, traces = served([_retrieved("pts_1000000000")])

    await SEARCH(query="a painting", content_id=CONTENT_ID)

    assert traces[0]["missing_content_id"] is None


async def test_search_closes_its_connection_when_retrieval_fails(served):
    """An unreachable embedding service is the one thing search raises on, and a raised search must
    not leak the connection it opened."""
    ledger, _, traces = served([], retrieval_error=RuntimeError("gateway down"))

    with pytest.raises(RuntimeError, match="gateway down"):
        await SEARCH(query="a painting")

    assert traces == []
    assert ledger.open == 0


# ---------------------------------------------------------------------------
# Connection lifetime. A pooled connection held across a gateway call is a connection every
# concurrent query waits behind, and holding one while asking the pool for a second is what turns a
# saturated pool into a stall no request can escape: at PG_POOL_MAX_SIZE concurrent searches, every
# one of them holds its outer connection and waits for an inner one that cannot arrive. The ordering
# in the handler is the only thing preventing both, so it is asserted rather than read for.
# ---------------------------------------------------------------------------


async def test_neither_gateway_call_runs_with_a_connection_checked_out(served):
    """The embedding and the rerank are the two slowest steps of a query and the two that reach
    outside this process. Both run between checkouts, so a slow gateway costs latency on its own
    query alone rather than occupying capacity the rest of the pool needs."""
    ledger, _, _ = served([_retrieved("pts_1000000000")])

    await SEARCH(query="a painting")

    assert ledger.held_during("embedding") == 0
    assert ledger.held_during("ranking") == 0


async def test_a_search_checks_out_one_connection_at_a_time_and_never_nests(served):
    """Three checkouts, sequential: one for the tenant's embedding profile the query is embedded
    with, one for retrieval's SQL, one for the trace write that can only happen after ranking. Never
    two at once - a query that needs a second connection while holding its first halves how many
    queries the pool can serve and deadlocks it at capacity."""
    ledger, _, _ = served([_retrieved("pts_1000000000")])

    await SEARCH(query="a painting")

    assert ledger.checkouts == 3
    assert ledger.max_open == 1
    assert [phase for phase, _ in ledger.phases] == [
        "embedding",
        "retrieval",
        "ranking",
        "trace_write",
    ]
    assert ledger.held_during("retrieval") == 1
    assert ledger.held_during("trace_write") == 1


# ---------------------------------------------------------------------------
# The per-tool budget: the backstop behind the timeout on each dependency a request waits on.
# ---------------------------------------------------------------------------


@pytest.mark.security
async def test_a_search_that_outlives_its_budget_fails_with_the_bound_it_exceeded(served, monkeypatch):
    """Without this a request has no bound at all: every wait belongs to some dependency, and one
    that escapes its own timeout holds the request open indefinitely. The error names the budget so
    the caller can act on it instead of guessing whether to retry."""

    async def never_finishes(conn, query_trace, **kwargs):
        await asyncio.sleep(10)

    served([])
    monkeypatch.setattr(search_server.config, "SEARCH_BUDGET_S", 0.05)
    monkeypatch.setattr(search_server, "retrieve_candidates", never_finishes)

    with pytest.raises(ToolError, match=r"search did not complete within its 0.05s budget"):
        await SEARCH(query="a painting")


async def test_a_dependencys_own_timeout_message_survives_the_budget(served, monkeypatch):
    """The budget relabels only the deadline it owns. A step that ran out of its own time already
    knows which step it was, and replacing that with "search took too long" would throw away the
    only part of the failure worth reading."""

    async def retrieval_budget_spent(conn, query_trace, **kwargs):
        raise TimeoutError("the retrieval budget was spent on the dense leg")

    served([])
    monkeypatch.setattr(search_server, "retrieve_candidates", retrieval_budget_spent)

    with pytest.raises(TimeoutError, match="the retrieval budget was spent"):
        await SEARCH(query="a painting")


# ---------------------------------------------------------------------------
# The trace step: fail-closed as a whole, checkout included, and outside the search budget.
# ---------------------------------------------------------------------------


def _trace_checkout_fails(ledger, error: Exception):
    """An acquire that serves the profile and retrieval checkouts and fails the one the trace step
    makes after them."""
    serve = ledger.acquire(FakeConnection())

    @asynccontextmanager
    async def acquire(timeout=None):
        if ledger.checkouts >= 2:
            raise error
        async with serve(timeout) as conn:
            yield conn

    return acquire


@pytest.mark.security
@pytest.mark.parametrize(
    "error",
    [
        PoolTimeout("couldn't get a connection after 2.00 sec"),
        OSError("connection refused"),
    ],
)
async def test_a_search_whose_trace_cannot_get_a_connection_returns_an_error(
    served,
    monkeypatch,
    error,
    caplog,
):
    """A result nobody can later account for is withheld: a saturated pool or an unreachable database
    at the trace step fails the search instead of returning moments that were never recorded."""
    ledger, _, traces = served([_retrieved("pts_0", rerank_score=0.9)])
    monkeypatch.setattr(search_server.db, "acquire", _trace_checkout_fails(ledger, error))

    with pytest.raises(RecordNotWritten, match="could not record its trace") as raised:
        await SEARCH(query="a painting")

    assert raised.value.__cause__ is error
    assert traces == []
    assert "search trace not recorded" in caplog.text


@pytest.mark.security
async def test_a_search_whose_trace_insert_fails_returns_an_error(served, monkeypatch):
    served([_retrieved("pts_0", rerank_score=0.9)])

    async def insert_fails(conn, **kwargs):
        raise RuntimeError("check constraint violated")

    monkeypatch.setattr(search_server, "log_search", insert_fails)

    with pytest.raises(RecordNotWritten):
        await SEARCH(query="a painting")


@pytest.mark.security
async def test_the_trace_checkout_is_bounded_by_the_trace_budget(served, monkeypatch):
    served([])
    waits: list[float | None] = []
    serve = search_server.db.acquire

    @asynccontextmanager
    async def acquire(timeout=None):
        waits.append(timeout)
        async with serve(timeout) as conn:
            yield conn

    monkeypatch.setattr(search_server.config, "SEARCH_TRACE_BUDGET_S", 0.5)
    monkeypatch.setattr(search_server.db, "acquire", acquire)

    await SEARCH(query="a painting")

    assert waits[-1] == 0.5


@pytest.mark.security
async def test_a_trace_write_that_hangs_fails_the_search_after_the_trace_budget(served, monkeypatch):
    served([_retrieved("pts_0", rerank_score=0.9)])

    async def hangs(conn, **kwargs):
        await asyncio.sleep(10)

    monkeypatch.setattr(search_server.config, "SEARCH_TRACE_BUDGET_S", 0.05)
    monkeypatch.setattr(search_server, "log_search", hangs)

    with pytest.raises(RecordNotWritten) as raised:
        await asyncio.wait_for(SEARCH(query="a painting"), timeout=2)

    assert isinstance(raised.value.__cause__, TimeoutError)


async def test_a_search_finished_near_its_budget_is_not_failed_by_the_trace_after_it(
    served,
    monkeypatch,
):
    """The search budget bounds producing the result. A trace that starts with little of it left
    must not turn a finished search into a budget timeout.

    The trace alone outlasts the whole search budget, so whatever is left of the budget when it
    starts, it fails the search if it runs inside that budget. Spending most of the budget in the
    search instead, by sleeping for a fixed share of it, left the real search steps so little time
    that a loaded host could fail the search before the trace started."""
    served([_retrieved("pts_0", rerank_score=0.9)])

    async def slow_trace(conn, **kwargs):
        await asyncio.sleep(0.75)

    monkeypatch.setattr(search_server.config, "SEARCH_BUDGET_S", 0.5)
    monkeypatch.setattr(search_server.config, "SEARCH_TRACE_BUDGET_S", 5)
    monkeypatch.setattr(search_server, "log_search", slow_trace)

    result = await SEARCH(query="a painting")

    assert [c.chunk_id for c in result.chunks] == ["pts_0"]


async def test_cancelling_a_search_during_its_trace_is_still_a_cancellation(served, monkeypatch):
    """A cancelled request is the caller abandoning it, not a trace failure to report."""
    served([])

    async def cancelled(conn, **kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(search_server, "log_search", cancelled)

    with pytest.raises(asyncio.CancelledError):
        await SEARCH(query="a painting")
