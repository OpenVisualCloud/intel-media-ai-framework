# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# pylint: disable=too-many-lines  # one module of the ranking cases, from fusion to the top_n cut

"""How search orders what it returns: fuse the two retrieval legs, rerank a pool wider than the
caller asked for, then cut it to top_n.

Reranking became unconditional and stopped being a tool, so nothing outside this module can observe
whether it happened - these tests are where that guarantee lives. The pool arithmetic matters for the
same reason: a cross-encoder can only improve an order over candidates it was shown, so a pool that
silently collapsed to top_n would leave every search paying for a rerank that cannot change anything.

The two phases are exercised as the pair they are: retrieve_candidates runs SQL on a connection and
rank_candidates reranks without one, so a test that wants a final ordering runs both.
"""

import itertools
import json

import httpx
import pytest
import vectors
from fakes import FakeConnection, FakeGateway, time_span

from search import config
from search import rerank as rerank_module
from search import search as search_module

RRF_K = 60

NAMESPACE = config.vector_namespace()
QUERY_VECTOR = vectors.constant()


_CANDIDATE_STARTS = itertools.count(step=10_000_000_000)


def _next_span():
    """Each retrieved moment on its own stretch of the timeline, so no two collapse as one shot."""
    start_ns = next(_CANDIDATE_STARTS)
    return time_span(start_ns, start_ns + 1_000_000_000)


def _candidate(chunk_id: str, caption: str, score: float) -> dict:
    return {
        "content_id": "e" * 64,
        "chunk_id": chunk_id,
        "fused_caption": caption,
        "score": score,
        "source_type": "video_frame",
        "source_range": _next_span(),
    }


def _leg_row(chunk_id: str, score: float) -> tuple:
    """One leg's row in the column order of the leg tests below."""
    return (
        "e" * 64,
        chunk_id,
        _next_span(),
        f"moment {chunk_id}",
        "video_frame",
        "public",
        "embedded",
        score,
    )


async def _returns(value):
    """A stub's answer for an awaited call, so a test can replace an async dependency with a lambda."""
    return value


async def _retrieve_and_rank(conn, query_text: str, tenant: str = "default", top_n: int = 10, **kwargs):
    """Both phases of a query, as the handler runs them: retrieval on a connection, ranking without
    one, sharing the trace the caller created."""
    trace = search_module.new_trace(top_n)
    candidates = await search_module.retrieve_candidates(
        conn,
        trace,
        tenant,
        query_text,
        QUERY_VECTOR,
        **kwargs,
        allowed_classifications=["public"],
        vector_namespace=NAMESPACE,
    )
    ranked = await search_module.rank_candidates(query_text, candidates, top_n=top_n, trace=trace)
    return ranked, trace


# ---------------------------------------------------------------------------
# The pool that gets reranked
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("top_n", "pool"), [(1, 30), (10, 30), (11, 33), (20, 60), (34, 100), (100, 100)])
def test_the_reranked_pool_is_wider_than_the_answer(top_n, pool):
    """Floored so a small top_n still gets a pool worth reranking, capped because every extra
    candidate is another scored pair through the slowest step of a query."""
    assert search_module._rerank_pool_size(top_n) == pool


async def test_every_search_reranks_the_pool_and_returns_only_top_n(monkeypatch):
    pool = [_candidate(f"pts_{i}", f"moment {i}", 1.0 - i / 100) for i in range(30)]
    asked_for: list[int] = []
    reranked: list[list[dict]] = []

    async def fake_hybrid(conn, query_text, embedding, tenant, top_n, content_id=None, **kwargs):
        asked_for.append(top_n)
        return pool

    async def fake_rerank(query_text, candidates, trace=None, model=None):
        reranked.append(candidates)
        return list(reversed(candidates))

    monkeypatch.setattr(search_module, "hybrid_search", fake_hybrid)
    monkeypatch.setattr(search_module, "rerank", fake_rerank)

    chunks, _ = await _retrieve_and_rank(None, "a painting", top_n=5)

    # Retrieval is asked for the pool, the reranker sees all of it, and the caller sees five.
    assert asked_for == [30]
    assert reranked == [pool]
    assert len(chunks) == 5
    # In the reranker's order, not retrieval's: the last candidate retrieved is now first.
    assert chunks[0]["chunk_id"] == "pts_29"


async def test_the_dense_strategy_skips_the_keyword_leg(monkeypatch):
    legs: list[str] = []

    async def fake_vector(
        conn,
        embedding,
        tenant,
        top_n,
        content_id=None,
        *,
        allowed_classifications,
        vector_namespace,
        from_ns=None,
        to_ns=None,
        source_type=None,
        trace=None,
    ):
        legs.append("dense")
        return []

    async def fake_hybrid(conn, *args, **kwargs):
        legs.append("hybrid")
        return []

    monkeypatch.setattr(search_module, "vector_search", fake_vector)
    monkeypatch.setattr(search_module, "hybrid_search", fake_hybrid)
    monkeypatch.setattr(search_module, "rerank", lambda query_text, candidates, **_: _returns(candidates))

    await _retrieve_and_rank(None, "a painting", strategy="dense")

    assert legs == ["dense"]


async def test_an_unknown_strategy_names_what_it_expected():
    with pytest.raises(ValueError, match="expected 'dense' or 'hybrid'"):
        await search_module.retrieve_candidates(
            None,
            search_module.new_trace(10),
            "default",
            "a painting",
            QUERY_VECTOR,
            strategy="sparse",
            allowed_classifications=["public"],
            vector_namespace=NAMESPACE,
        )


async def test_retrieval_never_reaches_the_model_gateway(monkeypatch):
    """The whole point of taking the embedding as an argument: retrieval runs with a pooled
    connection held, so a gateway round trip inside it is a connection a concurrent query cannot
    have. Any outbound HTTP from this phase fails the test rather than being merely slow."""
    columns = ("content_id", "chunk_id", "source_range", "fused_caption", "score")
    connection = FakeConnection((columns, []), (columns, []))

    def refuse(*args, **kwargs):
        raise AssertionError("retrieval must not open an HTTP client while holding a connection")

    monkeypatch.setattr(httpx, "AsyncClient", refuse)

    trace = search_module.new_trace(10)
    assert (
        await search_module.retrieve_candidates(
            connection,
            trace,
            "default",
            "a painting",
            QUERY_VECTOR,
            allowed_classifications=["public"],
            vector_namespace=NAMESPACE,
        )
        == []
    )


# ---------------------------------------------------------------------------
# Near-duplicate collapse: one continuous shot's sampled frames can share the same caption and the
# same detected-object label sentence, so without collapsing, top_n can be one scene repeated
# instead of top_n distinct moments. A sampled frame spans one frame duration, so frames of one shot
# are separated by the sampling interval less that duration; collapsing bridges gaps up to 2 s.
# ---------------------------------------------------------------------------

_FRAME_NS = 33_366_667


def _sampled_frame(chunk_id, pts_ns, caption="the same continuous shot", score=0.9):
    """A frame as sample_frames reports it: valid for one frame duration at its own timestamp."""
    return {
        "content_id": "e" * 64,
        "chunk_id": chunk_id,
        "fused_caption": caption,
        "source_type": "video_frame",
        "source_range": time_span(pts_ns, pts_ns + _FRAME_NS),
        "score": score,
    }


def _spoken(chunk_id, start_ns, end_ns, text="Yeah."):
    return {
        "content_id": "e" * 64,
        "chunk_id": chunk_id,
        "fused_caption": text,
        "source_type": "transcript_segment",
        "source_range": time_span(start_ns, end_ns),
        "score": 0.9,
    }


async def _collapsed(pool, monkeypatch):
    monkeypatch.setattr(search_module, "rerank", lambda query_text, candidates, **_: _returns(candidates))
    trace = search_module.new_trace(10)
    return await search_module.rank_candidates("a scene", pool, top_n=10, trace=trace)


async def test_frames_sampled_at_one_per_second_from_one_shot_collapse(monkeypatch):
    pool = [_sampled_frame(f"frame:{s}", s * 1_000_000_000) for s in range(4)]

    chunks = await _collapsed(pool, monkeypatch)

    assert [c["chunk_id"] for c in chunks] == ["frame:0"]
    assert chunks[0]["duplicate_count"] == 4
    assert (chunks[0]["source_range"].lower, chunks[0]["source_range"].upper) == (
        0,
        3_000_000_000 + _FRAME_NS,
    )


async def test_frames_sampled_every_two_seconds_still_collapse(monkeypatch):
    pool = [_sampled_frame(f"frame:{s}", s * 1_000_000_000) for s in (0, 2, 4)]

    chunks = await _collapsed(pool, monkeypatch)

    assert [c["duplicate_count"] for c in chunks] == [3]


async def test_a_gap_of_exactly_two_seconds_collapses_and_one_nanosecond_more_does_not(monkeypatch):
    bridged = [
        _sampled_frame("frame:a", 0),
        _sampled_frame("frame:b", _FRAME_NS + 2_000_000_000),
    ]
    separated = [
        _sampled_frame("frame:a", 0),
        _sampled_frame("frame:b", _FRAME_NS + 2_000_000_001),
    ]

    assert [c["duplicate_count"] for c in await _collapsed(bridged, monkeypatch)] == [2]
    assert [c["duplicate_count"] for c in await _collapsed(separated, monkeypatch)] == [1, 1]


async def test_the_same_text_returning_after_a_longer_gap_stays_a_separate_moment(monkeypatch):
    pool = [
        _sampled_frame("frame:0", 0),
        _sampled_frame("frame:10", 10_000_000_000, score=0.5),
    ]

    chunks = await _collapsed(pool, monkeypatch)

    assert [c["chunk_id"] for c in chunks] == ["frame:0", "frame:10"]
    assert all(c["duplicate_count"] == 1 for c in chunks)


async def test_a_different_moment_between_same_text_frames_breaks_the_run(monkeypatch):
    pool = [
        _sampled_frame("frame:0", 0),
        _sampled_frame("frame:1", 1_000_000_000, caption="a cutaway to the crowd"),
        _sampled_frame("frame:2", 2_000_000_000),
    ]

    chunks = await _collapsed(pool, monkeypatch)

    assert [c["chunk_id"] for c in chunks] == ["frame:0", "frame:1", "frame:2"]
    assert all(c["duplicate_count"] == 1 for c in chunks)


async def test_same_text_frames_two_seconds_apart_collapse_across_a_frame_the_pool_lacks(monkeypatch):
    """Collapsing sees only the retrieved pool: at 1 fps a frame between two same-text frames that
    was not retrieved cannot break their run, so the merged span covers it."""
    pool = [_sampled_frame("frame:0", 0), _sampled_frame("frame:2", 2_000_000_000)]

    chunks = await _collapsed(pool, monkeypatch)

    assert [c["duplicate_count"] for c in chunks] == [2]
    assert (chunks[0]["source_range"].lower, chunks[0]["source_range"].upper) == (
        0,
        2_000_000_000 + _FRAME_NS,
    )


async def test_a_run_is_measured_from_the_end_of_its_longest_member(monkeypatch):
    """A long moment followed by a short one inside it: the next moment's gap is measured from the
    long one's end, not from the short one's."""

    def moment(chunk_id, start_s, end_s):
        return {
            "content_id": "e" * 64,
            "chunk_id": chunk_id,
            "fused_caption": "the same shot",
            "source_type": "video_frame",
            "source_range": time_span(start_s * 1_000_000_000, end_s * 1_000_000_000),
            "score": 0.9,
        }

    pool = [moment("long", 0, 20), moment("inside", 1, 2), moment("after", 21, 22)]

    chunks = await _collapsed(pool, monkeypatch)

    assert [c["chunk_id"] for c in chunks] == ["long"]
    assert chunks[0]["duplicate_count"] == 3
    assert (chunks[0]["source_range"].lower, chunks[0]["source_range"].upper) == (0, 22_000_000_000)


async def test_the_same_words_spoken_twice_apart_stay_two_moments(monkeypatch):
    """The gap bridges sampled frames only. Two utterances are two moments unless their spans touch
    or overlap, however close they are."""
    pool = [
        _spoken("segment:a", 0, 500_000_000),
        _spoken("segment:b", 2_000_000_000, 2_500_000_000),
    ]

    chunks = await _collapsed(pool, monkeypatch)

    assert [c["duplicate_count"] for c in chunks] == [1, 1]


async def test_touching_segments_with_the_same_text_still_collapse(monkeypatch):
    pool = [
        _spoken("segment:a", 0, 1_000_000_000),
        _spoken("segment:b", 1_000_000_000, 2_000_000_000),
    ]

    chunks = await _collapsed(pool, monkeypatch)

    assert [c["duplicate_count"] for c in chunks] == [2]


async def test_speech_overlapping_a_shot_does_not_split_its_frames(monkeypatch):
    pool = [
        _sampled_frame("frame:0", 0),
        _spoken("segment:a", 500_000_000, 3_000_000_000, text="hello there"),
        _sampled_frame("frame:1", 1_000_000_000),
        _sampled_frame("frame:2", 2_000_000_000),
    ]

    chunks = await _collapsed(pool, monkeypatch)

    assert [(c["chunk_id"], c["duplicate_count"]) for c in chunks] == [
        ("frame:0", 3),
        ("segment:a", 1),
    ]


async def test_a_frame_and_a_moment_of_another_kind_never_collapse(monkeypatch):
    pool = [
        _sampled_frame("frame:0", 0, caption="the same words"),
        _spoken("segment:a", 0, 1_000_000_000, text="the same words"),
    ]

    chunks = await _collapsed(pool, monkeypatch)

    assert [c["duplicate_count"] for c in chunks] == [1, 1]


async def test_moments_of_different_assets_never_collapse(monkeypatch):
    other = {**_sampled_frame("frame:other", 1_000_000_000), "content_id": "f" * 64}
    pool = [_sampled_frame("frame:0", 0), other]

    chunks = await _collapsed(pool, monkeypatch)

    assert all(c["duplicate_count"] == 1 for c in chunks)


def _shot_frame(chunk_id, start_s, end_s, caption="the same continuous shot", score=0.9):
    return {
        "content_id": "e" * 64,
        "chunk_id": chunk_id,
        "fused_caption": caption,
        "source_type": "video_frame",
        "source_range": time_span(start_s * 1_000_000_000, end_s * 1_000_000_000),
        "score": score,
    }


async def test_a_repeated_shots_frames_collapse_into_one_representative(monkeypatch):
    pool = [
        _shot_frame("pts_0", 0, 1),
        _shot_frame("pts_1", 1, 2),
        _shot_frame("pts_2", 2, 3),
        # A genuinely different moment of the same asset - must survive uncollapsed.
        _shot_frame("pts_100", 100, 101, caption="a completely different scene", score=0.5),
    ]

    async def fake_hybrid(conn, query_text, embedding, tenant, top_n, content_id=None, **kwargs):
        return pool

    monkeypatch.setattr(search_module, "hybrid_search", fake_hybrid)
    monkeypatch.setattr(search_module, "rerank", lambda query_text, candidates, **_: _returns(candidates))

    chunks, _ = await _retrieve_and_rank(None, "a scene", top_n=10)

    assert [c["chunk_id"] for c in chunks] == ["pts_0", "pts_100"]
    representative = chunks[0]
    assert representative["duplicate_count"] == 3
    # The merged span covers the whole run, not just the representative's own instant.
    assert (representative["source_range"].lower, representative["source_range"].upper) == (
        0,
        3_000_000_000,
    )
    distinct = chunks[1]
    assert distinct["duplicate_count"] == 1
    # The count says how many frames the representative stands for; the folded-in keys themselves are
    # not carried. Their text is byte-identical to the representative's, so resolving one returns what
    # the caller already has, and a list of sibling pts_<start_ns> keys next to a start_ns teaches the
    # arithmetic that produces a fourth key matching nothing.
    assert "duplicate_chunk_ids" not in representative


async def test_non_adjacent_captions_do_not_collapse_even_if_touching_in_time(monkeypatch):
    """The similarity gate is fused_caption equality, not just temporal adjacency - two distinct
    moments that happen to be back-to-back in time must not be folded together."""
    pool = [
        _shot_frame("pts_0", 0, 1, caption="a red car drives by"),
        _shot_frame("pts_1", 1, 2, caption="a dog runs across the lawn"),
    ]

    async def fake_hybrid(conn, query_text, embedding, tenant, top_n, content_id=None, **kwargs):
        return pool

    monkeypatch.setattr(search_module, "hybrid_search", fake_hybrid)
    monkeypatch.setattr(search_module, "rerank", lambda query_text, candidates, **_: _returns(candidates))

    chunks, _ = await _retrieve_and_rank(None, "a scene", top_n=10)

    assert [c["chunk_id"] for c in chunks] == ["pts_0", "pts_1"]
    assert all(c["duplicate_count"] == 1 for c in chunks)


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion of the two legs
# ---------------------------------------------------------------------------


async def test_a_moment_both_legs_found_outranks_one_either_found_alone(monkeypatch):
    """Why hybrid exists: agreement between an embedding match and a literal keyword match is the
    signal, and RRF is what turns two incomparable score scales into one order."""
    columns = (
        "content_id",
        "chunk_id",
        "source_range",
        "fused_caption",
        "source_type",
        "classification",
        "embed_status",
        "score",
    )

    def row(chunk_id, score):
        return _leg_row(chunk_id, score)

    # Both legs run in sequence on the one connection the caller checked out, dense first.
    connection = FakeConnection(
        (columns, [row("both", 0.9), row("dense_only", 0.8)]),
        (columns, [row("sparse_only", 0.5), row("both", 0.4)]),
    )

    fused = await search_module.hybrid_search(
        connection,
        "a painting",
        QUERY_VECTOR,
        "default",
        top_n=3,
        allowed_classifications=["public"],
        vector_namespace=NAMESPACE,
    )

    assert [chunk["chunk_id"] for chunk in fused] == ["both", "sparse_only", "dense_only"]
    # The fused score is the sum of both legs' reciprocal ranks, and each leg's own score survives
    # beside it so a caller can see which signal surfaced the moment.
    assert fused[0]["score"] == pytest.approx(1 / (RRF_K + 1) + 1 / (RRF_K + 2))
    assert (fused[0]["dense_score"], fused[0]["sparse_score"]) == (0.9, 0.4)
    assert fused[1]["dense_score"] is None and fused[1]["sparse_score"] == 0.5
    assert fused[2]["dense_score"] == 0.8 and fused[2]["sparse_score"] is None
    # Both legs are asked for the same candidate pool, wider than what is returned. Indices 0-1 are
    # the SET LOCAL hnsw.ef_search/iterative_scan calls, which precede the dense SELECT whenever
    # content_id is unset, so the dense SELECT lands at index 2 and the sparse one at index 3.
    assert connection.params_of(2)["top_n"] == connection.params_of(3)["top_n"] == 50


async def test_a_transcript_segment_chunk_is_returned_for_a_speech_only_query():
    """Once ASR speech is its own chunk instead of copied into whichever frames it overlaps, search
    finds it the same way it finds any other moment - no source_type-specific handling anywhere in
    the retrieval path."""
    columns = (
        "content_id",
        "chunk_id",
        "source_range",
        "fused_caption",
        "source_type",
        "classification",
        "embed_status",
        "score",
    )

    def row(chunk_id, source_type, caption, score):
        return ("e" * 64, chunk_id, None, caption, source_type, "public", "embedded", score)

    connection = FakeConnection(
        (
            columns,
            [
                row(
                    "segment_9000000000",
                    "transcript_segment",
                    "there's a fire on the third floor get everyone out",
                    0.9,
                )
            ],
        ),
        (columns, []),
    )

    fused = await search_module.hybrid_search(
        connection,
        "someone shouting about a fire",
        QUERY_VECTOR,
        "default",
        top_n=3,
        allowed_classifications=["public"],
        vector_namespace=NAMESPACE,
    )

    assert [chunk["chunk_id"] for chunk in fused] == ["segment_9000000000"]
    assert fused[0]["source_type"] == "transcript_segment"


def _two_empty_legs() -> FakeConnection:
    """One connection answering both legs with no rows - enough to read back the parameters each leg
    was run with."""
    columns = ("content_id", "chunk_id", "source_range", "fused_caption", "score")
    return FakeConnection((columns, []), (columns, []))


# content_id is set in the filter tests below, so the dense leg takes the exact-scan path with no
# SET LOCAL calls: the dense SELECT is query 0 on the connection and the sparse SELECT query 1.
_DENSE_QUERY, _SPARSE_QUERY = 0, 1


async def test_the_classification_filter_reaches_both_legs():
    """Filtering happens in SQL rather than over returned rows, so a restricted moment never occupies
    a slot in the pool - which it would if it were dropped afterwards."""
    connection = _two_empty_legs()

    await search_module.hybrid_search(
        connection,
        "a painting",
        QUERY_VECTOR,
        "acme",
        top_n=5,
        content_id="e" * 64,
        allowed_classifications=["public"],
        vector_namespace=NAMESPACE,
    )

    for leg in (_DENSE_QUERY, _SPARSE_QUERY):
        assert connection.params_of(leg)["allowed_classifications"] == ["public"]
        assert connection.params_of(leg)["tenant"] == "acme"
        assert connection.params_of(leg)["content_id"] == "e" * 64


@pytest.mark.parametrize("leg", ["vector_search", "sparse_search", "hybrid_search"])
async def test_no_leg_can_be_run_without_a_classification_filter(leg):
    """The filter is a required argument rather than an optional one defaulting to "everything", so
    no internal caller can run a query that returns every classification by leaving it out."""
    function = getattr(search_module, leg)
    args = {
        "vector_search": (_two_empty_legs(), QUERY_VECTOR, "acme"),
        "sparse_search": (_two_empty_legs(), "a painting", "acme"),
        "hybrid_search": (_two_empty_legs(), "a painting", QUERY_VECTOR, "acme"),
    }[leg]

    with pytest.raises(TypeError, match="allowed_classifications"):
        await function(*args)


async def test_both_legs_run_on_the_one_connection_the_caller_checked_out():
    """hybrid_search makes no second checkout to run the sparse leg concurrently: the embedding is
    produced before retrieval, so there is nothing left to overlap, and a query holding two of the
    pool's connections would halve how many queries the pool can serve at once."""
    connection = _two_empty_legs()

    await search_module.hybrid_search(
        connection,
        "a painting",
        QUERY_VECTOR,
        "acme",
        top_n=5,
        content_id="e" * 64,
        allowed_classifications=["public"],
        vector_namespace=NAMESPACE,
    )

    assert len(connection.executed) == 2


async def test_search_reports_leg_cardinalities_pool_size_and_ef_search(monkeypatch):
    """search_trace records how many rows each leg returned, what pool size was requested and the
    effective hnsw.ef_search - exactly what explains a degraded query after the fact."""
    columns = (
        "content_id",
        "chunk_id",
        "source_range",
        "fused_caption",
        "source_type",
        "classification",
        "embed_status",
        "score",
    )

    def row(chunk_id, score):
        return _leg_row(chunk_id, score)

    connection = FakeConnection(
        (columns, [row("dense_0", 0.9)]),
        (columns, [row("sparse_0", 0.5), row("sparse_1", 0.4)]),
    )
    monkeypatch.setattr(search_module, "rerank", lambda query_text, candidates, **_: _returns(candidates))

    _, trace = await _retrieve_and_rank(connection, "a painting", top_n=5)

    assert trace["pool_size"] == 30
    assert trace["per_leg_requested"] == 150
    assert trace["dense_leg_count"] == 1
    assert trace["sparse_leg_count"] == 2
    assert trace["fused_count"] == 3
    assert trace["after_collapse"] == 3
    # hybrid_search asks each leg for max(pool_size * 5, 50) rows, so ef_search is floored there,
    # not at top_n itself.
    assert trace["effective_ef_search"] == 150


async def test_dense_search_reports_one_leg_asked_for_the_pool_itself(monkeypatch):
    columns = (
        "content_id",
        "chunk_id",
        "source_range",
        "fused_caption",
        "source_type",
        "classification",
        "embed_status",
        "score",
    )
    connection = FakeConnection((columns, [_leg_row("dense_0", 0.9)]))
    monkeypatch.setattr(search_module, "rerank", lambda query_text, candidates, **_: _returns(candidates))

    _, trace = await _retrieve_and_rank(connection, "a painting", top_n=5, strategy="dense")

    assert trace["per_leg_requested"] == 30
    assert trace["dense_leg_count"] == 1
    assert "sparse_leg_count" not in trace and "fused_count" not in trace


async def test_the_trace_counts_moments_after_collapsing_and_before_truncation(monkeypatch):
    pool = [
        _shot_frame("pts_0", 0, 1),
        _shot_frame("pts_1", 1, 2),
        _shot_frame("pts_100", 100, 101, caption="a completely different scene", score=0.5),
    ]

    async def fake_hybrid(conn, query_text, embedding, tenant, top_n, content_id=None, **kwargs):
        return pool

    monkeypatch.setattr(search_module, "hybrid_search", fake_hybrid)
    monkeypatch.setattr(search_module, "rerank", lambda query_text, candidates, **_: _returns(candidates))

    chunks, trace = await _retrieve_and_rank(None, "a scene", top_n=1)

    assert len(chunks) == 1
    assert trace["after_collapse"] == 2


async def test_a_retrieved_row_is_passed_up_as_the_query_returned_it():
    """Every moment carries its source_type and time span (both NOT NULL in the schema), so a leg adds
    nothing to a row: no default kind and no stand-in for a missing span."""
    columns = ("content_id", "chunk_id", "fused_caption", "source_type", "score")
    connection = FakeConnection((columns, [("e" * 64, "pts_0", "a painting", "video_frame", 0.4)]))

    (chunk,) = await search_module.vector_search(
        connection,
        QUERY_VECTOR,
        "default",
        allowed_classifications=["public"],
        vector_namespace=NAMESPACE,
    )

    assert chunk == {
        "content_id": "e" * 64,
        "chunk_id": "pts_0",
        "fused_caption": "a painting",
        "source_type": "video_frame",
        "score": 0.4,
    }


# ---------------------------------------------------------------------------
# The reranker itself
# ---------------------------------------------------------------------------


async def test_the_cross_encoders_order_replaces_retrievals(monkeypatch):
    candidates = [_candidate("pts_0", "a chair", 0.9), _candidate("pts_1", "a framed painting", 0.1)]
    gateway = FakeGateway(
        {
            "results": [
                {"index": 0, "relevance_score": 0.02},
                {"index": 1, "relevance_score": 0.98},
            ]
        }
    )
    monkeypatch.setattr(rerank_module.httpx, "AsyncClient", gateway)

    trace = {}
    ordered = await rerank_module.rerank("a painting on the wall", candidates, trace=trace)

    assert [chunk["chunk_id"] for chunk in ordered] == ["pts_1", "pts_0"]
    assert ordered[0]["rerank_score"] == 0.98
    # One model scored the whole pool, so it is recorded once on trace, not per candidate.
    assert "reranker_model" not in ordered[0]
    assert trace["reranker_model"] == config.RERANK_MODEL
    # Retrieval's own score is kept: the two can disagree, and that disagreement is readable.
    assert ordered[0]["score"] == 0.1


async def test_the_reranker_scores_the_text_the_query_was_matched_against(monkeypatch):
    candidates = [_candidate("pts_0", "a chair", 0.9), _candidate("pts_1", "a framed painting", 0.1)]
    gateway = FakeGateway({"results": [{"index": 0, "relevance_score": 0.5}, {"index": 1, "relevance_score": 0.4}]})
    monkeypatch.setattr(rerank_module.httpx, "AsyncClient", gateway)

    await rerank_module.rerank("a painting on the wall", candidates)

    request = gateway.request
    assert request["url"].endswith("/v1/rerank")
    assert request["json"]["query"] == "a painting on the wall"
    assert request["json"]["documents"] == ["a chair", "a framed painting"]
    assert request["json"]["model"] == config.RERANK_MODEL


async def test_an_unavailable_reranker_degrades_to_retrievals_own_order(monkeypatch):
    """The reason reranking every query is affordable as a hard dependency: when the reranker is down a
    search still answers, just in the order retrieval produced. A null rerank_score is what tells a
    caller that happened, so no score may be invented here."""
    candidates = [_candidate("pts_0", "a chair", 0.9), _candidate("pts_1", "a framed painting", 0.1)]
    monkeypatch.setattr(rerank_module.httpx, "AsyncClient", FakeGateway(error=httpx.ConnectError("connection refused")))

    trace = {}
    ordered = await rerank_module.rerank("a painting on the wall", candidates, trace=trace)

    assert [chunk["chunk_id"] for chunk in ordered] == ["pts_0", "pts_1"]
    assert all("rerank_score" not in chunk for chunk in ordered)
    assert all("reranker_model" not in chunk for chunk in ordered)
    assert "reranker_model" not in trace


async def test_the_reranker_request_carries_the_configured_timeout(monkeypatch):
    """The bound on the slowest step of a query is configurable rather than hardcoded, because it is
    what decides when a query stops waiting and answers in retrieval order."""
    candidates = [_candidate("pts_0", "a chair", 0.9)]
    gateway = FakeGateway({"results": [{"index": 0, "relevance_score": 0.7}]})
    monkeypatch.setattr(rerank_module.httpx, "AsyncClient", gateway)

    await rerank_module.rerank("a painting", candidates)

    assert gateway.request["timeout"] == config.RERANK_HTTP_TIMEOUT_S


async def test_a_reranker_that_never_answers_degrades_to_retrieval_order(monkeypatch):
    """The case the timeout exists for, and the one an unreachable reranker does not cover: the
    connection is accepted and then nothing comes back. Without a timeout the search waits forever;
    with one it answers in retrieval order, with no invented score."""
    candidates = [_candidate("pts_0", "a chair", 0.9), _candidate("pts_1", "a framed painting", 0.1)]
    monkeypatch.setattr(
        rerank_module.httpx,
        "AsyncClient",
        FakeGateway(error=httpx.ReadTimeout("the reranker accepted the request and never answered")),
    )
    trace: dict = {}

    ordered = await rerank_module.rerank("a painting on the wall", candidates, trace=trace)

    assert [chunk["chunk_id"] for chunk in ordered] == ["pts_0", "pts_1"]
    assert all("rerank_score" not in chunk for chunk in ordered)
    assert trace["reranker_outcome"] == "degraded"


async def test_reranking_leaves_the_retrieved_candidates_untouched(monkeypatch):
    """The scored candidates are copies, so the rows retrieval built - and anything else holding them -
    do not silently acquire a score."""
    candidates = [_candidate("pts_0", "a chair", 0.9)]
    monkeypatch.setattr(
        rerank_module.httpx,
        "AsyncClient",
        FakeGateway({"results": [{"index": 0, "relevance_score": 0.7}]}),
    )

    retrieved = [dict(candidate) for candidate in candidates]

    await rerank_module.rerank("a painting", candidates)

    assert candidates == retrieved


async def test_no_candidates_means_no_reranker_call(monkeypatch):
    """A query that matched nothing must not spend a model call on an empty document list."""
    gateway = FakeGateway({"results": []})
    monkeypatch.setattr(rerank_module.httpx, "AsyncClient", gateway)

    assert await rerank_module.rerank("a painting", []) == []
    assert not gateway.requests


async def test_malformed_response_missing_results_key_degrades(monkeypatch):
    """A 200 response missing the results key degrades rather than raising."""
    candidates = [_candidate("pts_0", "a chair", 0.9), _candidate("pts_1", "a painting", 0.1)]
    monkeypatch.setattr(rerank_module.httpx, "AsyncClient", FakeGateway({"data": []}))

    ordered = await rerank_module.rerank("a painting", candidates)

    assert [chunk["chunk_id"] for chunk in ordered] == ["pts_0", "pts_1"]
    assert all("rerank_score" not in chunk for chunk in ordered)


async def test_malformed_response_missing_relevance_score_degrades(monkeypatch):
    """A result missing its relevance_score degrades rather than raising."""
    candidates = [_candidate("pts_0", "a chair", 0.9)]
    monkeypatch.setattr(rerank_module.httpx, "AsyncClient", FakeGateway({"results": [{"index": 0}]}))

    ordered = await rerank_module.rerank("a painting", candidates)

    assert [chunk["chunk_id"] for chunk in ordered] == ["pts_0"]
    assert all("rerank_score" not in chunk for chunk in ordered)


async def test_malformed_response_index_out_of_range_degrades(monkeypatch):
    """A result index pointing past the candidate list degrades rather than raising."""
    candidates = [_candidate("pts_0", "a chair", 0.9)]
    monkeypatch.setattr(
        rerank_module.httpx, "AsyncClient", FakeGateway({"results": [{"index": 5, "relevance_score": 0.7}]})
    )

    ordered = await rerank_module.rerank("a painting", candidates)

    assert [chunk["chunk_id"] for chunk in ordered] == ["pts_0"]
    assert all("rerank_score" not in chunk for chunk in ordered)


# ---------------------------------------------------------------------------
# The reranker's outcome, for search_trace: a caller of rerank() can pass a trace dict and get told
# whether the reranker actually answered, or which way it degraded - "unavailable" and "malformed"
# must be distinguishable afterwards, not collapse into the same passthrough.
# ---------------------------------------------------------------------------


async def test_a_successful_rerank_reports_its_outcome_as_answered(monkeypatch):
    candidates = [_candidate("pts_0", "a chair", 0.9)]
    monkeypatch.setattr(
        rerank_module.httpx,
        "AsyncClient",
        FakeGateway({"results": [{"index": 0, "relevance_score": 0.7}]}),
    )
    trace: dict = {}

    await rerank_module.rerank("a painting", candidates, trace=trace)

    assert trace["reranker_outcome"] == "answered"


async def test_an_unreachable_reranker_reports_its_outcome_as_degraded(monkeypatch):
    candidates = [_candidate("pts_0", "a chair", 0.9)]
    monkeypatch.setattr(rerank_module.httpx, "AsyncClient", FakeGateway(error=httpx.ConnectError("connection refused")))
    trace: dict = {}

    await rerank_module.rerank("a painting", candidates, trace=trace)

    assert trace["reranker_outcome"] == "degraded"


async def test_a_malformed_response_reports_its_outcome_as_malformed(monkeypatch):
    candidates = [_candidate("pts_0", "a chair", 0.9)]
    monkeypatch.setattr(rerank_module.httpx, "AsyncClient", FakeGateway({"data": []}))
    trace: dict = {}

    await rerank_module.rerank("a painting", candidates, trace=trace)

    assert trace["reranker_outcome"] == "malformed"


class _NonJsonResponse:
    status_code = 200

    def raise_for_status(self) -> None:
        return None

    def json(self):
        raise json.JSONDecodeError("Expecting value", "<html>502</html>", 0)


class _NonJsonGateway(FakeGateway):
    async def post(self, url, headers=None, json=None, timeout=None):  # pyright: ignore[reportIncompatibleMethodOverride]
        self.requests.append({"url": url, "json": json or {}})
        return _NonJsonResponse()


def _score(index, relevance_score: object = 0.5):
    return {"index": index, "relevance_score": relevance_score}


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"results": []}, id="empty"),
        pytest.param({"results": [_score(0)]}, id="candidate-left-out"),
        pytest.param({"results": [_score(0, 0.9), _score(0, 0.1)]}, id="duplicate-index"),
        pytest.param({"results": [_score(0), _score(1), _score(2)]}, id="extra-result"),
        pytest.param({"results": [_score(0), _score(-1)]}, id="negative-index"),
        pytest.param({"results": [_score(0), _score(True)]}, id="boolean-index"),
        pytest.param({"results": [_score(0), _score("1")]}, id="string-index"),
        pytest.param({"results": [_score(0), _score(1, float("nan"))]}, id="nan-score"),
        pytest.param({"results": [_score(0), _score(1, float("inf"))]}, id="infinite-score"),
        pytest.param({"results": [_score(0), _score(1, "0.9")]}, id="string-score"),
        pytest.param({"results": [_score(0), _score(1, None)]}, id="null-score"),
        pytest.param({"results": [_score(0), "not a result"]}, id="non-object-result"),
        pytest.param({"results": {"0": 0.5}}, id="results-not-a-list"),
        pytest.param(["not", "an", "object"], id="non-object-body"),
    ],
)
async def test_a_reply_that_does_not_score_every_candidate_once_keeps_retrieval_order(
    monkeypatch,
    payload,
):
    """An empty list is not an answer that turns a non-empty pool into no results, and a repeated
    index must not return one candidate twice while dropping another."""
    candidates = [_candidate("pts_0", "a chair", 0.9), _candidate("pts_1", "a painting", 0.1)]
    monkeypatch.setattr(rerank_module.httpx, "AsyncClient", FakeGateway(payload))
    trace: dict = {}

    ordered = await rerank_module.rerank("a painting", candidates, trace=trace)

    assert [chunk["chunk_id"] for chunk in ordered] == ["pts_0", "pts_1"]
    assert all("rerank_score" not in chunk for chunk in ordered)
    assert trace["reranker_outcome"] == "malformed"
    assert "reranker_model" not in trace


async def test_a_non_json_reply_keeps_retrieval_order_instead_of_failing_the_search(monkeypatch):
    candidates = [_candidate("pts_0", "a chair", 0.9), _candidate("pts_1", "a painting", 0.1)]
    monkeypatch.setattr(rerank_module.httpx, "AsyncClient", _NonJsonGateway())
    trace: dict = {}

    ranked = await search_module.rank_candidates("a painting", candidates, top_n=10, trace=trace)

    assert [chunk["chunk_id"] for chunk in ranked] == ["pts_0", "pts_1"]
    assert all("rerank_score" not in chunk for chunk in ranked)
    assert trace["reranker_outcome"] == "malformed"


async def test_an_integer_score_is_a_valid_score(monkeypatch):
    candidates = [_candidate("pts_0", "a chair", 0.9), _candidate("pts_1", "a painting", 0.1)]
    monkeypatch.setattr(
        rerank_module.httpx,
        "AsyncClient",
        FakeGateway({"results": [_score(0, 0), _score(1, 1)]}),
    )

    ordered = await rerank_module.rerank("a painting", candidates)

    assert [(c["chunk_id"], c["rerank_score"]) for c in ordered] == [("pts_1", 1), ("pts_0", 0)]
