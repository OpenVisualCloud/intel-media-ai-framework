# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Query internals: dense vector search or hybrid (dense+sparse) search over fusion_chunk,
dispatched by strategy, then cross-encoder reranked. Result dicts alias fusion_chunk's
source_id/chunk_key back to content_id/chunk_id for wire compatibility. Nothing here falls back to
an id+time-range lookup - that's retrieve_evidence's range mode, so there is exactly one lookup
implementation in this server.

A query is two phases, deliberately kept as two functions rather than one: retrieve_candidates runs
SQL and nothing else, and rank_candidates calls the reranker and holds no connection. The query
embedding is likewise the caller's to produce, before either phase. That split is what lets the
handler hold a pooled connection for the database work alone - a connection held across a call to
the model gateway is a connection a concurrent query cannot have, so no gateway call happens
while one is held, and each query uses a single connection for both retrieval legs.

Reranking is not optional and not a separate call. Every query retrieves a pool wider than the
caller's top_n, reranks it, and returns only top_n, so the cross-encoder sees candidates the caller
never pays context for - which is the ordering it can actually improve. The reranker degrades to
retrieval order when it is unavailable (see rerank.py), so this adds a failure mode to latency
only, not to correctness.
"""

import re

from psycopg.types.range import Range

from .profiles import RerankModel
from .rerank import rerank

# websearch_to_tsquery combines unquoted terms with AND, so contracts.py's own advertised query
# style ("a player in a white jersey releases a jump shot") becomes a six-lexeme conjunction a
# one-or-two-sentence caption almost never satisfies in full. _or_tsquery_text extracts the bare
# words and joins them with tsquery's OR operator instead, so the sparse leg's gate passes on any
# one matching word rather than requiring every word - broadening recall for prose at the cost of
# not understanding this OR-lexeme branch's own quoting/negation (a query wrapped in quotes or
# using a leading "-" to exclude a word still gets its literal words OR'd in here too).
# websearch_to_tsquery's own tsquery is still OR'd in alongside it (see _SPARSE_SQL), so a query
# that already satisfies the strict AND-conjunction still matches.
_WORD_RE = re.compile(r"[A-Za-z0-9']+")


def _or_tsquery_text(query_text: str) -> str:
    words = _WORD_RE.findall(query_text)
    return " | ".join(words)


# Classification filtering fails closed: every leg requires the list of classifications it may
# return, and the handler resolves an omitted one to DEFAULT_ALLOWED_CLASSIFICATIONS before it gets
# here, so no query runs unfiltered.
# from_ns/to_ns use the GiST-indexed `&&` overlap operator, same as retrieve.py's own range mode -
# a moment is kept when its time_span overlaps [from_ns, to_ns) at all, not only when it fits
# entirely inside. Both null (the common case, no time filter) short-circuits to true without ever
# constructing a range. source_type is a plain equality on an already-projected column. A frame
# chunk's time_span is often a near-instant unless the caller supplied source_duration_ns on the
# bundle, so this predicate is only as accurate as the coverage span the caller gave it. That is a
# known limitation, documented in docs/security-and-limitations.md.
_VECTOR_SQL = """
SELECT source_id AS content_id, chunk_key AS chunk_id, time_span AS source_range, fused_text AS fused_caption,
       source_type, classification, embed_status,
       1 - (embedding <=> %(query_embedding)s::vector) AS score
FROM fusion_chunk
WHERE tenant = %(tenant)s
  AND vector_namespace = %(vector_namespace)s
  AND (%(content_id)s::text IS NULL OR source_id = %(content_id)s::text)
  AND classification = ANY(%(allowed_classifications)s::text[])
  AND (%(from_ns)s::bigint IS NULL OR time_span && int8range(%(from_ns)s, %(to_ns)s))
  AND (%(source_type)s::text IS NULL OR source_type = %(source_type)s::text)
  AND embedding IS NOT NULL
ORDER BY embedding <=> %(query_embedding)s::vector
LIMIT %(top_n)s;
"""

# content_id-scoped variant: one asset is a few thousand rows at most, so filter to it exactly
# first (a plain btree lookup on tenant+source_id, not the lossy ANN index) inside a MATERIALIZED
# CTE - which has no index of its own - so the outer ORDER BY can only be satisfied by an exact,
# in-memory sort over that small filtered set. This is deliberately a different query, not the
# same one the planner might optimize differently: pgvector's default hnsw.ef_search (40) bounds
# how many candidates the ANN scan behind _VECTOR_SQL considers *before* any WHERE predicate is
# applied, so at real corpus scale the planner can and does choose the HNSW index for the ORDER BY
# even when content_id narrows the true answer to a handful of rows, silently dropping a chunk
# that is the only possible right answer for that content_id.
_VECTOR_SQL_EXACT = """
WITH scoped AS MATERIALIZED (
    SELECT source_id AS content_id, chunk_key AS chunk_id, time_span AS source_range,
           fused_text AS fused_caption, source_type, classification, embed_status,
           embedding
    FROM fusion_chunk
    WHERE tenant = %(tenant)s
      AND vector_namespace = %(vector_namespace)s
      AND source_id = %(content_id)s::text
      AND classification = ANY(%(allowed_classifications)s::text[])
      AND (%(from_ns)s::bigint IS NULL OR time_span && int8range(%(from_ns)s, %(to_ns)s))
      AND (%(source_type)s::text IS NULL OR source_type = %(source_type)s::text)
      AND embedding IS NOT NULL
)
SELECT content_id, chunk_id, source_range, fused_caption, source_type,
       classification, embed_status,
       1 - (embedding <=> %(query_embedding)s::vector) AS score
FROM scoped
ORDER BY embedding <=> %(query_embedding)s::vector
LIMIT %(top_n)s;
"""

# Sparse/keyword leg of hybrid_search. Backed by fusion_chunk's generated `fts`
# tsvector column + GIN index. The query tsquery is websearch's own (phrase/negation-aware) parse
# OR'd with the plain-lexeme OR query computed in Python - a CTE so it is parsed once, not once
# per row. Normalization `1|32` on ts_rank_cd removes the free length bonus a longer fused_text
# would otherwise get, and bounds the score to [0, 1]; it does not add a real IDF term, so a chunk
# matching only common words can still outrank one matching a rare word - that structural gap is
# a known limitation of this leg.
#
# vector_namespace and embedding IS NOT NULL gate this leg the same way the dense legs already do:
# without them, a chunk that is "stale" (embedded under a superseded model, so it still carries a
# non-null vector under an old vector_namespace) or "pending" (never embedded) could match on text
# alone and surface through hybrid_search's fusion, contradicting the "only embedded moments are
# returned by search" invariant that get_index_state's own searchable count relies on.
_SPARSE_SQL = """
WITH query AS MATERIALIZED (
    SELECT websearch_to_tsquery('english', %(query_text)s)
           || to_tsquery('english', %(or_query_text)s) AS tsquery
)
SELECT source_id AS content_id, chunk_key AS chunk_id, time_span AS source_range, fused_text AS fused_caption,
       source_type, classification, embed_status,
       ts_rank_cd(fts, query.tsquery, 1 | 32) AS score
FROM fusion_chunk, query
WHERE tenant = %(tenant)s
  AND vector_namespace = %(vector_namespace)s
  AND (%(content_id)s::text IS NULL OR source_id = %(content_id)s::text)
  AND classification = ANY(%(allowed_classifications)s::text[])
  AND (%(from_ns)s::bigint IS NULL OR time_span && int8range(%(from_ns)s, %(to_ns)s))
  AND (%(source_type)s::text IS NULL OR source_type = %(source_type)s::text)
  AND embedding IS NOT NULL
  AND fts @@ query.tsquery
ORDER BY score DESC
LIMIT %(top_n)s;
"""

# One aggregate per asset rather than a row per moment: a long asset is thousands of moments, and the
# question get_index_state answers - can search see this content, and all of it - is a question about
# the asset. Every asked-for asset gets its row, so an unindexed one costs the same single row as an
# indexed one and needs no empty-result special case: its counts are 0 and its bounds null.
#
# searchable applies the same gates the retrieval legs do rather than trusting embed_status alone:
# retrieval matches on vector_namespace and a non-null vector, never on status. A row embedded under
# a model the deployment no longer queries with is excluded from search whatever its status says,
# including a row reindex has marked stale while leaving the superseded vector and vector_namespace
# in place, so neither may count as findable here. A stale row is left out even when its vector is
# under the current namespace, which a model change reverted part-way through a reindex leaves
# behind: retrieval can match it, but reindex still has it queued, so it is not settled as findable.
#
# The coverage bounds come from the range endpoints, not from the chunk keys: keys are opaque
# upstream identities that carry no ordering in time.
_INDEX_STATE_SQL = """
WITH asked AS (
    SELECT DISTINCT source_id FROM unnest(%(content_ids)s::text[]) AS source_id
),
scoped AS (
    SELECT fc.source_id, fc.source_type, fc.embed_status, fc.embedding IS NOT NULL AS has_vector,
           fc.vector_namespace, fc.index_version, fc.time_span
    FROM fusion_chunk fc
    JOIN asked ON asked.source_id = fc.source_id
    WHERE fc.tenant = %(tenant)s
      AND (%(chunk_id)s::text IS NULL OR fc.chunk_key = %(chunk_id)s::text)
),
type_counts AS (
    SELECT source_id, jsonb_object_agg(source_type, n) AS source_type_counts
    FROM (SELECT source_id, source_type, count(*) AS n FROM scoped GROUP BY source_id, source_type) c
    GROUP BY source_id
)
SELECT asked.source_id AS content_id,
       count(s.source_id) AS moment_count,
       count(*) FILTER (
           WHERE s.embed_status = 'embedded' AND s.has_vector
             AND s.vector_namespace = %(vector_namespace)s
       ) AS searchable,
       count(*) FILTER (WHERE s.embed_status = 'pending') AS pending,
       count(*) FILTER (WHERE s.embed_status = 'stale') AS stale,
       coalesce(
           array_agg(DISTINCT s.vector_namespace) FILTER (WHERE s.has_vector),
           '{}'::text[]
       ) AS vector_namespaces,
       coalesce(
           array_agg(DISTINCT s.index_version) FILTER (WHERE s.index_version IS NOT NULL),
           '{}'::int[]
       ) AS index_versions,
       min(lower(s.time_span)) AS covered_from_ns,
       max(upper(s.time_span)) AS covered_to_ns,
       coalesce(tc.source_type_counts, '{}'::jsonb) AS source_type_counts
FROM asked
LEFT JOIN scoped s ON s.source_id = asked.source_id
LEFT JOIN type_counts tc ON tc.source_id = asked.source_id
GROUP BY asked.source_id, tc.source_type_counts
ORDER BY asked.source_id;
"""

# Every moment the tenant holds, whatever its state: zero is what lets its embedding model change.
_TENANT_MOMENTS_SQL = "SELECT count(*) AS moments FROM fusion_chunk WHERE tenant = %(tenant)s;"

# The assets a job wrote moments of, one past the bound so the caller can be told the list was cut.
_JOB_ASSETS_SQL = """
SELECT DISTINCT source_id
FROM fusion_chunk
WHERE tenant = %(tenant)s AND job_id = %(job_id)s
ORDER BY source_id
LIMIT %(limit)s;
"""

# Every index_chunk call of the job, added up. One row whether or not any call was recorded.
_JOB_SUMMARY_SQL = """
SELECT count(*) AS calls,
       coalesce(sum(bundle_count), 0) AS bundles,
       coalesce(sum(indexed), 0) AS indexed,
       coalesce(sum(skipped), 0) AS skipped,
       coalesce(sum(failed), 0) AS failed,
       (SELECT coalesce(jsonb_object_agg(code, n), '{}'::jsonb)
          FROM (SELECT code, sum(count::int) AS n
                  FROM indexing_record, jsonb_each_text(reason_codes) AS rc(code, count)
                 WHERE tenant = %(tenant)s AND job_id = %(job_id)s
                 GROUP BY code) codes) AS reason_codes,
       min(created_at) AS first_call_at,
       max(updated_at) AS last_update_at
FROM indexing_record
WHERE tenant = %(tenant)s AND job_id = %(job_id)s;
"""


async def _run(conn, sql: str, params: dict) -> list[dict]:
    async with conn.cursor() as cur:
        await cur.execute(sql, params)
        columns = [c.name for c in cur.description]
        return [dict(zip(columns, row)) for row in await cur.fetchall()]


async def _raise_ef_search_for_unfiltered_ann_scan(conn, top_n: int) -> int:
    """Postgres's SET does not accept bind parameters, so the value is interpolated directly -
    safe here since top_n is always an int derived from validated tool arguments, never a raw
    string. Floored at pgvector's own default (40) so a small top_n never *lowers* ef_search.
    hnsw.iterative_scan='relaxed_order' lets the ANN scan keep expanding past its initial
    candidate list when a post-scan filter (tenant/classification) removes rows from it, instead
    of returning whatever survived out of just the first ef_search candidates. Returns the value
    set, so a caller can record it rather than it being thrown away after the SET LOCAL.

    SET LOCAL scopes both settings to the surrounding transaction, so under hybrid retrieval they
    also cover the sparse leg's query on the same connection. Harmless: that leg is a GIN scan,
    which neither setting applies to.
    """
    ef_search = max(int(top_n), 40)
    async with conn.cursor() as cur:
        await cur.execute(f"SET LOCAL hnsw.ef_search = {ef_search};")
        await cur.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order';")
    return ef_search


async def vector_search(  # pylint: disable=too-many-arguments
    conn,
    embedding: list[float],
    tenant: str,
    top_n: int = 10,
    content_id: str | None = None,
    *,
    allowed_classifications: list[str],
    vector_namespace: str,
    from_ns: int | None = None,
    to_ns: int | None = None,
    source_type: str | None = None,
    trace: dict | None = None,
) -> list[dict]:
    """Takes the already-embedded query rather than the query text, so this function is SQL and
    nothing else and the gateway round trip happens with no connection checked out. vector_namespace
    is the tenant's, the one the query was embedded in."""
    params = {
        "query_embedding": embedding,
        "tenant": tenant,
        "vector_namespace": vector_namespace,
        "content_id": content_id,
        "top_n": top_n,
        "allowed_classifications": list(allowed_classifications),
        "from_ns": from_ns,
        "to_ns": to_ns,
        "source_type": source_type,
    }
    if content_id is not None:
        # One asset is a few thousand rows at most: brute-force cosine over that is
        # sub-millisecond and perfectly recalled, so skip the ANN index entirely rather than risk
        # its ef_search-bounded scan under-returning past the content_id filter.
        rows = await _run(conn, _VECTOR_SQL_EXACT, params)
    else:
        ef_search = await _raise_ef_search_for_unfiltered_ann_scan(conn, top_n)
        if trace is not None:
            trace["effective_ef_search"] = ef_search
        rows = await _run(conn, _VECTOR_SQL, params)
    if trace is not None:
        trace["per_leg_requested"] = top_n
        trace["dense_leg_count"] = len(rows)
    return rows


async def sparse_search(  # pylint: disable=too-many-arguments
    conn,
    query_text: str,
    tenant: str,
    top_n: int = 10,
    content_id: str | None = None,
    *,
    allowed_classifications: list[str],
    vector_namespace: str,
    from_ns: int | None = None,
    to_ns: int | None = None,
    source_type: str | None = None,
    trace: dict | None = None,
) -> list[dict]:
    rows = await _run(
        conn,
        _SPARSE_SQL,
        {
            "query_text": query_text,
            "or_query_text": _or_tsquery_text(query_text),
            "tenant": tenant,
            "vector_namespace": vector_namespace,
            "content_id": content_id,
            "top_n": top_n,
            "allowed_classifications": list(allowed_classifications),
            "from_ns": from_ns,
            "to_ns": to_ns,
            "source_type": source_type,
        },
    )
    if trace is not None:
        trace["sparse_leg_count"] = len(rows)
    return rows


async def hybrid_search(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    conn,
    query_text: str,
    embedding: list[float],
    tenant: str,
    top_n: int = 10,
    content_id: str | None = None,
    rrf_k: int = 60,
    *,
    allowed_classifications: list[str],
    vector_namespace: str,
    from_ns: int | None = None,
    to_ns: int | None = None,
    source_type: str | None = None,
    trace: dict | None = None,
) -> list[dict]:
    """Reciprocal Rank Fusion of dense vector + sparse keyword search, so exact-match terms (names,
    IDs, jersey numbers) aren't missed by embeddings alone.

    Both legs run in sequence on the caller's single connection. The query embedding is produced
    before any connection is checked out, so the only thing left to overlap would be two index scans,
    and buying that overlap with a second connection per query would halve how many queries the pool
    can serve at once.
    """
    candidate_pool = max(top_n * 5, 50)
    filters = {
        "allowed_classifications": allowed_classifications,
        "vector_namespace": vector_namespace,
        "from_ns": from_ns,
        "to_ns": to_ns,
        "source_type": source_type,
        "trace": trace,
    }
    dense = await vector_search(conn, embedding, tenant, candidate_pool, content_id, **filters)
    sparse = await sparse_search(conn, query_text, tenant, candidate_pool, content_id, **filters)

    fused: dict[tuple, dict] = {}
    for rank, chunk in enumerate(dense):
        key = (chunk["content_id"], chunk["chunk_id"])
        entry = fused.setdefault(key, chunk)
        entry["rrf_score"] = entry.get("rrf_score", 0.0) + 1.0 / (rrf_k + rank + 1)
        entry["dense_score"] = chunk["score"]
    for rank, chunk in enumerate(sparse):
        key = (chunk["content_id"], chunk["chunk_id"])
        entry = fused.setdefault(key, chunk)
        entry["rrf_score"] = entry.get("rrf_score", 0.0) + 1.0 / (rrf_k + rank + 1)
        entry["sparse_score"] = float(chunk["score"])

    if trace is not None:
        trace["fused_count"] = len(fused)
    ranked = sorted(fused.values(), key=lambda c: c["rrf_score"], reverse=True)[:top_n]
    for chunk in ranked:
        chunk["score"] = chunk.pop("rrf_score")
        chunk.setdefault("dense_score", None)
        chunk.setdefault("sparse_score", None)
    return ranked


async def get_index_state(
    conn,
    tenant: str,
    content_ids: list[str],
    chunk_id: str | None = None,
    *,
    vector_namespace: str,
) -> list[dict]:
    """How much of each asset is indexed, one aggregate row per asset in content_id order: how many
    moments exist, how many of those search can return, which vector namespaces and pipeline
    revisions built them, and what stretch of the timeline they cover. chunk_id narrows the same
    aggregate to one moment. Every asset asked about gets a row, including one this tenant holds
    nothing for."""
    if not content_ids:
        return []
    return await _run(
        conn,
        _INDEX_STATE_SQL,
        {
            "content_ids": list(content_ids),
            "tenant": tenant,
            "chunk_id": chunk_id,
            "vector_namespace": vector_namespace,
        },
    )


async def tenant_moment_count(conn, tenant: str) -> int:
    rows = await _run(conn, _TENANT_MOMENTS_SQL, {"tenant": tenant})
    return rows[0]["moments"]


async def job_assets(conn, tenant: str, job_id: str, limit: int) -> tuple[list[str], bool]:
    """The assets a job wrote moments of, at most `limit`, and whether there were more."""
    rows = await _run(conn, _JOB_ASSETS_SQL, {"tenant": tenant, "job_id": job_id, "limit": limit + 1})
    content_ids = [row["source_id"] for row in rows]
    return content_ids[:limit], len(content_ids) > limit


async def job_summary(conn, tenant: str, job_id: str) -> dict:
    """The job's index_chunk calls added up; zero counts when none was recorded in this tenant."""
    rows = await _run(conn, _JOB_SUMMARY_SQL, {"tenant": tenant, "job_id": job_id})
    return rows[0]


# How many candidates to rerank before truncating to the caller's top_n. Wider than top_n because a
# cross-encoder can only improve an ordering over candidates it was shown, and the ones past top_n are
# exactly the ones retrieval may have ranked too low - they cost a scored pair each, not caller context.
# Floored so a small top_n still gets a pool worth reranking, and capped because every extra candidate
# is another pair through the reranker, which is the slowest step of a query.
_RERANK_POOL_FACTOR = 3
_RERANK_POOL_MIN = 30
_RERANK_POOL_MAX = 100


def _rerank_pool_size(top_n: int) -> int:
    return min(max(top_n * _RERANK_POOL_FACTOR, _RERANK_POOL_MIN), _RERANK_POOL_MAX)


# How far apart in time two same-text sampled frames of one asset may be and still collapse as one
# shot. A sampled frame spans one frame duration, so frames of one shot are separated by the sampling
# interval less that duration: 2 s bridges interval sampling at 0.5 fps or faster. Not wider, because
# the same text returning after a longer gap is more likely the shot returning after a cutaway the
# pool did not retrieve. Only frames are bridged: a transcript segment or event spans its own
# measured range, so the same words spoken twice are two moments unless their spans touch.
_COLLAPSE_GAP_NS = 2_000_000_000


def _collapse_near_duplicates(ranked: list[dict]) -> list[dict]:
    """Collapse the near-duplicates one continuous shot produces: its sampled frames can get the same
    caption profile output and the same deduplicated label sentence, so without this a reranked pool
    can be one scene repeated across all of top_n instead of top_n distinct moments. Candidates of
    the same content_id and source_type collapse when their fused_caption is byte-identical and, in
    time order, each starts no later than the latest end of the run so far, plus _COLLAPSE_GAP_NS for
    video frames; a candidate of the same kind with other text in between breaks the run. Runs chain,
    so a merged span can cover frames the pool did not retrieve. The group's highest-ranked member
    survives as the
    representative, with start_ns/end_ns widened to the merged span and duplicate_count recording how
    many moments it stands for. Runs after reranking and before truncation, so the cross-encoder still
    sees the full, uncollapsed pool.

    The folded-in chunk keys are deliberately not carried: they are addresses of moments whose text is
    byte-identical to the representative's, so resolving one returns what the caller already has, and
    a list of sibling keys beside a start_ns invites the caller to treat them as addresses it can
    compose - which matches nothing and reports no error.
    """
    by_kind: dict[tuple[str, str], list[tuple[int, dict]]] = {}
    for rank, chunk in enumerate(ranked):
        by_kind.setdefault((chunk["content_id"], chunk["source_type"]), []).append((rank, chunk))

    groups: list[list[tuple[int, dict]]] = []
    for (_, source_type), members in by_kind.items():
        gap_ns = _COLLAPSE_GAP_NS if source_type == "video_frame" else 0
        in_time_order = sorted(members, key=lambda pair: pair[1]["source_range"].lower)

        current: list[tuple[int, dict]] = []
        run_upper = 0
        for rank, chunk in in_time_order:
            span = chunk["source_range"]
            if current:
                same_text = chunk["fused_caption"] == current[-1][1]["fused_caption"]
                if same_text and span.lower - run_upper <= gap_ns:
                    current.append((rank, chunk))
                    run_upper = max(run_upper, span.upper)
                    continue
                groups.append(current)
            current = [(rank, chunk)]
            run_upper = span.upper
        if current:
            groups.append(current)

    collapsed: list[tuple[int, dict]] = []
    for group in groups:
        best_rank, representative = min(group, key=lambda pair: pair[0])
        representative = dict(representative)
        if len(group) > 1:
            lowers = [c["source_range"].lower for _, c in group]
            uppers = [c["source_range"].upper for _, c in group]
            representative["source_range"] = Range(min(lowers), max(uppers), "[)")
        representative["duplicate_count"] = len(group)
        collapsed.append((best_rank, representative))

    collapsed.sort(key=lambda pair: pair[0])
    return [chunk for _, chunk in collapsed]


def new_trace(top_n: int) -> dict:
    """Diagnostics for search_trace, not part of the advertised tool result: how wide a pool was
    asked for, how many rows each leg was asked for and returned, how many distinct moments fusion
    and duplicate collapsing left, the effective hnsw.ef_search (unfiltered ANN path only), and
    whether the reranker answered or degraded - the things a degraded query needs explained after
    the fact. Created by the caller and passed through both phases, since the
    pool width is decided before retrieval and the reranker outcome is only known after it."""
    return {"pool_size": _rerank_pool_size(top_n)}


async def retrieve_candidates(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    conn,
    trace: dict,
    tenant: str,
    query_text: str,
    embedding: list[float],
    strategy: str = "hybrid",
    content_id: str | None = None,
    *,
    allowed_classifications: list[str],
    vector_namespace: str,
    from_ns: int | None = None,
    to_ns: int | None = None,
    source_type: str | None = None,
) -> list[dict]:
    """Retrieval half of a query, SQL only: strategy="dense" for pure cosine similarity,
    strategy="hybrid" (default) for RRF-fused dense+sparse. Returns the candidate pool in retrieval
    order, wider than the caller's top_n so rank_candidates has something to reorder.

    query_text and its embedding are both required, and the embedding is the caller's to produce -
    this function must not reach the model gateway, because it runs with a pooled connection held.
    There is no id+time-range lookup fallback here, that is retrieve_evidence's range mode.
    from_ns/to_ns/source_type narrow which moments are even candidates, evaluated in SQL alongside
    tenant/content_id/allowed_classifications - not applied afterwards to a wider result."""
    pool_size = trace["pool_size"]
    if strategy == "dense":
        return await vector_search(
            conn,
            embedding,
            tenant,
            pool_size,
            content_id,
            allowed_classifications=allowed_classifications,
            vector_namespace=vector_namespace,
            from_ns=from_ns,
            to_ns=to_ns,
            source_type=source_type,
            trace=trace,
        )
    if strategy == "hybrid":
        return await hybrid_search(
            conn,
            query_text,
            embedding,
            tenant,
            pool_size,
            content_id,
            allowed_classifications=allowed_classifications,
            vector_namespace=vector_namespace,
            from_ns=from_ns,
            to_ns=to_ns,
            source_type=source_type,
            trace=trace,
        )
    raise ValueError(f"unknown search strategy: {strategy!r} (expected 'dense' or 'hybrid')")


async def rank_candidates(
    query_text: str,
    candidates: list[dict],
    top_n: int,
    trace: dict,
    reranker: RerankModel | None = None,
) -> list[dict]:
    """Ranking half of a query: rerank the retrieved pool, collapse the near-duplicates one
    continuous shot produces, and cut to the caller's top_n. Takes no connection, because the
    reranker call is the slowest step of a query and holding one across it is what makes a slow
    reranker everyone else's problem too."""
    reranked = await rerank(query_text, candidates, trace=trace, model=reranker)
    collapsed = _collapse_near_duplicates(reranked)
    trace["after_collapse"] = len(collapsed)
    return collapsed[:top_n]
