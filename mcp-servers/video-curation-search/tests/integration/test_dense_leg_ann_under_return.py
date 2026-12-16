# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Guards against the dense leg's under-return against a real HNSW index: pgvector's default
hnsw.ef_search (40) bounds how many candidates the ANN scan considers *before* any WHERE predicate
is applied, so a post-scan filter (here, allowed_classifications - fusion_chunk.classification has
no index of its own) can silently drop a chunk that is the only possible right answer for that
filter, even though its own embedding is a genuinely close match.

At this test's scale (3001 rows), Postgres's planner normally prefers a plan that touches every
row exactly (via fusion_chunk's other indexes covering `tenant`) over the HNSW scan, which
would sidestep this entirely regardless of whether vector_search is correct, and the problem
grows with corpus size, so it does not appear in small-corpus testing. The alternate indexes are
dropped for the duration of each test (inside
the same rolled-back transaction the `conn` fixture already uses) to stand in for a corpus large
enough that the planner would choose the HNSW path on cost alone - the regime where this failure occurs.

Needs a real Postgres with the HNSW index actually built and populated - a fake cursor returns
whatever rows a test hands it and can't exercise an ANN scan's own under-return.
"""

import random

import vectors

from search import config
from search import search as search_module

_VECTOR_NAMESPACE = vectors.namespace()
_SOURCE_ID = "e" * 64
_RESTRICTED_SOURCE_ID = "r" * 64

_INSERT_SOURCE_SQL = """
INSERT INTO source_asset (source_id, tenant, classification)
VALUES (%(source_id)s, %(tenant)s, %(classification)s)
ON CONFLICT (tenant, source_id) DO NOTHING;
"""

_INSERT_CHUNK_SQL = f"""
INSERT INTO fusion_chunk
    (source_id, chunk_key, tenant, source_type, time_span, fused_text, embedding,
     vector_namespace, embed_status, classification, embed_model, {vectors.CONFIGURATION_COLUMNS})
VALUES
    (%(source_id)s, %(chunk_key)s, %(tenant)s, 'video_frame', int8range(%(start_ns)s, %(end_ns)s),
     %(fused_text)s, %(embedding)s, %(vector_namespace)s, 'embedded', %(classification)s,
     '{config.EMBEDDING_MODEL}', {vectors.CONFIGURATION_VALUES});
"""


_unit_vector = vectors.unit
_near = vectors.near


async def _force_the_ann_path(conn) -> None:
    """Stand in for corpus scale: at a few thousand rows, the btree index behind
    UNIQUE (tenant, source_id, chunk_key) and the GiST index led by tenant both cover `tenant`
    cheaply enough that Postgres correctly avoids the lossy ANN path altogether. Both are dropped
    inside this same transaction, which the `conn` fixture rolls back at teardown, so no other test
    sees this change."""
    await conn.execute("ANALYZE fusion_chunk;")
    await conn.execute("DROP INDEX fusion_chunk_source_time_idx;")
    await conn.execute("ALTER TABLE fusion_chunk DROP CONSTRAINT fusion_chunk_tenant_source_id_chunk_key_key;")
    await conn.execute("SET LOCAL enable_seqscan = off;")


async def test_classification_filtered_dense_leg_still_finds_a_row_crowded_out_of_default_ef_search(
    conn,
):
    rng = random.Random(0)
    query_vector = _unit_vector(rng)

    await conn.execute(
        _INSERT_SOURCE_SQL,
        {"source_id": _SOURCE_ID, "tenant": "default", "classification": "public"},
    )
    await conn.execute(
        _INSERT_SOURCE_SQL,
        {"source_id": _RESTRICTED_SOURCE_ID, "tenant": "default", "classification": "restricted"},
    )

    # A crowd of chunks classified "public" (so allowed_classifications=["restricted"] below never
    # matches them), each an almost-exact match for the
    # query vector - filling every slot pgvector's HNSW scan can see under the default ef_search=40
    # before classification is even considered.
    background_rows = [
        {
            "source_id": _SOURCE_ID,
            "chunk_key": f"bg_{i}",
            "tenant": "default",
            "start_ns": i * 1_000_000_000,
            "end_ns": i * 1_000_000_000 + 500_000_000,
            "fused_text": "background filler content",
            "embedding": _near(query_vector, rng, noise=0.01),
            "vector_namespace": _VECTOR_NAMESPACE,
            "classification": "public",
        }
        for i in range(3000)
    ]
    async with conn.cursor() as cur:
        await cur.executemany(_INSERT_CHUNK_SQL, background_rows)

    # The target: the only "restricted" chunk, on an asset of its own because classification
    # belongs to the asset, and a genuinely close match for the query (noise=0.05, still
    # cosine-similar) - but every one of the 3000 background rows above is a tighter match, so it
    # never enters the unfiltered top-40 pgvector's default ef_search allows.
    await conn.execute(
        _INSERT_CHUNK_SQL,
        {
            "source_id": _RESTRICTED_SOURCE_ID,
            "chunk_key": "target_1",
            "tenant": "default",
            "start_ns": 0,
            "end_ns": 500_000_000,
            "fused_text": "the one true answer",
            "embedding": _near(query_vector, rng, noise=0.05),
            "vector_namespace": _VECTOR_NAMESPACE,
            "classification": "restricted",
        },
    )
    # ANALYZE sees this transaction's own uncommitted inserts, and no commit is needed - keep this
    # transaction uncommitted so the `conn` fixture's teardown rollback still isolates this test.
    await _force_the_ann_path(conn)

    rows = await search_module.vector_search(
        conn,
        query_vector,
        tenant="default",
        top_n=200,
        allowed_classifications=["restricted"],
        vector_namespace=config.vector_namespace(),
    )

    # allowed_classifications=["restricted"] matches exactly one row, and that row is a genuinely
    # close cosine match for the query - vector_search must find it even though 3000 tighter
    # "public" matches would otherwise fill the HNSW scan's default ef_search=40 candidate window
    # before classification is ever considered.
    assert [row["chunk_id"] for row in rows] == ["target_1"]


async def test_content_id_scoped_dense_leg_finds_its_only_row_even_as_the_worst_cosine_match(conn):
    """A content_id-scoped search(content_id=X) must find X's own chunk even if none of the
    corpus's global nearest neighbours belong to X - vector_search's content_id
    branch never touches the ANN index at all, so this holds regardless of how good or bad a match
    the target embedding is, unlike the classification case above which still depends on ef_search.
    """
    rng = random.Random(1)
    query_vector = _unit_vector(rng)

    await conn.execute(
        _INSERT_SOURCE_SQL,
        {"source_id": "background_asset", "tenant": "default", "classification": "public"},
    )
    await conn.execute(
        _INSERT_SOURCE_SQL,
        {"source_id": "target_asset", "tenant": "default", "classification": "public"},
    )

    background_rows = [
        {
            "source_id": "background_asset",
            "chunk_key": f"bg_{i}",
            "tenant": "default",
            "start_ns": i * 1_000_000_000,
            "end_ns": i * 1_000_000_000 + 500_000_000,
            "fused_text": "background filler content",
            "embedding": _near(query_vector, rng, noise=0.01),
            "vector_namespace": _VECTOR_NAMESPACE,
            "classification": "public",
        }
        for i in range(3000)
    ]
    async with conn.cursor() as cur:
        await cur.executemany(_INSERT_CHUNK_SQL, background_rows)

    # The target: the only chunk under its own content_id, deliberately the worst possible cosine
    # match in the whole corpus (the query vector's negation) - a brute-force scan of just this
    # asset's own rows still finds it, since content_id already narrows the universe to one row.
    await conn.execute(
        _INSERT_CHUNK_SQL,
        {
            "source_id": "target_asset",
            "chunk_key": "target_1",
            "tenant": "default",
            "start_ns": 0,
            "end_ns": 500_000_000,
            "fused_text": "the one true answer",
            "embedding": [-v for v in query_vector],
            "vector_namespace": _VECTOR_NAMESPACE,
            "classification": "public",
        },
    )

    rows = await search_module.vector_search(
        conn,
        query_vector,
        tenant="default",
        top_n=200,
        content_id="target_asset",
        allowed_classifications=["public"],
        vector_namespace=config.vector_namespace(),
    )

    assert [row["chunk_id"] for row in rows] == ["target_1"]


async def test_tenant_filtered_dense_leg_returns_only_the_callers_tenant_and_still_fills_top_n(conn):
    """Another tenant's vectors, every one a tighter match for the query than any of the caller's,
    fill the HNSW scan's first candidate window; the caller must still get a full top_n, all of it
    their own."""
    rng = random.Random(2)
    query_vector = _unit_vector(rng)
    for tenant in ("ann-neighbour", "ann-caller"):
        await conn.execute(_INSERT_SOURCE_SQL, {"source_id": _SOURCE_ID, "tenant": tenant, "classification": "public"})

    def rows_for(tenant: str, count: int, noise: float) -> list[dict]:
        return [
            {
                "source_id": _SOURCE_ID,
                "chunk_key": f"{tenant}_{i}",
                "tenant": tenant,
                "start_ns": i * 1_000_000_000,
                "end_ns": i * 1_000_000_000 + 500_000_000,
                "fused_text": f"{tenant} content",
                "embedding": _near(query_vector, rng, noise=noise),
                "vector_namespace": _VECTOR_NAMESPACE,
                "classification": "public",
            }
            for i in range(count)
        ]

    async with conn.cursor() as cur:
        await cur.executemany(_INSERT_CHUNK_SQL, rows_for("ann-neighbour", 3000, noise=0.01))
        await cur.executemany(_INSERT_CHUNK_SQL, rows_for("ann-caller", 60, noise=0.05))
    await _force_the_ann_path(conn)

    rows = await search_module.vector_search(
        conn,
        query_vector,
        tenant="ann-caller",
        top_n=50,
        allowed_classifications=["public"],
        vector_namespace=config.vector_namespace(),
    )

    assert len(rows) == 50
    assert all(row["chunk_id"].startswith("ann-caller_") for row in rows)
