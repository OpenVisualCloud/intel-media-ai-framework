# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Index state coverage must be computed numerically, not lexicographically on chunk_key.

chunk_key is a string derived from source_pts_ns, and string ordering breaks at magnitude boundaries:
"pts_1000000000" sorts before "pts_999000000" lexicographically, even though 1_000_000_000 ns is the
later instant. The state summary reports the covered span rather than a row per moment, so the failure
this guards has moved from a wrongly-ordered list to a wrongly-bounded span - taken from the time_span
column itself, where the values are integers and a decade boundary means nothing.
"""

import vectors

from search import config, search

_CURRENT_NAMESPACE = config.vector_namespace()


async def test_index_state_covers_the_span_by_time_not_by_chunk_key_string_order(conn):
    source_id = "a" * 64

    await conn.execute(
        """
        INSERT INTO source_asset (source_id, tenant, classification) VALUES (%s, %s, 'public')
        """,
        (source_id, "default"),
    )

    await conn.execute(
        """
        INSERT INTO fusion_chunk (source_id, chunk_key, tenant, time_span, fused_text, source_type, classification)
        VALUES
            (%s, 'pts_999000000', 'default', int8range(999000000, 1000000000), 'first', 'video_frame', 'public'),
            (%s, 'pts_1500000000', 'default', int8range(1500000000, 1600000000), 'third', 'video_frame', 'public'),
            (%s, 'pts_1000000000', 'default', int8range(1000000000, 1100000000), 'second', 'video_frame', 'public')
        """,
        (source_id, source_id, source_id),
    )

    await conn.commit()

    (state,) = await search.get_index_state(conn, "default", [source_id], vector_namespace=config.vector_namespace())

    assert state["moment_count"] == 3
    # The earliest lower bound and the latest upper bound, regardless of how the keys sort as strings.
    assert (state["covered_from_ns"], state["covered_to_ns"]) == (999_000_000, 1_600_000_000)
    assert state["source_type_counts"] == {"video_frame": 3}


async def test_index_state_counts_only_moments_search_can_return(conn):
    """The rows exist, so moment_count sees all three; only one carries a built embedding, so that is
    the count that answers whether search will find this asset. A vector alone is not enough: the
    stale row here carries one under the current namespace, as a model change reverted part-way
    through a reindex leaves it, so retrieval can match it, yet reindex still has it queued and it
    must not be reported as searchable.

    Written under its own tenant, not "default": pg_container is session-scoped and shared, and the
    stale row this test needs is exactly what reindex's tenant-wide stale count scans for.
    """
    source_id = "b" * 64
    tenant = "index-state-counts"

    await conn.execute(
        "INSERT INTO source_asset (source_id, tenant, classification) VALUES (%s, %s, 'public')", (source_id, tenant)
    )
    await conn.execute(
        f"""
        INSERT INTO fusion_chunk
            (source_id, chunk_key, tenant, time_span, fused_text, source_type, embed_status,
             embed_model, embedding, vector_namespace, classification,
             {vectors.CONFIGURATION_COLUMNS})
        VALUES
            (%s, 'pts_0', %s, int8range(0, 1000000000), 'built', 'video_frame',
             'embedded', 'BAAI/bge-base-en-v1.5', %s::vector, %s, 'public', {vectors.CONFIGURATION_VALUES}),
            (%s, 'pts_1000000000', %s, int8range(1000000000, 2000000000), 'queued',
             'video_frame', 'pending', NULL, NULL, 'default', 'public', {vectors.CONFIGURATION_VALUES}),
            (%s, 'segment_0', %s, int8range(0, 2000000000), 'superseded',
             'transcript_segment', 'stale', 'BAAI/bge-base-en-v1.5', %s::vector, %s, 'public',
             {vectors.CONFIGURATION_VALUES})
        """,
        (
            source_id,
            tenant,
            str(vectors.constant()),
            _CURRENT_NAMESPACE,
            source_id,
            tenant,
            source_id,
            tenant,
            str(vectors.constant(0.2)),
            _CURRENT_NAMESPACE,
        ),
    )

    (state,) = await search.get_index_state(conn, tenant, [source_id], vector_namespace=config.vector_namespace())

    assert state["moment_count"] == 3
    assert state["searchable"] == 1
    assert (state["pending"], state["stale"]) == (1, 1)
    assert state["vector_namespaces"] == [_CURRENT_NAMESPACE]
    assert state["index_versions"] == [1]
    assert state["source_type_counts"] == {"video_frame": 2, "transcript_segment": 1}


async def test_a_moment_embedded_under_another_model_is_not_counted_as_searchable(conn):
    """Both retrieval legs match only vectors in the deployment's current namespace, so a row embedded
    and marked done under a model the deployment no longer queries with is invisible to search. The
    count must agree with what search actually returns, or an asset reads as findable while every
    query for it comes back empty."""
    source_id = "c" * 64
    tenant = "index-state-namespace"
    vector = str(vectors.constant())

    await conn.execute(
        "INSERT INTO source_asset (source_id, tenant, classification) VALUES (%s, %s, 'public')", (source_id, tenant)
    )
    await conn.execute(
        f"""
        INSERT INTO fusion_chunk
            (source_id, chunk_key, tenant, time_span, fused_text, source_type, embed_status,
             embed_model, embedding, vector_namespace, classification,
             {vectors.CONFIGURATION_COLUMNS})
        VALUES
            (%s, 'pts_0', %s, int8range(0, 1000000000), 'current', 'video_frame',
             'embedded', %s, %s::vector, %s, 'public', {vectors.CONFIGURATION_VALUES}),
            (%s, 'pts_1000000000', %s, int8range(1000000000, 2000000000), 'previous model',
             'video_frame', 'embedded', 'retired-model', %s::vector, 'retired-model@768', 'public',
             {vectors.CONFIGURATION_VALUES}),
            (%s, 'pts_2000000000', %s, int8range(2000000000, 3000000000), 'never namespaced',
             'video_frame', 'embedded', %s, %s::vector, 'default', 'public', {vectors.CONFIGURATION_VALUES})
        """,
        (
            source_id,
            tenant,
            config.EMBEDDING_MODEL,
            vector,
            _CURRENT_NAMESPACE,
            source_id,
            tenant,
            vector,
            source_id,
            tenant,
            config.EMBEDDING_MODEL,
            vector,
        ),
    )

    (state,) = await search.get_index_state(conn, tenant, [source_id], vector_namespace=config.vector_namespace())
    found = await search.vector_search(
        conn,
        vectors.constant(),
        tenant,
        top_n=10,
        content_id=source_id,
        allowed_classifications=["public"],
        vector_namespace=config.vector_namespace(),
    )

    assert state["moment_count"] == 3
    assert state["searchable"] == 1
    assert [row["chunk_id"] for row in found] == ["pts_0"]
    assert state["searchable"] == sum(1 for row in found if row["embed_status"] == "embedded")


async def test_retrieval_matches_a_stale_moment_by_namespace_and_never_counts_it_searchable(conn):
    """reindex marks a row stale and leaves its vector and namespace in place until it re-embeds it,
    and retrieval matches on namespace rather than status. A stale row still carrying a superseded
    model's vector is therefore absent from both legs, while one whose vector is under the current
    namespace, as a model change reverted part-way through a reindex leaves it, is still matched.
    Neither is counted as searchable, since reindex still has both queued."""
    source_id = "d" * 64
    tenant = "index-state-stale-namespace"
    vector = str(vectors.constant())

    await conn.execute(
        "INSERT INTO source_asset (source_id, tenant, classification) VALUES (%s, %s, 'public')", (source_id, tenant)
    )
    await conn.execute(
        f"""
        INSERT INTO fusion_chunk
            (source_id, chunk_key, tenant, time_span, fused_text, source_type, embed_status,
             embed_model, embedding, vector_namespace, classification,
             {vectors.CONFIGURATION_COLUMNS})
        VALUES
            (%s, 'pts_0', %s, int8range(0, 1000000000), 'harbour crane', 'video_frame',
             'stale', 'retired-model', %s::vector, 'retired-model@768', 'public', {vectors.CONFIGURATION_VALUES}),
            (%s, 'pts_1000000000', %s, int8range(1000000000, 2000000000), 'harbour crane',
             'video_frame', 'stale', %s, %s::vector, %s, 'public', {vectors.CONFIGURATION_VALUES})
        """,
        (source_id, tenant, vector, source_id, tenant, config.EMBEDDING_MODEL, vector, _CURRENT_NAMESPACE),
    )

    dense = await search.vector_search(
        conn,
        vectors.constant(),
        tenant,
        top_n=10,
        content_id=source_id,
        allowed_classifications=["public"],
        vector_namespace=config.vector_namespace(),
    )
    sparse = await search.sparse_search(
        conn,
        "harbour crane",
        tenant,
        top_n=10,
        content_id=source_id,
        allowed_classifications=["public"],
        vector_namespace=config.vector_namespace(),
    )
    (state,) = await search.get_index_state(conn, tenant, [source_id], vector_namespace=config.vector_namespace())

    assert [row["chunk_id"] for row in dense] == ["pts_1000000000"]
    assert [row["chunk_id"] for row in sparse] == ["pts_1000000000"]
    assert (state["moment_count"], state["searchable"], state["stale"]) == (2, 0, 2)


async def test_index_state_answers_for_an_asset_this_tenant_holds_nothing_for(conn):
    """One row out of an aggregate over zero rows, which is what makes "never ingested here" answerable
    without a special case: the same shape, all zeros, rather than an empty result the caller has to
    interpret before it can act."""
    (state,) = await search.get_index_state(conn, "default", ["f" * 64], vector_namespace=config.vector_namespace())

    assert state["moment_count"] == 0
    assert (state["covered_from_ns"], state["covered_to_ns"]) == (None, None)
    assert state["vector_namespaces"] == [] and state["index_versions"] == []
    assert state["source_type_counts"] == {}
