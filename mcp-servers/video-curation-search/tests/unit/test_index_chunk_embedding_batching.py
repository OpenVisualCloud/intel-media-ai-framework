# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""index_chunk must not await one embedding call per bundle, serially: an asset sampled at 1 fps for
ten minutes would cost 600 sequential gateway round trips inside one MCP call. This asserts the real
embeddings.generate_embeddings_batched path is called a bounded number of times regardless of how
many bundles are indexed in one call, not once per bundle - fuse_chunk/ingest_chunk themselves are
replaced (as in test_index_chunk_tool.py) so this test is only about round-trip count, not fusion
or persistence.
"""

import httpx
import vectors
from fakes import FakeConnection, FakeGateway, fake_acquire, fake_fusion, handler

from search import embeddings as embeddings_module
from search import search_server

index_chunk_tool = handler(search_server.index_chunk)

CONTENT_ID = "d" * 64


def _without_indexing_records(monkeypatch):
    async def create(conn, **kwargs):
        return "record-1"

    async def outcome(conn, record_id, outcome):
        return None

    monkeypatch.setattr(search_server.sw, "create_indexing_record", create)
    monkeypatch.setattr(search_server.sw, "record_outcome", outcome)


async def test_many_bundles_in_one_call_cost_a_bounded_number_of_gateway_round_trips(monkeypatch):
    connection = FakeConnection()
    written: list[dict] = []

    def fake_fuse(bundle):
        return {
            "content_id": CONTENT_ID,
            "chunk_id": bundle["at"],
            "fused_caption": f"caption for {bundle['at']}",
        }

    async def fake_ingest(conn, descriptor, tenant, embedding, classification, **kwargs):
        written.append({"descriptor": descriptor, "embedding": embedding})
        return 1

    gateway = FakeGateway(
        {
            "data": [{"index": i, "embedding": vectors.constant()} for i in range(20)],
        }
    )

    monkeypatch.setattr(search_server.db, "acquire", fake_acquire(lambda: connection))
    _without_indexing_records(monkeypatch)
    fake_fusion(monkeypatch, fake_fuse)
    monkeypatch.setattr(search_server, "ingest_chunk", fake_ingest)
    monkeypatch.setattr(embeddings_module.httpx, "AsyncClient", gateway)

    bundles = [{"at": f"pts_{i}"} for i in range(20)]
    result = await index_chunk_tool(bundles=bundles, classification="public")

    assert result.indexed == 20
    assert len(written) == 20
    # 20 bundles, one batch (well under the 64-per-batch cap) - one gateway round trip, not 20.
    assert len(gateway.requests) == 1
    assert len(gateway.requests[0]["json"]["input"]) == 20


async def test_a_batch_wide_embedding_failure_fails_only_the_bundles_in_that_batch(monkeypatch):
    """A batch's own HTTP failure is reported per bundle rather than raised, matching every other
    failure mode index_chunk already isolates - one bad batch must not lose bundles that fused
    successfully."""
    connection = FakeConnection()
    written: list[dict] = []

    def fake_fuse(bundle):
        return {
            "content_id": CONTENT_ID,
            "chunk_id": bundle["at"],
            "fused_caption": f"caption for {bundle['at']}",
        }

    async def fake_ingest(conn, descriptor, tenant, embedding, classification, **kwargs):
        written.append(descriptor)
        return 1

    gateway = FakeGateway(error=httpx.ConnectError("gateway unreachable"))

    monkeypatch.setattr(search_server.db, "acquire", fake_acquire(lambda: connection))
    _without_indexing_records(monkeypatch)
    fake_fusion(monkeypatch, fake_fuse)
    monkeypatch.setattr(search_server, "ingest_chunk", fake_ingest)
    monkeypatch.setattr(embeddings_module.httpx, "AsyncClient", gateway)

    result = await index_chunk_tool(bundles=[{"at": "pts_0"}, {"at": "pts_1"}], classification="public")

    assert (result.indexed, result.failed) == (0, 2)
    assert not written
    assert all("embedding failed" in (entry.reason or "") for entry in result.results)
    assert {entry.reason_code for entry in result.results} == {"embedding_failed"}


async def test_an_incomplete_embedding_reply_reports_failures_and_writes_nothing(monkeypatch):
    """The gateway answering with fewer vectors than bundles must not leave the unanswered ones
    without a vector yet handed to the writer, which would record them as indexed and embedded
    while search could never find them."""
    connection = FakeConnection()
    written: list[dict] = []

    def fake_fuse(bundle):
        return {
            "content_id": CONTENT_ID,
            "chunk_id": bundle["at"],
            "fused_caption": f"caption for {bundle['at']}",
        }

    async def fake_ingest(conn, descriptor, tenant, embedding, classification, **kwargs):
        written.append(descriptor)
        return 1

    gateway = FakeGateway({"data": [{"index": 0, "embedding": vectors.constant()}]})

    monkeypatch.setattr(search_server.db, "acquire", fake_acquire(lambda: connection))
    _without_indexing_records(monkeypatch)
    fake_fusion(monkeypatch, fake_fuse)
    monkeypatch.setattr(search_server, "ingest_chunk", fake_ingest)
    monkeypatch.setattr(embeddings_module.httpx, "AsyncClient", gateway)

    result = await index_chunk_tool(bundles=[{"at": "pts_0"}, {"at": "pts_1"}], classification="public")

    assert (result.indexed, result.failed) == (0, 2)
    assert not written
    assert all("embedding failed" in (r.reason or "") for r in result.results)
