# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A tool called without a tenant uses the deployment's DEFAULT_TENANT, resolved when the call runs.

Single-tenant deployments take their tenant from configuration, so a caller that omits it must land in
that tenant and never in a literal "default" baked into a signature. Each tool's storage step is
replaced so what is asserted is the tenant the handler passed down.
"""

import inspect

import pytest
import vectors
from fakes import FakeConnection, fake_acquire, handler
from media_payloads import captioned_frame_bundle

from search import config, contracts, delete, search_server

_TENANT = "single-tenant-demo"
_CONTENT_ID = "c" * 64
_TENANT_TOOLS = (
    "search",
    "retrieve_evidence",
    "get_index_state",
    "index_chunk",
    "reindex",
    "delete_content",
)


async def _no_moments(conn, tenant):
    return 0


@pytest.fixture
def seen(monkeypatch):
    """Every tenant a replaced storage step was handed, in call order."""
    tenants: list[str] = []
    monkeypatch.setattr(config, "DEFAULT_TENANT", _TENANT)
    monkeypatch.setattr(search_server.db, "acquire", fake_acquire(FakeConnection))

    async def fake_embed(text, profile, is_query=False):
        return vectors.constant()

    async def fake_embed_batch(texts, profile, is_query=False):
        return [vectors.constant() for _ in texts]

    async def fake_retrieve(conn, trace, tenant, **kwargs):
        tenants.append(tenant)
        return []

    async def fake_rank(query_text, candidates, top_n, trace, reranker=None):
        return []

    async def fake_trace(**fields):
        tenants.append(fields["tenant"])

    async def fake_resolve_moment(conn, content_id, chunk_id, tenant, **kwargs):
        tenants.append(tenant)

    async def fake_resolve_range(conn, content_id, from_ns, to_ns, tenant, **kwargs):
        tenants.append(tenant)
        return []

    async def fake_index_state(conn, tenant, content_ids, chunk_id, *, vector_namespace):
        tenants.append(tenant)
        return [
            {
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
            }
            for content_id in content_ids
        ]

    async def fake_log_read(conn, tenant, **kwargs):
        tenants.append(tenant)

    async def fake_ingest(conn, descriptor, tenant, embedding, classification, **kwargs):
        tenants.append(tenant)

    async def fake_create_record(conn, tenant, **kwargs):
        tenants.append(tenant)
        return "record-1"

    monkeypatch.setattr(search_server.sw, "create_indexing_record", fake_create_record)

    async def fake_queue_reindex(tenant, **kwargs):
        tenants.append(tenant)

    async def fake_delete(conn, tenant, **kwargs):
        tenants.append(tenant)
        return {"record_id": "record-1", "deleted": dict.fromkeys(delete.DELETED_TABLES, 0)}

    for name, fake in {
        "generate_embedding": fake_embed,
        "generate_embeddings_batched": fake_embed_batch,
        "retrieve_candidates": fake_retrieve,
        "rank_candidates": fake_rank,
        "_record_trace": fake_trace,
        "resolve_moment": fake_resolve_moment,
        "resolve_range": fake_resolve_range,
        "_get_index_state": fake_index_state,
        "ingest_chunk": fake_ingest,
        "queue_reindex": fake_queue_reindex,
        "_delete_content": fake_delete,
        "log_read": fake_log_read,
        "tenant_moment_count": _no_moments,
    }.items():
        monkeypatch.setattr(search_server, name, fake)
    return tenants


def _frame_bundle() -> dict:
    return captioned_frame_bundle("frm_default_tenant", 1_000_000_000, "A red car")


async def test_search_without_a_tenant_reads_and_traces_the_default_tenant(seen):
    await handler(search_server.search)(query="a red car")

    assert seen == [_TENANT, _TENANT]


@pytest.mark.parametrize("address", [{"chunk_id": "frame:x"}, {"from_ns": 0, "to_ns": 10}])
async def test_retrieve_evidence_without_a_tenant_reads_the_default_tenant(seen, address):
    await handler(search_server.retrieve_evidence)(content_id=_CONTENT_ID, **address)

    assert seen == [_TENANT, _TENANT], "both the read and its audit"


async def test_index_state_without_a_tenant_reads_and_reports_the_default_tenant(seen):
    state = await handler(search_server.get_index_state)(content_id=_CONTENT_ID)

    assert seen == [_TENANT, _TENANT], "both the read and its audit"
    assert state.tenant == _TENANT


async def test_index_chunk_without_a_tenant_writes_the_default_tenant(seen):
    result = await handler(search_server.index_chunk)(
        bundles=[_frame_bundle()],
        classification="public",
    )

    assert result.indexed == 1
    assert seen == [_TENANT, _TENANT], "both the call's record and its moment"


async def test_reindex_without_a_tenant_re_embeds_the_default_tenant(seen):
    await handler(search_server.reindex)()

    assert seen == [_TENANT]


async def test_delete_content_without_a_tenant_deletes_from_the_default_tenant(seen):
    result = await handler(search_server.delete_content)(content_id=_CONTENT_ID)

    assert seen == [_TENANT]
    assert result.tenant == _TENANT


async def test_an_explicit_tenant_still_wins(seen):
    await handler(search_server.get_index_state)(content_id=_CONTENT_ID, tenant="acme")

    assert seen == ["acme", "acme"]


def test_the_tenant_description_says_an_omitted_tenant_is_the_deployments_own():
    description = contracts.TENANT_DESCRIPTION

    assert "Omit it" in description
    assert "deployment's own tenant" in description
    assert '"default"' not in description


@pytest.mark.parametrize("tool", _TENANT_TOOLS)
def test_no_tool_hardcodes_a_tenant_default(tool):
    parameter = inspect.signature(handler(getattr(search_server, tool))).parameters["tenant"]

    assert parameter.default is None


def test_the_server_instructions_no_longer_name_a_literal_default_tenant():
    assert '"default"' not in search_server.INSTRUCTIONS
