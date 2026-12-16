# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Numbers quoted in advertised text must equal the constants the code enforces.

A tool description is read by a calling model that plans around what it says, so a figure left
behind after a constant changes misleads it silently. Each assertion below derives the sentence's
figure from the constant itself.
"""

import asyncio

from fastmcp import Client

from search import contracts, retrieve, search_server
from search import search as search_module


def _description(name: str) -> str:
    async def collect():
        async with Client(search_server.mcp) as client:
            return {tool.name: tool for tool in await client.list_tools()}

    description = asyncio.run(collect())[name].description
    assert description is not None
    return " ".join(description.split())


def test_search_quotes_its_real_rerank_pool():
    description = _description("search")
    factor, floor, ceiling = (
        search_module._RERANK_POOL_FACTOR,
        search_module._RERANK_POOL_MIN,
        search_module._RERANK_POOL_MAX,
    )
    floor_top_n = floor // factor

    assert f"{floor} moments for any top_n up to {floor_top_n}" in description
    assert "three times top_n" in description and factor == 3
    assert f"up to {ceiling}" in description


def test_index_chunk_quotes_its_real_bundle_ceiling():
    assert f"calls of up to {contracts.MAX_BUNDLES_PER_CALL} entries" in _description("index_chunk")


def test_retrieve_evidence_quotes_its_real_default_page():
    assert f"{retrieve.DEFAULT_WINDOW_LIMIT} by default" in _description("retrieve_evidence")
