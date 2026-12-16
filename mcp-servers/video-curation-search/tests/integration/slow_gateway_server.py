# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Serves the real search application under uvicorn, in its own process, for the shutdown tests.

Only the gateway is replaced: the query embedding prints EMBEDDING_STARTED, then waits
SLOW_EMBED_S, so a test knows a call is in flight before it sends SIGTERM. The reranker passes its
pool through. The database is the one the PG* variables name.

Usage: python slow_gateway_server.py <port>, with src and tests on PYTHONPATH.
"""

import asyncio
import os
import sys

import uvicorn
import vectors

from search import search as search_module
from search import search_server

EMBEDDING_STARTED = "EMBEDDING_STARTED"


async def slow_embed(text, profile, is_query=False):
    print(EMBEDDING_STARTED, flush=True)
    await asyncio.sleep(float(os.environ["SLOW_EMBED_S"]))
    return vectors.constant()


async def passthrough(query_text, candidates, trace=None, model=None):
    return candidates


if __name__ == "__main__":
    search_server.generate_embedding = slow_embed
    search_module.rerank = passthrough
    uvicorn.run(search_server.app, host="127.0.0.1", port=int(sys.argv[1]), log_level="info", access_log=False)
