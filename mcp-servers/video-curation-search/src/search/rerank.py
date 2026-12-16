# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Cross-encoder reranking of retrieved candidates, via a reranker model served by the gateway.

Called only by search.py, which reranks every query's candidate pool before truncating it to the
caller's top_n; there is no separate rerank tool, so this is not a public entry point.

Async rather than blocking, because the search handler awaits it inside the server's event loop - a
blocking call here would stall every other in-flight request for the duration of the reranker call.
It runs with no database connection held, so a slow reranker costs latency on its own query only.

If the reranker is unavailable the candidates are returned in their original order with no
rerank_score, so a query degrades to retrieval ranking instead of failing. The request timeout is
what makes that reachable in the case that matters most: a reranker that accepts the connection and
then never answers is otherwise indistinguishable from one that is merely slow.

A reply is used only when it scores every candidate exactly once. Anything less - an empty list, a
candidate left out or scored twice, an index outside the pool, a score that is not a finite number,
a body that is not JSON - degrades the same way, since ordering by a partial reply would silently
drop or duplicate candidates the query did retrieve.
"""

import logging
import math
from typing import cast

import httpx

from . import config
from .profiles import RerankModel, rerank_model

logger = logging.getLogger(__name__)


class _MalformedRerankReply(ValueError):
    pass


def _scores_by_candidate(payload, pool_size: int) -> list[float]:
    results = payload["results"]
    if not isinstance(results, list) or len(results) != pool_size:
        raise _MalformedRerankReply("reply does not score every candidate exactly once")
    scores: list[float | None] = [None] * pool_size
    for result in results:
        index, score = result["index"], result["relevance_score"]
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < pool_size:
            raise _MalformedRerankReply(f"invalid candidate index {index!r}")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise _MalformedRerankReply(f"invalid relevance score {score!r}")
        if scores[index] is not None:
            raise _MalformedRerankReply(f"candidate {index} scored twice")
        scores[index] = score
    return cast(list[float], scores)


async def rerank(
    query_text: str,
    candidates: list[dict],
    trace: dict | None = None,
    model: RerankModel | None = None,
) -> list[dict]:
    """model is the reranker the search chose, the deployment default when omitted.

    trace, when given, is set to one of "answered" (the reranker scored the pool), "degraded"
    (transport/service failure - the reranker was unreachable) or "malformed" (a 200 response whose
    body didn't have the shape expected) under trace["reranker_outcome"], so a caller logging the
    query can tell the two passthrough cases apart instead of both looking like "no rerank_score".
    trace["reranker_model"] is set only on "answered" - one value for the whole pool, since one call
    scores every candidate with the same model, not a per-candidate fact.
    """
    if not candidates:
        return []
    if model is None:
        model = rerank_model(None)
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{config.LITELLM_BASE_URL}/v1/rerank",
                headers={"Authorization": f"Bearer {config.LITELLM_API_KEY}"},
                json={
                    "model": model.model,
                    "query": query_text,
                    "documents": [c["fused_caption"] for c in candidates],
                },
                timeout=config.RERANK_HTTP_TIMEOUT_S,
            )
            response.raise_for_status()
            scores = _scores_by_candidate(response.json(), len(candidates))

        ordered = sorted(
            ({**candidate, "rerank_score": score} for candidate, score in zip(candidates, scores)),
            key=lambda c: c["rerank_score"],
            reverse=True,
        )
        if trace is not None:
            trace["reranker_outcome"] = "answered"
            trace["reranker_model"] = model.model
        return ordered
    except httpx.HTTPError:
        logger.warning("reranker %s unavailable, passing candidates through unranked", model.model)
        if trace is not None:
            trace["reranker_outcome"] = "degraded"
        return candidates
    except (KeyError, TypeError, ValueError):
        logger.warning(
            "reranker %s returned a malformed response, passing candidates through unranked",
            model.model,
        )
        if trace is not None:
            trace["reranker_outcome"] = "malformed"
        return candidates
