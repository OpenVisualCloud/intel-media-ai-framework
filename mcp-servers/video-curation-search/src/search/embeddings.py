"""Text -> embedding via a LiteLLM gateway.

Called in-process by ingest.py, search.py and reindex.py, so there is exactly one embedding call
path and one network hop (this process -> gateway). Embedding is a library call rather than a
separate service because such a service would add a hop to every ingested chunk and every query
while holding no state of its own.
"""

import asyncio
import math
import re

import httpx

from . import config
from .db import EmbeddingDimensionMismatch

# Parses the model's real token limit out of a too-long-input rejection. The rejection's own
# token-count figure is deliberately not parsed too: only the limit is trusted, and a safe size is
# found by retrying smaller inputs instead of computing one from a reported count.
_CONTEXT_LENGTH_ERROR_RE = re.compile(r"maximum context length is (\d+) tokens")

# One retry per halving, capped so a pathological input can't retry forever.
_MAX_SHRINK_ATTEMPTS = 4

# Fallback starting point when a 400's body doesn't match the pattern above (an unrecognized
# gateway/backend wording). Conservative for English WordPiece at ~1.3 tokens/word.
_MAX_EMBEDDING_INPUT_WORDS = 350


def embedding_configuration() -> dict:
    """How this deployment builds a stored vector, recorded beside it so a vector is never compared
    with one built differently."""
    return {
        "vector_namespace": config.vector_namespace(),
        "embed_model": config.EMBEDDING_MODEL,
        "embed_model_revision": config.EMBEDDING_MODEL_REVISION or None,
        "embed_dim": config.EMBEDDING_DIM,
        "embed_query_prefix": config.embedding_query_prefix(),
        "embed_document_prefix": config.EMBEDDING_DOCUMENT_PREFIX,
        "embed_max_input_words": _MAX_EMBEDDING_INPUT_WORDS,
    }


def _parse_context_length_limit(response: httpx.Response) -> int | None:
    try:
        message = response.json()["error"]["message"]
    except (KeyError, TypeError, ValueError):
        return None
    match = _CONTEXT_LENGTH_ERROR_RE.search(message)
    return int(match.group(1)) if match is not None else None


class MalformedEmbeddingResponse(ValueError):
    """The gateway answered, but not with exactly one usable vector per input sent."""


def _assert_dimension(embedding: list[float]) -> None:
    if len(embedding) != config.EMBEDDING_DIM:
        raise EmbeddingDimensionMismatch(
            f"embedding gateway returned a {len(embedding)}-dim vector for "
            f"EMBEDDING_MODEL={config.EMBEDDING_MODEL!r}, but config.EMBEDDING_DIM is "
            f"{config.EMBEDDING_DIM}."
        )


def _valid_vector(embedding) -> list[float]:
    if not isinstance(embedding, list) or not all(
        isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
        for x in embedding
    ):
        raise MalformedEmbeddingResponse("embedding gateway returned a non-numeric or non-finite vector")
    _assert_dimension(embedding)
    return embedding


def _parse_embeddings(response: httpx.Response, expected: int) -> list[list[float]]:
    """Return one vector per input, in input order, or raise.

    A partial answer is rejected as a whole rather than filled in: a position the gateway left out,
    named twice, or named outside the request cannot be attributed to an input, and a vector written
    against the wrong text or no vector at all would be recorded as a successful embedding.
    """
    try:
        data = response.json()["data"]
    except (KeyError, TypeError, ValueError) as exc:
        raise MalformedEmbeddingResponse(f"embedding gateway returned an unreadable reply: {exc!r}") from exc
    if not isinstance(data, list) or len(data) != expected:
        count = len(data) if isinstance(data, list) else "no"
        raise MalformedEmbeddingResponse(
            f"embedding gateway returned {count} embeddings for {expected} inputs"
        )
    vectors: list[list[float] | None] = [None] * expected
    for item in data:
        index = item.get("index") if isinstance(item, dict) else None
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < expected:
            raise MalformedEmbeddingResponse(f"embedding gateway returned an invalid index {index!r}")
        if vectors[index] is not None:
            raise MalformedEmbeddingResponse(f"embedding gateway returned index {index} twice")
        vectors[index] = _valid_vector(item.get("embedding"))
    return vectors


async def _post_embeddings(input_value, timeout: float) -> httpx.Response:
    async with httpx.AsyncClient() as client:
        return await client.post(
            f"{config.LITELLM_BASE_URL.rstrip('/')}/v1/embeddings",
            headers={"Authorization": f"Bearer {config.LITELLM_API_KEY}"},
            json={"model": config.EMBEDDING_MODEL, "input": input_value},
            timeout=timeout,
        )


async def _embed_one_with_retry(text: str, timeout: float | None = None) -> tuple[list[float], bool]:
    """Send one text as-is; if the gateway rejects it as too long for the model's real context
    window, retry with it repeatedly halved until it fits or the retry budget runs out - discovered
    from the rejection itself, not a limit guessed up front. Returns (embedding, was_shortened).

    The whole sequence is bounded, not just each request in it: the shrink retries are serial, so a
    per-request timeout alone would let one embedding take that timeout multiplied by the retry
    count. Raises TimeoutError once the operation budget is spent, whichever request it was in.
    """
    if timeout is None:
        timeout = config.EMBEDDING_HTTP_TIMEOUT_S
    async with asyncio.timeout(config.EMBEDDING_BUDGET_S):
        return await _embed_one_shrinking_on_reject(text, timeout)


async def _embed_one_shrinking_on_reject(text: str, timeout: float) -> tuple[list[float], bool]:
    response = await _post_embeddings(text, timeout)
    if response.status_code != 400:
        response.raise_for_status()
        return _parse_embeddings(response, 1)[0], False

    max_tokens = _parse_context_length_limit(response)
    words = text.split()
    keep = max_tokens // 2 if max_tokens is not None else _MAX_EMBEDDING_INPUT_WORDS
    keep = max(1, min(keep, len(words) - 1)) if len(words) > 1 else 1

    for _ in range(_MAX_SHRINK_ATTEMPTS):
        response = await _post_embeddings(" ".join(words[:keep]), timeout)
        if response.status_code != 400 or keep <= 1:
            break
        keep = max(1, keep // 2)
    response.raise_for_status()
    return _parse_embeddings(response, 1)[0], True


def _prefixed(text: str, is_query: bool) -> str:
    prefix = config.embedding_query_prefix() if is_query else config.EMBEDDING_DOCUMENT_PREFIX
    return prefix + text


async def generate_embedding(text: str, is_query: bool = False) -> list[float]:
    embedding, _ = await _embed_one_with_retry(_prefixed(text, is_query))
    return embedding


async def generate_embedding_reporting_truncation(
    text: str, is_query: bool = False,
) -> tuple[list[float], bool]:
    """Like generate_embedding, but also reports whether the gateway's real limit forced a
    shortened retry - for create_text_embedding, which exists so a caller can inspect what actually
    happened to their text rather than trust a prediction made before the call.
    """
    return await _embed_one_with_retry(_prefixed(text, is_query))


# Caps how many texts ride in one request, independent of any single text's own length limit -
# an unbounded batch trades many round trips for one request large enough to time out or be rejected.
# Public because a caller that writes as it embeds sizes its own work groups to match, so one group
# is one round trip.
MAX_BATCH_SIZE = 64


async def generate_embeddings_batched(
    texts: list[str], is_query: bool = False,
) -> list[list[float] | Exception]:
    """Embeds many texts in as few gateway round trips as possible. Embedding per bundle, serially,
    would make a long asset cost one sequential network round trip per moment inside a single MCP
    call. Returns one entry per input text, in the same order - either
    that text's embedding, or the exception that failed it, so one bad batch does not lose bundles
    from a different batch. A batch rejected as too long is retried one text at a time, since the
    rejection doesn't say which item overflowed - only the actual oversized text(s) then fail.

    A text whose own embedding budget runs out is recorded as that text's failure like any other,
    rather than aborting the call, so the caller still gets a per-text report. Total time is
    therefore proportional to how many texts a single call may carry, which is what bounds it.
    """
    if not texts:
        return []
    inputs = [_prefixed(text, is_query) for text in texts]

    results: list[list[float] | Exception] = [None] * len(texts)
    for start in range(0, len(inputs), MAX_BATCH_SIZE):
        batch = inputs[start:start + MAX_BATCH_SIZE]
        try:
            response = await _post_embeddings(batch, timeout=config.EMBEDDING_BATCH_HTTP_TIMEOUT_S)
            if response.status_code == 400:
                for offset, text in enumerate(batch):
                    try:
                        embedding, _ = await _embed_one_with_retry(text)
                        results[start + offset] = embedding
                    except (httpx.HTTPError, TimeoutError, MalformedEmbeddingResponse,
                            EmbeddingDimensionMismatch) as exc:
                        results[start + offset] = exc
                continue
            response.raise_for_status()
            results[start:start + len(batch)] = _parse_embeddings(response, len(batch))
        except (httpx.HTTPError, TimeoutError, MalformedEmbeddingResponse,
                EmbeddingDimensionMismatch) as exc:
            for offset in range(len(batch)):
                results[start + offset] = exc
    return results
