# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""generate_embeddings_batched batches many texts into as few gateway round trips as possible,
bounded by a per-request cap, and maps each result back to its input position by the gateway's
own `index` field rather than assuming the response preserves input order.

Also where the time one embedding may take is pinned. A per-request timeout alone does not bound
this module: the shrink retries after a rejection are serial, so one text could take that timeout
multiplied by the retry count, and a batch's per-text fallback multiplies it again by the batch size.
The operation budget is what caps the sequence, and a text that exhausts it has to be reported as
that text's own failure so the rest of the batch still comes back.
"""

import asyncio
import json as json_module
from typing import Any

import httpx
import pytest

from search import embeddings as embeddings_module
from search.profiles import default_embedding_profile


class _Response:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _embed(monkeypatch, payloads, texts, embedding_dim=3):
    monkeypatch.setattr(embeddings_module.config, "EMBEDDING_DIM", embedding_dim)
    requests: list[dict] = []
    responses = list(payloads)

    async def fake_post(self, url, headers=None, json: Any = None, timeout: Any = None):
        requests.append({"url": url, "headers": headers or {}, "json": json or {}, "timeout": timeout})
        return _Response(responses.pop(0))

    monkeypatch.setattr(embeddings_module.httpx.AsyncClient, "post", fake_post)
    return requests, asyncio.run(embeddings_module.generate_embeddings_batched(texts, default_embedding_profile()))


def test_more_texts_than_the_batch_cap_split_into_multiple_requests(monkeypatch):
    texts = [f"text {i}" for i in range(70)]
    batch_1 = {"data": [{"index": i, "embedding": [float(i)] * 3} for i in range(64)]}
    batch_2 = {"data": [{"index": i, "embedding": [float(i)] * 3} for i in range(6)]}

    requests, results = _embed(monkeypatch, [batch_1, batch_2], texts)

    assert len(requests) == 2
    assert len(requests[0]["json"]["input"]) == 64
    assert len(requests[1]["json"]["input"]) == 6
    assert [r[0] if isinstance(r, list) else r for r in results] == [float(i % 64) for i in range(70)]


def test_results_are_mapped_by_the_gateways_own_index_not_response_order(monkeypatch):
    # The gateway returns embeddings out of order - generate_embeddings_batched must still place
    # each one at its own input's position, not the position it appeared in the response.
    payload = {
        "data": [
            {"index": 2, "embedding": [2.0]},
            {"index": 0, "embedding": [0.0]},
            {"index": 1, "embedding": [1.0]},
        ]
    }

    _, results = _embed(monkeypatch, [payload], ["a", "b", "c"], embedding_dim=1)

    assert results == [[0.0], [1.0], [2.0]]


def test_empty_input_makes_no_gateway_call(monkeypatch):
    requests, results = _embed(monkeypatch, [], [])
    assert results == []
    assert not requests


def test_a_batches_own_failure_is_reported_for_every_text_in_that_batch_only(monkeypatch):
    monkeypatch.setattr(embeddings_module.config, "EMBEDDING_DIM", 3)
    texts = [f"text {i}" for i in range(70)]
    batch_2 = {"data": [{"index": i, "embedding": [float(i)] * 3} for i in range(6)]}

    async def fake_post(self, url, headers=None, json: Any = None, timeout: Any = None):
        if len(json["input"]) == 64:
            raise httpx.ConnectError("gateway unreachable")
        return _Response(batch_2)

    monkeypatch.setattr(embeddings_module.httpx.AsyncClient, "post", fake_post)
    results = asyncio.run(embeddings_module.generate_embeddings_batched(texts, default_embedding_profile()))

    assert all(isinstance(r, httpx.ConnectError) for r in results[:64])
    assert all(isinstance(r, list) for r in results[64:])


def test_a_batch_rejected_as_too_long_is_retried_one_text_at_a_time(monkeypatch):
    """The gateway's rejection of a batch does not say which item overflowed, so isolation falls
    back to embedding each of that batch's texts individually - only the actual oversized one(s)
    fail, and the rest still succeed."""
    monkeypatch.setattr(embeddings_module.config, "EMBEDDING_DIM", 3)
    long_text = " ".join(f"word{i}" for i in range(700))
    texts = ["short one", long_text, "short two"]

    context_length_error = (
        400,
        {
            "error": {
                "message": (
                    "This model's maximum context length is 512 tokens. However, you requested 0 output "
                    "tokens and your prompt contains at least 700 input tokens, for a total of at least "
                    "700 tokens."
                )
            }
        },
    )
    responses = [
        context_length_error,  # the whole batch, sent together
        (200, {"data": [{"index": 0, "embedding": [1.0, 1.0, 1.0]}]}),  # "short one", isolated
        context_length_error,  # long_text's own isolated attempt, still too long on its own
        (200, {"data": [{"index": 0, "embedding": [2.0, 2.0, 2.0]}]}),  # long_text, shortened
        (200, {"data": [{"index": 0, "embedding": [3.0, 3.0, 3.0]}]}),  # "short two", isolated
    ]
    call_log: list[dict] = []

    async def fake_post(self, url, headers=None, json: Any = None, timeout: Any = None):
        call_log.append(json)
        status_code, payload = responses.pop(0)
        return _Response(payload, status_code=status_code)

    monkeypatch.setattr(embeddings_module.httpx.AsyncClient, "post", fake_post)

    results = asyncio.run(embeddings_module.generate_embeddings_batched(texts, default_embedding_profile()))

    assert results == [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]]
    # Call 0: the whole batch together. Calls 1-4: per-item isolation, in order - "short one",
    # long_text (unshortened, still too long on its own), long_text's shortened retry, "short two".
    assert len(call_log[0]["input"]) == 3
    assert call_log[2]["input"] == long_text
    assert call_log[3]["input"] != long_text  # the long text's own retry was shortened


def test_a_batch_and_a_single_text_carry_their_own_request_timeouts(monkeypatch):
    """A batch of up to 64 texts is legitimately slower than one text, so the two are bounded
    separately - one number covering both would either cut batches short or leave a single embedding
    waiting far longer than it should."""
    monkeypatch.setattr(embeddings_module.config, "EMBEDDING_DIM", 1)
    timeouts: list[float] = []

    async def fake_post(self, url, headers=None, json: Any = None, timeout: Any = None):
        timeouts.append(timeout)
        if isinstance(json["input"], list):
            return _Response({"error": {"message": "input too long"}}, status_code=400)
        return _Response({"data": [{"index": 0, "embedding": [1.0]}]})

    monkeypatch.setattr(embeddings_module.httpx.AsyncClient, "post", fake_post)

    asyncio.run(embeddings_module.generate_embeddings_batched(["a", "b"], default_embedding_profile()))

    assert timeouts[0] == embeddings_module.config.EMBEDDING_BATCH_HTTP_TIMEOUT_S
    assert timeouts[1:] == [embeddings_module.config.EMBEDDING_HTTP_TIMEOUT_S] * 2


def test_the_operation_budget_stops_the_shrink_retries_rather_than_multiplying_the_timeout(monkeypatch):
    """The retries after a too-long rejection are serial, so without a budget over the whole
    sequence one text costs the request timeout once per attempt. The budget cuts it off part-way
    through instead of letting a pathological input run the retries out."""
    monkeypatch.setattr(embeddings_module.config, "EMBEDDING_DIM", 1)
    monkeypatch.setattr(embeddings_module.config, "EMBEDDING_BUDGET_S", 0.2)
    attempts = 0

    async def slow_rejection(self, url, headers=None, json=None, timeout=None):
        nonlocal attempts
        attempts += 1
        await asyncio.sleep(0.08)
        return _Response({"error": {"message": "input too long"}}, status_code=400)

    monkeypatch.setattr(embeddings_module.httpx.AsyncClient, "post", slow_rejection)
    long_text = " ".join(f"word{i}" for i in range(700))

    with pytest.raises(TimeoutError):
        asyncio.run(embeddings_module.generate_embedding(long_text, default_embedding_profile()))

    # 1 + _MAX_SHRINK_ATTEMPTS requests would fit if only each request were bounded; the budget ends
    # the sequence before it gets there.
    assert 0 < attempts < 1 + embeddings_module._MAX_SHRINK_ATTEMPTS


def test_a_text_that_spends_its_budget_fails_alone_and_the_batch_still_returns(monkeypatch):
    """Reported as that text's own exception, like any other per-text failure: aborting the call
    would discard the texts that embedded perfectly well beside it, and index_chunk's per-bundle
    report is built from exactly these entries."""
    monkeypatch.setattr(embeddings_module.config, "EMBEDDING_DIM", 1)
    texts = ["short one", "the one that never answers", "short two"]

    async def fake_post(self, url, headers=None, json: Any = None, timeout: Any = None):
        if isinstance(json["input"], list):
            return _Response({"error": {"message": "input too long"}}, status_code=400)
        if json["input"] == "the one that never answers":
            raise TimeoutError("the embedding budget was spent on this text")
        return _Response({"data": [{"index": 0, "embedding": [1.0]}]})

    monkeypatch.setattr(embeddings_module.httpx.AsyncClient, "post", fake_post)

    results = asyncio.run(embeddings_module.generate_embeddings_batched(texts, default_embedding_profile()))

    assert results[0] == [1.0] and results[2] == [1.0]
    assert isinstance(results[1], TimeoutError)


class _UnparseableResponse(_Response):
    def json(self):
        raise json_module.JSONDecodeError("Expecting value", "<html>", 0)


def _vec(value):
    return [value, value, value]


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"data": [{"index": 0, "embedding": _vec(0.0)}]}, id="missing-item"),
        pytest.param(
            {
                "data": [
                    {"index": 0, "embedding": _vec(0.0)},
                    {"index": 1, "embedding": _vec(1.0)},
                    {"index": 2, "embedding": _vec(2.0)},
                ]
            },
            id="extra-item",
        ),
        pytest.param(
            {
                "data": [
                    {"index": 0, "embedding": _vec(0.0)},
                    {"index": 0, "embedding": _vec(1.0)},
                ]
            },
            id="duplicate-index",
        ),
        pytest.param(
            {
                "data": [
                    {"index": 0, "embedding": _vec(0.0)},
                    {"index": 2, "embedding": _vec(1.0)},
                ]
            },
            id="out-of-range-index",
        ),
        pytest.param(
            {
                "data": [
                    {"index": 0, "embedding": _vec(0.0)},
                    {"index": -1, "embedding": _vec(1.0)},
                ]
            },
            id="negative-index",
        ),
        pytest.param(
            {
                "data": [
                    {"index": 0, "embedding": _vec(0.0)},
                    {"index": True, "embedding": _vec(1.0)},
                ]
            },
            id="boolean-index",
        ),
        pytest.param(
            {
                "data": [
                    {"index": 0, "embedding": _vec(0.0)},
                    {"embedding": _vec(1.0)},
                ]
            },
            id="no-index",
        ),
        pytest.param(
            {
                "data": [
                    {"index": 0, "embedding": _vec(0.0)},
                    {"index": 1, "embedding": None},
                ]
            },
            id="null-vector",
        ),
        pytest.param(
            {
                "data": [
                    {"index": 0, "embedding": _vec(0.0)},
                    {"index": 1, "embedding": [1.0, float("nan"), 1.0]},
                ]
            },
            id="nan-component",
        ),
        pytest.param(
            {
                "data": [
                    {"index": 0, "embedding": _vec(0.0)},
                    {"index": 1, "embedding": [1.0, float("inf"), 1.0]},
                ]
            },
            id="infinite-component",
        ),
        pytest.param(
            {
                "data": [
                    {"index": 0, "embedding": _vec(0.0)},
                    {"index": 1, "embedding": [1.0, "1.0", 1.0]},
                ]
            },
            id="string-component",
        ),
        pytest.param(
            {
                "data": [
                    {"index": 0, "embedding": _vec(0.0)},
                    {"index": 1, "embedding": [1.0, 1.0]},
                ]
            },
            id="wrong-dimension",
        ),
        pytest.param({"data": [{"index": 0, "embedding": _vec(0.0)}, "not an item"]}, id="non-object-item"),
        pytest.param({"data": {"index": 0}}, id="data-not-a-list"),
        pytest.param({"error": "no data key"}, id="no-data"),
        pytest.param(["not", "an", "object"], id="non-object-body"),
    ],
)
def test_an_unusable_batch_reply_fails_every_text_in_the_batch_instead_of_leaving_gaps(
    monkeypatch,
    payload,
):
    """A missing position must not stay None, because the writers do not treat None as a failure and a
    text with no vector would be recorded as embedded. A reply that cannot be matched one vector to one
    input is not trusted for any of them."""
    _, results = _embed(monkeypatch, [payload], ["a", "b"])

    assert len(results) == 2
    assert all(isinstance(r, Exception) for r in results)


def test_a_non_json_batch_reply_is_a_per_text_failure_not_a_crash(monkeypatch):
    monkeypatch.setattr(embeddings_module.config, "EMBEDDING_DIM", 3)

    async def fake_post(self, url, headers=None, json: Any = None, timeout: Any = None):
        return _UnparseableResponse(None)

    monkeypatch.setattr(embeddings_module.httpx.AsyncClient, "post", fake_post)

    results = asyncio.run(embeddings_module.generate_embeddings_batched(["a", "b"], default_embedding_profile()))

    assert all(isinstance(r, embeddings_module.MalformedEmbeddingResponse) for r in results)


def test_an_unusable_reply_to_one_batch_does_not_fail_the_next(monkeypatch):
    texts = [f"text {i}" for i in range(70)]
    incomplete = {"data": [{"index": i, "embedding": _vec(float(i))} for i in range(63)]}
    complete = {"data": [{"index": i, "embedding": _vec(float(i))} for i in range(6)]}

    _, results = _embed(monkeypatch, [incomplete, complete], texts)

    assert all(isinstance(r, embeddings_module.MalformedEmbeddingResponse) for r in results[:64])
    assert results[64:] == [_vec(float(i)) for i in range(6)]


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(_Response({"data": []}), id="empty"),
        pytest.param(
            _Response(
                {
                    "data": [
                        {"index": 0, "embedding": _vec(0.0)},
                        {"index": 1, "embedding": _vec(1.0)},
                    ]
                }
            ),
            id="two-for-one",
        ),
        pytest.param(_Response({"data": [{"index": 0, "embedding": [float("nan")] * 3}]}), id="nan"),
        pytest.param(_UnparseableResponse(None), id="non-json"),
    ],
)
def test_an_unusable_single_text_reply_raises_instead_of_returning_a_vector(monkeypatch, response):
    monkeypatch.setattr(embeddings_module.config, "EMBEDDING_DIM", 3)

    async def fake_post(self, url, headers=None, json: Any = None, timeout: Any = None):
        return response

    monkeypatch.setattr(embeddings_module.httpx.AsyncClient, "post", fake_post)

    with pytest.raises(embeddings_module.MalformedEmbeddingResponse):
        asyncio.run(embeddings_module.generate_embedding("a", default_embedding_profile()))
