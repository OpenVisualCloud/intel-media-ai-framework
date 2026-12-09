# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""create_text_embedding exists so a vector is inspectable when a search result is surprising, which
only helps if the answer says which model produced it and whether the text survived intact: a vector
alone reveals neither, and a silently truncated one describes the opening of what was passed.

Those three facts are the whole answer for almost every call, and they are four orders of magnitude
smaller than the thousand floats beside them - floats a reader cannot do anything with by reading. So the
vector is opt-in, and the tests below hold both halves of that: the report always arrives, the numbers
only when asked for.

Whether a text needs shortening is discovered from the gateway's own rejection rather than guessed
from a fixed word count, so `truncated` reports what actually happened, not a prediction.

Every answered call leaves a read_audit row naming the model call, with a digest of the text rather
than the text itself, and a call whose audit cannot be written returns an error instead of the vector.
"""

import asyncio
import hashlib
import json

import httpx
import pytest
import vectors
from fakes import FakeConnection, FakeGateway, fake_acquire, handler

from search import config, embeddings, search_server
from search.profiles import default_embedding_profile
from search.trace import RecordNotWritten

create_embedding_tool = handler(search_server.create_text_embedding)

VECTOR = vectors.constant()


@pytest.fixture(autouse=True)
def audits(monkeypatch):
    """Record the audit each call writes, on a fake connection; set `error` to refuse it."""

    class Recorded(list):
        error = None

        def refuse(self, error):
            self.error = error

    connection = FakeConnection()
    recorded = Recorded()

    async def fake_log_read(conn, **kwargs):
        assert conn is connection
        if recorded.error is not None:
            raise recorded.error
        recorded.append(kwargs)

    monkeypatch.setattr(search_server.db, "acquire", fake_acquire(lambda: connection))
    monkeypatch.setattr(search_server, "log_read", fake_log_read)
    return recorded


@pytest.fixture
def gateway(monkeypatch):
    """Answer the embedding call with a canned vector, and hand back the request that was made."""

    def install(vector=VECTOR):
        fake = FakeGateway({"data": [{"index": 0, "embedding": vector}]})
        monkeypatch.setattr(embeddings.httpx, "AsyncClient", fake)
        return fake

    return install


def test_the_vector_travels_with_the_model_that_produced_it(gateway):
    """Vectors from different embedding models are not comparable, so the model is part of the answer
    rather than something a caller has to remember."""
    gateway()

    result = asyncio.run(create_embedding_tool(text="a framed painting on a wall", include_vector=True))

    assert result.embedding == VECTOR
    assert result.model == config.EMBEDDING_MODEL
    assert result.truncated is False


def test_the_report_arrives_without_the_numbers_unless_they_were_asked_for(gateway):
    """The model, the dimension and whether the text was truncated are what a caller reads to diagnose
    a surprising search result. The floats are what it would compute with, and nothing can be read
    off them, so they are opt-in: the default answer is the same diagnosis at a fraction of its size."""
    gateway()

    result = asyncio.run(create_embedding_tool(text="a framed painting on a wall"))

    assert result.embedding is None
    assert result.dim == len(VECTOR)
    assert result.model == config.EMBEDDING_MODEL
    assert result.truncated is False


def test_the_dimension_is_reported_the_same_way_whether_the_vector_travels_or_not(gateway):
    """dim is what makes the omission safe to act on: a dimension mismatch against the index is the
    usual reason to reach for this tool, and answering it must not require shipping the vector to
    count it."""
    gateway()

    omitted = asyncio.run(create_embedding_tool(text="a framed painting"))
    included = asyncio.run(create_embedding_tool(text="a framed painting", include_vector=True))

    assert included.embedding is not None
    assert omitted.dim == included.dim == len(included.embedding)


def test_a_normal_length_text_is_sent_whole_and_not_reported_as_truncated(gateway):
    fake = gateway()

    result = asyncio.run(create_embedding_tool(text="a short piece of text"))

    assert result.truncated is False
    assert len(fake.requests) == 1


def test_an_oversized_text_is_shortened_to_the_gateways_own_real_limit_and_reported_as_truncated(monkeypatch):
    """The limit is discovered from the gateway's own rejection, not guessed up front - the second,
    successful attempt is what actually reached the model, and it is shorter than the first."""
    fake = FakeGateway(
        responses=[
            (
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
            ),
            (200, {"data": [{"index": 0, "embedding": VECTOR}]}),
        ]
    )
    monkeypatch.setattr(embeddings.httpx, "AsyncClient", fake)
    long_text = " ".join(f"word{i}" for i in range(700))

    result = asyncio.run(create_embedding_tool(text=long_text))

    assert result.truncated is True
    assert len(fake.requests) == 2
    first_words = fake.requests[0]["json"]["input"].split()
    second_words = fake.requests[1]["json"]["input"].split()
    assert len(first_words) == 700  # sent whole first, not pre-truncated
    assert len(second_words) < len(first_words)


def test_an_unrecognized_rejection_falls_back_to_the_static_word_limit(monkeypatch):
    """A 400 whose body doesn't match the known pattern (a different gateway/backend's own wording)
    still degrades to something embeddable instead of an unbounded retry or an opaque failure."""
    fake = FakeGateway(
        responses=[
            (400, {"error": {"message": "input too long"}}),
            (200, {"data": [{"index": 0, "embedding": VECTOR}]}),
        ]
    )
    monkeypatch.setattr(embeddings.httpx, "AsyncClient", fake)
    long_text = " ".join(f"word{i}" for i in range(400))

    result = asyncio.run(create_embedding_tool(text=long_text))

    assert result.truncated is True
    assert len(fake.requests[1]["json"]["input"].split()) == 350


def test_the_embedding_request_names_the_model_and_carries_the_key(gateway, monkeypatch):
    fake = gateway()
    monkeypatch.setattr(config, "LITELLM_BASE_URL", "http://gateway.example/")
    monkeypatch.setattr(config, "LITELLM_API_KEY", "sk-test")

    asyncio.run(embeddings.generate_embedding("a framed painting", default_embedding_profile()))

    request = fake.request
    # The trailing slash on the configured base URL must not produce a double slash in the path.
    assert request["url"] == "http://gateway.example/v1/embeddings"
    assert request["headers"]["Authorization"] == "Bearer sk-test"
    assert request["json"]["model"] == config.EMBEDDING_MODEL
    assert request["timeout"] == config.EMBEDDING_HTTP_TIMEOUT_S


def test_an_unreachable_embedding_service_raises_rather_than_returning_nothing(monkeypatch):
    """The one failure this server does not degrade: an empty result would be indistinguishable from
    "nothing matched", so search's contract promises an error instead."""
    monkeypatch.setattr(embeddings.httpx, "AsyncClient", FakeGateway(error=httpx.ConnectError("no route to host")))

    with pytest.raises(httpx.HTTPError):
        asyncio.run(embeddings.generate_embedding("a framed painting", default_embedding_profile()))


def test_query_embeddings_carry_bge_prefix_for_bge_models(gateway, monkeypatch):
    """BGE models use query/passage asymmetry - queries get the instruction prefix."""
    fake = gateway()
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")

    asyncio.run(embeddings.generate_embedding("a painting", default_embedding_profile(), is_query=True))

    assert fake.request["json"]["input"].startswith("Represent this sentence for searching relevant passages: ")
    assert "a painting" in fake.request["json"]["input"]


def test_query_embeddings_omit_prefix_for_non_bge_models(gateway, monkeypatch):
    """The BGE instruction is model-specific and breaks other embedders."""
    fake = gateway()
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "openai/text-embedding-3-small")

    asyncio.run(embeddings.generate_embedding("a painting", default_embedding_profile(), is_query=True))

    assert fake.request["json"]["input"] == "a painting"


def test_passage_embeddings_never_carry_prefix(gateway, monkeypatch):
    """Passage embeddings must not carry the query prefix, even for BGE models."""
    fake = gateway()
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")

    asyncio.run(embeddings.generate_embedding("a painting", default_embedding_profile(), is_query=False))

    assert fake.request["json"]["input"] == "a painting"


def test_a_new_model_family_gets_its_prefix_from_the_table_alone(gateway, monkeypatch):
    """The query-instruction table is what makes a new model family supportable without touching
    embeddings.py itself - adding an entry is enough."""
    fake = gateway()
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "intfloat/e5-large-v2")
    monkeypatch.setattr(config, "EMBEDDING_QUERY_PREFIXES", {"intfloat/e5-": "query: "})

    asyncio.run(embeddings.generate_embedding("a painting", default_embedding_profile(), is_query=True))

    assert fake.request["json"]["input"] == "query: a painting"


@pytest.mark.security
def test_every_call_is_audited_as_a_model_call_with_a_digest_of_its_text(gateway, audits):
    gateway()
    text = "a framed painting on a wall"

    result = asyncio.run(create_embedding_tool(text=text, job_id="job-embed", tenant="acme"))

    (audit,) = audits
    assert audit == {
        "tool": "create_text_embedding",
        "tenant": "acme",
        "job_id": "job-embed",
        "source_id": None,
        "request": {
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "text_length": len(text),
            "include_vector": False,
            "model": config.EMBEDDING_MODEL,
            "dim": result.dim,
            "truncated": False,
        },
        "exposed": [],
        "found": True,
    }


@pytest.mark.security
def test_the_audit_never_keeps_the_text_itself(gateway, audits):
    gateway()

    asyncio.run(create_embedding_tool(text="the quarterly figures nobody may see"))

    assert "quarterly" not in json.dumps(audits[0])


def test_an_omitted_tenant_is_audited_under_the_deployment_default(gateway, audits, monkeypatch):
    gateway()
    monkeypatch.setattr(config, "DEFAULT_TENANT", "deployment-tenant")

    asyncio.run(create_embedding_tool(text="a framed painting"))

    assert (audits[0]["tenant"], audits[0]["job_id"]) == ("deployment-tenant", None)


@pytest.mark.security
def test_an_embedding_whose_audit_cannot_be_written_is_withheld(gateway, audits):
    gateway()
    audits.refuse(RuntimeError("database refused the row"))

    with pytest.raises(RecordNotWritten, match="create_text_embedding could not record its audit"):
        asyncio.run(create_embedding_tool(text="a framed painting", include_vector=True))


@pytest.mark.security
def test_a_model_call_that_failed_leaves_no_audit(monkeypatch, audits):
    monkeypatch.setattr(
        embeddings.httpx,
        "AsyncClient",
        FakeGateway(error=httpx.ConnectError("gateway down")),
    )

    with pytest.raises(Exception):
        asyncio.run(create_embedding_tool(text="a framed painting"))

    assert audits == []
