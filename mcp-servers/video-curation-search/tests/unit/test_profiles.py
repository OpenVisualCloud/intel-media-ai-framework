# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Which models a tenant's index is built with, and the order the selection takes its locks in.

The SQL itself is exercised against real Postgres in tests/integration/test_model_selection.py; these
tests hold the profile arithmetic and the statement order that makes a selection and an indexed
moment exclude each other.
"""

import pytest
import vectors
from fakes import FakeConnection

from search import config, ingest, profiles

pytestmark = pytest.mark.real_profile_reads

_OTHER = "BAAI/bge-large-en-v1.5"


@pytest.fixture(autouse=True)
def second_embedding_model(monkeypatch):
    """A model beside the default, as an operator offers one through EMBEDDING_MODELS."""
    monkeypatch.setitem(config.EMBEDDING_MODELS, _OTHER, ("", config.EMBEDDING_DIM))


def test_the_default_profile_follows_the_deployments_own_settings(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_MODEL_REVISION", "rev-9")

    profile = profiles.default_embedding_profile()

    assert (profile.model, profile.revision, profile.dim) == (
        config.EMBEDDING_MODEL,
        "rev-9",
        config.EMBEDDING_DIM,
    )
    assert profile.namespace == config.vector_namespace()
    assert profile.configuration()["embed_model_revision"] == "rev-9"


def test_an_offered_model_takes_its_listed_revision_and_its_familys_prefix(monkeypatch):
    monkeypatch.setitem(config.EMBEDDING_MODELS, _OTHER, ("rev-l", config.EMBEDDING_DIM))

    profile = profiles.embedding_profile(_OTHER)

    assert profile.namespace == f"{_OTHER}@rev-l@{config.EMBEDDING_DIM}"
    assert profile.query_prefix == "Represent this sentence for searching relevant passages: "
    assert profile.configuration() == {
        "vector_namespace": profile.namespace,
        "embed_model": _OTHER,
        "embed_model_revision": "rev-l",
        "embed_dim": config.EMBEDDING_DIM,
        "embed_query_prefix": profile.query_prefix,
        "embed_document_prefix": "",
        "embed_max_input_words": profiles.MAX_EMBEDDING_INPUT_WORDS,
    }


def test_an_unpinned_model_is_recorded_without_a_revision():
    assert profiles.embedding_profile(_OTHER).configuration()["embed_model_revision"] is None


@pytest.mark.security
def test_a_model_not_offered_names_the_ones_that_are():
    with pytest.raises(profiles.ModelNotOffered, match=f"{config.EMBEDDING_MODEL}, {_OTHER}"):
        profiles.embedding_profile("BAAI/bge-small-en-v1.5")


@pytest.mark.security
def test_the_reranker_is_the_default_unless_one_is_named(monkeypatch):
    monkeypatch.setattr(config, "RERANK_MODEL_REVISION", "rev-r")

    assert profiles.rerank_model(None) == profiles.RerankModel(config.RERANK_MODEL, "rev-r")
    assert profiles.rerank_model("BAAI/bge-reranker-v2-m3").model == "BAAI/bge-reranker-v2-m3"
    with pytest.raises(profiles.ModelNotOffered, match="BAAI/bge-reranker-v2-m3"):
        profiles.rerank_model("BAAI/bge-reranker-large")


async def test_a_tenant_without_a_row_uses_the_default_and_one_with_a_row_its_model():
    assert await profiles.tenant_embedding_profile(FakeConnection((("model",), [])), "a") == (
        profiles.default_embedding_profile()
    )
    assert (await profiles.tenant_embedding_profile(FakeConnection((("model",), [(_OTHER,)])), "b")).model == _OTHER


async def test_a_moment_takes_the_shared_lock_before_reading_the_model():
    """In separate statements: a read in the same statement as the lock would use a snapshot taken
    before the lock was granted, and miss a selection that committed while it waited."""
    connection = FakeConnection(((), [()]), (("model",), [(_OTHER,)]))

    namespace = await profiles.hold_embedding_profile(connection, "acme")

    assert namespace == profiles.embedding_profile(_OTHER).namespace
    assert "pg_advisory_xact_lock_shared" in connection.executed[0][0]
    assert "FROM tenant_embedding_profile" in connection.executed[1][0]


async def test_a_selection_takes_the_exclusive_lock_then_checks_the_index_is_empty():
    connection = FakeConnection(
        ((), [()]),
        (("model",), []),
        (("count",), [(0,)]),
        (("exists",), [(False,)]),
        ((), []),
        (("record_id",), [("rec-1",)]),
    )

    outcome = await profiles.select_embedding_model(connection, "acme", _OTHER, "job-1")

    statements = [sql for sql, _ in connection.executed]
    assert "pg_advisory_xact_lock(" in statements[0]
    assert "FROM fusion_chunk" in statements[2] and "FROM reindex_run" in statements[3]
    assert "INSERT INTO tenant_embedding_profile" in statements[4]
    assert "INSERT INTO embedding_selection_record" in statements[5]
    assert connection.params_of(4)["job_id"] == "job-1"
    assert outcome == {
        "model": _OTHER,
        "previous_model": config.EMBEDDING_MODEL,
        "changed": True,
        "vector_namespace": profiles.embedding_profile(_OTHER).namespace,
        "record_id": "rec-1",
    }
    assert (connection.commits, connection.rollbacks) == (1, 0)


async def test_a_selection_of_a_populated_tenant_writes_nothing():
    connection = FakeConnection(((), [()]), (("model",), []), (("count",), [(3,)]))

    with pytest.raises(profiles.SelectionRefused, match="holds 3 indexed moments"):
        await profiles.select_embedding_model(connection, "acme", _OTHER, None)

    assert len(connection.executed) == 3
    assert (connection.commits, connection.rollbacks) == (0, 1)


@pytest.mark.security
async def test_an_unknown_model_is_refused_before_any_statement():
    connection = FakeConnection()

    with pytest.raises(profiles.ModelNotOffered):
        await profiles.select_embedding_model(connection, "acme", "nope/model", None)

    assert not connection.executed


async def test_a_moment_embedded_under_a_model_since_replaced_writes_nothing():
    connection = FakeConnection(((), [()]), (("model",), [(_OTHER,)]))
    descriptor = {
        "content_id": "k" * 64,
        "chunk_id": "frame:frm_0",
        "start_ns": 0,
        "end_ns": 1,
        "fused_caption": "a caption",
        "descriptor": {},
        "tool_contracts": {},
        "discontinuity": False,
        "reproducibility": "deterministic",
    }

    with pytest.raises(ingest.EmbeddingModelChanged) as raised:
        await ingest.ingest_chunk(
            connection,
            descriptor,
            tenant="acme",
            embedding=vectors.constant(),
            classification="public",
            profile=profiles.default_embedding_profile(),
        )

    assert raised.value.reason_code == "embedding_model_changed"
    assert len(connection.executed) == 2
    assert connection.commits == 0
