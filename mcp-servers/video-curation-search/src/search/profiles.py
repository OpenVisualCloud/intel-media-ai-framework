# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Which models build and rank a tenant's vectors.

A tenant's embedding model decides the vector namespace every moment it indexes is written to and
every query it searches is read from, so it is a property of the tenant's index rather than of a
call. It is stored in tenant_embedding_profile; a tenant with no row uses the deployment default
(EMBEDDING_MODEL). Only the model is stored: its revision and dimension are what the deployment
states it serves today, so a revision change puts the tenant's vectors outside its namespace, and
reindex rebuilds them, exactly as it does for the default model.

A selection is accepted only while the tenant holds no moments, because vectors from two models are
not comparable and search reads one namespace. Every index_chunk moment checks, inside its own
transaction, that the tenant's model is still the one its vector was built with, under a shared
per-tenant lock that a selection takes exclusively. Either the selection sees the moment and refuses,
or the moment sees the new model and fails, never both committing.

The reranker is a per-search choice from RERANK_MODELS and is never stored.
"""

from dataclasses import dataclass

from . import config
from .errors import InvalidRequest


class ModelNotOffered(InvalidRequest):
    """A model the deployment does not offer for that role."""


class SelectionRefused(InvalidRequest):
    """An embedding model selection the tenant's current index state does not allow."""


@dataclass(frozen=True)
class EmbeddingProfile:
    """How one tenant's vectors are built: the model, the revision and dimension the deployment
    serves it at, and the instruction prefixes its family needs."""

    model: str
    revision: str
    dim: int
    query_prefix: str
    document_prefix: str
    max_input_words: int

    @property
    def namespace(self) -> str:
        return config.vector_namespace(self.model, self.dim, self.revision)

    def configuration(self) -> dict:
        """The columns recorded beside every vector this profile builds."""
        return {
            "vector_namespace": self.namespace,
            "embed_model": self.model,
            "embed_model_revision": self.revision or None,
            "embed_dim": self.dim,
            "embed_query_prefix": self.query_prefix,
            "embed_document_prefix": self.document_prefix,
            "embed_max_input_words": self.max_input_words,
        }


# The input length a rejected text is cut back to when the gateway's rejection names no limit.
# Conservative for English WordPiece at about 1.3 tokens per word, for every offered model.
MAX_EMBEDDING_INPUT_WORDS = 350


def offered_embedding_models() -> list[str]:
    return list(dict.fromkeys([config.EMBEDDING_MODEL, *config.EMBEDDING_MODELS]))


def offered_rerank_models() -> list[str]:
    return list(dict.fromkeys([config.RERANK_MODEL, *config.RERANK_MODELS]))


def embedding_profile(model: str) -> EmbeddingProfile:
    """The profile the deployment serves model at. The default model follows its own settings, read
    per call; any other must be in EMBEDDING_MODELS."""
    if model == config.EMBEDDING_MODEL:
        revision, dim = config.EMBEDDING_MODEL_REVISION, config.EMBEDDING_DIM
    elif model in config.EMBEDDING_MODELS:
        revision, dim = config.EMBEDDING_MODELS[model]
    else:
        raise ModelNotOffered(
            f"embedding model {model!r} is not offered by this deployment; choose one of "
            f"{', '.join(offered_embedding_models())}"
        )
    return EmbeddingProfile(
        model=model,
        revision=revision,
        dim=dim,
        query_prefix=config.embedding_query_prefix(model),
        document_prefix=config.EMBEDDING_DOCUMENT_PREFIX,
        max_input_words=MAX_EMBEDDING_INPUT_WORDS,
    )


def default_embedding_profile() -> EmbeddingProfile:
    return embedding_profile(config.EMBEDDING_MODEL)


@dataclass(frozen=True)
class RerankModel:
    model: str
    revision: str


def rerank_model(model: str | None) -> RerankModel:
    """The reranker a search uses: the one it named, or the deployment default."""
    name = config.RERANK_MODEL if model is None else model
    if name == config.RERANK_MODEL:
        return RerankModel(name, config.RERANK_MODEL_REVISION)
    if name in config.RERANK_MODELS:
        return RerankModel(name, config.RERANK_MODELS[name])
    raise ModelNotOffered(
        f"reranker {name!r} is not offered by this deployment; choose one of {', '.join(offered_rerank_models())}"
    )


_LOCK_KEY = "hashtext('tenant_embedding_profile'), hashtext(%(tenant)s)"
_LOCK_SHARED_SQL = f"SELECT pg_advisory_xact_lock_shared({_LOCK_KEY});"
_LOCK_EXCLUSIVE_SQL = f"SELECT pg_advisory_xact_lock({_LOCK_KEY});"

_SELECTED_MODEL_SQL = "SELECT model FROM tenant_embedding_profile WHERE tenant = %(tenant)s;"

_HAS_MOMENTS_SQL = "SELECT count(*) FROM fusion_chunk WHERE tenant = %(tenant)s;"

_RUNNING_REINDEX_SQL = """
SELECT EXISTS (SELECT 1 FROM reindex_run WHERE tenant = %(tenant)s AND status = 'running');
"""

_UPSERT_PROFILE_SQL = """
INSERT INTO tenant_embedding_profile (tenant, model, vector_namespace, job_id)
VALUES (%(tenant)s, %(model)s, %(vector_namespace)s, %(job_id)s)
ON CONFLICT (tenant) DO UPDATE
SET model = EXCLUDED.model, vector_namespace = EXCLUDED.vector_namespace,
    job_id = EXCLUDED.job_id, selected_at = NOW();
"""

_INSERT_SELECTION_RECORD_SQL = """
INSERT INTO embedding_selection_record (tenant, model, previous_model, vector_namespace, job_id)
VALUES (%(tenant)s, %(model)s, %(previous_model)s, %(vector_namespace)s, %(job_id)s)
RETURNING record_id;
"""


async def _selected_model(cur, tenant: str) -> str | None:
    await cur.execute(_SELECTED_MODEL_SQL, {"tenant": tenant})
    row = await cur.fetchone()
    return None if row is None else row[0]


async def tenant_embedding_profile(conn, tenant: str) -> EmbeddingProfile:
    """The tenant's embedding profile, or the deployment default when it selected none. Raises
    ModelNotOffered when the stored model is no longer offered, rather than querying a namespace
    nothing can embed into."""
    async with conn.cursor() as cur:
        model = await _selected_model(cur, tenant)
    return default_embedding_profile() if model is None else embedding_profile(model)


async def hold_embedding_profile(conn, tenant: str) -> str:
    """Hold the tenant's embedding model for the rest of the caller's transaction, and return its
    namespace as of now. A selection waits until the transaction ends."""
    async with conn.cursor() as cur:
        await cur.execute(_LOCK_SHARED_SQL, {"tenant": tenant})
        model = await _selected_model(cur, tenant)
    profile = default_embedding_profile() if model is None else embedding_profile(model)
    return profile.namespace


async def select_embedding_model(conn, tenant: str, model: str, job_id: str | None) -> dict:
    """Make model the tenant's embedding model, in one transaction. Refused while the tenant holds
    any moment or has a reindex run open. Selecting the model already in effect changes nothing and
    writes nothing."""
    profile = embedding_profile(model)
    try:
        async with conn.cursor() as cur:
            await cur.execute(_LOCK_EXCLUSIVE_SQL, {"tenant": tenant})
            stored = await _selected_model(cur, tenant)
            previous = config.EMBEDDING_MODEL if stored is None else stored
            if previous == model:
                await conn.commit()
                return {
                    "model": model,
                    "previous_model": previous,
                    "changed": False,
                    "vector_namespace": profile.namespace,
                    "record_id": None,
                }
            await cur.execute(_HAS_MOMENTS_SQL, {"tenant": tenant})
            (moments,) = await cur.fetchone()
            if moments:
                raise SelectionRefused(
                    f"tenant {tenant!r} holds {moments} indexed moments built with {previous!r}; "
                    f"its embedding model can change only while the index is empty. Call "
                    f"clear_index first, then select the model and index the content again"
                )
            await cur.execute(_RUNNING_REINDEX_SQL, {"tenant": tenant})
            (reindexing,) = await cur.fetchone()
            if reindexing:
                raise SelectionRefused(
                    f"tenant {tenant!r} has a reindex run open; its embedding model can change only "
                    f"once no run is open. Call clear_index, which supersedes it, then select again"
                )
            params = {
                "tenant": tenant,
                "model": model,
                "previous_model": previous,
                "vector_namespace": profile.namespace,
                "job_id": job_id,
            }
            await cur.execute(_UPSERT_PROFILE_SQL, params)
            await cur.execute(_INSERT_SELECTION_RECORD_SQL, params)
            (record_id,) = await cur.fetchone()
        await conn.commit()
    except BaseException:
        await conn.rollback()
        raise
    return {
        "model": model,
        "previous_model": previous,
        "changed": True,
        "vector_namespace": profile.namespace,
        "record_id": str(record_id),
    }
