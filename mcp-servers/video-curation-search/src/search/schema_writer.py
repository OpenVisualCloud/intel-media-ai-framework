# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Low-level persistence for the normalized schema (sql/schema.sql): one function per table, each
a plain upsert/insert/delete taking an open connection (no commit - the caller controls the
transaction boundary).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

# Each writer takes one argument per column it writes, so the argument count follows the table, not a design choice.
# pylint: disable=too-many-arguments,too-many-positional-arguments

_UPSERT_SOURCE_ASSET_SQL = """
INSERT INTO source_asset (source_id, tenant, uri, sha256, size_bytes, duration_ns, classification)
VALUES (%(source_id)s, %(tenant)s, %(uri)s, %(sha256)s, %(size_bytes)s, %(duration_ns)s, %(classification)s)
ON CONFLICT (tenant, source_id) DO UPDATE SET
    uri = COALESCE(EXCLUDED.uri, source_asset.uri),
    sha256 = COALESCE(EXCLUDED.sha256, source_asset.sha256),
    size_bytes = COALESCE(EXCLUDED.size_bytes, source_asset.size_bytes),
    duration_ns = COALESCE(EXCLUDED.duration_ns, source_asset.duration_ns),
    updated_at = NOW()
WHERE source_asset.classification = EXCLUDED.classification
RETURNING duration_ns;
"""

_SOURCE_ASSET_CLASSIFICATION_SQL = """
SELECT classification FROM source_asset WHERE tenant = %(tenant)s AND source_id = %(source_id)s;
"""

_INSERT_ARTIFACT_SQL = """
INSERT INTO artifact (tenant, artifact_id, source_id, kind, uri, sha256, source_range, source_pts_ns)
VALUES (
    %(tenant)s, %(artifact_id)s, %(source_id)s, %(kind)s, %(uri)s, %(sha256)s,
    CASE WHEN %(start_ns)s::bigint IS NULL THEN NULL ELSE int8range(%(start_ns)s::bigint, %(end_ns)s::bigint, '[)') END,
    %(source_pts_ns)s
)
ON CONFLICT (tenant, artifact_id) DO UPDATE SET
    uri = EXCLUDED.uri,
    sha256 = EXCLUDED.sha256,
    source_range = EXCLUDED.source_range,
    source_pts_ns = EXCLUDED.source_pts_ns;
"""

_UPSERT_FUSION_CHUNK_SQL = """
INSERT INTO fusion_chunk (
    source_id, chunk_key, tenant, classification, source_type, time_span, fused_text,
    embedding, vector_namespace, embed_model, embed_model_revision, embed_dim, embed_query_prefix,
    embed_document_prefix, embed_max_input_words, embed_status,
    artifact_refs, tool_contracts, language, discontinuity, job_id, reproducibility, index_version,
    descriptor
) VALUES (
    %(source_id)s, %(chunk_key)s, %(tenant)s, %(classification)s, %(source_type)s,
    int8range(%(start_ns)s, %(end_ns)s, '[)'), %(fused_text)s,
    %(embedding)s, %(vector_namespace)s, %(embed_model)s, %(embed_model_revision)s, %(embed_dim)s,
    %(embed_query_prefix)s, %(embed_document_prefix)s, %(embed_max_input_words)s, 'embedded',
    %(artifact_refs)s, %(tool_contracts)s, %(language)s, %(discontinuity)s, %(job_id)s,
    %(reproducibility)s, %(index_version)s, %(descriptor)s
)
ON CONFLICT (tenant, source_id, chunk_key) DO UPDATE SET
    classification = EXCLUDED.classification,
    source_type = EXCLUDED.source_type,
    time_span = EXCLUDED.time_span,
    fused_text = EXCLUDED.fused_text,
    embedding = EXCLUDED.embedding,
    vector_namespace = EXCLUDED.vector_namespace,
    embed_model = EXCLUDED.embed_model,
    embed_model_revision = EXCLUDED.embed_model_revision,
    embed_dim = EXCLUDED.embed_dim,
    embed_query_prefix = EXCLUDED.embed_query_prefix,
    embed_document_prefix = EXCLUDED.embed_document_prefix,
    embed_max_input_words = EXCLUDED.embed_max_input_words,
    embed_status = 'embedded',
    artifact_refs = EXCLUDED.artifact_refs,
    tool_contracts = EXCLUDED.tool_contracts,
    language = EXCLUDED.language,
    discontinuity = EXCLUDED.discontinuity,
    job_id = EXCLUDED.job_id,
    reproducibility = EXCLUDED.reproducibility,
    index_version = EXCLUDED.index_version,
    descriptor = EXCLUDED.descriptor,
    updated_at = NOW()
RETURNING chunk_id;
"""

_INSERT_TEXT_OBSERVATION_SQL = """
INSERT INTO text_observation (
    tenant, source_id, chunk_id, artifact_id, modality, content, confidence, region, source_range,
    model, model_revision, model_profile, prompt_profile, tool_contract, idempotency_key, local_id
) VALUES (
    %(tenant)s, %(source_id)s, %(chunk_id)s, %(artifact_id)s, %(modality)s, %(content)s,
    %(confidence)s, %(region)s,
    CASE WHEN %(start_ns)s::bigint IS NULL THEN NULL ELSE int8range(%(start_ns)s::bigint, %(end_ns)s::bigint, '[)') END,
    %(model)s, %(model_revision)s, %(model_profile)s,
    %(prompt_profile)s, %(tool_contract)s, %(idempotency_key)s, %(local_id)s
)
RETURNING observation_pk;
"""

# Everything derived beneath one moment, cleared in one statement so a re-indexed moment is replaced
# rather than merged with what an earlier derivation of it left behind. The moment row itself is
# upserted, never deleted, so its chunk_id stays stable for anything already holding it.
_DELETE_CHUNK_CHILDREN_SQL = """
WITH observations AS (
    DELETE FROM text_observation WHERE chunk_id = %(chunk_id)s
), detections AS (
    DELETE FROM detection WHERE chunk_id = %(chunk_id)s
)
DELETE FROM video_event WHERE chunk_id = %(chunk_id)s;
"""

_INSERT_DETECTION_SQL = """
INSERT INTO detection (
    tenant, chunk_id, frame_artifact_id, crop_artifact_id, detection_id, label, confidence, box,
    detection_profile_id, detection_profile_version
) VALUES (
    %(tenant)s, %(chunk_id)s, %(frame_artifact_id)s, %(crop_artifact_id)s, %(detection_id)s,
    %(label)s, %(confidence)s, %(box)s,
    %(detection_profile_id)s, %(detection_profile_version)s
);
"""

_INSERT_VIDEO_EVENT_SQL = """
INSERT INTO video_event (
    tenant, source_id, chunk_id, event_type, event_taxonomy, event_taxonomy_version, confidence,
    source_pts_ns, thumbnail_artifact_id
) VALUES (
    %(tenant)s, %(source_id)s, %(chunk_id)s, %(event_type)s, %(event_taxonomy)s,
    %(event_taxonomy_version)s, %(confidence)s, %(source_pts_ns)s, %(thumbnail_artifact_id)s
);
"""

_CREATE_INDEXING_RECORD_SQL = """
INSERT INTO indexing_record (
    tenant, job_id, classification, bundle_count, skipped, failed, reason_codes, outcomes
)
VALUES (%(tenant)s, %(job_id)s, %(classification)s, %(bundle_count)s, %(skipped)s, %(failed)s,
        %(reason_codes)s, %(outcomes)s)
RETURNING record_id;
"""

_RECORD_OUTCOME_SQL = """
UPDATE indexing_record SET
    indexed = indexed + (%(status)s = 'indexed')::int,
    skipped = skipped + (%(status)s = 'skipped')::int,
    failed = failed + (%(status)s = 'failed')::int,
    reason_codes = CASE WHEN %(reason_code)s::text IS NULL THEN reason_codes
        ELSE jsonb_set(reason_codes, ARRAY[%(reason_code)s::text],
                       to_jsonb(COALESCE((reason_codes ->> %(reason_code)s::text)::int, 0) + 1))
    END,
    outcomes = outcomes || %(outcome)s::jsonb,
    updated_at = NOW()
WHERE record_id = %(record_id)s;
"""


def local_id_for(local_id: str | None, content: str) -> str:
    """A stable per-observation key: the upstream observation_id if given, else a short hash of
    its content (deterministic across re-runs of the same source, unlike a random uuid)."""
    if local_id:
        return local_id
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


class ClassificationMismatch(ValueError):
    """The asset is already stored with a different classification than the one being written."""

    def __init__(self, source_id: str, stored: str, given: str):
        super().__init__(
            f"content_id {source_id} is classified {stored!r}, but this call gave {given!r}; indexing "
            f"never changes an asset's classification"
        )


async def upsert_source_asset(
    conn,
    source_id: str,
    tenant: str,
    uri: str | None,
    sha256: str | None,
    size_bytes: int | None,
    classification: str,
    duration_ns: int | None = None,
) -> int | None:
    """Insert the asset, or refresh its metadata when it exists with the same classification, and
    return its duration as now stored. A stored classification is never changed: a differing one
    raises ClassificationMismatch with the row left untouched. The check is part of the upsert
    itself, so two concurrent first writes with different classifications cannot both succeed."""
    params = {
        "source_id": source_id,
        "tenant": tenant,
        "uri": uri,
        "sha256": sha256,
        "size_bytes": size_bytes,
        "duration_ns": duration_ns,
        "classification": classification,
    }
    async with conn.cursor() as cur:
        await cur.execute(_UPSERT_SOURCE_ASSET_SQL, params)
        written = await cur.fetchone()
        if written is not None:
            return written[0]
        await cur.execute(_SOURCE_ASSET_CLASSIFICATION_SQL, params)
        (stored,) = await cur.fetchone()
    raise ClassificationMismatch(source_id, stored, classification)


async def insert_artifact(
    conn,
    tenant: str,
    artifact_id: str,
    source_id: str,
    kind: str,
    uri: str,
    sha256: str | None = None,
    source_range: tuple[int, int] | None = None,
    source_pts_ns: int | None = None,
) -> None:
    start_ns, end_ns = source_range if source_range else (None, None)
    async with conn.cursor() as cur:
        await cur.execute(
            _INSERT_ARTIFACT_SQL,
            {
                "tenant": tenant,
                "artifact_id": artifact_id,
                "source_id": source_id,
                "kind": kind,
                "uri": uri,
                "sha256": sha256,
                "start_ns": start_ns,
                "end_ns": end_ns,
                "source_pts_ns": source_pts_ns,
            },
        )


async def upsert_fusion_chunk(
    conn,
    source_id: str,
    chunk_key: str,
    tenant: str,
    classification: str,
    source_type: str,
    start_ns: int,
    end_ns: int,
    fused_text: str,
    embedding: list[float],
    embedding_configuration: dict,
    artifact_refs: list[dict],
    tool_contracts: dict[str, str],
    language: str | None,
    discontinuity: bool,
    job_id: str | None,
    reproducibility: str,
    index_version: int,
    descriptor: dict,
) -> int:
    async with conn.cursor() as cur:
        await cur.execute(
            _UPSERT_FUSION_CHUNK_SQL,
            {
                "source_id": source_id,
                "chunk_key": chunk_key,
                "tenant": tenant,
                "classification": classification,
                "source_type": source_type,
                "start_ns": start_ns,
                "end_ns": end_ns,
                "fused_text": fused_text,
                "embedding": embedding,
                **embedding_configuration,
                "artifact_refs": json.dumps(artifact_refs),
                "tool_contracts": json.dumps(tool_contracts),
                "language": language,
                "discontinuity": discontinuity,
                "job_id": job_id,
                "reproducibility": reproducibility,
                "index_version": index_version,
                "descriptor": json.dumps(descriptor),
            },
        )
        return (await cur.fetchone())[0]


def bundle_outcome(
    bundle: int,
    status: str,
    reason_code: str | None = None,
    content_id: str | None = None,
    chunk_id: str | None = None,
) -> dict:
    """One bundle's outcome as its indexing record lists it."""
    return {
        "bundle": bundle,
        "content_id": content_id,
        "chunk_id": chunk_id,
        "status": status,
        "reason_code": reason_code,
    }


async def create_indexing_record(
    conn,
    tenant: str,
    job_id: str | None,
    classification: str,
    bundle_count: int,
    outcomes: list[dict],
) -> str:
    """Open one index_chunk call's record, already counting and listing the bundles that were
    skipped or failed before any write. outcomes holds one bundle_outcome per such bundle."""
    reason_codes: dict[str, int] = {}
    for outcome in outcomes:
        reason_codes[outcome["reason_code"]] = reason_codes.get(outcome["reason_code"], 0) + 1
    async with conn.cursor() as cur:
        await cur.execute(
            _CREATE_INDEXING_RECORD_SQL,
            {
                "tenant": tenant,
                "job_id": job_id,
                "classification": classification,
                "bundle_count": bundle_count,
                "skipped": sum(outcome["status"] == "skipped" for outcome in outcomes),
                "failed": sum(outcome["status"] == "failed" for outcome in outcomes),
                "reason_codes": json.dumps(reason_codes),
                "outcomes": json.dumps(outcomes),
            },
        )
        return (await cur.fetchone())[0]


async def record_outcome(conn, record_id, outcome: dict) -> None:
    """Count and list one bundle_outcome on the call's record."""
    async with conn.cursor() as cur:
        await cur.execute(
            _RECORD_OUTCOME_SQL,
            {
                "record_id": record_id,
                "status": outcome["status"],
                "reason_code": outcome["reason_code"],
                "outcome": json.dumps([outcome]),
            },
        )


async def delete_chunk_children(conn, chunk_id: int) -> None:
    async with conn.cursor() as cur:
        await cur.execute(_DELETE_CHUNK_CHILDREN_SQL, {"chunk_id": chunk_id})


async def insert_text_observation(
    conn,
    tenant: str,
    source_id: str,
    chunk_id: int,
    modality: str,
    content: str,
    artifact_id: str | None = None,
    confidence: float | None = None,
    region: dict | None = None,
    source_range: tuple[int, int] | None = None,
    model: str | None = None,
    model_revision: str | None = None,
    model_profile: str | None = None,
    prompt_profile: str | None = None,
    tool_contract: str | None = None,
    idempotency_key: str | None = None,
    local_id: str | None = None,
) -> int:
    """Insert a chunk-scoped observation (chunk_id required).

    A plain insert: ingest_chunk clears the moment's earlier observations first, so a conflict on
    (source_id, chunk_id, modality, local_id) can only be two observations of one derivation claiming
    the same id, which is a defect to surface rather than one to resolve by keeping the last.
    """
    start_ns, end_ns = source_range if source_range else (None, None)
    async with conn.cursor() as cur:
        await cur.execute(
            _INSERT_TEXT_OBSERVATION_SQL,
            {
                "tenant": tenant,
                "source_id": source_id,
                "chunk_id": chunk_id,
                "artifact_id": artifact_id,
                "modality": modality,
                "content": content,
                "confidence": confidence,
                "region": json.dumps(region) if region is not None else None,
                "start_ns": start_ns,
                "end_ns": end_ns,
                "model": model,
                "model_revision": model_revision,
                "model_profile": model_profile,
                "prompt_profile": prompt_profile,
                "tool_contract": tool_contract,
                "idempotency_key": idempotency_key,
                "local_id": local_id_for(local_id, content),
            },
        )
        return (await cur.fetchone())[0]


async def insert_detection(
    conn,
    tenant: str,
    chunk_id: int | None,
    frame_artifact_id: str | None,
    detection_id: str | None,
    label: str,
    crop_artifact_id: str | None = None,
    confidence: float | None = None,
    box: dict | None = None,
    detection_profile_id: str | None = None,
    detection_profile_version: int | None = None,
) -> None:
    async with conn.cursor() as cur:
        await cur.execute(
            _INSERT_DETECTION_SQL,
            {
                "tenant": tenant,
                "chunk_id": chunk_id,
                "frame_artifact_id": frame_artifact_id,
                "crop_artifact_id": crop_artifact_id,
                "detection_id": detection_id,
                "label": label,
                "confidence": confidence,
                "box": json.dumps(box) if box is not None else None,
                "detection_profile_id": detection_profile_id,
                "detection_profile_version": detection_profile_version,
            },
        )


async def insert_video_event(
    conn,
    tenant: str,
    source_id: str,
    chunk_id: int | None,
    event_type: str | None,
    event_taxonomy: str | None = None,
    event_taxonomy_version: str | None = None,
    confidence: float | None = None,
    source_pts_ns: int | None = None,
    thumbnail_artifact_id: str | None = None,
) -> None:
    async with conn.cursor() as cur:
        await cur.execute(
            _INSERT_VIDEO_EVENT_SQL,
            {
                "tenant": tenant,
                "source_id": source_id,
                "chunk_id": chunk_id,
                "event_type": event_type,
                "event_taxonomy": event_taxonomy,
                "event_taxonomy_version": event_taxonomy_version,
                "confidence": confidence,
                "source_pts_ns": source_pts_ns,
                "thumbnail_artifact_id": thumbnail_artifact_id,
            },
        )


def artifact_id_of(ref: dict[str, Any] | None) -> str | None:
    if not ref:
        return None
    return ref.get("artifact_id")
