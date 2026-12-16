# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Explode one fuse.py descriptor into the normalized schema (source_asset/artifact/fusion_chunk/
text_observation/detection/video_event) and embed it in a single call/transaction.

Indexing a moment again replaces it. The moment row is upserted on its upstream identity, and every
row derived beneath it is cleared and rewritten from the new descriptor inside the same transaction,
so an identical replay leaves the same rows and a corrected derivation leaves only the corrected
ones: a caption that changed, a detection that disappeared, or an event re-reported is never kept
beside its successor.
"""

from typing import cast

from . import config
from . import schema_writer as sw
from .fuse import BundleRejected, require_within_duration
from .lineage import normalize_sha256
from .profiles import EmbeddingProfile, hold_embedding_profile

# fuse.py's caption "kind" -> text_observation.modality
_MODALITY_BY_CAPTION_KIND = {
    "frame": "vlm_caption",
    "region": "entity_caption",
    "event": "scene_caption",
}


async def _insert_one_artifact(conn, ref: dict, tenant: str, source_id: str, kind: str) -> None:
    artifact_id = ref.get("artifact_id")
    if not artifact_id or not ref.get("uri"):
        return
    ref_range = ref.get("source_range") or {}
    source_range = (
        (ref_range["start_ns"], ref_range["end_ns"]) if "start_ns" in ref_range and "end_ns" in ref_range else None
    )
    # ArtifactRef carries no source_pts_ns field of its own upstream - only source_range - so the
    # instant this artifact covers is the start of its own range, which for a point-like artifact
    # (frame, thumbnail, crop) is exactly its pts, and for a ranged one (audio) is where the range
    # begins.
    source_pts_ns = source_range[0] if source_range else None
    await sw.insert_artifact(
        conn,
        tenant=tenant,
        artifact_id=artifact_id,
        source_id=source_id,
        kind=kind,
        uri=ref["uri"],
        sha256=normalize_sha256(ref.get("sha256")),
        source_range=source_range,
        source_pts_ns=source_pts_ns,
    )


async def _persist_artifacts(conn, descriptor: dict, tenant: str, source_id: str) -> None:
    # fuse.py tags every artifact_ref with an explicit "kind" (frame/crop/thumbnail/audio) - see
    # fuse.py's _fuse_frame_chunk/_fuse_event_chunk/_resolve_crop_refs. `source_range`, when
    # present, is the upstream SourceTimeRange shape ({start_ns, end_ns, ...}).
    for ref in descriptor.get("artifact_refs") or []:
        await _insert_one_artifact(conn, ref, tenant, source_id, kind=ref.get("kind", "frame"))


def _find_artifact_id(descriptor: dict, kind: str) -> str | None:
    for ref in descriptor.get("artifact_refs") or []:
        if ref.get("kind") == kind:
            return ref.get("artifact_id")
    return None


async def _persist_observations(
    conn,
    descriptor: dict,
    tenant: str,
    source_id: str,
    chunk_pk: int,
) -> int:
    d = descriptor["descriptor"]
    # A caption has no temporal extent of its own distinct from the chunk it describes - a region
    # caption's evidence is validated upstream to cite the same instant as the frame it describes -
    # so every caption on this chunk is stamped with the chunk's own span.
    chunk_start, chunk_end = descriptor.get("start_ns"), descriptor.get("end_ns")
    chunk_span = (chunk_start, chunk_end) if chunk_start is not None and chunk_end is not None else None
    written = 0
    for cap in d.get("captions", []):
        modality = _MODALITY_BY_CAPTION_KIND.get(cap["kind"], "vlm_caption")
        evidence = cap.get("evidence")
        artifact_id = sw.artifact_id_of(evidence) if isinstance(evidence, dict) else None
        lineage = cap.get("lineage") or {}
        await sw.insert_text_observation(
            conn,
            tenant=tenant,
            source_id=source_id,
            chunk_id=chunk_pk,
            modality=modality,
            content=cap["description"],
            artifact_id=artifact_id,
            confidence=cap.get("confidence"),
            region=cap.get("region"),
            source_range=chunk_span,
            model=lineage.get("model"),
            model_revision=lineage.get("model_revision"),
            model_profile=lineage.get("model_profile"),
            prompt_profile=lineage.get("prompt_profile"),
            tool_contract=cap.get("tool_contract"),
            local_id=cap.get("observation_id"),
        )
        written += 1
    return written


async def _persist_detections(conn, descriptor: dict, tenant: str, chunk_pk: int) -> int:
    d = descriptor["descriptor"]
    detections = d.get("detections") or []
    if not detections:
        return 0
    meta = d.get("detect_objects_meta") or {}
    # The image the detector ran on: a frame moment's frame, or an event moment's thumbnail.
    frame_artifact_id = _find_artifact_id(descriptor, "frame") or _find_artifact_id(descriptor, "thumbnail")
    written = 0
    for det in detections:
        label = det.get("label")
        if not label:
            continue
        await sw.insert_detection(
            conn,
            tenant=tenant,
            chunk_id=chunk_pk,
            frame_artifact_id=frame_artifact_id,
            detection_id=det.get("detection_id"),
            label=label,
            crop_artifact_id=det.get("crop_artifact_id"),
            confidence=det.get("confidence"),
            box=det.get("box"),
            detection_profile_id=meta.get("detection_profile_id"),
            detection_profile_version=meta.get("detection_profile_version"),
        )
        written += 1
    return written


async def _persist_video_event(
    conn,
    descriptor: dict,
    tenant: str,
    source_id: str,
    chunk_pk: int,
) -> int:
    d = descriptor["descriptor"]
    if "event_id" not in d:
        return 0
    await sw.insert_video_event(
        conn,
        tenant=tenant,
        source_id=source_id,
        chunk_id=chunk_pk,
        event_type=d.get("event_type"),
        event_taxonomy=d.get("event_taxonomy"),
        event_taxonomy_version=d.get("event_taxonomy_version"),
        confidence=d.get("confidence"),
        source_pts_ns=d.get("source_pts_ns"),
        thumbnail_artifact_id=_find_artifact_id(descriptor, "thumbnail"),
    )
    return 1


class EmbeddingModelChanged(BundleRejected):
    """The tenant's embedding model changed after this moment's vector was built, so the vector
    belongs to a namespace the tenant no longer searches."""

    def __init__(self, built: str, current: str):
        super().__init__(
            f"this moment was embedded in {built!r}, but the tenant's embedding model changed to "
            f"{current!r} during the call; send it again to embed it with the new model",
            "embedding_model_changed",
        )


async def ingest_chunk(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    conn,
    descriptor: dict,
    tenant: str,
    embedding: list[float],
    classification: str,
    profile: EmbeddingProfile,
    job_id: str | None = None,
    record_id=None,
    bundle: int | None = None,
) -> int:
    """Persist one fuse.py descriptor: upsert source_asset and its artifacts, upsert the fusion_chunk
    row with its (already-computed) embedding, then replace the text_observation/detection/
    video_event rows beneath it, all in one transaction. Returns fusion_chunk.chunk_id.

    classification is the asset's. When the asset is already stored with a different one this raises
    schema_writer.ClassificationMismatch before writing anything, and when the moment ends past the
    asset's duration as now stored, beyond the tolerance, fuse.BundleRejected; the caller rolls
    either back. With a record_id, the moment is counted on that indexing record, under its bundle
    position in the call, in the same transaction.

    Embedding is computed by the caller, not here - search_server.index_chunk batches every bundle's
    fused_caption into as few gateway round trips as possible before writing any of them, so this
    function never awaits a network call itself; it is async only because every write beneath it
    goes through an AsyncConnection.

    profile is the embedding profile that built embedding. The tenant's model is held for the
    transaction before anything is written, and a moment whose profile is no longer the tenant's
    raises EmbeddingModelChanged with nothing written.
    """
    current_namespace = await hold_embedding_profile(conn, tenant)
    if current_namespace != profile.namespace:
        raise EmbeddingModelChanged(profile.namespace, current_namespace)
    source_id = descriptor["content_id"]
    d = descriptor["descriptor"]
    if "segment_id" in d:
        source_type = "transcript_segment"
    elif "event_id" in d:
        source_type = "video_event"
    else:
        source_type = "video_frame"

    # duration_ns is only present when the caller probed the source and passed it on the bundle's
    # `source` block. It is what makes partial coverage detectable afterwards, and what a moment's range
    # is checked against: a duration an earlier call recorded applies to a bundle that carries none.
    # Every metadata column is COALESCE'd on conflict, so a null here never clears a known duration.
    duration_ns = await sw.upsert_source_asset(
        conn,
        source_id=source_id,
        tenant=tenant,
        uri=descriptor.get("source_uri"),
        sha256=descriptor.get("source_sha256"),
        size_bytes=descriptor.get("source_size_bytes"),
        duration_ns=descriptor.get("source_duration_ns"),
        classification=classification,
    )
    require_within_duration(descriptor["end_ns"], duration_ns)
    await _persist_artifacts(conn, descriptor, tenant, source_id)

    chunk_pk = await sw.upsert_fusion_chunk(
        conn,
        source_id=source_id,
        chunk_key=descriptor["chunk_id"],
        tenant=tenant,
        classification=classification,
        source_type=source_type,
        start_ns=descriptor["start_ns"],
        end_ns=descriptor["end_ns"],
        fused_text=descriptor["fused_caption"],
        embedding=embedding,
        embedding_configuration=profile.configuration(),
        artifact_refs=descriptor.get("artifact_refs") or [],
        tool_contracts=descriptor["tool_contracts"],
        language=descriptor.get("language"),
        discontinuity=descriptor["discontinuity"],
        job_id=job_id,
        reproducibility=descriptor["reproducibility"],
        index_version=config.PIPELINE_VERSION,
        descriptor=d,
    )

    await sw.delete_chunk_children(conn, chunk_pk)
    await _persist_observations(conn, descriptor, tenant, source_id, chunk_pk)
    await _persist_detections(conn, descriptor, tenant, chunk_pk)
    await _persist_video_event(conn, descriptor, tenant, source_id, chunk_pk)
    if record_id is not None:
        await sw.record_outcome(
            conn,
            record_id,
            sw.bundle_outcome(
                cast(int, bundle),
                "indexed",
                content_id=source_id,
                chunk_id=descriptor["chunk_id"],
            ),
        )

    await conn.commit()
    return chunk_pk
