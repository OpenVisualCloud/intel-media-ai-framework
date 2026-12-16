# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The one boundary between an index row and what a calling model reads.

Every read tool projects its rows through this module, so what reaches a caller is decided in one
place rather than field by field across three handlers. Two rules it enforces:

- A field reaches the wire only by being named in a projection here and described in contracts.py.
  Storage rows carry columns a caller cannot act on - the internal primary key, embedding
  bookkeeping, the per-leg retrieval scores - and an unnamed column is dropped rather than passed
  through. Diagnostics an operator needs go to search_trace, which reads the rows before they get
  here.
- Anything a caller would otherwise have to compute is computed here. A time span arrives as
  nanoseconds and leaves with a formatted timecode beside it; which retrieval leg found a moment
  arrives as two scores and leaves as one word. The nanoseconds stay, because they are what a
  further call takes as arguments; the arithmetic does not have to be repeated by the reader.
- Every moment a read tool returns says which tenant it was read from and which classification
  filter admitted it, as one access-policy object built here from the call's own resolution.
"""

from datetime import datetime
from decimal import Decimal

_CHUNK_FIELDS = (
    "content_id",
    "chunk_id",
    "start_ns",
    "end_ns",
    "fused_caption",
    "source_type",
    "rerank_score",
    "duplicate_count",
)

_EVIDENCE_FIELDS = (
    "content_id",
    "chunk_id",
    "start_ns",
    "end_ns",
    "fused_text",
    "discontinuity",
    "source_type",
    "source_uri",
)

_SPEECH_SOURCE_TYPES = frozenset({"transcript_segment"})

_OBSERVATION_FIELDS = (
    "modality",
    "content",
    "confidence",
    "start_ns",
    "end_ns",
    "box",
    "crop_uri",
)

_ARTIFACT_REF_FIELDS = ("kind", "uri")

# Artifact kinds already reported where a caller can act on them: the sampled frame once on the
# moment as frame_uri, and each detection's crop on the detection itself, which is what keeps the
# crop tied to the label it belongs to. Listing them again under artifacts costs bytes and invites a
# reader to treat an unlabelled crop URI as a separate piece of evidence.
_ARTIFACT_KINDS_REPORTED_ELSEWHERE = frozenset({"frame", "crop"})

# Box coordinates are normalized fractions of the frame's width and height. Two decimals is 1% of a
# dimension, finer than anything a caller can do with it here - this server serves no pixels, so a
# box is only ever read as a rough position - while a raw float carries 17 significant digits.
_BOX_PRECISION = 2


def format_timestamp(ns: int) -> str:
    """One point on the asset's timeline as HH:MM:SS.mmm."""
    milliseconds, remainder = divmod(ns, 1_000_000)
    if remainder >= 500_000:
        milliseconds += 1
    seconds, milliseconds = divmod(milliseconds, 1_000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def format_timespan(start_ns: int | None, end_ns: int | None) -> str | None:
    """A moment's span as HH:MM:SS.mmm-HH:MM:SS.mmm, or None when either bound is missing.

    A missing bound yields None rather than a half-formatted range, so a caller never reads a
    timecode that silently stands in for an unknown boundary.
    """
    if start_ns is None or end_ns is None:
        return None
    return f"{format_timestamp(start_ns)}-{format_timestamp(end_ns)}"


def normalize_row(row: dict) -> dict:
    """Postgres types to JSON-serializable ones, without changing which fields are present.

    Applied before any projection: int8range becomes start_ns/end_ns, and the numeric and timestamp
    types psycopg hands back become float and ISO-8601 strings.
    """
    wire = dict(row)
    source_range = wire.pop("source_range", None)
    if source_range is not None:
        wire["start_ns"] = source_range.lower
        wire["end_ns"] = source_range.upper
    for key, value in wire.items():
        if isinstance(value, Decimal):
            wire[key] = float(value)
        elif isinstance(value, datetime):
            wire[key] = value.isoformat()
    return wire


def matched_by(row: dict) -> str:
    """Which retrieval leg found this moment, from the per-leg scores the legs left on it.

    The per-leg scores themselves do not go to the caller: they are incomparable between legs, and
    the one retrieval score a caller gets is the one the order was built from. Which leg matched is
    the part that is actionable - a keyword-only hit on a conceptual query is the shape a wrong-sense
    word match takes.

    The dense-only strategy never runs the keyword leg and so annotates neither score; every moment
    it returns came from the embedding leg.
    """
    dense = row.get("dense_score")
    sparse = row.get("sparse_score")
    if dense is not None and sparse is not None:
        return "both"
    if sparse is not None:
        return "keyword"
    return "semantic"


def modality(source_type: str) -> str:
    """Whether a moment's text is what was said or what is on screen."""
    return "speech" if source_type in _SPEECH_SOURCE_TYPES else "visual"


def access_policy(row: dict, tenant: str, admitted_by: str) -> dict:
    """The filter decision behind one returned moment: the tenant the call read, the moment's
    classification, and whether the caller's list or the deployment default admitted it."""
    return {"tenant": tenant, "classification": row["classification"], "admitted_by": admitted_by}


def search_chunk(row: dict, *, tenant: str, admitted_by: str) -> dict:
    """One retrieved moment as search advertises it.

    retrieval_score is the score the candidate pool was ordered by before reranking - the fused one
    under hybrid, the cosine one under dense - so a reranker that degraded leaves the results in the
    order of the one number the caller can see.
    """
    normalized = normalize_row(row)
    chunk = {field: normalized[field] for field in _CHUNK_FIELDS if field in normalized}
    chunk["timecode"] = format_timespan(chunk.get("start_ns"), chunk.get("end_ns"))
    chunk["retrieval_score"] = normalized["score"]
    chunk["modality"] = modality(normalized["source_type"])
    chunk["matched_by"] = matched_by(normalized)
    chunk["access_policy"] = access_policy(normalized, tenant, admitted_by)
    return chunk


def artifact_ref(ref: dict) -> dict:
    """One artifact reference, trimmed to what a caller can cite: what it is and where it lives.

    The stored reference is the upstream artifact object in full, including a sha256 of the
    artifact's own bytes. That digest sits one field away from content_id, which is also a sha256 of
    bytes but of the whole source asset, and passing the wrong one to any tool here returns an empty
    result with no error - so the two are never published side by side. The artifact's own id goes
    the same way: no tool here accepts one, so it can only be mistaken for the content_id beside it.
    Size, media type and access class are equally unusable from here, since this server serves no
    bytes.
    """
    return {field: ref.get(field) for field in _ARTIFACT_REF_FIELDS}


def _observation(observation: dict) -> dict:
    projected = {field: observation.get(field) for field in _OBSERVATION_FIELDS}
    box = projected.get("box")
    if isinstance(box, dict):
        projected["box"] = {
            edge: round(value, _BOX_PRECISION) if isinstance(value, (int, float)) else value
            for edge, value in box.items()
        }
    return projected


def evidence_moment(row: dict, *, tenant: str, admitted_by: str) -> dict:
    """One resolved moment as retrieve_evidence advertises it.

    An absent observation list means the row came from time-window mode, which does not resolve
    them; it stays absent so the model's None default carries that through, distinct from the empty
    list a resolved moment with nothing recorded gets.
    """
    normalized = normalize_row(row)
    moment = {field: normalized[field] for field in _EVIDENCE_FIELDS if field in normalized}
    moment["timecode"] = format_timespan(moment.get("start_ns"), moment.get("end_ns"))
    moment["modality"] = modality(normalized["source_type"])
    moment["access_policy"] = access_policy(normalized, tenant, admitted_by)

    refs = [artifact_ref(ref) for ref in normalized.get("artifact_refs") or [] if isinstance(ref, dict)]
    # Resolved from the full list before it is filtered, so hiding the frame reference from
    # artifacts cannot take frame_uri with it.
    moment["frame_uri"] = next((ref["uri"] for ref in refs if ref["kind"] == "frame"), None)
    moment["artifacts"] = [ref for ref in refs if ref["kind"] not in _ARTIFACT_KINDS_REPORTED_ELSEWHERE]

    observations = normalized.get("observations")
    if observations is not None:
        moment["observations"] = [_observation(observation) for observation in observations]
    return moment


def asset_state(row: dict, chunk_id: str | None) -> dict:
    """One asset's index-state aggregate plus the moment it was narrowed to.

    The aggregate answers for zero rows too - an asset nobody indexed here is moment_count 0 with
    null bounds, not an error and not an empty list a caller has to interpret.
    """
    state = {
        "content_id": row["content_id"],
        "chunk_id": chunk_id,
        "moment_count": row["moment_count"],
        "searchable": row["searchable"],
        "pending": row["pending"],
        "stale": row["stale"],
        "vector_namespaces": sorted(row["vector_namespaces"] or []),
        "index_versions": sorted(row["index_versions"] or []),
        "covered_from_ns": row["covered_from_ns"],
        "covered_to_ns": row["covered_to_ns"],
        "source_type_counts": row["source_type_counts"] or {},
    }
    state["coverage"] = format_timespan(state["covered_from_ns"], state["covered_to_ns"])
    return state


def job_summary(row: dict, job_id: str) -> dict:
    """A job's added-up indexing records, with its timestamps as ISO 8601."""
    normalized = normalize_row(row)
    return {
        "job_id": job_id,
        "calls": normalized["calls"],
        "bundles": normalized["bundles"],
        "indexed": normalized["indexed"],
        "skipped": normalized["skipped"],
        "failed": normalized["failed"],
        "reason_codes": normalized["reason_codes"] or {},
        "first_call_at": normalized["first_call_at"],
        "last_update_at": normalized["last_update_at"],
    }


def index_state(  # pylint: disable=too-many-arguments
    *,
    tenant: str,
    current_vector_namespace: str,
    embedding_model: str,
    tenant_moment_count: int,
    job: dict | None,
    assets: list[dict],
    assets_truncated: bool,
) -> dict:
    return {
        "tenant": tenant,
        "current_vector_namespace": current_vector_namespace,
        "embedding_model": embedding_model,
        "tenant_moment_count": tenant_moment_count,
        "job": job,
        "assets": assets,
        "assets_truncated": assets_truncated,
    }


# Storage table -> the name a caller reads the count under.
_DELETED_COUNT_NAMES = {
    "source_asset": "assets",
    "artifact": "artifacts",
    "fusion_chunk": "moments",
    "text_observation": "observations",
    "detection": "detections",
    "video_event": "events",
}


def deletion(outcome: dict, content_id: str, tenant: str, source_type: str | None, job_id: str | None) -> dict:
    """delete.delete_content's per-table counts, renamed out of storage vocabulary, plus the
    identifiers the call was asked about."""
    return {
        "record_id": outcome["record_id"],
        "content_id": content_id,
        "tenant": tenant,
        "source_type": source_type,
        "job_id": job_id,
        "deleted": {name: outcome["deleted"][table] for table, name in _DELETED_COUNT_NAMES.items()},
    }


def clearing(outcome: dict, tenant: str, job_id: str | None, embedding_model: str) -> dict:
    """delete.clear_tenant's per-table counts, renamed as for one asset's deletion."""
    return {
        "record_id": outcome["record_id"],
        "tenant": tenant,
        "job_id": job_id,
        "deleted": {name: outcome["deleted"][table] for table, name in _DELETED_COUNT_NAMES.items()},
        "reindex_superseded": outcome["reindex_superseded"],
        "embedding_model": embedding_model,
    }


def embedding_selection(outcome: dict, tenant: str, job_id: str | None) -> dict:
    return {
        "tenant": tenant,
        "model_id": outcome["model"],
        "previous_model_id": outcome["previous_model"],
        "changed": outcome["changed"],
        "vector_namespace": outcome["vector_namespace"],
        "record_id": outcome["record_id"],
        "job_id": job_id if outcome["changed"] else None,
    }
