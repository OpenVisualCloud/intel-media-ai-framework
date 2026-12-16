# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Resolve moments to their evidence, in two modes backing the one retrieve_evidence tool.

resolve_moment (one chunk_key): fusion_chunk joined with source_asset for source-level identity, plus
the caption(s) tied to this exact chunk (text_observation) and any transcript_segment chunk whose
time_span overlaps it - three queries, the full evidence for something the caller is about to cite.

resolve_range (a time window): the same joined row for every chunk overlapping [from_ns, to_ns), in
time order, in one query and WITHOUT the two per-chunk observation queries. That is the deliberate
asymmetry - a wide window over a long asset is hundreds of chunks, and resolving observations for each
would be hundreds of queries and a caption-text payload far larger than the caller asked for. Rows
from this mode carry no observation list at all, which wire.py turns into a null rather than an empty
one, so "not looked up" stays distinct from "nothing recorded" without a second flag to read first.

Skipping the observations bounds the payload per chunk but not the number of chunks: a window can be
the whole asset, and an hour sampled once a second is thousands of rows the caller did not ask for one
by one. So window mode is paged, with a default that returns a readable page rather than a timeline
dump. The order carries the chunk key as a tiebreaker because two chunks can start at the same
instant, and paging over a non-deterministic order silently drops and repeats rows across pages.

This server serves no media bytes, so both modes return references and text only.

Classification filtering happens in SQL in both modes rather than over already-returned rows, and
both require the list of classifications to return: there is no unfiltered call.
"""

DEFAULT_WINDOW_LIMIT = 50

_RESOLVE_MOMENT_SQL = """
SELECT fc.chunk_id AS chunk_pk, fc.source_id AS content_id, sa.uri AS source_uri,
       fc.chunk_key AS chunk_id, fc.time_span AS source_range, fc.fused_text, fc.artifact_refs,
       fc.classification, fc.discontinuity, fc.source_type
FROM fusion_chunk fc
JOIN source_asset sa ON sa.tenant = fc.tenant AND sa.source_id = fc.source_id
WHERE fc.source_id = %(content_id)s AND fc.chunk_key = %(chunk_id)s AND fc.tenant = %(tenant)s
  AND fc.classification = ANY(%(allowed_classifications)s::text[]);
"""

# Same projection as _RESOLVE_MOMENT_SQL minus chunk_pk, which only exists to key the observation
# queries this mode does not run.
_RESOLVE_RANGE_SQL = """
SELECT fc.source_id AS content_id, sa.uri AS source_uri, fc.chunk_key AS chunk_id,
       fc.time_span AS source_range, fc.fused_text, fc.artifact_refs, fc.classification,
       fc.discontinuity, fc.source_type
FROM fusion_chunk fc
JOIN source_asset sa ON sa.tenant = fc.tenant AND sa.source_id = fc.source_id
WHERE fc.source_id = %(content_id)s AND fc.tenant = %(tenant)s
  AND fc.classification = ANY(%(allowed_classifications)s::text[])
  AND fc.time_span && int8range(%(start_ns)s, %(end_ns)s, '[)')
ORDER BY lower(fc.time_span), fc.chunk_key
LIMIT %(limit)s OFFSET %(offset)s;
"""

# Reading order, not alphabetical: the whole-chunk caption (vlm_caption for a frame, scene_caption
# for an event) before the region detail that refines it, both then ordered by their own time span,
# with observation_pk as a stable final tiebreaker. NULLS LAST places observations that have no
# source_range after those that do.
_CAPTIONS_SQL = """
SELECT modality, content, confidence, source_range
FROM text_observation
WHERE tenant = %(tenant)s AND source_id = %(source_id)s AND chunk_id = %(chunk_pk)s
ORDER BY lower(source_range) NULLS LAST,
         CASE modality WHEN 'vlm_caption' THEN 0 WHEN 'scene_caption' THEN 0 ELSE 1 END,
         observation_pk;
"""

# transcript_segment chunks are their own fusion_chunk rows, time-ranged on the segment's own
# source_range independent of frame sampling, so "the spoken line(s) co-occurring with this chunk" is
# a time_span overlap, not a text_observation join. Each overlapping segment is a moment in its own
# right, so it passes the same tenant and classification filter as the moment it is attached to:
# a frame must never carry another tenant's speech, or speech the filter excludes, as its evidence.
_OVERLAPPING_TRANSCRIPT_SQL = """
SELECT fused_text, time_span
FROM fusion_chunk
WHERE source_id = %(source_id)s AND source_type = 'transcript_segment'
  AND tenant = %(tenant)s
  AND classification = ANY(%(allowed_classifications)s::text[])
  AND chunk_id != %(chunk_pk)s
  AND time_span && int8range(%(start_ns)s, %(end_ns)s, '[)')
ORDER BY time_span;
"""

# The frame every detection in a chunk sits in is the same one, reported once on the moment from its
# artifact references rather than repeated per box. What differs per detection is its own crop, so
# that is what is joined here.
_DETECTIONS_SQL = """
SELECT d.label, d.confidence, d.box, crop.uri AS crop_uri
FROM detection d
LEFT JOIN artifact crop ON crop.tenant = d.tenant AND crop.artifact_id = d.crop_artifact_id
WHERE d.tenant = %(tenant)s AND d.chunk_id = %(chunk_pk)s
ORDER BY d.confidence DESC NULLS LAST;
"""


async def _rows(cur) -> list[dict]:
    columns = [c.name for c in cur.description]
    return [dict(zip(columns, row)) for row in await cur.fetchall()]


async def resolve_moment(
    conn,
    content_id: str,
    chunk_id: str,
    tenant: str,
    *,
    allowed_classifications: list[str],
) -> dict | None:
    """One moment with its underlying observations resolved."""
    async with conn.cursor() as cur:
        await cur.execute(
            _RESOLVE_MOMENT_SQL,
            {
                "content_id": content_id,
                "chunk_id": chunk_id,
                "tenant": tenant,
                "allowed_classifications": list(allowed_classifications),
            },
        )
        rows = await _rows(cur)
    if not rows:
        return None
    result = rows[0]
    chunk_pk = result.pop("chunk_pk")
    time_span = result["source_range"]

    async with conn.cursor() as cur:
        await cur.execute(
            _CAPTIONS_SQL,
            {"tenant": tenant, "source_id": content_id, "chunk_pk": chunk_pk},
        )
        caption_rows = await cur.fetchall()
    async with conn.cursor() as cur:
        await cur.execute(_DETECTIONS_SQL, {"tenant": tenant, "chunk_pk": chunk_pk})
        detection_rows = await cur.fetchall()
    async with conn.cursor() as cur:
        await cur.execute(
            _OVERLAPPING_TRANSCRIPT_SQL,
            {
                "source_id": content_id,
                "chunk_pk": chunk_pk,
                "tenant": tenant,
                "allowed_classifications": list(allowed_classifications),
                "start_ns": time_span.lower,
                "end_ns": time_span.upper,
            },
        )
        transcript_rows = await cur.fetchall()

    result["observations"] = (
        [
            {
                "modality": modality,
                "content": content,
                "confidence": confidence,
                "start_ns": obs_range.lower if obs_range is not None else None,
                "end_ns": obs_range.upper if obs_range is not None else None,
            }
            for modality, content, confidence, obs_range in caption_rows
        ]
        + [
            {
                "modality": "detection",
                "content": label,
                "confidence": confidence,
                "box": box,
                "crop_uri": crop_uri,
            }
            for label, confidence, box, crop_uri in detection_rows
        ]
        + [
            {
                "modality": "transcript_segment",
                "content": fused_text,
                "start_ns": span.lower,
                "end_ns": span.upper,
            }
            for fused_text, span in transcript_rows
        ]
    )
    return result


async def resolve_range(  # pylint: disable=too-many-arguments  # the window, the tenant scope and the paging, each its own argument
    conn,
    content_id: str,
    from_ns: int,
    to_ns: int,
    tenant: str,
    *,
    allowed_classifications: list[str],
    limit: int = DEFAULT_WINDOW_LIMIT,
    offset: int = 0,
) -> list[dict]:
    """One page of the moments overlapping the window, in time order, without their observations.

    Rows come back with no observation key at all rather than an empty list, which is what lets the
    advertised result distinguish "not resolved" from "resolved and empty".
    """
    if not tenant:
        return []
    async with conn.cursor() as cur:
        await cur.execute(
            _RESOLVE_RANGE_SQL,
            {
                "content_id": content_id,
                "tenant": tenant,
                "start_ns": from_ns,
                "end_ns": to_ns,
                "allowed_classifications": list(allowed_classifications),
                "limit": limit,
                "offset": offset,
            },
        )
        return await _rows(cur)
