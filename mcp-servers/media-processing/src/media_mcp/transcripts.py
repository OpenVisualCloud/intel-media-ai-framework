# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from media_mcp.contracts.artifact import ArtifactRef, SourceTimeRange
from media_mcp.contracts.transcript import (
    ArtifactTranscriptData,
    TranscriptData,
    TranscriptEvidence,
    TranscriptSegment,
)

MAX_TIME_NS = (1 << 63) - 1


class TranscriptTimeMappingError(ValueError):
    pass


def map_transcript_to_source_time(
    audio_artifact: ArtifactRef,
    transcript: ArtifactTranscriptData,
    *,
    language: str | None = None,
) -> TranscriptData:
    """Rewrite an artifact-time transcript onto the source's own timeline.

    `language` is the dominant language the model reported for the whole reply, which the
    artifact-time shape does not carry: it is a property of the reply rather than of any segment, and
    the published shape summarizes it. Defaulted to `None` because "the model reported none" is the
    honest answer whenever a caller has nothing to pass, and nothing here may invent one.
    """
    if audio_artifact.source_range.discontinuity:
        raise TranscriptTimeMappingError("discontinuous artifact time cannot be mapped")
    artifact_duration_ns = audio_artifact.source_range.end_ns - audio_artifact.source_range.start_ns
    mapped_segments = []
    previous_end_ns = 0
    for segment in transcript.segments:
        evidence = segment.evidence
        artifact_range = evidence.artifact_range
        if evidence.artifact_id != audio_artifact.artifact_id:
            raise TranscriptTimeMappingError("transcript evidence crosses artifacts")
        if artifact_range.start_ns < 0 or artifact_range.end_ns <= 0:
            raise TranscriptTimeMappingError("transcript evidence contains negative time")
        if artifact_range.end_ns > artifact_duration_ns:
            raise TranscriptTimeMappingError("transcript evidence is outside the artifact")
        if artifact_range.start_ns < previous_end_ns:
            raise TranscriptTimeMappingError("transcript evidence must be ordered and non-overlapping")
        source_start_ns = audio_artifact.source_range.start_ns + artifact_range.start_ns
        source_end_ns = audio_artifact.source_range.start_ns + artifact_range.end_ns
        if source_start_ns > MAX_TIME_NS or source_end_ns > MAX_TIME_NS:
            raise TranscriptTimeMappingError("source time overflows signed nanoseconds")
        mapped_segments.append(
            TranscriptSegment(
                segment_id=segment.segment_id,
                text=segment.text,
                language=segment.language,
                confidence=segment.confidence,
                evidence=TranscriptEvidence(
                    artifact_id=audio_artifact.artifact_id,
                    source_range=SourceTimeRange(
                        start_ns=source_start_ns,
                        end_ns=source_end_ns,
                    ),
                ),
            )
        )
        previous_end_ns = artifact_range.end_ns
    return TranscriptData(
        language=language,
        segment_count=len(mapped_segments),
        segments=mapped_segments,
    )
