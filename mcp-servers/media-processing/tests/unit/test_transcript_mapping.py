import pytest

from media_mcp.contracts.artifact import ArtifactRef
from media_mcp.contracts.transcript import (
    ArtifactTimeRange,
    ArtifactTranscriptData,
    ArtifactTranscriptEvidence,
    ArtifactTranscriptSegment,
)
from media_mcp.transcripts import (
    TranscriptTimeMappingError,
    map_transcript_to_source_time,
)


def _artifact(*, start_ns: int = 10_000, end_ns: int = 20_000) -> ArtifactRef:
    return ArtifactRef.model_validate(
        {
            "artifact_id": "audio-clip",
            "uri": "workspace://artifacts/audio/clip.wav",
            "media_type": "audio/x-wav",
            "size_bytes": 16,
            "sha256": f"sha256:{'b' * 64}",
            "source_range": {"start_ns": start_ns, "end_ns": end_ns},
        }
    )


def _transcript(
    *, artifact_id: str = "audio-clip", start_ns: int = 100, end_ns: int = 900
) -> ArtifactTranscriptData:
    return ArtifactTranscriptData(
        segments=[
            ArtifactTranscriptSegment(
                segment_id="speech-1",
                text="Mapped speech.",
                evidence=ArtifactTranscriptEvidence(
                    artifact_id=artifact_id,
                    artifact_range=ArtifactTimeRange(
                        start_ns=start_ns,
                        end_ns=end_ns,
                    ),
                ),
            )
        ]
    )


def _two_segments(
    *, first: tuple[int, int], second: tuple[int, int]
) -> ArtifactTranscriptData:
    """Two segments in the order given, so a test can put them out of order or overlap them.

    Built with the ordinary validating constructor, which needs no bypass: `ArtifactTranscriptData`
    accepts any pair, because it is the artifact-time shape and deliberately does not check ordering,
    while the *source*-time shape it maps into does. So an out-of-order pair arrives at the mapper
    already valid, and the refusal a case asserts is unambiguously the mapper's own. Were the
    artifact-time shape ever to gain an ordering rule, these constructions would fail here loudly
    instead of proving the wrong layer — which is the signal worth having, and is why nothing here
    reaches for `model_construct`.
    """
    return ArtifactTranscriptData(
        segments=[
            ArtifactTranscriptSegment(
                segment_id=f"speech-{index}",
                text=f"Segment {index}.",
                evidence=ArtifactTranscriptEvidence(
                    artifact_id="audio-clip",
                    artifact_range=ArtifactTimeRange(start_ns=start_ns, end_ns=end_ns),
                ),
            )
            for index, (start_ns, end_ns) in enumerate((first, second))
        ]
    )


def test_transcript_mapper_offsets_a_segment_onto_the_sources_own_timeline() -> None:
    """The one piece of arithmetic this module exists for, asserted on a non-zero offset.

    An artifact starting 10,000 ns into the source carries a segment at 100-900 ns of its own
    timeline, and the caller must be handed 10,100-10,900 — the whole reason a transcript is worth
    storing is that this addition already happened server-side.
    """
    mapped = map_transcript_to_source_time(
        _artifact(start_ns=10_000, end_ns=20_000),
        _transcript(start_ns=100, end_ns=900),
    )

    (segment,) = mapped.segments
    assert segment.evidence.source_range.time_domain == "source"
    assert segment.evidence.source_range.start_ns == 10_100
    assert segment.evidence.source_range.end_ns == 10_900
    assert segment.evidence.artifact_id == "audio-clip"
    assert segment.text == "Mapped speech."


def test_transcript_mapper_refuses_overlapping_evidence() -> None:
    """Overlap is refused here rather than corrected, because neither time is known to be wrong.

    This is what lets a caller store the result without de-duplicating: a returned transcript is
    non-overlapping by construction, and a reply that is not never becomes one.
    """
    with pytest.raises(TranscriptTimeMappingError, match="ordered and non-overlapping"):
        map_transcript_to_source_time(
            _artifact(), _two_segments(first=(100, 900), second=(800, 1_500))
        )


def test_transcript_mapper_refuses_evidence_that_runs_backwards() -> None:
    """Out of order is the same refusal as overlapping, and needs its own case.

    A single check enforces both, so one test passing says nothing about the other: a reply whose
    second segment ends before the first begins shares no nanosecond with it and would slip past a
    check that only looked for intersection.
    """
    with pytest.raises(TranscriptTimeMappingError, match="ordered and non-overlapping"):
        map_transcript_to_source_time(
            _artifact(), _two_segments(first=(2_000, 3_000), second=(100, 900))
        )


def test_transcript_mapper_refuses_a_discontinuous_artifact() -> None:
    """A gap inside the artifact makes its own offset arithmetic a lie.

    Adding one start offset to every segment assumes the audio runs continuously from it. Where the
    extraction recorded a discontinuity, some later segment sits at an unknown distance from that
    start, so there is no offset to add and the refusal is the only honest answer.
    """
    discontinuous = ArtifactRef.model_validate(
        {
            "artifact_id": "audio-clip",
            "uri": "workspace://artifacts/audio/clip.wav",
            "media_type": "audio/x-wav",
            "size_bytes": 16,
            "sha256": f"sha256:{'b' * 64}",
            "source_range": {
                "start_ns": 10_000,
                "end_ns": 20_000,
                "discontinuity": True,
            },
        }
    )

    with pytest.raises(TranscriptTimeMappingError, match="discontinuous"):
        map_transcript_to_source_time(discontinuous, _transcript())


def test_transcript_mapper_rejects_invalid_artifact_evidence() -> None:
    with pytest.raises(TranscriptTimeMappingError, match="crosses artifacts"):
        map_transcript_to_source_time(
            _artifact(), _transcript(artifact_id="different-artifact")
        )

    with pytest.raises(TranscriptTimeMappingError, match="outside"):
        map_transcript_to_source_time(
            _artifact(), _transcript(start_ns=9_500, end_ns=10_500)
        )

    with pytest.raises(TranscriptTimeMappingError, match="overflows"):
        map_transcript_to_source_time(
            _artifact(start_ns=(1 << 63) - 500, end_ns=(1 << 63) + 1_000),
            _transcript(start_ns=100, end_ns=600),
        )


def test_transcript_mapper_rejects_negative_unvalidated_evidence() -> None:
    invalid_range = ArtifactTimeRange.model_construct(start_ns=-1, end_ns=5)
    transcript = ArtifactTranscriptData.model_construct(
        segments=[
            ArtifactTranscriptSegment.model_construct(
                segment_id="negative",
                text="Invalid.",
                language=None,
                confidence=None,
                evidence=ArtifactTranscriptEvidence.model_construct(
                    artifact_id="audio-clip",
                    artifact_range=invalid_range,
                ),
            )
        ]
    )

    with pytest.raises(TranscriptTimeMappingError, match="negative"):
        map_transcript_to_source_time(_artifact(), transcript)