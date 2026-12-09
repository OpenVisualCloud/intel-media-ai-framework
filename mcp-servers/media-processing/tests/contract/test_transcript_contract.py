# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
from pydantic import ValidationError

from media_mcp.contracts.transcript import (
    MAX_SEGMENT_TEXT_BYTES,
    MAX_TRANSCRIPT_SEGMENTS,
    ArtifactTranscriptData,
    TranscribeAudioRequest,
    TranscriptAudioRef,
    TranscriptResult,
    require_within_transcript_text_budget,
)


def _result_payload() -> dict[str, object]:
    return {
        "status": "ok",
        "operation_id": "operation-1",
        "source": {
            "uri": "workspace://inputs/basketball.mp4",
            "source_id": f"sha256:{'c' * 64}",
            "sha256": "c" * 64,
            "size_bytes": 48_221_904,
        },
        "audio_artifact": {
            "artifact_id": "audio-clip",
            "uri": "workspace://artifacts/audio/clip.wav",
            "media_type": "audio/x-wav",
            "size_bytes": 32_000,
            "sha256": f"sha256:{'a' * 64}",
            "source_range": {"start_ns": 5_000, "end_ns": 10_000},
        },
        "data": {
            "language": "en",
            "segment_count": 1,
            "segments": [
                {
                    "segment_id": "speech-1",
                    "text": "Evidence-bound speech.",
                    "language": "en",
                    "confidence": 0.9,
                    "evidence": {
                        "artifact_id": "audio-clip",
                        "source_range": {"start_ns": 5_100, "end_ns": 5_900},
                    },
                }
            ],
        },
        "artifacts": [],
        "warnings": [],
        "execution": {
            "contract_version": "interim-1",
            "tool_contract": "transcribe_audio@interim-1",
            "model": "fake-asr-model",
            "model_revision": "test-revision",
            "model_profile": "fake-balanced",
            "configuration": "fake-asr-config-v1",
            "reproducibility": "model_bound",
        },
        "metrics": {"elapsed_ns": 21_884_113_002},
        "error": None,
    }


def _with_data(**fields: object) -> dict[str, object]:
    """The standing payload with its `data` block overridden field by field."""
    payload = _result_payload()
    data = payload["data"]
    assert isinstance(data, dict)
    payload["data"] = data | fields
    return payload


def test_a_transcript_states_its_dominant_language_and_its_own_segment_count() -> None:
    """Both are summaries of the segments, so both must agree with them or say nothing.

    `segment_count` is redundant with the list on purpose — a consumer paging a stored transcript
    reads it without loading the segments — and redundancy that can disagree is worse than none, so a
    count that does not match the list is refused rather than corrected.
    """
    result = TranscriptResult.model_validate(_result_payload())

    assert result.data is not None
    assert result.data.language == "en"
    assert result.data.segment_count == 1

    with pytest.raises(ValidationError, match="segment_count"):
        TranscriptResult.model_validate(_with_data(segment_count=2))

    # The model reported no language, which is a fact rather than a gap to fill in.
    assert (
        TranscriptResult.model_validate(_with_data(language=None)).data.language  # type: ignore[union-attr]
        is None
    )


def test_audio_with_no_speech_is_a_successful_empty_transcript() -> None:
    """Silence is an answer, and a searchable one: "nothing was said here" is worth storing.

    An error whose retry can never succeed would be a trap, and the same audio holds the same
    silence however often it is sent. The count and the language follow the emptiness rather than
    being invented.
    """
    result = TranscriptResult.model_validate(_with_data(language=None, segment_count=0, segments=[]))

    assert result.status == "ok"
    assert result.data is not None
    assert result.data.segments == []
    assert result.data.segment_count == 0
    assert result.error is None


def test_a_failed_transcription_can_be_expressed_at_all() -> None:
    """`audio_artifact` is nullable because a call can fail before the artifact is verified.

    While it was required, no error result could be constructed: a refusal of an unknown artifact had
    no artifact to echo, so the contract could only describe calls that had already succeeded.
    """
    payload = _result_payload() | {
        "status": "error",
        "audio_artifact": None,
        "source": None,
        "data": None,
        "error": {
            "code": "EXTERNAL_UNAVAILABLE",
            "category": "external",
            "message": "The inference endpoint is unavailable.",
            "retryable": True,
        },
    }

    result = TranscriptResult.model_validate(payload)

    assert result.status == "error"
    assert result.audio_artifact is None
    assert result.data is None
    assert result.error is not None
    assert result.error.category == "external"
    # Lineage survives a failure, because it is built before the first thing that can fail.
    assert result.execution is not None


def test_lineage_declares_a_transcript_model_bound_and_admits_an_absent_revision() -> None:
    """A transcript is an observation by a named model, never a fact about the audio.

    `reproducibility` says so in the result rather than in prose a consumer has to find, which is
    what tells them never to cache it as ground truth. `model_revision` is nullable in the same
    breath: the transcription route reports no revision, and synthesizing one would put a value in
    the field a consumer keys re-embedding on that no model ever had.
    """
    result = TranscriptResult.model_validate(_result_payload())
    assert result.execution is not None
    assert result.execution.reproducibility == "model_bound"

    payload = _result_payload()
    execution = payload["execution"]
    assert isinstance(execution, dict)
    payload["execution"] = execution | {"model_revision": None}
    unrevisioned = TranscriptResult.model_validate(payload)
    assert unrevisioned.execution is not None
    assert unrevisioned.execution.model_revision is None

    # Nothing else may be claimed: a deterministic transcript would be a false promise.
    payload["execution"] = execution | {"reproducibility": "deterministic"}
    with pytest.raises(ValidationError):
        TranscriptResult.model_validate(payload)

    payload["execution"] = {key: value for key, value in execution.items() if key != "reproducibility"}
    with pytest.raises(ValidationError):
        TranscriptResult.model_validate(payload)


def test_an_empty_model_revision_is_refused_rather_than_read_as_absent() -> None:
    """Null says the route reported no revision; `""` says it reported one that is nothing.

    The nullability above is the whole reason this bound matters: a nullable field without
    `min_length` would publish the synthesized-value-worse-than-absent that the same field's own
    description argues against, and the sealed `provenance@1` would make that promise permanent.
    Every sibling field of this model carries the same bound.
    """
    payload = _result_payload()
    execution = payload["execution"]
    assert isinstance(execution, dict)

    payload["execution"] = execution | {"model_revision": ""}
    with pytest.raises(ValidationError, match="model_revision"):
        TranscriptResult.model_validate(payload)


def test_a_published_subtitle_sidecar_travels_as_an_artifact_reference() -> None:
    """The sidecar is a file, so it appears where every other produced file does.

    Bounded at one, because one call transcribes one artifact and publishes at most one sidecar for
    it — an `artifacts` list that could hold more would invite a caller to look for more.
    """
    sidecar = {
        "artifact_id": "subtitle-1",
        "uri": "workspace://artifacts/subtitles/subtitle-1.vtt",
        "media_type": "text/vtt",
        "size_bytes": 128,
        "sha256": f"sha256:{'d' * 64}",
        "source_range": {"start_ns": 5_000, "end_ns": 10_000},
    }

    result = TranscriptResult.model_validate(_result_payload() | {"artifacts": [sidecar]})

    assert [artifact.media_type for artifact in result.artifacts] == ["text/vtt"]
    assert result.artifacts[0].source_range.start_ns == 5_000

    with pytest.raises(ValidationError):
        TranscriptResult.model_validate(_result_payload() | {"artifacts": [sidecar, sidecar]})


@pytest.mark.security
def test_the_audio_argument_is_an_artifact_channel_and_only_that() -> None:
    """A `workspace://inputs/...` URI is refused by the contract, before any filesystem lookup.

    This tool transcribes what `extract_audio` produced rather than a container it would have to
    demux itself, and an artifact input is its own named channel, never a `source`. The digest
    carries the `sha256:` prefix an artifact reference uses, not the bare form a source takes, so
    the two cannot be pasted into each other's field.
    """
    for uri in (
        "workspace://inputs/basketball.mp4",
        "workspace://artifacts/../inputs/basketball.mp4",
        "/tmp/basketball.wav",
    ):
        with pytest.raises(ValidationError):
            TranscriptAudioRef(artifact_uri=uri, expected_sha256=f"sha256:{'a' * 64}")

    with pytest.raises(ValidationError):
        TranscriptAudioRef(artifact_uri="workspace://artifacts/audio/clip.wav", expected_sha256="a" * 64)


def test_the_request_defaults_to_no_language_hint_and_no_sidecar() -> None:
    """Both options are absent by default, and the deadline is bounded by the frozen envelope.

    A language hint the caller did not give must not become one, since the model detects a language
    better than a default would guess, and a sidecar nobody asked for would be an artifact published
    as a side effect.
    """
    request = TranscribeAudioRequest.model_validate(
        {
            "workspace_id": "workspace-1",
            "idempotency_key": "attempt-1",
            "audio": {
                "artifact_uri": "workspace://artifacts/audio/clip.wav",
                "expected_sha256": f"sha256:{'a' * 64}",
            },
        }
    )

    assert request.options.language is None
    assert request.options.publish_subtitles is False
    # No budget: the server computes the deadline from the model's measured speed on this machine.
    assert request.execution.timeout_seconds is None

    with pytest.raises(ValidationError):
        TranscribeAudioRequest.model_validate(
            {
                "workspace_id": "workspace-1",
                "idempotency_key": "attempt-1",
                "audio": {
                    "artifact_uri": "workspace://artifacts/audio/clip.wav",
                    "expected_sha256": f"sha256:{'a' * 64}",
                },
                "execution": {"timeout_seconds": 3601},
            }
        )


@pytest.mark.parametrize("hint", ["en-US-und-x-" + "a" * 64, "en; rm -rf", "en\nmodel=other"])
def test_a_language_hint_that_is_not_a_language_tag_is_refused(hint: str) -> None:
    """The one caller-supplied string that reaches the provider request, so it is constrained.

    It is sent as a form field in a multipart body, which is exactly the shape where an unconstrained
    string is worth refusing at the contract rather than trusting an encoder with.
    """
    with pytest.raises(ValidationError):
        TranscribeAudioRequest.model_validate(
            {
                "workspace_id": "workspace-1",
                "idempotency_key": "attempt-1",
                "audio": {
                    "artifact_uri": "workspace://artifacts/audio/clip.wav",
                    "expected_sha256": f"sha256:{'a' * 64}",
                },
                "options": {"language": hint},
            }
        )


def test_each_segment_has_evidence_and_execution_lineage() -> None:
    result = TranscriptResult.model_validate(_result_payload())

    assert result.data is not None
    assert result.audio_artifact is not None
    segment = result.data.segments[0]
    assert segment.evidence.artifact_id == result.audio_artifact.artifact_id
    assert segment.evidence.source_range.time_domain == "source"
    assert segment.evidence.source_range.start_ns == 5_100
    assert result.execution is not None
    assert result.execution.contract_version == "interim-1"
    assert result.execution.tool_contract == "transcribe_audio@interim-1"
    assert result.execution.model_profile == "fake-balanced"
    assert result.execution.configuration == "fake-asr-config-v1"

    missing_evidence = _result_payload()
    data = missing_evidence["data"]
    assert isinstance(data, dict)
    segments = data["segments"]
    assert isinstance(segments, list)
    assert isinstance(segments[0], dict)
    segments[0].pop("evidence")
    with pytest.raises(ValidationError):
        TranscriptResult.model_validate(missing_evidence)

    missing_lineage = _result_payload()
    missing_lineage["execution"] = None
    with pytest.raises(ValidationError):
        TranscriptResult.model_validate(missing_lineage)


#: A phrase-length segment, which is what whisper emits. The measurements below fill segments to the
#: byte budget instead, because that is the shape the bounds exist to refuse.
_SEGMENT_TEXT = "A rim and a ball."

#: Three bytes per character in UTF-8, which is what every CJK transcript costs. Used to prove the
#: text bounds are denominated in bytes rather than characters: this string is one third the length
#: of an ASCII string of the same weight, and the bound must treat them the same.
_CJK_CHARACTER = "漢"


def _source_segments(count: int, text: str = _SEGMENT_TEXT) -> list[dict[str, object]]:
    """Ordered, non-overlapping segments, because `TranscriptData` refuses anything else."""
    return [
        {
            "segment_id": f"segment-{index}",
            "text": text,
            "language": "english",
            "confidence": None,
            "evidence": {
                "artifact_id": "audio-clip",
                "source_range": {
                    "start_ns": index * 1_000_000,
                    "end_ns": index * 1_000_000 + 900_000,
                },
            },
        }
        for index in range(count)
    ]


def _source_data(count: int, text: str = _SEGMENT_TEXT) -> dict[str, object]:
    """A whole `data` block, so a bound under test is the only thing a case can fail on.

    `segment_count` is derived rather than passed: a case about the segment ceiling that also
    disagreed with its own count would fail for the wrong reason and still look green.
    """
    segments = _source_segments(count, text)
    return {"language": "english", "segment_count": len(segments), "segments": segments}


def _artifact_segments(count: int, text: str = _SEGMENT_TEXT) -> list[dict[str, object]]:
    return [
        {
            "segment_id": f"segment-{index}",
            "text": text,
            "language": "english",
            "confidence": None,
            "evidence": {
                "artifact_id": "audio-clip",
                "artifact_range": {
                    "start_ns": index * 1_000_000,
                    "end_ns": index * 1_000_000 + 900_000,
                },
            },
        }
        for index in range(count)
    ]


@pytest.mark.security
def test_both_transcript_shapes_bound_the_segment_count() -> None:
    """The segment list is bounded, because the 1 MiB response ceiling bounds it.

    It is the one field of a transcript that grows with what a model produced, so it is the only one
    that can carry a result past the frozen ceiling — and whisper's repetition loop is a measured way
    for a real reply to grow without limit. Both shapes are bounded, not just the published one: the
    artifact-time shape is what the client builds first, so an unbounded one there would only be
    caught after the whole reply had been converted.
    """
    at_the_bound = {"segments": _artifact_segments(MAX_TRANSCRIPT_SEGMENTS)}
    assert len(ArtifactTranscriptData.model_validate(at_the_bound).segments) == MAX_TRANSCRIPT_SEGMENTS
    with pytest.raises(ValidationError):
        ArtifactTranscriptData.model_validate({"segments": _artifact_segments(MAX_TRANSCRIPT_SEGMENTS + 1)})

    payload = _result_payload()
    payload["data"] = _source_data(MAX_TRANSCRIPT_SEGMENTS)
    assert (
        len(
            TranscriptResult.model_validate(payload).data.segments  # type: ignore[union-attr]
        )
        == MAX_TRANSCRIPT_SEGMENTS
    )
    with pytest.raises(ValidationError):
        TranscriptResult.model_validate(payload | {"data": _source_data(MAX_TRANSCRIPT_SEGMENTS + 1)})


#: The four text kinds a provider could return, chosen for what each costs **serialized** rather than
#: raw: an ASCII character costs 1 byte either way, a CJK character 3 either way, a quote 1 raw and 2
#: serialized, and a control character 1 raw and 6. CJK is the worst case for raw bytes and the *best*
#: case for escaping, so measuring it alone proves the opposite of what the ceiling needs. The caption
#: contract's own ceiling measurement is parametrized over the same four, so the two tools cannot
#: disagree about what "1 MiB serialized JSON" counts.
_TEXT_KINDS = {"ascii": "x", "cjk": _CJK_CHARACTER, "quote": '"', "control": "\x01"}


def _longest_admitted_fill(character: str) -> str:
    """The longest run of `character` a full transcript may carry, found by **asking** the contract.

    Derived rather than computed from the budget constant, so this test states no opinion about how the
    budget is denominated and measures whatever the contract actually admits. A test that sized its own
    filler would only measure the shape its author had in mind, which is how the escaping gap survived
    a green suite here for as long as it did.
    """
    low, high = 0, MAX_SEGMENT_TEXT_BYTES // len(character.encode("utf-8"))
    while low < high:
        candidate = (low + high + 1) // 2
        try:
            require_within_transcript_text_budget([character * candidate] * MAX_TRANSCRIPT_SEGMENTS)
        except ValueError:
            high = candidate - 1
        else:
            low = candidate
    assert low, f"a full transcript admits no {character!r} at all"
    return character * low


@pytest.mark.parametrize("character", _TEXT_KINDS.values(), ids=_TEXT_KINDS.keys())
def test_a_transcript_at_the_segment_bound_stays_inside_the_response_ceiling(
    character: str,
) -> None:
    """The ceiling constrains the *product* of the bounds, so the product is what is measured here.

    `docs/using/contract-semantics.md` freezes the structured response at 1 MiB serialized JSON. Bounding
    the segment count alone did not deliver that: 1024 segments of 1000 characters serialize to
    1,249,622 bytes, which the case below refuses and which passed before the text budget existed.

    Neither did bounding **raw** UTF-8 bytes, which is what the two-kind parametrization this replaced
    could not see: JSON escaping is not in a raw byte count, so 1024 segments of 512 quote characters
    were accepted at exactly the budget and serialized to 1,274,380 bytes. The filler here is the
    longest run the contract admits, so the property pinned is the one the ceiling needs — no
    transcript that passes the budget serializes past it, for any text a provider can return.
    """
    filled = _longest_admitted_fill(character)
    payload = _result_payload()
    payload["data"] = _source_data(MAX_TRANSCRIPT_SEGMENTS, filled)

    serialized = TranscriptResult.model_validate(payload).model_dump_json()

    size = len(serialized.encode("utf-8"))
    assert size < 1024 * 1024, (
        f"1024 segments of {len(filled)} {character!r} serialize to {size} bytes, past the ceiling"
    )

    # And it really is at the budget: one more character in every segment is refused.
    with pytest.raises(ValidationError, match="one response can carry"):
        TranscriptResult.model_validate(payload | {"data": _source_data(MAX_TRANSCRIPT_SEGMENTS, filled + character)})


@pytest.mark.security
def test_the_shape_that_broke_the_ceiling_is_now_refused() -> None:
    """The reproduction that showed the count bound alone was not enough, pinned as a case.

    1024 well-formed ordered placeable segments of 1000 characters each: accepted whole before the
    text budget, 1.19 MiB serialized, past a frozen ceiling with nothing between the reply and a
    caller to measure it.
    """
    payload = _result_payload()
    payload["data"] = _source_data(MAX_TRANSCRIPT_SEGMENTS, "x" * 1000)

    with pytest.raises(ValidationError):
        TranscriptResult.model_validate(payload)


@pytest.mark.security
@pytest.mark.parametrize("character", ["x", _CJK_CHARACTER])
def test_both_transcript_shapes_bound_one_segment_text_in_bytes(character: str) -> None:
    """A per-segment bound in characters cannot hold a ceiling denominated in bytes.

    The published schema carries `maxLength` in characters because that is all JSON Schema can say,
    and it is a true upper bound — a value inside the byte bound never holds more characters than
    bytes. The exact rule is the byte one, which is why a CJK string of a third the character count
    is refused at the same weight.
    """
    per_character = len(character.encode("utf-8"))
    inside = character * (MAX_SEGMENT_TEXT_BYTES // per_character)
    outside = inside + character

    assert ArtifactTranscriptData.model_validate({"segments": _artifact_segments(1, inside)}).segments[0].text == inside
    with pytest.raises(ValidationError):
        ArtifactTranscriptData.model_validate({"segments": _artifact_segments(1, outside)})
    with pytest.raises(ValidationError):
        TranscriptResult.model_validate(_result_payload() | {"data": _source_data(1, outside)})


@pytest.mark.security
def test_both_transcript_shapes_refuse_inline_media_in_segment_text() -> None:
    """Media never travels inside a result, and segment text is a place it could arrive.

    `SummaryClaim.text` and `CaptionData.description` both run this validator; a transcript segment is
    the same kind of model-produced free text and the client is its first writer, so the gap closes
    before any tool publishes the shape and seals it.
    """
    inline = "data:image/png;base64,AAAA"

    with pytest.raises(ValidationError):
        ArtifactTranscriptData.model_validate({"segments": _artifact_segments(1, inline)})
    with pytest.raises(ValidationError):
        TranscriptResult.model_validate(_result_payload() | {"data": _source_data(1, inline)})
