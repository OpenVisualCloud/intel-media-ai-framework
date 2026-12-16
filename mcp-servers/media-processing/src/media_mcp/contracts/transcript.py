# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterable
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from media_mcp.contracts.artifact import ArtifactRef, SourceTimeRange
from media_mcp.contracts.caption import (
    json_escaped_text_bytes,
    validate_no_inline_media_data_uri,
)
from media_mcp.contracts.common import (
    IDEMPOTENCY_KEY_DESCRIPTION,
    WORKSPACE_ID_DESCRIPTION,
    ContractModel,
    ErrorField,
    ExecutionMetrics,
    OperationIdField,
    ResultContractModel,
    ResultSourceField,
    StatusField,
    WarningsField,
    validate_result_state,
)
from media_mcp.contracts.constraints import WORKSPACE_ARTIFACT_URI_PATTERN
from media_mcp.contracts.model_profile import model_profile_field

# Three bounds hold a transcript inside the 1 MiB serialized-JSON response ceiling
# (`docs/using/contract-semantics.md#media-operating-envelope`), which nothing between a reply and a
# caller measures, so a per-contract bound is the whole enforcement — as it is for
# `MAX_DETECTIONS_PER_FRAME`.
#
# **The ceiling constrains the product, and no single field does.** A count bound alone was tried and
# did not deliver it: 1024 segments of 1000 characters serialize to 1,249,622 bytes, every segment
# well-formed and placeable. Bounding the count against short text and the text against few segments
# is two arguments about two different worst cases, and the dangerous reply — whisper's repetition
# loop restating the same words — is at neither. So the count and per-segment bounds keep each
# dimension above what speech can produce, and the aggregate budget is what the ceiling requires.
#
# The arithmetic, from measurements pinned in `tests/contract/test_transcript_contract.py`: one
# segment's fixed structure costs about 220 bytes serialized, a transcript's other blocks about 600
# between them, and text costs what it costs serialized. At every bound at once,
# 1024 x 220 + 600 + 524,288 = 750,168 bytes, or 0.72 MiB — 28% inside the ceiling, with room for a
# field to be added to a segment later.
#
# **The text bounds are in bytes, not characters, because the ceiling is.** A character bound is three
# times looser for a CJK transcript and four times for one carrying emoji, so it cannot state this
# arithmetic. Segment text also carries a character `max_length`, because that is all a JSON Schema can
# express and a consumer generating types from the published document should see a bound. It is a true
# upper bound rather than the exact rule: a value inside the byte bound never holds more characters
# than bytes.
#
# **The aggregate budget charges each segment its JSON-escaped length rather than its raw one**, because
# what the ceiling bounds is the serialized document and escaping is not in a raw count: `"` and `\`
# cost two serialized bytes each and a control character six. 1024 segments of 512 quote characters are
# exactly 524,288 raw bytes and serialize to 1,274,621 — accepted by a raw budget, every segment inside
# the per-segment bound, and past the ceiling. The per-segment bound stays raw: it says what one segment
# of speech may hold, and the aggregate is what the ceiling needs. `json_escaped_text_bytes`, shared
# with the caption contract, is what makes the two tools count the ceiling the same way.
#
# A reply past any of the three is **refused rather than truncated**, exactly as an overfull frame is:
# a shortened transcript reads as a complete account of what was said.

#: One segment per second of the longest admissible audio — the same envelope caps a source at 15
#: minutes, so 900 seconds of speech — rounded up to the power of two the sibling bounds use. Whisper
#: segments a phrase at a time, so real speech sits several times inside this.
MAX_TRANSCRIPT_SEGMENTS = 1024

#: What one segment may carry, in UTF-8 bytes. Whisper decodes in a 30-second window, so one segment
#: is at most 30 seconds of speech: about 450 bytes of English at 150 words a minute and 810 at 250,
#: and about 900 bytes of Japanese at three bytes a character. 1024 clears every one of those, so the
#: bound refuses no segment a speaker can produce.
MAX_SEGMENT_TEXT_BYTES = 1024

#: The same number as a character bound, which is what the published schema can state.
MAX_SEGMENT_TEXT_CHARACTERS = MAX_SEGMENT_TEXT_BYTES

#: What all of a transcript's segments may carry together, in **JSON-escaped** bytes. **This is the bound
#: that delivers the ceiling**, and it refuses nothing real by a wide margin: 900 seconds of speech at 250
#: words a minute is about 3,750 words, roughly 25 KB of English or 75 KB of a three-byte script, so
#: this sits some twenty times above the most text the longest admissible audio can hold. Only a reply
#: that stopped describing the audio can reach it.
MAX_TRANSCRIPT_TEXT_BYTES = 512 * 1024


#: The words of one segment, described once because both time domains carry the same field.
SEGMENT_TEXT_DESCRIPTION = (
    "What was said in this segment. At most 1024 UTF-8 bytes, and a transcript's segments carry at "
    "most 512 KiB between them once JSON-escaped — a quote, a backslash or a control character costs "
    "more than one byte there — so that one result always fits the response ceiling. A reply past "
    "either is refused rather than shortened."
)


def validate_segment_text(value: str) -> str:
    """One rule for a segment's words, applied in both time domains.

    Two things are refused. Text past `MAX_SEGMENT_TEXT_BYTES` cannot be part of a transcript that
    fits the response ceiling, and an inline data URI is media travelling inside a result, which
    the contract forbids and this validator enforces. Model-produced free text is
    where that arrives, which is why the caption and summary contracts run the same check.
    """
    if len(value.encode("utf-8")) > MAX_SEGMENT_TEXT_BYTES:
        raise ValueError(f"segment text exceeds {MAX_SEGMENT_TEXT_BYTES} UTF-8 bytes")
    validate_no_inline_media_data_uri(value)
    return value


def require_within_transcript_text_budget(texts: Iterable[str]) -> None:
    """Refuse a transcript whose segments together outgrow one response.

    The bound the ceiling actually needs, because the ceiling constrains the total and neither the
    count nor the per-segment length does. Callable rather than only a validator so the client can
    translate it into a registered failure code instead of letting a bare `ValueError` escape.

    Each segment is charged what it costs **serialized**, since a JSON document is what the ceiling
    bounds — the same measurement the caption batch's budget uses, and the same reason.
    """
    total = sum(json_escaped_text_bytes(text) for text in texts)
    if total > MAX_TRANSCRIPT_TEXT_BYTES:
        raise ValueError(
            f"transcript text totals {total} JSON-escaped bytes, above the "
            f"{MAX_TRANSCRIPT_TEXT_BYTES} bytes one response can carry"
        )


#: A language hint, as a BCP-47 tag. Constrained because this is the **one caller-supplied string that
#: reaches the provider request**, where it is sent as a form field in a multipart body: an
#: unconstrained value there is a string trusted to an encoder rather than validated at the boundary
#: that owns it. The shape admits a primary subtag plus up to four refinements, which covers `en`,
#: `en-US`, `zh-Hans-CN`, and the longer names a model reports back, and admits nothing carrying a
#: newline, a separator, or a shell character.
LANGUAGE_TAG_PATTERN = r"^[A-Za-z]{2,8}(-[A-Za-z0-9]{1,8}){0,4}$"

#: The most one transcription may be given, which is also the default ceiling of a computed deadline
#: (`media_mcp.inference.speed.DeadlinePolicy`). The tool makes one provider call, so the operation's
#: deadline is that call's; how long it actually gets is computed from the chosen model's measured speed on
#: this machine for this much audio. The operator's `MEDIA_MCP_INFERENCE_TIMEOUT_SECONDS`, when set, bounds
#: the request too, and the shorter of the two wins.
MAX_TRANSCRIPTION_TIMEOUT_SECONDS = 3600

#: How many artifacts one call publishes. A sidecar is the only file this tool can produce, and it
#: produces at most one, so a wider list would invite a caller to look for something that is never
#: there.
MAX_TRANSCRIPT_ARTIFACTS = 1


class TranscriptAudioRef(ContractModel):
    """The audio to transcribe, as a reference to an artifact this server published earlier.

    This is **not** a source argument. A `workspace://inputs/...` URI is refused: this tool
    transcribes what `extract_audio` produced rather than a container it would have to demux itself,
    and an artifact input travels through its own explicitly named channel, because an artifact is
    output only.
    """

    artifact_uri: str = Field(
        pattern=WORKSPACE_ARTIFACT_URI_PATTERN,
        description=(
            "The WAV, as workspace://artifacts/<name>. Copy it unchanged from an extract_audio "
            "reply. A workspace://inputs/... URI is refused."
        ),
    )
    expected_sha256: str = Field(
        pattern=r"^sha256:[0-9a-f]{64}$",
        description=(
            "The artifact's checksum, as sha256: followed by 64 lowercase hexadecimal characters. "
            "**Note the prefix**: this is copied verbatim from an artifact's own sha256, unlike a "
            "source's expected_sha256, which carries none."
        ),
    )


class TranscribeAudioOptions(ContractModel):
    """How to transcribe, and what to publish alongside the transcript."""

    language: str | None = Field(
        default=None,
        pattern=LANGUAGE_TAG_PATTERN,
        description=(
            "A language hint, as a BCP-47 tag such as en. Omit to let the model detect it. A hint is "
            "not a guarantee: the language the model actually reports comes back per segment, and it "
            "may differ from the hint on multilingual audio."
        ),
    )
    publish_subtitles: bool = Field(
        default=False,
        description=(
            "When true, a WebVTT sidecar is published as its own artifact alongside the inline "
            "segments, for a player that wants to display captions. **The inline segments remain "
            "authoritative**: the sidecar is derived from them, carries the same source times at "
            "millisecond precision, and is regenerable at any time."
        ),
    )
    model_profile: str | None = model_profile_field("speech")


class TranscribeAudioExecution(ContractModel):
    """The deadline for one transcription."""

    timeout_seconds: int | None = Field(
        default=None,
        ge=1,
        le=MAX_TRANSCRIPTION_TIMEOUT_SECONDS,
        description=(
            "The most this transcription may take, in seconds, at most 3600. **Omit it** to let the server "
            "compute the deadline from how fast the chosen model has been on this machine for this much audio. "
            "A transcription predicted to need longer than the value given is refused at once with "
            "DEADLINE_TOO_SHORT, saying how many seconds of audio would fit, so extract a shorter piece. "
            "A deadline that expires returns DEADLINE_EXCEEDED, retryable."
        ),
    )


class TranscribeAudioRequest(ContractModel):
    workspace_id: str = Field(min_length=1, description=WORKSPACE_ID_DESCRIPTION)
    idempotency_key: str = Field(min_length=1, max_length=256, description=IDEMPOTENCY_KEY_DESCRIPTION)
    audio: TranscriptAudioRef
    options: TranscribeAudioOptions = Field(default_factory=TranscribeAudioOptions)
    execution: TranscribeAudioExecution = Field(default_factory=TranscribeAudioExecution)


class ArtifactTimeRange(ContractModel):
    time_domain: Literal["artifact"] = "artifact"
    start_ns: int = Field(ge=0)
    end_ns: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        if self.end_ns <= self.start_ns:
            raise ValueError("end_ns must be greater than start_ns")
        return self


class ArtifactTranscriptEvidence(ContractModel):
    artifact_id: str = Field(min_length=1)
    artifact_range: ArtifactTimeRange


class ArtifactTranscriptSegment(ContractModel):
    segment_id: str = Field(min_length=1)
    text: str = Field(
        min_length=1,
        max_length=MAX_SEGMENT_TEXT_CHARACTERS,
        description=SEGMENT_TEXT_DESCRIPTION,
    )
    language: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    evidence: ArtifactTranscriptEvidence

    @field_validator("text")
    @classmethod
    def reject_untranscribable_text(cls, value: str) -> str:
        return validate_segment_text(value)


class ArtifactTranscriptData(ContractModel):
    segments: list[ArtifactTranscriptSegment] = Field(max_length=MAX_TRANSCRIPT_SEGMENTS)

    @model_validator(mode="after")
    def validate_text_budget(self) -> Self:
        require_within_transcript_text_budget(segment.text for segment in self.segments)
        return self


class TranscriptEvidence(ContractModel):
    """What to cite when a segment is stored or reported."""

    artifact_id: str = Field(
        min_length=1,
        description=(
            "The audio artifact this segment came from, matching the result's `audio_artifact."
            "artifact_id`. Cite it rather than the video, because it is the bytes a model actually "
            "heard."
        ),
    )
    source_range: SourceTimeRange = Field(
        description=(
            "The span in the **original video's** timeline, in integer nanoseconds, half-open. "
            "Already mapped from the audio's own timeline, so no offset arithmetic is needed on your "
            "side. **This is the field to index**: it is what joins a spoken line to a frame, a clip "
            "or an event over the same moment."
        )
    )


class TranscriptSegment(ContractModel):
    segment_id: str = Field(
        min_length=1,
        description=(
            "Identifier for this segment **within this result**, stable across a replayed call. "
            "**Not globally unique** — the same value recurs in every transcript, so a primary key "
            "must be composite, for example the source, the tool contract, the idempotency key and "
            "this."
        ),
    )
    text: str = Field(
        min_length=1,
        max_length=MAX_SEGMENT_TEXT_CHARACTERS,
        description=SEGMENT_TEXT_DESCRIPTION,
    )
    language: str | None = Field(
        default=None,
        description=(
            "The language the model reported for **this segment**, as a BCP-47 tag, or null where it "
            "reported none. Per segment rather than per transcript so multilingual audio is "
            "representable, though a route that reports one language for the whole reply gives every "
            "segment the same value."
        ),
    )
    confidence: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "The model's own confidence for this segment, or null where it reports none. **Never "
            "synthesized**: a log-probability is not a calibrated confidence, so this stays null "
            "rather than carrying a rescaled guess."
        ),
    )
    evidence: TranscriptEvidence = Field(description="What to cite when this segment is stored or reported.")

    @field_validator("text")
    @classmethod
    def reject_untranscribable_text(cls, value: str) -> str:
        return validate_segment_text(value)


class TranscriptData(ContractModel):
    """What was said, in the original video's own timeline."""

    language: str | None = Field(
        description=(
            "The dominant language the model reported across the whole transcript, exactly as it "
            "reported it, or null when it reported none. A summary of the per-segment values rather "
            "than a substitute for them, and never synthesized from a hint."
        )
    )
    segment_count: int = Field(
        ge=0,
        description=(
            "How many segments the transcript holds. Always equal to the length of segments — a "
            "result whose count disagreed with its list is refused rather than corrected — so a "
            "consumer can read the size of a stored transcript without loading it."
        ),
    )
    segments: list[TranscriptSegment] = Field(
        max_length=MAX_TRANSCRIPT_SEGMENTS,
        description=(
            "The transcript, in source order. **Validated ordered and non-overlapping**: each "
            "segment's start is at or after the previous segment's end, so a time index over a "
            "stored transcript needs no de-duplication. Silence is absent rather than represented, "
            "so the segments do not tile the range. **Empty is a valid successful answer**: audio "
            "with no detected speech is silence, not a failure."
        ),
    )

    @model_validator(mode="after")
    def validate_text_budget(self) -> Self:
        require_within_transcript_text_budget(segment.text for segment in self.segments)
        return self

    @model_validator(mode="after")
    def validate_segment_count(self) -> Self:
        if self.segment_count != len(self.segments):
            raise ValueError("segment_count must equal the number of segments")
        return self

    @model_validator(mode="after")
    def validate_ordered_non_overlapping_segments(self) -> Self:
        previous_end_ns = 0
        for index, segment in enumerate(self.segments):
            source_range = segment.evidence.source_range
            if index > 0 and source_range.start_ns < previous_end_ns:
                raise ValueError("transcript segments must be ordered and non-overlapping")
            previous_end_ns = source_range.end_ns
        return self


class ExternalExecutionLineage(ContractModel):
    """How a hosted model produced this answer, so a stored observation stays re-derivable.

    Published as `provenance@1`. The model revision may be null, because a transcription route
    that reports no revision could otherwise be satisfied only by inventing a value, and the lineage
    states its reproducibility, so a consumer holding a `model_bound` result can tell that from the
    result itself.
    """

    contract_version: str = Field(
        min_length=1,
        description=(
            "The version of the **external** contract this reply was validated against, which moves "
            "independently of tool_contract: our tool version and the shape the endpoint answers in "
            "are separate facts."
        ),
    )
    tool_contract: str = Field(
        min_length=1,
        description=(
            "The tool and its contract version, as name@x.y.z. Store this on every row: it scopes "
            "idempotency replay and is hashed into artifact identifiers."
        ),
    )
    model: str = Field(
        min_length=1,
        description=(
            "Which model answered, as the reply named it rather than as the alias we asked for, so a "
            "gateway routing a capability to a specific model is visible here."
        ),
    )
    model_revision: str | None = Field(
        min_length=1,
        description=(
            "Which revision of it, or null where the route reports none. **Persist this on every "
            "vector row**: a revision change invalidates the embedding. Null is reported rather than "
            "a synthesized value, because a made-up revision is worse than an absent one for exactly "
            "the consumer who keys re-embedding on it."
        ),
    )
    model_profile: str = Field(
        min_length=1,
        description=(
            "The model profile this call used, by the name this deployment gives it, such as "
            "speech-to-text. Never a URL and never a raw model identifier."
        ),
    )
    configuration: str = Field(
        min_length=1,
        description="Which server configuration was in force, identified for support rather than for branching.",
    )
    reproducibility: Literal["model_bound"] = Field(
        description=(
            'Always "model_bound". **Never cache this answer as ground truth about the media**: the '
            "same call can answer differently if the model changes. No model-backed result may claim "
            "determinism, which is why this admits exactly one value."
        )
    )


class TranscriptResult(ResultContractModel):
    status: StatusField
    operation_id: OperationIdField
    source: ResultSourceField
    audio_artifact: ArtifactRef | None = Field(
        description=(
            "The submitted audio artifact, echoed in full, so a stored transcript is self-contained "
            "and its source range is readable without a second lookup. Null when the call failed "
            "before the artifact was verified — which is every refusal of an unknown or tampered "
            "one."
        )
    )
    data: TranscriptData | None
    artifacts: list[ArtifactRef] = Field(
        default_factory=list,
        max_length=MAX_TRANSCRIPT_ARTIFACTS,
        description=(
            "The WebVTT sidecar when publish_subtitles was set, otherwise empty. Its source_range is "
            "the audio artifact's own range. Publication is atomic, so a failure leaves nothing "
            "behind and no half-written file."
        ),
    )
    warnings: WarningsField
    execution: ExternalExecutionLineage | None
    metrics: ExecutionMetrics = Field(
        description=(
            "What the run cost. There is **no bus_outcome and no pipeline block**: no GStreamer graph "
            "is built when the model is reached over the inference API."
        )
    )
    error: ErrorField

    @model_validator(mode="after")
    def validate_status_state(self) -> Self:
        validate_result_state(status=self.status, data=self.data, error=self.error)
        if self.status in {"ok", "partial"} and self.execution is None:
            raise ValueError("transcript data requires external execution lineage")
        return self
