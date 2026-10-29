from typing import Literal, Self

from pydantic import Field, model_validator

from media_mcp.contracts.artifact import ArtifactRef, SourceTimeRange
from media_mcp.contracts.common import (
    ContractModel,
    ErrorField,
    ExecutionField,
    ExecutionMetrics,
    IDEMPOTENCY_KEY_DESCRIPTION,
    OperationIdField,
    ResultContractModel,
    ResultSourceField,
    StatusField,
    validate_result_state,
    WarningsField,
    WORKSPACE_ID_DESCRIPTION,
)
from media_mcp.contracts.source import SourceRef

#: One sample at 16 kHz, exactly: 1e9 divides by 16000 with no remainder. Every published span sits on
#: this grid, because the extractor derives a piece's end from the samples it wrote, so a covered span
#: and a sample count are one fact rather than two that must agree.
NS_PER_AUDIO_SAMPLE = 1_000_000_000 // 16_000
#: The shortest piece a caller may ask for, matching `chunk_video`'s floor so the two tools cannot
#: disagree about what is too short to be a piece.
MIN_PIECE_DURATION_NS = 1_000_000_000
#: The longest, matching `chunk_video`'s ceiling and the envelope's own source limit, so no request can
#: name a piece longer than the longest admissible source.
MAX_PIECE_DURATION_NS = 900_000_000_000
#: The piece length the descriptions point a caller at. Short enough that the span of a piece is a useful
#: timestamp on its own, and that is a **permanent** requirement rather than a workaround: the hosted
#: route does not return word-level times and will not, so the audio a request covers is the finest
#: placement a caller can get. `local-docs/whisper-gateway-repro/README.md` measures it. Not a default,
#: because a default turns a bare request into a split request: a caller who named no geometry would get
#: many files instead of one, under ids that a whole-range extraction never publishes.
RECOMMENDED_PIECE_DURATION_NS = 6_000_000_000
#: The overlap that goes with it. **An overlap only has to outlast the longest word that can straddle a
#: cut**, so a couple of seconds is generous; it is not sized against a transcript segment, because
#: placing speech by segment time is not available on the measured route. Half of the recommended piece,
#: which is also the most any piece may repeat.
RECOMMENDED_OVERLAP_NS = 3_000_000_000
#: What one response can carry. Each piece costs one artifact reference and nothing else, so the count is
#: what the response budget bounds. A maximal reply was measured while raising this on 2026-09-04, the way
#: `MAX_SAMPLED_FRAMES` was: 256 pieces serialize to 120,683 bytes, 11.5% of the 1 MiB response
#: ceiling, at 471 bytes an artifact reference. **No test holds that figure**, so it is the reason the
#: count is admissible rather than something that would fail if a field were added to an artifact
#: reference. It is set at 256 rather than lower because the ceiling has to be reachable at the recommended
#: geometry — 6 second pieces overlapping by 3 advance 3 seconds each, so 128 covered only 387 seconds of
#: a source that may run to 900, and the longest admissible source needed three calls with hand-computed
#: ranges. At 256 it covers 771 seconds, and a 900 second source still needs two.
MAX_AUDIO_PIECES_PER_RESULT = 256


def quantize_to_sample(duration_ns: int) -> int:
    """The largest whole number of samples that fits in `duration_ns`.

    Rounding down rather than refusing an off-grid value is what keeps the sample grid out of the
    caller's arithmetic: every whole millisecond is already 16 samples, so a figure anyone writes by
    hand survives unchanged, and the applied value is reported beside the requested one either way.
    """
    return duration_ns - duration_ns % NS_PER_AUDIO_SAMPLE


def next_whole_sample(duration_ns: int) -> int:
    """The smallest whole number of samples that is at least `duration_ns`.

    The counterpart of `quantize_to_sample`, and it exists for one job: a refusal that names the
    smallest workable piece length has to name a value the tool will not then round back below the
    figure that was needed, which would make the remedy loop forever.
    """
    return -(-duration_ns // NS_PER_AUDIO_SAMPLE) * NS_PER_AUDIO_SAMPLE


class ExtractAudioOptions(ContractModel):
    """Which part of the audio to take, from which track, and how it is cut into pieces."""

    source_range: SourceTimeRange | None = Field(
        default=None,
        description="Which part of the source to extract. Omit for the whole source.",
    )
    stream_index: int = Field(
        default=0,
        ge=0,
        description=(
            "Which audio track to take, counting from 0 among the audio tracks only. Read the "
            "available indexes from probe_video."
        ),
    )
    piece_duration_ns: int | None = Field(
        default=None,
        ge=MIN_PIECE_DURATION_NS,
        le=MAX_PIECE_DURATION_NS,
        description=(
            "How long every published piece is, in nanoseconds; one second is 1000000000. **Omit it "
            "for one piece covering the whole extracted range**, which is what a caller who is not "
            "fighting a transcription deadline wants. Set it to split: every piece is then exactly "
            "this long except the last, which stops at the end of the range and reports its own span. "
            "6000000000 is the value to reach for, with 3000000000 as the overlap that goes with it, "
            "because **a piece's span is the finest placement a transcript can get**: the route "
            "returns no word-level times, so six-second pieces locate speech to six seconds. Going "
            "longer trades that resolution away for fewer transcription calls, and 120000000000 is as "
            "far as it is worth going, being transcribe_audio's own deadline cap and so the longest "
            "piece that fits one call whatever the endpoint's throughput turns out to be. At most 256 "
            "pieces fit in one response, so "
            "a length that would need more over the range you asked for is refused with the smallest "
            "length that fits. Rounded down to a whole sample, which changes nothing for any whole "
            "number of milliseconds, and the applied figure comes back in the result."
        ),
    )
    overlap_ns: int | None = Field(
        default=None,
        ge=0,
        description=(
            "How much of the previous piece each piece repeats, in nanoseconds, and the same for "
            "every adjacent pair. **Required whenever piece_duration_ns is set, and meaningless "
            "without it.** At most half of piece_duration_ns, so the pieces keep advancing. **Size it "
            "against the longest word that can land on a cut**, not against anything larger: a couple "
            "of seconds is generous, and 3000000000 is what goes with the recommended 6-second piece. "
            "What it buys: a word split by a cut is spoken whole inside at least one of the two pieces, "
            "so the shared span is transcribed twice and you keep whichever reading you prefer. 0 asks "
            "for none of that: pieces butt-join, and a word on a cut arrives as two fragments. Rounded "
            "down to a whole sample, like piece_duration_ns, and overlap_ns in the result is the figure "
            "that was applied — so anything under 62500 ns is less than one sample at 16 kHz and comes "
            "back as 0, which is the butt-joined set rather than a nearly-touching one."
        ),
    )

    @model_validator(mode="after")
    def require_an_overlap_that_de_duplicates_or_none_at_all(self) -> Self:
        """Refused rather than clamped, for the reason `sample_frames` refuses the wrong mode's
        parameter: silently adjusting an overlap produces a set the caller never asked for and cannot
        tell apart from the one they did.

        The only bound left on the overlap is geometric: it may not exceed half the piece, or the set
        stops advancing. There is no lower bound, because an overlap only has to outlast the longest
        word that can land on a cut, and nothing here knows how long that is for a caller's audio.
        """
        if self.piece_duration_ns is None:
            if self.overlap_ns is not None:
                raise ValueError(
                    "overlap_ns requires piece_duration_ns: without a piece length there are no "
                    "pieces to overlap"
                )
            return self
        if self.overlap_ns is None:
            raise ValueError(
                "piece_duration_ns requires overlap_ns: pass 0 to accept a word split at a cut, or "
                f"{RECOMMENDED_OVERLAP_NS} to have every cut covered twice"
            )
        if self.overlap_ns == 0:
            return self
        # Against the quantized length, not the raw one. The service publishes the quantized figure,
        # so bounding the request on the raw half admitted requests whose own result could not be
        # serialized: an off-grid length plus its exact half became an untyped crash after the artifact
        # had already been written.
        if self.overlap_ns > quantize_to_sample(self.piece_duration_ns) // 2:
            raise ValueError("overlap_ns must be at most half of piece_duration_ns")
        return self


class ExtractAudioExecution(ContractModel):
    """The deadline and the quality setting for one extraction."""

    timeout_seconds: int = Field(
        default=300,
        ge=1,
        le=300,
        description="Give up after this many seconds and return DEADLINE_EXCEEDED.",
    )
    quality_profile: Literal["balanced"] = Field(
        default="balanced",
        description=(
            'Always "balanced". The field exists so a second profile can be added without changing '
            "this request shape; there is no other value to pass today."
        ),
    )


class ExtractAudioRequest(ContractModel):
    workspace_id: str = Field(min_length=1, description=WORKSPACE_ID_DESCRIPTION)
    idempotency_key: str = Field(
        min_length=1, max_length=256, description=IDEMPOTENCY_KEY_DESCRIPTION
    )
    source: SourceRef
    options: ExtractAudioOptions = Field(default_factory=ExtractAudioOptions)
    execution: ExtractAudioExecution = Field(default_factory=ExtractAudioExecution)


class ExtractAudioData(ContractModel):
    """What the extracted audio is, and the geometry of the pieces it came back as.

    **There is no per-piece record here, deliberately.** `artifacts` on the result is the ordered piece
    list: each entry already carries the URI, the checksum and the span of the source it covers, so a
    second copy of any of that would be two things to keep true. Everything else a per-piece record
    could say is one of the three numbers below, because every piece is the same length and repeats the
    same amount of the piece before it.

    Piece `i` covers `actual_source_range.start_ns + i * (piece_duration_ns - overlap_ns)` for
    `piece_duration_ns`. The last piece is the only exception: it stops at the end of the range.
    """

    sample_rate_hz: Literal[16000] = Field(
        default=16000,
        description="Always 16000. The rate speech models expect, so no caller has to resample.",
    )
    channels: Literal[1] = Field(
        default=1, description="Always 1. Multi-channel input is downmixed to mono."
    )
    sample_format: Literal["S16LE"] = Field(
        default="S16LE",
        description="Always S16LE: signed 16-bit samples, little-endian, uncompressed.",
    )
    piece_count: int = Field(
        gt=0,
        description=(
            "How many pieces were published, and therefore how many transcription calls this is. "
            "Always the length of artifacts."
        ),
    )
    requested_piece_duration_ns: int | None = Field(
        description=(
            "The piece length you asked for, echoed back, in nanoseconds. Null when you asked for one "
            "piece covering the whole range, because no length was named."
        )
    )
    piece_duration_ns: int = Field(
        gt=0,
        description=(
            "The piece length used, after rounding down to a whole sample. Every piece covers exactly "
            "this except the last, whose own artifact range says how much it covers. Never longer than "
            "the length you requested."
        ),
    )
    overlap_ns: int = Field(
        ge=0,
        description=(
            "How much of the previous piece each piece re-covers, in nanoseconds. **The same for every "
            "adjacent pair**, which is what lets one number here replace a field on every piece. 0 "
            "means the pieces butt-join."
        ),
    )
    requested_source_range: SourceTimeRange | None = Field(
        description="The range you asked for, echoed back. Null when you asked for the whole source."
    )
    actual_source_range: SourceTimeRange = Field(
        description=(
            "The range the pieces cover between them, which is what to trust. Compare it with the "
            "requested range rather than assuming they match, in **either** direction. The start can "
            "be later than the instant that was asked for, because an audio stream can start late. The "
            "end can be up to one 16 kHz sample — 62500 ns — *past* the range asked for, because a "
            "range end that is not itself a whole number of samples leaves a final sample that opens "
            "inside the range and closes after it: that sample's own timestamp is inside what you "
            "asked for, so it is written rather than dropped, and this field says where the audio "
            "really ends. Every interior piece boundary is exact, so this affects only the last one."
        )
    )

    @model_validator(mode="after")
    def validate_the_geometry_is_self_consistent(self) -> Self:
        """The published geometry has to satisfy the same rules the request does.

        Each rule is repeated here rather than trusted from the request, because the result is what a
        caller reads and a service could otherwise publish a geometry no request could have asked for.
        """
        if (
            self.requested_piece_duration_ns is not None
            and self.piece_duration_ns > self.requested_piece_duration_ns
        ):
            raise ValueError("piece_duration_ns cannot exceed the length that was requested")
        if self.piece_duration_ns % NS_PER_AUDIO_SAMPLE:
            raise ValueError("piece_duration_ns must be a whole number of samples at 16 kHz")
        # Against the quantized length, not the raw one. The service publishes the quantized figure,
        # so bounding the request on the raw half admitted requests whose own result could not be
        # serialized: an off-grid length plus its exact half became an untyped crash after the artifact
        # had already been written.
        if self.overlap_ns > quantize_to_sample(self.piece_duration_ns) // 2:
            raise ValueError("overlap_ns must be at most half of piece_duration_ns")
        return self


class AudioPipelineLineage(ContractModel):
    """Which media runtime produced the bytes, for reproducing a result later."""

    image: str = Field(description="The container image the pipeline ran in.")
    gstreamer: str = Field(description="The GStreamer version inside that image.")
    elements: list[str] = Field(
        description="The pipeline elements, in order. Diagnostic — no caller may supply these."
    )


class ExtractAudioMetrics(ExecutionMetrics):
    """What the run cost and how the pipeline ended. For your logs rather than your logic."""

    bus_outcome: Literal["eos", "error", "cancelled"] | None = Field(
        default=None,
        description=(
            "How the pipeline finished: eos for a clean end of stream, error, or cancelled. Null "
            "when no pipeline was built, which is what a source or authorization failure looks like."
        ),
    )
    pipeline_final_state: Literal["NULL"] | None = Field(
        default=None,
        description=(
            'Always "NULL" when a pipeline ran, which is the evidence it was torn down rather than '
            "left alive. Null when none was built."
        ),
    )


class ExtractAudioResult(ResultContractModel):
    status: StatusField
    operation_id: OperationIdField
    source: ResultSourceField
    data: ExtractAudioData | None
    artifacts: list[ArtifactRef] = Field(
        default_factory=list,
        max_length=MAX_AUDIO_PIECES_PER_RESULT,
        description=(
            "**The pieces, in source order — this list is the set.** Every file this call published is "
            "one WAV piece, so the nth entry is the nth piece and nothing has to be looked up by id. "
            "Each entry's source_range is the span of the original video it covers, and it is the record "
            "transcribe_audio reads to place a transcript. Read the bytes from your workspace directory. "
            "Empty on any outcome that published nothing, including a cancelled run: publication is "
            "atomic, so a failure leaves no half-written file behind."
        ),
    )
    warnings: WarningsField
    execution: ExecutionField
    pipeline: AudioPipelineLineage | None
    metrics: ExtractAudioMetrics
    error: ErrorField

    @model_validator(mode="after")
    def validate_status_state(self) -> Self:
        validate_result_state(status=self.status, data=self.data, error=self.error)
        return self

    @model_validator(mode="after")
    def validate_the_pieces_tile_the_range_as_described(self) -> Self:
        """A uniform set is a checkable set, so the geometry is validated rather than promised.

        This is `chunk_video`'s coverage rule with the arithmetic added: there the pieces only have to
        meet, here they have to meet **and** be the length the block says they are. A service that
        published a gap, an uneven overlap, a short interior piece, or a span it did not measure cannot
        serialize this model.

        It lives on the result rather than on the data block because the pieces are the `artifacts`
        list, and only this model holds both halves.
        """
        if self.data is None:
            return self
        pieces = self.artifacts
        if len(pieces) != self.data.piece_count:
            raise ValueError("piece_count must be the number of published pieces")
        if not pieces:
            raise ValueError("a successful extraction publishes at least one piece")
        duration, overlap = self.data.piece_duration_ns, self.data.overlap_ns
        for earlier, later in zip(pieces, pieces[1:]):
            measured = earlier.source_range.end_ns - later.source_range.start_ns
            if measured != overlap:
                raise ValueError(
                    "every adjacent pair of pieces must overlap by exactly overlap_ns"
                )
            span = earlier.source_range.end_ns - earlier.source_range.start_ns
            if span != duration:
                raise ValueError(
                    "every piece but the last must cover exactly piece_duration_ns"
                )
        final = pieces[-1].source_range
        if final.end_ns - final.start_ns > duration:
            raise ValueError("the last piece cannot cover more than piece_duration_ns")
        if len(pieces) > 1 and final.end_ns <= pieces[-2].source_range.end_ns:
            # Without this the endpoint checks below pass while the tail folds back inside its own
            # predecessor: a last piece no longer than the overlap ends before the piece it repeats,
            # so `actual_source_range` would name an end the set does not actually reach.
            raise ValueError("the last piece must end after the piece before it")
        covered = self.data.actual_source_range
        if (
            pieces[0].source_range.start_ns != covered.start_ns
            or final.end_ns != covered.end_ns
        ):
            raise ValueError("actual_source_range must span exactly the published pieces")
        return self
