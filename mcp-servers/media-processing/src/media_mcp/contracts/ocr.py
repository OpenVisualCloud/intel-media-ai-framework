"""The `run_frame_ocr` contract: text read from caller-named regions at caller-named instants.

A request names instants of one video and, at each, up to `MAX_REGIONS_PER_INSTANT` normalized boxes
with the caller's own identifiers. Each instant resolves to the first decoded frame at or after it, as
`sample_frames` resolves a target, and the reply reports both the requested and the actual
timestamp. Each region comes back read, empty, or — in digits mode — holding something that is not
only digits. The tool never
searches for text: the caller says where to look, and what the text means is the caller's.
"""

import unicodedata
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, model_validator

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
from media_mcp.contracts.detections import NormalizedBox, PipelineLineage
from media_mcp.contracts.source import SourceRef
from media_mcp.contracts.tracks import SourcePtsNs, UnitValue

#: What a region is read as. `digits` reads numbers, a single digit included; `text` reads whatever the
#: recogniser's alphabet holds.
OcrMode = Literal["digits", "text"]

#: How one region's read came out.
OcrReadStatus = Literal["read", "no_text", "not_digits"]

#: The decoders a reply may name. One today: greedy CTC over the recogniser's raw output.
OcrDecoder = Literal["ctc-greedy-v1"]

#: The symbols digits mode reads.
DIGIT_SYMBOLS = "0123456789"

# **The bounds are derived from bytes**, because the 1 MiB serialized-JSON response ceiling
# (`docs/using/contract-semantics.md#media-operating-envelope`) is enforced by nothing but the bounds
# each contract derives from it. The reads — instants, regions and their characters — must
# fit `OCR_READ_BYTE_BUDGET`, 0.8 MiB, leaving the rest to the envelope and lineage.
#
# **The counts come from use, the characters from what is left.** Instants and regions are bounded by
# what one call needs: a 6-second segment read at 10 instants a second is 60 instants, and about 34
# regions an instant reads every tracked person through two windows each, so 2,040 regions; the bounds
# are about twice that. Characters are independent of the region count, since one region may hold one
# digit or a line of text, so they are bounded over the whole reply, as a transcript's text is.
#
# **Worst bytes per item**, each the longest serialization the field constraints admit and each pinned
# by `tests/contract/test_ocr_contract.py`: an instant costs 89 bytes beyond its regions (two 19-digit
# timestamps and its keys), a region 128 beyond its characters (a 32-character identifier, a confidence,
# and its longest status form, which is not_digits), and a character 13 (four UTF-8 bytes and its own
# grid confidence).
#
#   characters = (838,860 - 256 x 89 - 4,096 x 128) // 13 = 291,788 // 13 = 22,445
#
# That is five and a half characters a region with every region bound used, and a jersey number or a
# score box needs one to three.

#: The part of the response ceiling the reads may use: 0.8 MiB.
OCR_READ_BYTE_BUDGET = 838_860

#: Instants one call may name. 256 covers 25 s at 10 a second, or every frame of 8 s at 30 a second.
MAX_OCR_INSTANTS = 256

#: Regions one instant may name.
MAX_REGIONS_PER_INSTANT = 64

#: Regions one call may name across all its instants.
MAX_OCR_REGIONS = 4_096

#: Characters one region's text may hold: one per CTC step of a 320-pixel-wide recogniser input, which
#: emits 40 steps. A greedy decode cannot emit more characters than it has steps.
MAX_TEXT_CHARACTERS = 40

#: The longest serialization of one item of each kind, measured; the test file holds them true.
WORST_INSTANT_BYTES = 89
WORST_REGION_BYTES = 128
WORST_CHARACTER_BYTES = 13

#: The arithmetic above, computed rather than restated, so a changed cost moves the bound with it.
MAX_OCR_CHARACTERS = (
    OCR_READ_BYTE_BUDGET
    - MAX_OCR_INSTANTS * WORST_INSTANT_BYTES
    - MAX_OCR_REGIONS * WORST_REGION_BYTES
) // WORST_CHARACTER_BYTES

#: The pixels one call may name as regions, 64 Mi: 4,096 regions of 128 x 128 each, which is every
#: region bound used at a size larger than a torso window or a score box at 1080p. Bounded because the
#: regions' pixels are held between decoding and recognition, and naming the whole frame at every
#: instant would otherwise ask for 25 GB. Refused with UNSUPPORTED_MEDIA, never shortened.
MAX_OCR_REGION_PIXELS = 4_096 * 128 * 128

#: A caller's region identifier: short, lowercase, and needing no escape in JSON.
REGION_ID_PATTERN = r"^[a-z0-9_-]{1,32}$"

RegionId = Annotated[
    str,
    Field(
        pattern=REGION_ID_PATTERN,
        description=(
            "Your identifier for the region, 1 to 32 of a-z, 0-9, underscore and hyphen, unique within "
            "its instant. The reply answers under the same identifier."
        ),
    ),
]


def _strictly_increasing(values: list[int]) -> bool:
    return all(earlier < later for earlier, later in zip(values, values[1:]))


def _require_unique_regions(region_ids: list[str]) -> None:
    if len(set(region_ids)) != len(region_ids):
        raise ValueError("region identifiers must be unique within an instant")


def _require_region_total(total: int) -> None:
    if total > MAX_OCR_REGIONS:
        raise ValueError(f"{total} regions, above MAX_OCR_REGIONS, {MAX_OCR_REGIONS}")


def _printable(text: str) -> str:
    if any(unicodedata.category(character) == "Cc" for character in text):
        raise ValueError("text must not contain a control character")
    return text


class OcrRegion(ContractModel):
    """One region to read at one instant."""

    region_id: RegionId
    box: NormalizedBox = Field(
        description=(
            "Where to read, as fractions of the decoded frame's width and height. It must have area; "
            "one too small to read once converted to pixels is refused with UNSUPPORTED_MEDIA."
        )
    )

    @model_validator(mode="after")
    def require_area(self) -> Self:
        if self.box.x_min >= self.box.x_max or self.box.y_min >= self.box.y_max:
            raise ValueError("a region's box must have area: x_min < x_max and y_min < y_max")
        return self


class OcrInstant(ContractModel):
    """One instant to read, and the regions to read there."""

    requested_pts_ns: SourcePtsNs = Field(
        description=(
            "The instant, as a source timestamp in nanoseconds. It resolves to the first decoded frame "
            "at or after it, the rule sample_frames uses; a frame's own timestamp, such as one "
            "track_objects reported, resolves to that frame."
        )
    )
    regions: list[OcrRegion] = Field(
        min_length=1,
        max_length=MAX_REGIONS_PER_INSTANT,
        description=f"The regions to read in that frame, 1 to {MAX_REGIONS_PER_INSTANT}.",
    )

    @model_validator(mode="after")
    def require_unique_regions(self) -> Self:
        _require_unique_regions([region.region_id for region in self.regions])
        return self


class RunFrameOcrOptions(ContractModel):
    """Which recogniser reads, how, and where."""

    recognition_profile_id: str = Field(
        min_length=1,
        description=(
            "An installed text recognition profile. Its alphabet, input geometry and device come from "
            "it. Refused with ANALYSIS_PROFILE_UNSUPPORTED before any media work when it is not "
            "installed, or cannot read the requested mode."
        ),
    )
    recognition_profile_version: int = Field(ge=1, description="That profile's version, from 1.")
    mode: OcrMode = Field(
        description=(
            "digits reads numbers, and keeps a single digit; a region whose best reading includes "
            "anything else comes back not_digits rather than as the digits around it. text reads "
            "whatever the profile's alphabet holds."
        )
    )
    instants: list[OcrInstant] = Field(
        min_length=1,
        max_length=MAX_OCR_INSTANTS,
        description=(
            f"The instants to read, 1 to {MAX_OCR_INSTANTS}, in strictly increasing order, with at "
            f"most {MAX_OCR_REGIONS} regions between them. An instant no frame is reached for "
            "before the source ends is FRAME_NOT_FOUND. Refused with UNSUPPORTED_MEDIA rather than "
            f"shortened: regions holding more than {MAX_OCR_REGION_PIXELS} pixels between them, a "
            f"reply that would hold more than {MAX_OCR_CHARACTERS} characters, and a source that "
            "cannot be positioned before a requested instant without losing the frames there."
        ),
    )

    @model_validator(mode="after")
    def validate_instants(self) -> Self:
        if not _strictly_increasing([instant.requested_pts_ns for instant in self.instants]):
            raise ValueError("requested instants must be strictly increasing")
        _require_region_total(sum(len(instant.regions) for instant in self.instants))
        return self


class RunFrameOcrExecution(ContractModel):
    """The deadline for one reading run."""

    timeout_seconds: int = Field(
        default=120,
        ge=1,
        le=120,
        description=(
            "Give up after this many seconds and return DEADLINE_EXCEEDED. 120 by default, which is "
            "also the most you may ask for."
        ),
    )


class RunFrameOcrRequest(ContractModel):
    workspace_id: str = Field(min_length=1, description=WORKSPACE_ID_DESCRIPTION)
    idempotency_key: str = Field(
        min_length=1, max_length=256, description=IDEMPOTENCY_KEY_DESCRIPTION
    )
    source: SourceRef
    options: RunFrameOcrOptions
    execution: RunFrameOcrExecution = Field(default_factory=RunFrameOcrExecution)


class OcrRegionRead(ContractModel):
    """What one region held."""

    region_id: RegionId
    status: OcrReadStatus = Field(
        description=(
            "read: text was decoded. no_text: the recogniser emitted nothing, which includes a region "
            "too faint or too small to read; it is an answer, not a failure. not_digits: digits mode "
            "only, the best reading included something other than a digit, so no number is "
            "reported."
        )
    )
    text: Annotated[str, AfterValidator(_printable)] | None = Field(
        min_length=1,
        max_length=MAX_TEXT_CHARACTERS,
        description=(
            f"The decoded text, 1 to {MAX_TEXT_CHARACTERS} characters, exactly as decoded: no "
            "trimming and no interpretation. Null unless status is read."
        ),
    )
    confidence: UnitValue | None = Field(
        description=(
            "The lowest of the character confidences, 0 to 1: one doubtful character makes a "
            "doubtful read. Null unless status is read. A recogniser's confidence, not a probability "
            "the read is right; calibrate a threshold on your own data."
        )
    )
    character_confidences: list[UnitValue] = Field(
        max_length=MAX_TEXT_CHARACTERS,
        description=(
            "One confidence per character of text, in order: the recogniser's probability for that "
            "character where it first appeared. Empty unless status is read."
        ),
    )

    @model_validator(mode="after")
    def validate_read(self) -> Self:
        if self.status != "read":
            if self.text is not None or self.confidence is not None or self.character_confidences:
                raise ValueError("only a read region carries text and confidences")
            return self
        if self.text is None or self.confidence is None:
            raise ValueError("a read region carries text and a confidence")
        if len(self.character_confidences) != len(self.text):
            raise ValueError("a read carries one character confidence per character")
        if self.confidence != min(self.character_confidences):
            raise ValueError("a read's confidence is its lowest character confidence")
        return self


class OcrInstantRead(ContractModel):
    """One requested instant: the frame that answered it, and every region read there."""

    requested_pts_ns: SourcePtsNs = Field(description="The instant asked for, echoed.")
    source_pts_ns: SourcePtsNs = Field(
        description=(
            "The timestamp of the frame actually read, in nanoseconds: the first decoded frame at or "
            "after the request, so never earlier. Store this, not the request. Two requests can land "
            "on one frame, and each still gets its own entry."
        )
    )
    regions: list[OcrRegionRead] = Field(
        min_length=1,
        max_length=MAX_REGIONS_PER_INSTANT,
        description="One entry per requested region, in request order.",
    )

    @model_validator(mode="after")
    def validate_instant(self) -> Self:
        if self.source_pts_ns < self.requested_pts_ns:
            raise ValueError("a read comes from a frame at or after its requested instant")
        _require_unique_regions([region.region_id for region in self.regions])
        return self


class RunFrameOcrData(ContractModel):
    """Every requested instant and region, in request order."""

    mode: OcrMode = Field(description="The mode read in, echoed.")
    frame_width: int = Field(gt=0, description="Pixel width of the decoded frames.")
    frame_height: int = Field(gt=0, description="Pixel height of the decoded frames.")
    instants: list[OcrInstantRead] = Field(
        min_length=1,
        max_length=MAX_OCR_INSTANTS,
        description=(
            f"One entry per requested instant, in request order, with at most {MAX_OCR_REGIONS} "
            f"regions and {MAX_OCR_CHARACTERS} characters between them. Never shortened: a reply "
            "past a bound is refused with UNSUPPORTED_MEDIA."
        ),
    )

    @model_validator(mode="after")
    def validate_instants(self) -> Self:
        if not _strictly_increasing([instant.requested_pts_ns for instant in self.instants]):
            raise ValueError("requested instants must be strictly increasing")
        actual = [instant.source_pts_ns for instant in self.instants]
        if any(earlier > later for earlier, later in zip(actual, actual[1:])):
            raise ValueError("source_pts_ns must not decrease from one instant to the next")
        regions = [region for instant in self.instants for region in instant.regions]
        _require_region_total(len(regions))
        characters = sum(len(region.text or "") for region in regions)
        if characters > MAX_OCR_CHARACTERS:
            raise ValueError(
                f"{characters} characters, above MAX_OCR_CHARACTERS, {MAX_OCR_CHARACTERS}"
            )
        self._validate_mode(regions)
        return self

    def _validate_mode(self, regions: list[OcrRegionRead]) -> None:
        if self.mode == "text" and any(region.status == "not_digits" for region in regions):
            raise ValueError("not_digits is a digits-mode status")
        if self.mode == "digits" and not all(
            region.text is None or (region.text.isascii() and region.text.isdigit())
            for region in regions
        ):
            raise ValueError("a digits-mode read holds only the digits 0 to 9")


class OcrLineage(ContractModel):
    """What read the text. Store it beside the reads: any change here invalidates them."""

    profile_id: str = Field(
        min_length=1, max_length=128, description="The installed recognition profile resolved."
    )
    profile_version: int = Field(ge=1, description="That profile's version, from 1.")
    model_family: str = Field(
        min_length=1, max_length=128, description="The recogniser's family name, from its profile."
    )
    network_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$", description="Checksum of the network topology file."
    )
    weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$", description="Checksum of the weights.")
    alphabet_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description=(
            "Checksum of the alphabet the output was decoded against: SHA-256 of its symbols, in "
            "class order and without the blank, joined by newlines as UTF-8. Reads are comparable "
            "only between replies naming the same profile, version, weights and alphabet: two "
            "dictionaries of one size are still different alphabets."
        ),
    )
    alphabet_size: int = Field(ge=1, description="How many symbols that alphabet holds.")
    decoder: OcrDecoder = Field(
        description=(
            "How the recogniser's output became text: ctc-greedy-v1 takes the likeliest class per "
            "step, merges repeats and drops the blank, with digits mode first folding every "
            "non-digit class into one."
        )
    )
    input_width: int = Field(gt=0, description="The recogniser's input width in pixels.")
    input_height: int = Field(gt=0, description="The recogniser's input height in pixels.")
    canvas_fill: int = Field(
        ge=0,
        le=255,
        description=(
            "The grey each region was padded with to the input's aspect ratio before inference, as "
            "an 8-bit value. The region's pixels are never scaled or altered here; the inference "
            "element performs the one resize, of region and padding together, to the input size."
        ),
    )
    device: str = Field(min_length=1, max_length=32, description="Which device ran it, such as CPU.")


class RunFrameOcrMetrics(ExecutionMetrics):
    """What the run cost and how its pipeline ended. For your logs rather than your logic."""

    decoded_frame_count: int = Field(
        default=0, ge=0, description="How many source frames were decoded to reach the instants."
    )
    recognised_region_count: int = Field(
        default=0,
        ge=0,
        le=MAX_OCR_REGIONS,
        description="How many regions reached the recogniser.",
    )
    bus_outcome: Literal["eos", "error", "cancelled"] | None = Field(
        default=None,
        description=(
            "How the pipeline finished: eos for a clean end, or error, or cancelled. Null when no "
            "pipeline was built."
        ),
    )
    pipeline_final_state: Literal["NULL"] | None = Field(
        default=None,
        description=(
            'Always "NULL" when a pipeline ran, which is the evidence it was torn down. Null when '
            "none was built."
        ),
    )


class RunFrameOcrResult(ResultContractModel):
    status: StatusField
    operation_id: OperationIdField
    source: ResultSourceField
    data: RunFrameOcrData | None
    lineage: OcrLineage | None = Field(
        default=None,
        description="What read the text. Null when the call failed before the profile resolved.",
    )
    pipeline: PipelineLineage | None = Field(
        default=None, description="Which media runtime ran it. Null when no pipeline was built."
    )
    warnings: WarningsField
    execution: ExecutionField
    metrics: RunFrameOcrMetrics
    error: ErrorField

    @model_validator(mode="after")
    def validate_status_state(self) -> Self:
        validate_result_state(status=self.status, data=self.data, error=self.error)
        if self.data is not None and self.lineage is None:
            raise ValueError("a result carrying reads names its lineage")
        if self.lineage is not None and (
            self.execution.reproducibility != "model_bound"
            or self.execution.model_profile != self.lineage.profile_id
        ):
            raise ValueError(
                "a result with lineage is model_bound, and execution.model_profile names its profile"
            )
        return self

