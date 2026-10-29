"""The `track_objects` contract: people followed through one bounded range of one video.

A track result is per-track columnar samples, appearance evidence and a colour summary per tracklet,
the camera motion between analysed frames, and either keypoints inside caller-named sub-ranges or the
four torso points on every n-th analysed frame. Each
tracklet covers samples of the analysed range alone: the tool runs on the range it was given, with no
context before or after it, so two results never claim the same instant for one tracklet and a caller
can link tracklets across calls without de-duplicating them.
"""

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, model_validator

from media_mcp.contracts.artifact import SourceTimeRange
from media_mcp.contracts.common import (
    ContractModel,
    ErrorField,
    ExecutionField,
    ExecutionMetrics,
    ExecutionRef,
    IDEMPOTENCY_KEY_DESCRIPTION,
    OperationIdField,
    ResultContractModel,
    ResultSourceField,
    StatusField,
    validate_result_state,
    WarningsField,
    WORKSPACE_ID_DESCRIPTION,
)
from media_mcp.contracts.detections import NormalizedBox
from media_mcp.contracts.source import SourceRef
from media_mcp.transcripts import MAX_TIME_NS


# **The range bound is derived from bytes**, because the 1 MiB serialized-JSON response ceiling
# (`docs/using/contract-semantics.md#media-operating-envelope`) is enforced by nothing but the bounds
# each contract derives from it. Everything range-derived in a reply — samples, tracklet
# appearance and colour, camera motion — must fit `TRACK_RANGE_BYTE_BUDGET`, 0.8 MiB, and the maximal
# reply's envelope is measured inside it too; keypoints, or torso points, have their own cap in what
# is left.
#
# **Worst-case density, measured on the Bristol dev clip** (606 s, 1080p30): 17 people per
# frame at the 99th percentile of detections (19 at most; 14 at the p99 of tracked samples), and 89
# tracklets present in the busiest 6-second window, 14.8 a second. Tracklets are short — median 0.5 s,
# 2,908 born in 606 s — so a window holds far more tracklets than people, and the busiest window per
# second is the shortest one: 108 in 8 s is 13.5 a second, 177 in 20 s is 8.85. Charging the 6-second
# rate is therefore conservative for any longer range, and 6 s is the segment the measured caller sent.
#
# **Worst bytes per item**, each the longest serialization the field constraints admit, and each pinned
# by `tests/contract/test_tracks_contract.py`: a sample costs 56 bytes (a 19-digit timestamp and four
# grid coordinates), a tracklet 4,782 beyond its samples (three 256-d int8 vectors at "-127" each, the
# colour summary, a null torso, and its own keys), a frame of camera motion 88 (a timestamp and six
# signed grid entries), and a keypoint sample 523.
#
#   per second  = 17 x 30 x 56 + 15 x 4,782 + 30 x 88 = 28,560 + 71,730 + 2,640 = 102,930 bytes
#   range bound = floor(838,860 / 102,930) = 8 s
#
# At the bound that is 4,080 samples, 120 tracklets and 239 camera-motion frames: 823,352 bytes. The
# 306 keypoint samples add 160,038, and the envelope about 2 KB, so the maximal reply is 0.94 MiB.
#
# **The counts assume frames no denser than the analysis rate**: at 30 frames/s an 8-second half-open
# range holds at most 240 frame instants, and that is what `MAX_TRACK_FRAMES` charges. A reply that
# needs more than any count bound below is refused with UNSUPPORTED_MEDIA, the code registered for a
# result the result shape cannot carry, as `detect_objects` refuses an overfull frame.
#
# **Appearance is what costs**: float vectors (about 5.3 KB each serialized) would make a tracklet 16 KB
# and the bound 3 s, which is why they are int8. A reply past any count bound below is **refused rather
# than truncated**: a shortened track list reads as a complete account of who was in the range.

#: The serialized ceiling every reply stays under (`docs/using/contract-semantics.md`).
RESPONSE_CEILING_BYTES = 1_048_576

#: The part of the response ceiling the range-derived content may use: 0.8 MiB.
TRACK_RANGE_BYTE_BUDGET = 838_860

#: The analysis rate the density was measured at. A faster source is analysed at this rate, so a
#: 60 frames/s source contributes the same number of frames per second as a 30 frames/s one.
TRACK_ANALYSIS_FPS = 30

#: Bristol's p99 detections per frame, the density each analysed frame is charged.
TRACK_PEOPLE_PER_FRAME = 17

#: Tracklets per second of range in the busiest 6-second Bristol window, rounded up from 14.8.
TRACKLETS_PER_SECOND = 15

#: The longest serialization of one item of each kind, measured; the test file holds them true.
WORST_SAMPLE_BYTES = 56
WORST_TRACKLET_BYTES = 4_782
WORST_CAMERA_FRAME_BYTES = 88
WORST_KEYPOINT_SAMPLE_BYTES = 523
WORST_TORSO_SAMPLE_BYTES = 134
WORST_TORSO_TRACKLET_BYTES = 46

#: The arithmetic above, computed rather than restated, so a changed cost moves the bound with it.
WORST_BYTES_PER_SECOND = (
    TRACK_PEOPLE_PER_FRAME * TRACK_ANALYSIS_FPS * WORST_SAMPLE_BYTES
    + TRACKLETS_PER_SECOND * WORST_TRACKLET_BYTES
    + TRACK_ANALYSIS_FPS * WORST_CAMERA_FRAME_BYTES
)
MAX_TRACK_RANGE_SECONDS = TRACK_RANGE_BYTE_BUDGET // WORST_BYTES_PER_SECOND

#: The longest range one call may analyse: 8 seconds.
MAX_TRACK_RANGE_NS = MAX_TRACK_RANGE_SECONDS * 1_000_000_000

#: Analysed frames one reply may cover: the bounded range at the analysis rate.
MAX_TRACK_FRAMES = MAX_TRACK_RANGE_SECONDS * TRACK_ANALYSIS_FPS

#: Samples one reply may carry across every track: each analysed frame at the p99 density.
MAX_TRACK_SAMPLES = MAX_TRACK_FRAMES * TRACK_PEOPLE_PER_FRAME

#: Tracklets one reply may carry: the bounded range at the busiest window's tracklet rate. 108 were
#: present in Bristol's busiest 8 seconds.
MAX_TRACKLETS = MAX_TRACK_RANGE_SECONDS * TRACKLETS_PER_SECOND

#: A tracker identifier's ceiling, so its serialization is bounded too. Identifiers count births
#: within one call, so a real one sits far below.
MAX_TRACK_ID = (1 << 31) - 1

#: Keypoint sub-ranges one request may name, and their total span. Keypoints are the dearest sample —
#: 17 points of three numbers, 523 bytes — so they are asked for around the moments that need them
#: rather than returned for the whole range.
MAX_KEYPOINT_RANGES = 4
MAX_KEYPOINT_SPAN_NS = 500_000_000

#: Analysed frames the keypoint sub-ranges can cover. A half-open range of length L holds at most
#: ceil(L / P) frames at period P, so k ranges totalling S hold at most ceil(S / P) + k - 1: each range
#: can round up by one frame, and only k - 1 of those round-ups are not already in ceil(S / P). At
#: 30 frames/s that is 15 + 3 = 18, where a naive S / P gives 15 — four ranges of 0.1 s plus one
#: nanosecond and one of the remainder, each starting on a frame, reach all 18.
MAX_KEYPOINT_FRAMES = (
    -(-MAX_KEYPOINT_SPAN_NS * TRACK_ANALYSIS_FPS // 1_000_000_000) + MAX_KEYPOINT_RANGES - 1
)

#: Keypoint samples one reply may carry: those frames at the p99 density, 18 x 17 = 306. At 523 bytes
#: each that is 160,038 bytes, which with the 0.79 MiB range-derived part and the envelope keeps the
#: maximal reply at 0.94 MiB.
MAX_KEYPOINT_SAMPLES = MAX_KEYPOINT_FRAMES * TRACK_PEOPLE_PER_FRAME

#: The keypoint layout: COCO's 17 body points, in COCO order.
KEYPOINT_COUNT = 17

#: The torso points, as COCO indices in this order: left shoulder, right shoulder, left hip, right hip.
TORSO_KEYPOINTS = (5, 6, 11, 12)

# **Torso points are the cheap alternative to keypoints**: four of the seventeen points, on every n-th
# analysed frame of the whole range rather than inside sub-ranges, and never in the same reply as
# keypoints, so the two share what the range budget leaves. Their bound is derived from bytes like the
# range's. A torso sample costs 134 bytes (a 19-digit timestamp and three columns of four grid values),
# and a tracklet's torso object 46 bytes more than its null; the maximal reply's envelope is measured
# inside the range budget, so the whole remainder is theirs.
#
#   torso budget = 1,048,576 - 838,860                                    = 209,716 bytes
#   per tracklet = 120 x 46                                               =   5,520 bytes
#   min stride   = ceil(240 x 17 x 134 / (209,716 - 5,520)) = ceil(2.68)  = 3 frames
#
# At that stride 80 of the 240 frames carry torso points, so 1,360 samples at the p99 density: 182,240
# bytes, 187,760 with the tracklets' torso objects; a stride of 2 would need 278,880. The maximal torso
# reply measured 1,012,639 bytes, 0.97 MiB. As for every other count, a reply needing more is refused
# with UNSUPPORTED_MEDIA rather than thinned.

#: What the range budget leaves under the ceiling, for keypoints or torso points.
TORSO_BYTE_BUDGET = RESPONSE_CEILING_BYTES - TRACK_RANGE_BYTE_BUDGET

#: The smallest stride a request may ask for: the arithmetic above, computed.
MIN_TORSO_EVERY_FRAMES = -(
    -MAX_TRACK_FRAMES
    * TRACK_PEOPLE_PER_FRAME
    * WORST_TORSO_SAMPLE_BYTES
    // (TORSO_BYTE_BUDGET - MAX_TRACKLETS * WORST_TORSO_TRACKLET_BYTES)
)

#: Analysed frames that carry torso points at the smallest stride: frame 0, then every stride-th.
MAX_TORSO_FRAMES = -(-MAX_TRACK_FRAMES // MIN_TORSO_EVERY_FRAMES)

#: Torso samples one reply may carry: those frames at the p99 density, 80 x 17 = 1,360.
MAX_TORSO_SAMPLES = MAX_TORSO_FRAMES * TRACK_PEOPLE_PER_FRAME

#: Dimensions of one appearance vector. Fixed, because the byte arithmetic charges exactly this many
#: components; a re-ID profile with another width is a contract change, not a profile change.
APPEARANCE_DIMENSIONS = 256

#: Samples at each end of a tracklet that its head and tail vectors average.
APPEARANCE_END_SAMPLES = 10

#: Bins of the colour summary's histogram: 6 hue x 3 saturation x 3 value.
COLOUR_HISTOGRAM_BINS = 54

#: The decimal places every fractional number in a reply is rounded to. One millionth of a 1920-pixel
#: frame is 0.002 pixels, below anything a detector resolves, and the grid is what bounds each number's
#: serialization at eight characters rather than the seventeen significant digits a float can print.
GRID_DECIMALS = 6

#: The largest magnitude an affine entry may take. Camera motion between consecutive frames is near
#: identity; an entry past this is a failed estimate, which is reported as null instead.
MAX_CAMERA_MOTION_MAGNITUDE = 16

#: The largest stripe energy: a 3x3 Sobel response over 8-bit pixels, scaled by 255, cannot exceed 4.
MAX_STRIPE_ENERGY = 4


def _on_grid(value: float) -> float:
    if round(value, GRID_DECIMALS) != value:
        raise ValueError(f"value must be rounded to {GRID_DECIMALS} decimal places")
    return value


#: A fraction of the frame, or any other unit-interval number, on the grid.
UnitValue = Annotated[float, Field(ge=0, le=1), AfterValidator(_on_grid)]

#: A source timestamp, inside the signed-nanosecond ceiling so its serialization is bounded.
SourcePtsNs = Annotated[int, Field(ge=0, le=MAX_TIME_NS)]

AffineEntry = Annotated[
    float,
    Field(ge=-MAX_CAMERA_MOTION_MAGNITUDE, le=MAX_CAMERA_MOTION_MAGNITUDE),
    AfterValidator(_on_grid),
]


def require_trackable_span(source_range: SourceTimeRange) -> None:
    span = source_range.end_ns - source_range.start_ns
    if span > MAX_TRACK_RANGE_NS:
        raise ValueError(
            f"a range of {span} ns is longer than MAX_TRACK_RANGE_NS, {MAX_TRACK_RANGE_NS} ns"
        )


def require_keypoint_ranges(ranges: list[SourceTimeRange], within: SourceTimeRange) -> None:
    """Keypoint sub-ranges are ordered, disjoint, inside the analysed range, and under the span cap."""
    previous_end = within.start_ns
    total = 0
    for keypoint_range in ranges:
        if keypoint_range.start_ns < previous_end or keypoint_range.end_ns > within.end_ns:
            raise ValueError(
                "keypoint ranges must be ordered, disjoint, and inside the analysed range"
            )
        previous_end = keypoint_range.end_ns
        total += keypoint_range.end_ns - keypoint_range.start_ns
    if total > MAX_KEYPOINT_SPAN_NS:
        raise ValueError(
            f"keypoint ranges total {total} ns, above MAX_KEYPOINT_SPAN_NS, {MAX_KEYPOINT_SPAN_NS} ns"
        )


def _strictly_increasing(values: list[int]) -> bool:
    return all(earlier < later for earlier, later in zip(values, values[1:]))


def _inside(pts_ns: int, source_range: SourceTimeRange) -> bool:
    return source_range.start_ns <= pts_ns < source_range.end_ns


KEYPOINT_RANGES_DESCRIPTION = (
    f"Where keypoints are wanted, as up to {MAX_KEYPOINT_RANGES} ordered, disjoint sub-ranges of the "
    f"analysed range totalling at most {MAX_KEYPOINT_SPAN_NS} ns. Keypoints are returned for track "
    "samples inside them and nowhere else. Empty asks for none."
)

TORSO_EVERY_FRAMES_DESCRIPTION = (
    "Return each tracklet's torso points — COCO points 5, 6, 11 and 12 — on every analysed frame whose "
    "index, counted from 0 at the range's first analysed frame, is a multiple of this. At least "
    f"{MIN_TORSO_EVERY_FRAMES}; null asks for none. Cannot be combined with keypoint_ranges."
)


def require_one_pose_selection(
    keypoint_ranges: list[SourceTimeRange], torso_every_frames: int | None
) -> None:
    if keypoint_ranges and torso_every_frames is not None:
        raise ValueError("torso_every_frames and keypoint_ranges cannot both be set")


class TrackObjectsOptions(ContractModel):
    """Which models track, over which range, and what the reply carries."""

    detection_profile_id: str = Field(
        min_length=1,
        description=(
            "An installed person detection profile, the detector whose boxes are tracked. Refused "
            "with ANALYSIS_PROFILE_UNSUPPORTED before any model work when it is not installed."
        ),
    )
    detection_profile_version: int = Field(ge=1, description="That profile's version, from 1.")
    reid_profile_id: str = Field(
        min_length=1,
        description=(
            "An installed re-identification profile. The tracker associates with its vectors whether "
            "or not they are returned, so this and appearance are independent: turning appearance "
            "off never changes a track."
        ),
    )
    reid_profile_version: int = Field(ge=1, description="That profile's version, from 1.")
    source_range: SourceTimeRange = Field(
        description=(
            f"The half-open range to track over, at most {MAX_TRACK_RANGE_NS} ns long. Tracking "
            "uses nothing outside it, so a tracklet starts no earlier than the range does. A range "
            "inside the bound can still be refused with UNSUPPORTED_MEDIA when it holds more "
            f"people than one reply carries — more than {MAX_TRACKLETS} tracklets or "
            f"{MAX_TRACK_SAMPLES} samples. The bound was sized on dense footage, so a crowded "
            "scene is the case to split into shorter ranges."
        )
    )
    keypoint_ranges: list[SourceTimeRange] = Field(
        default_factory=list,
        max_length=MAX_KEYPOINT_RANGES,
        description=KEYPOINT_RANGES_DESCRIPTION,
    )
    torso_every_frames: int | None = Field(
        default=None,
        ge=MIN_TORSO_EVERY_FRAMES,
        le=MAX_TRACK_FRAMES,
        description=TORSO_EVERY_FRAMES_DESCRIPTION,
    )
    appearance: bool = Field(
        default=True,
        description=(
            "Whether each tracklet carries its appearance vectors. Off for a caller that only draws "
            "tracks, which shrinks the reply by about three quarters."
        ),
    )
    camera_motion_exclusions: list[NormalizedBox] = Field(
        default_factory=list,
        max_length=8,
        description=(
            "Regions of the picture the camera-motion estimate ignores, at most 8, such as a score "
            "overlay that stays put while the camera pans. People are always ignored."
        ),
    )

    @model_validator(mode="after")
    def validate_ranges(self) -> Self:
        require_trackable_span(self.source_range)
        require_keypoint_ranges(self.keypoint_ranges, self.source_range)
        require_one_pose_selection(self.keypoint_ranges, self.torso_every_frames)
        return self


class TrackObjectsExecution(ContractModel):
    """The deadline for one tracking run."""

    timeout_seconds: int = Field(
        default=300,
        ge=1,
        le=300,
        description="Give up after this many seconds and return DEADLINE_EXCEEDED. Capped at 300.",
    )


class TrackObjectsRequest(ContractModel):
    workspace_id: str = Field(min_length=1, description=WORKSPACE_ID_DESCRIPTION)
    idempotency_key: str = Field(
        min_length=1, max_length=256, description=IDEMPOTENCY_KEY_DESCRIPTION
    )
    source: SourceRef
    options: TrackObjectsOptions
    execution: TrackObjectsExecution = Field(default_factory=TrackObjectsExecution)


class TrackSamples(ContractModel):
    """Where one tracklet was, frame by frame, as columns of one length.

    Index i of every column is one sample. The box columns are a `NormalizedBox` per sample, laid out
    as columns so a reply carries each key once rather than once per sample.
    """

    source_pts_ns: list[SourcePtsNs] = Field(
        min_length=1,
        max_length=MAX_TRACK_FRAMES,
        description=(
            "The analysed frames this tracklet was matched in, as source timestamps in nanoseconds, "
            "strictly increasing. A gap is a frame where the tracker held the track without a "
            "detection; no box is invented for it."
        ),
    )
    x_min: list[UnitValue] = Field(
        min_length=1, max_length=MAX_TRACK_FRAMES, description="Left edges, 0 to 1."
    )
    y_min: list[UnitValue] = Field(
        min_length=1, max_length=MAX_TRACK_FRAMES, description="Top edges, 0 to 1."
    )
    x_max: list[UnitValue] = Field(
        min_length=1, max_length=MAX_TRACK_FRAMES, description="Right edges, 0 to 1."
    )
    y_max: list[UnitValue] = Field(
        min_length=1, max_length=MAX_TRACK_FRAMES, description="Bottom edges, 0 to 1."
    )

    @model_validator(mode="after")
    def validate_columns(self) -> Self:
        columns = (self.x_min, self.y_min, self.x_max, self.y_max)
        if any(len(column) != len(self.source_pts_ns) for column in columns):
            raise ValueError("every sample column must have the same length")
        if not _strictly_increasing(self.source_pts_ns):
            raise ValueError("sample timestamps must be strictly increasing")
        if any(left > right for left, right in zip(self.x_min, self.x_max)):
            raise ValueError("x_min must be less than or equal to x_max")
        if any(top > bottom for top, bottom in zip(self.y_min, self.y_max)):
            raise ValueError("y_min must be less than or equal to y_max")
        return self


class QuantizedVector(ContractModel):
    """One appearance vector, int8-quantised: the vector is `scale` times `values`."""

    scale: float = Field(
        gt=0,
        allow_inf_nan=False,
        description=(
            "The quantisation step. Cosine similarity needs only values, since the scale cancels; "
            "multiply by it to recover the unit-length vector."
        ),
    )
    values: list[Annotated[int, Field(ge=-127, le=127)]] = Field(
        min_length=APPEARANCE_DIMENSIONS,
        max_length=APPEARANCE_DIMENSIONS,
        description=f"{APPEARANCE_DIMENSIONS} components, each -127 to 127.",
    )


class TrackletAppearance(ContractModel):
    """**Model-bound tracking evidence, not an embedding.**

    Comparable only with vectors whose lineage.reid matches on all three of profile_id,
    profile_version and sha256, the digest of the weights that actually ran; across any of them the
    numbers mean nothing. They exist to link tracklets of one recording or event, not for search, and
    a holder should not store them past that use.
    """

    mean: QuantizedVector = Field(description="The unit-length mean over every sample.")
    head: QuantizedVector = Field(
        description=f"The unit-length mean over the first {APPEARANCE_END_SAMPLES} samples."
    )
    tail: QuantizedVector = Field(
        description=f"The unit-length mean over the last {APPEARANCE_END_SAMPLES} samples."
    )


class TrackletColour(ContractModel):
    """The torso colour of one tracklet, for grouping tracklets by clothing colour.

    Averaged over the samples where the torso was measurable: the shoulders and hips when the pose is
    confident, otherwise a fixed band of the box. Every number is a per-sample statistic averaged over
    those samples, so a clusterer reads one vector per tracklet.
    """

    sample_count: int = Field(
        ge=1,
        le=MAX_TRACK_FRAMES,
        description="How many of the tracklet's samples contributed. Never more than it has.",
    )
    hsv_histogram: list[UnitValue] = Field(
        min_length=COLOUR_HISTOGRAM_BINS,
        max_length=COLOUR_HISTOGRAM_BINS,
        description=(
            "Torso pixels by colour, as fractions summing to about 1: 6 hue bins of 60 degrees from "
            "red (30 units each of OpenCV's 0-180 hue scale), each split into 3 saturation and then 3 "
            "value bins of equal width, so bin index is hue x 9 + saturation x 3 + value."
        ),
    )
    lab_mean: list[UnitValue] = Field(
        min_length=3,
        max_length=3,
        description="Mean CIE Lab of the torso, as 8-bit L, a and b divided by 255.",
    )
    lab_std: list[UnitValue] = Field(
        min_length=3,
        max_length=3,
        description="Standard deviation of those, divided by 255 the same way.",
    )
    stripe_energy: list[
        Annotated[float, Field(ge=0, le=MAX_STRIPE_ENERGY), AfterValidator(_on_grid)]
    ] = Field(
        min_length=2,
        max_length=2,
        description=(
            "Mean absolute horizontal then vertical 3x3 Sobel response of the torso's grey level, "
            "divided by 255. Vertical stripes raise the first."
        ),
    )


class KeypointSample(ContractModel):
    """One sample's body points, in the keypoint layout the data names."""

    source_pts_ns: SourcePtsNs = Field(
        description="Which of the track's samples these belong to, by its timestamp."
    )
    x: list[UnitValue] = Field(
        min_length=KEYPOINT_COUNT,
        max_length=KEYPOINT_COUNT,
        description="Horizontal position of each point, as a fraction of the frame width.",
    )
    y: list[UnitValue] = Field(
        min_length=KEYPOINT_COUNT,
        max_length=KEYPOINT_COUNT,
        description="Vertical position of each point, as a fraction of the frame height.",
    )
    confidence: list[UnitValue] = Field(
        min_length=KEYPOINT_COUNT,
        max_length=KEYPOINT_COUNT,
        description="The model's confidence in each point, 0 to 1.",
    )


#: One sample's torso points, in `TORSO_KEYPOINTS` order.
TorsoValues = Annotated[
    list[UnitValue], Field(min_length=len(TORSO_KEYPOINTS), max_length=len(TORSO_KEYPOINTS))
]


class TorsoPoints(ContractModel):
    """One tracklet's torso points, as columns of one length, like its samples.

    Index i of every column is one sample, and each entry holds four numbers: left shoulder, right
    shoulder, left hip, right hip — COCO points 5, 6, 11 and 12, in that order. The points are the
    model's output with one change: a point the model placed outside the frame is clamped to the
    nearest edge, 0 or 1, with its confidence unchanged. Deciding which points are confident enough to
    use is the caller's.
    """

    source_pts_ns: list[SourcePtsNs] = Field(
        max_length=MAX_TORSO_FRAMES,
        description=(
            "Every one of the tracklet's samples on an analysed frame whose index is a multiple of "
            "torso_every_frames, by its timestamp, strictly increasing. Empty when none of its "
            "samples falls on one."
        ),
    )
    x: list[TorsoValues] = Field(
        max_length=MAX_TORSO_FRAMES,
        description="Horizontal position of each point, as a fraction of the frame width.",
    )
    y: list[TorsoValues] = Field(
        max_length=MAX_TORSO_FRAMES,
        description="Vertical position of each point, as a fraction of the frame height.",
    )
    confidence: list[TorsoValues] = Field(
        max_length=MAX_TORSO_FRAMES,
        description="The model's confidence in each point, 0 to 1.",
    )

    @model_validator(mode="after")
    def validate_columns(self) -> Self:
        columns = (self.x, self.y, self.confidence)
        if any(len(column) != len(self.source_pts_ns) for column in columns):
            raise ValueError("every torso column must have the same length")
        if not _strictly_increasing(self.source_pts_ns):
            raise ValueError("torso timestamps must be strictly increasing")
        return self


class Tracklet(ContractModel):
    """One tracker identity, inside this reply only."""

    track_id: int = Field(
        ge=1,
        le=MAX_TRACK_ID,
        description=(
            "The tracker's identifier, unique within this reply and meaningless outside it: the next "
            "call numbers its own tracklets from 1 again. Linking across calls is the caller's work."
        ),
    )
    samples: TrackSamples
    appearance: TrackletAppearance | None = Field(
        description="The appearance vectors when they were requested, else null."
    )
    colour: TrackletColour | None = Field(
        description="The torso colour, or null when no sample had a measurable torso."
    )
    keypoints: list[KeypointSample] = Field(
        default_factory=list,
        max_length=MAX_KEYPOINT_SAMPLES,
        description=(
            "Body points for this tracklet's samples inside the keypoint ranges, in timestamp order. "
            "Empty outside them."
        ),
    )
    torso: TorsoPoints | None = Field(
        default=None,
        description="The torso points when torso_every_frames was requested, else null.",
    )

    @model_validator(mode="after")
    def validate_keypoints(self) -> Self:
        pts = [keypoints.source_pts_ns for keypoints in self.keypoints]
        if not _strictly_increasing(pts):
            raise ValueError("keypoint samples must be in strictly increasing timestamp order")
        if not set(pts) <= set(self.samples.source_pts_ns):
            raise ValueError(
                "a keypoint sample is not at one of the track's samples, so not an analysed frame"
            )
        if self.colour is not None and self.colour.sample_count > len(self.samples.source_pts_ns):
            raise ValueError("colour sample_count cannot exceed the track's samples")
        return self


#: One camera motion estimate: [a, b, tx, c, d, ty], mapping (x, y) to (a x + b y + tx, c x + d y + ty).
CameraAffine = Annotated[list[AffineEntry], Field(min_length=6, max_length=6)]


class CameraMotion(ContractModel):
    """How the picture moved between consecutive analysed frames, as columns of one length.

    Each affine maps a point in the **previous** analysed frame to where it is in this one, in the
    same normalized coordinates as the boxes. Chain them to bring a box from one frame into another.
    Normalized axes differ in scale when the frame is not square, so a pixel-space similarity arrives
    as a general affine; multiply by the frame size to return to pixels.
    """

    source_pts_ns: list[SourcePtsNs] = Field(
        max_length=MAX_TRACK_FRAMES - 1,
        description=(
            "Each analysed frame after the first, strictly increasing. The first has no earlier frame "
            "in the range, so it has no entry."
        ),
    )
    affines: list[CameraAffine | None] = Field(
        max_length=MAX_TRACK_FRAMES - 1,
        description=(
            "The motion into that frame, or null where it could not be estimated — too few tracked "
            "background points. Null is not identity: treat the frame pair as unknown."
        ),
    )

    @model_validator(mode="after")
    def validate_columns(self) -> Self:
        if len(self.affines) != len(self.source_pts_ns):
            raise ValueError("camera motion columns must have the same length")
        if not _strictly_increasing(self.source_pts_ns):
            raise ValueError("camera motion timestamps must be strictly increasing")
        return self


class TrackObjectsData(ContractModel):
    """Every tracklet in the analysed range, and the camera motion through it."""

    requested_source_range: SourceTimeRange = Field(description="The range asked for, echoed.")
    actual_source_range: SourceTimeRange = Field(
        description=(
            "The range the analysed frames actually span, always inside the requested one: from the "
            "first analysed frame's timestamp to min(requested end, last frame's timestamp plus its "
            "duration), as every sampling result reports it. A later start means the first frame "
            "fell after the requested start; an earlier end means frames ran out."
        )
    )
    frame_width: int = Field(gt=0, description="Pixel width of the analysed frames.")
    frame_height: int = Field(gt=0, description="Pixel height of the analysed frames.")
    analysed_frame_count: int = Field(
        ge=1,
        le=MAX_TRACK_FRAMES,
        description=(
            f"How many frames were analysed, at most {TRACK_ANALYSIS_FPS} a second. At least one: "
            "the first is at actual_source_range.start_ns and every later one has a camera_motion "
            "entry, so every sample and keypoint instant is one of these frames."
        ),
    )
    appearance_included: bool = Field(
        description="Whether tracklets carry appearance vectors, as requested."
    )
    keypoint_layout: Literal["coco-17"] = Field(
        description="Always coco-17: COCO's 17 body points, in COCO order."
    )
    keypoint_ranges: list[SourceTimeRange] = Field(
        max_length=MAX_KEYPOINT_RANGES, description=KEYPOINT_RANGES_DESCRIPTION
    )
    torso_every_frames: int | None = Field(
        default=None,
        ge=MIN_TORSO_EVERY_FRAMES,
        le=MAX_TRACK_FRAMES,
        description=f"The torso stride asked for, echoed. {TORSO_EVERY_FRAMES_DESCRIPTION}",
    )
    camera_motion: CameraMotion
    tracks: list[Tracklet] = Field(
        max_length=MAX_TRACKLETS,
        description=(
            f"Every tracklet with a sample in the range, at most {MAX_TRACKLETS}, with at most "
            f"{MAX_TRACK_SAMPLES} samples, {MAX_KEYPOINT_SAMPLES} keypoint samples and "
            f"{MAX_TORSO_SAMPLES} torso samples between them. A range holding more is refused "
            "with UNSUPPORTED_MEDIA rather than shortened. **Empty is an answer**: no person was "
            "tracked."
        ),
    )

    @model_validator(mode="after")
    def validate_ranges(self) -> Self:
        requested, actual = self.requested_source_range, self.actual_source_range
        require_trackable_span(requested)
        if actual.start_ns < requested.start_ns or actual.end_ns > requested.end_ns:
            raise ValueError("the actual range must lie inside the requested range")
        require_keypoint_ranges(self.keypoint_ranges, requested)
        require_one_pose_selection(self.keypoint_ranges, self.torso_every_frames)
        if len(self.camera_motion.source_pts_ns) != self.analysed_frame_count - 1:
            raise ValueError("camera motion needs one entry per analysed frame after the first")
        instants = [actual.start_ns, *self.camera_motion.source_pts_ns]
        if not _strictly_increasing(instants) or instants[-1] >= actual.end_ns:
            raise ValueError("analysed frame instants must be increasing and inside the actual range")
        return self

    @model_validator(mode="after")
    def validate_tracks(self) -> Self:
        if len({track.track_id for track in self.tracks}) != len(self.tracks):
            raise ValueError("track identifiers must be unique within a reply")
        samples = sum(len(track.samples.source_pts_ns) for track in self.tracks)
        if samples > MAX_TRACK_SAMPLES:
            raise ValueError(f"{samples} track samples, above MAX_TRACK_SAMPLES, {MAX_TRACK_SAMPLES}")
        keypoints = sum(len(track.keypoints) for track in self.tracks)
        if keypoints > MAX_KEYPOINT_SAMPLES:
            raise ValueError(
                f"{keypoints} keypoint samples, above MAX_KEYPOINT_SAMPLES, {MAX_KEYPOINT_SAMPLES}"
            )
        torso = sum(len(track.torso.source_pts_ns) for track in self.tracks if track.torso)
        if torso > MAX_TORSO_SAMPLES:
            raise ValueError(f"{torso} torso samples, above MAX_TORSO_SAMPLES, {MAX_TORSO_SAMPLES}")
        instants = [self.actual_source_range.start_ns, *self.camera_motion.source_pts_ns]
        stride = self.torso_every_frames
        strided = set(instants[::stride]) if stride is not None else set()
        analysed = set(instants)
        for track in self.tracks:
            self._validate_track(track, analysed)
            self._validate_torso(track, strided)
        return self

    def _validate_track(self, track: Tracklet, analysed: set[int]) -> None:
        if (track.appearance is not None) != self.appearance_included:
            raise ValueError("appearance must be present exactly when appearance_included is true")
        if not analysed.issuperset(track.samples.source_pts_ns):
            raise ValueError("a track sample is at an instant that is not an analysed frame")
        for keypoints in track.keypoints:
            if not any(_inside(keypoints.source_pts_ns, r) for r in self.keypoint_ranges):
                raise ValueError("a keypoint sample lies outside every keypoint range")

    def _validate_torso(self, track: Tracklet, strided: set[int]) -> None:
        """Torso points are present exactly when asked for, at every strided sample and no other."""
        if (track.torso is not None) != (self.torso_every_frames is not None):
            raise ValueError("torso must be present exactly when torso_every_frames is set")
        if track.torso is None:
            return
        expected = [pts for pts in track.samples.source_pts_ns if pts in strided]
        if track.torso.source_pts_ns != expected:
            raise ValueError(
                "torso points must be at exactly the track's samples on strided analysed frames"
            )


class TrackingModelLineage(ContractModel):
    """One model the tracker used, named by profile and by the exact bytes that ran."""

    profile_id: str = Field(
        min_length=1, max_length=128, description="The installed profile identifier resolved."
    )
    profile_version: int = Field(ge=1, description="That profile's version, from 1.")
    sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description=(
            "The SHA-256 of the weights file that actually ran, as 64 lowercase hexadecimal "
            "characters: the demo asset's own sha256 when demo_asset_id names one, else the sha256 "
            "of the profile's weights file as committed. Part of the comparability key: appearance "
            "vectors compare only across replies whose reid lineage matches on profile_id, "
            "profile_version and this."
        ),
    )
    demo_asset_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description=(
            "The admitted demo asset whose weights replaced the profile's, such as a re-ID model "
            "fine-tuned offline for one event, or null for the profile's stock weights."
        ),
    )


class TrackingLineage(ContractModel):
    """What produced the tracks. Store it beside them: a model or tracker change invalidates both.

    The pipeline-wide `execution.model_profile` names the detection profile; this names both models
    and the tracker, which one string cannot.
    """

    detector: TrackingModelLineage = Field(description="The person detector whose boxes were tracked.")
    reid: TrackingModelLineage = Field(
        description=(
            "The re-identification model. Appearance vectors are comparable only between replies "
            "whose reid lineage matches on profile_id, profile_version and sha256."
        )
    )
    tracker: str = Field(
        min_length=1,
        max_length=64,
        description=(
            "The association algorithm and its parameters, as one identifier. Track identities "
            "differ between trackers on the same detections."
        ),
    )


class TrackObjectsMetrics(ExecutionMetrics):
    """What the run cost and how its pipeline ended. For your logs rather than your logic."""

    bus_outcome: Literal["eos", "range-complete", "error", "cancelled"] | None = Field(
        default=None,
        description=(
            "How the pipeline finished: eos or range-complete for a clean end, or error, or "
            "cancelled. Null when no pipeline was built."
        ),
    )
    pipeline_final_state: Literal["NULL"] | None = Field(
        default=None,
        description=(
            'Always "NULL" when a pipeline ran, which is the evidence it was torn down. Null when '
            "none was built."
        ),
    )


class TrackObjectsResult(ResultContractModel):
    status: StatusField
    operation_id: OperationIdField
    source: ResultSourceField
    data: TrackObjectsData | None
    lineage: TrackingLineage | None = Field(
        default=None,
        description=(
            "What produced the tracks. Present on every ok or partial result; null only when the "
            "call failed before the profiles resolved."
        ),
    )
    warnings: WarningsField
    execution: ExecutionField
    metrics: TrackObjectsMetrics
    error: ErrorField

    @model_validator(mode="after")
    def validate_status_state(self) -> Self:
        validate_result_state(status=self.status, data=self.data, error=self.error)
        if self.data is not None and self.lineage is None:
            raise ValueError("an ok or partial result must carry its lineage")
        if self.lineage is not None:
            require_lineage_execution(self.execution, self.lineage)
        return self


def require_lineage_execution(execution: ExecutionRef, lineage: TrackingLineage) -> None:
    """Tracks are model-bound, and the envelope's one profile slot names the detector (review C3).

    The sibling model-bound results (`detect_objects`, `detect_video_events`) do not cross-check
    their lineage against `execution`. Nothing there says that is deliberate, and a track result
    names three things where they name one, so here the two are held to agree.
    """
    if execution.reproducibility != "model_bound":
        raise ValueError("a result with tracking lineage is model_bound")
    if execution.model_profile != lineage.detector.profile_id:
        raise ValueError("execution.model_profile must name the detection profile")
