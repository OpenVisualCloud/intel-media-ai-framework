"""The frame-OCR port: what a recogniser is handed, what it returns, and the decisions made before it.

`run_frame_ocr` reads caller-named regions at caller-named instants. Everything decided before a
pipeline exists lives here as a pure function, so the unit layer proves it on a bare host: converting a
region to pixels and refusing one with none, bounding the pixels one call may hold, reading the
recogniser's alphabet from its profile's model-proc, packing grey canvases into synthetic frames, and
turning one region's output tensor into a read.

**The alphabet is the profile's, read from its vendored model-proc.** DL Streamer's own `paddle_ocr_ctc`
converter takes its dictionary from the model-proc's `character_dict` and requires the output to have
two classes more: the CTC blank first and one last class
(`dlstreamer@v2026.2.0`, `post_processor/converters/to_tensor/paddle_ocr.cpp`). PaddleOCR names that
last class with `use_space_char`, and the converter skips it. This tool reads the same field, so a
model-proc that DL Streamer's decoder can read is the one this decoder reads, and `use_space_char`
states the last class instead of leaving it to whichever reader looks.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from media_mcp.contracts.detections import NormalizedBox
from media_mcp.contracts.ocr import (
    DIGIT_SYMBOLS,
    MAX_OCR_REGION_PIXELS,
    OcrInstant,
    OcrMode,
    OcrRegion,
)
from media_mcp.pipelines.ctc import CtcAlphabet, CtcInputError, CtcRead, ctc_decode
from media_mcp.pipelines.models import InferencePrecision
from media_mcp.pipelines.ocr_canvas import grey_canvas
from media_mcp.pipelines.operation import MediaOperationCancelled, MediaOperationError

#: The contract's bound on the pixels one call's regions may hold, enforced here before any pipeline.
MAX_OCR_CROP_PIXELS = MAX_OCR_REGION_PIXELS

#: The converter whose `character_dict` names the alphabet, in DL Streamer's own model-proc vocabulary.
CTC_CONVERTER = "paddle_ocr_ctc"
#: PaddleOCR's name for the last class being a space, recorded beside the dictionary.
SPACE_CHARACTER_KEY = "use_space_char"

#: The smallest synthetic frame. Small canvases share one frame as several regions, so a call reading
#: thousands of small regions pushes tens of frames rather than thousands; a canvas larger than this
#: widens the frame for that call.
MIN_MOSAIC_WIDTH = 1920
MIN_MOSAIC_HEIGHT = 1080


class FrameOcrCancelled(MediaOperationCancelled):
    message = "Frame OCR was cancelled."


class FrameOcrError(MediaOperationError):
    """A stable failure of frame OCR, carrying a registered code and its pipeline diagnostics."""


@dataclass(frozen=True)
class PixelBox:
    """A region in the decoded frame's pixels: left and top inclusive, right and bottom exclusive."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


def _axis(low: float, high: float, extent: int) -> tuple[int, int]:
    """One axis in pixels: each edge rounded to the nearest pixel boundary and kept inside `extent`.

    The rounding is `detect_objects`' crop rounding (`gst_detections._axis_insets`) without its
    one-pixel clamp. A detection may be zero-area, so a crop grows to one pixel; a region must have
    area, so one that rounds to no pixels has nothing to read and is refused instead.
    """
    near = min(max(round(low * extent), 0), extent)
    far = min(max(round(high * extent), 0), extent)
    return near, far


def pixel_box(box: NormalizedBox, width: int, height: int) -> PixelBox | None:
    """`box` in the pixels of a `width` x `height` frame, or None when it holds no whole pixel."""
    left, right = _axis(box.x_min, box.x_max, width)
    top, bottom = _axis(box.y_min, box.y_max, height)
    if right <= left or bottom <= top:
        return None
    return PixelBox(left=left, top=top, right=right, bottom=bottom)


@dataclass(frozen=True)
class OcrRegionPlan:
    region_id: str
    box: PixelBox


@dataclass(frozen=True)
class OcrInstantPlan:
    requested_pts_ns: int
    regions: tuple[OcrRegionPlan, ...]


@dataclass(frozen=True)
class OcrPlan:
    """Every instant and region of one call, in pixels of frames of exactly this size."""

    frame_width: int
    frame_height: int
    instants: tuple[OcrInstantPlan, ...]

    @property
    def region_count(self) -> int:
        return sum(len(instant.regions) for instant in self.instants)


#: The smallest canvas side the inference element reads. Measured in the pinned image with
#: `gvainference inference-region=roi-list`: it attaches no output tensor to a 4x1 canvas, and does to
#: 8x2, 4x2 and every larger one tried. A region whose canvas is smaller has nothing the recogniser will
#: read, so it is refused before any pipeline rather than failing the call once the element skips it.
MIN_CANVAS_SIDE = 2


@dataclass(frozen=True)
class InputGeometry:
    """The recogniser's input size, which decides each region's canvas."""

    width: int
    height: int


def _region_plan(
    region: OcrRegion, width: int, height: int, geometry: InputGeometry
) -> OcrRegionPlan:
    """One region in pixels, or UNSUPPORTED_MEDIA when it is too small to read once converted."""
    box = pixel_box(region.box, width, height)
    if box is None:
        raise FrameOcrError(
            "UNSUPPORTED_MEDIA",
            f"Region {region.region_id} holds no whole pixel of a {width}x{height} frame.",
        )
    if min(canvas_size(box.width, box.height, geometry.width, geometry.height)) < MIN_CANVAS_SIDE:
        raise FrameOcrError(
            "UNSUPPORTED_MEDIA",
            f"Region {region.region_id}, {box.width}x{box.height} pixels, is too small to read.",
        )
    return OcrRegionPlan(region_id=region.region_id, box=box)


def plan_reads(
    instants: Sequence[OcrInstant], width: int, height: int, *, input_width: int, input_height: int
) -> OcrPlan:
    """Convert every region to pixels, refusing one too small to read and a call holding too many.

    All are UNSUPPORTED_MEDIA and all are decided here, before any pipeline exists: the frame size
    comes from discovery and the input size from the verified profile, so a refused call has no
    pipeline and no final state to report.
    """
    geometry = InputGeometry(width=input_width, height=input_height)
    planned = tuple(
        OcrInstantPlan(
            requested_pts_ns=instant.requested_pts_ns,
            regions=tuple(_region_plan(region, width, height, geometry) for region in instant.regions),
        )
        for instant in instants
    )
    pixels = sum(
        region.box.width * region.box.height for instant in planned for region in instant.regions
    )
    if pixels > MAX_OCR_CROP_PIXELS:
        raise FrameOcrError(
            "UNSUPPORTED_MEDIA",
            f"The regions hold {pixels} pixels, above the {MAX_OCR_CROP_PIXELS} one call may read.",
        )
    return OcrPlan(frame_width=width, frame_height=height, instants=planned)


class AlphabetUnavailable(ValueError):
    """A model-proc that names no alphabet this decoder can read."""


def recognition_alphabet(model_proc: bytes) -> CtcAlphabet:
    """The alphabet a recogniser's output is decoded against, from its profile's model-proc.

    Classes 1 to C - 2 are `character_dict` in order, and class C - 1 is a space exactly when
    `use_space_char` is true. Without it the last class has no symbol this tool may emit, so a profile
    must say which it is rather than have the decoder guess.
    """
    try:
        document = json.loads(model_proc.decode("utf-8"))
        (converter,) = [
            entry
            for entry in document["output_postproc"]
            if entry.get("converter") == CTC_CONVERTER
        ]
        symbols = converter["character_dict"]
        space = converter[SPACE_CHARACTER_KEY]
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise AlphabetUnavailable(
            f"the model-proc names no {CTC_CONVERTER} character_dict and {SPACE_CHARACTER_KEY}"
        ) from error
    if space is not True or not isinstance(symbols, list) or " " in symbols:
        raise AlphabetUnavailable(
            f"{SPACE_CHARACTER_KEY} must be true, and the space must not also be in character_dict"
        )
    try:
        return CtcAlphabet(symbols=(*symbols, " "))
    except CtcInputError as error:
        raise AlphabetUnavailable(str(error)) from error


@dataclass(frozen=True)
class RecogniserSpec:
    """The verified profile's settings, as the adapter needs them, plus the alphabet and the mode."""

    network_path: Path
    #: The vendored model-proc: the alphabet's carrier, and the input pre-processing the element applies.
    model_proc_path: Path
    device: str
    preprocessing_backend: str
    color_order: str
    input_width: int
    input_height: int
    alphabet: CtcAlphabet
    mode: OcrMode
    #: The profile's own precision hint, or None to leave the element's default.
    inference_precision: InferencePrecision | None = None


def serves_mode(alphabet: CtcAlphabet, mode: OcrMode) -> bool:
    """Whether a profile's alphabet can read `mode` at all, decided before the source is opened.

    Digits mode needs every digit. Text mode needs a symbol other than the digits and the space: an
    alphabet of nothing else is a digit recogniser, whose last class stands for "anything else", and
    text mode would print that as a space rather than say what was there.
    """
    if mode == "digits":
        return set(DIGIT_SYMBOLS) <= set(alphabet.symbols)
    return bool(set(alphabet.symbols) - set(DIGIT_SYMBOLS) - {" "})


def read_region_tensor(values: np.ndarray, dims: Sequence[int], spec: RecogniserSpec) -> CtcRead:
    """Decode one region's output tensor, `[1, T, C]`, against the profile's alphabet.

    A tensor the decoder refuses — the wrong width, rows that are not probabilities — means the model
    did not produce what its profile declares, so it is MODEL_PROFILE_UNAVAILABLE rather than a read.
    """
    shape = tuple(int(dimension) for dimension in dims)
    if len(shape) != 3 or shape[0] != 1:
        raise FrameOcrError(
            "MODEL_PROFILE_UNAVAILABLE", f"The recogniser returned a tensor shaped {shape}."
        )
    try:
        rows = np.asarray(values, dtype=np.float32).reshape(shape[1:])
        return ctc_decode(rows, spec.alphabet, mode=spec.mode)
    except (CtcInputError, ValueError) as error:
        raise FrameOcrError(
            "MODEL_PROFILE_UNAVAILABLE", "The recogniser's output disagrees with its profile."
        ) from error


class InstantCursor:
    """Which requested instants each decoded frame answers: the first frame at or after each one.

    The rule `sample_frames` uses. One frame may answer several instants, and each still gets its own
    entry. Fed timestamps in decode order, which is presentation order for a decoder's output.
    """

    def __init__(self, targets_ns: Sequence[int]) -> None:
        self._targets_ns = tuple(targets_ns)
        self._next = 0

    @property
    def done(self) -> bool:
        return self._next == len(self._targets_ns)

    def take(self, pts_ns: int) -> tuple[int, ...]:
        """The indices of the instants a frame at `pts_ns` answers, which are then no longer pending."""
        start = self._next
        while self._next < len(self._targets_ns) and pts_ns >= self._targets_ns[self._next]:
            self._next += 1
        return tuple(range(start, self._next))


def canvas_size(width: int, height: int, input_width: int, input_height: int) -> tuple[int, int]:
    """The `(width, height)` of the grey canvas a `width` x `height` crop is read through.

    Measured by building one, on a single-channel view that allocates no crop, so the canvas rule
    stays in `ocr_canvas.grey_canvas` alone.
    """
    canvas = grey_canvas(
        np.broadcast_to(np.uint8(0), (height, width)),
        input_width=input_width,
        input_height=input_height,
    )
    return canvas.shape[1], canvas.shape[0]


@dataclass(frozen=True)
class Placement:
    """Where one canvas sits in its synthetic frame, which is also the region inference reads."""

    slot: int
    x: int
    y: int
    width: int
    height: int


def mosaic_size(canvas_sizes: Sequence[tuple[int, int]]) -> tuple[int, int]:
    """The synthetic frame size for one call: the minimum, or wider and taller for a larger canvas.

    One size for the whole call, because the frames are one stream with one set of caps.
    """
    width = max([MIN_MOSAIC_WIDTH, *(size[0] for size in canvas_sizes)])
    height = max([MIN_MOSAIC_HEIGHT, *(size[1] for size in canvas_sizes)])
    return width, height


def pack_canvases(
    canvas_sizes: Sequence[tuple[int, int]], frame_width: int, frame_height: int
) -> tuple[tuple[Placement, ...], ...]:
    """Pack `(width, height)` canvases into frames, in order, left to right on shelves.

    Order is kept so the n-th canvas is always in a frame no earlier than the (n-1)-th, which is what
    lets the frames be fed as soon as the decode has produced their canvases. Canvases never overlap,
    so each region's pixels are its own canvas and nothing else.
    """
    frames: list[tuple[Placement, ...]] = []
    current: list[Placement] = []
    x = y = shelf = 0
    for width, height in canvas_sizes:
        if width > frame_width or height > frame_height:
            raise ValueError(f"a {width}x{height} canvas does not fit a {frame_width}x{frame_height} frame")
        if x + width > frame_width:
            x, y, shelf = 0, y + shelf, 0
        if y + height > frame_height:
            frames.append(tuple(current))
            current, x, y, shelf = [], 0, 0, 0
        current.append(Placement(slot=len(current), x=x, y=y, width=width, height=height))
        x += width
        shelf = max(shelf, height)
    if current:
        frames.append(tuple(current))
    return tuple(frames)


@dataclass(frozen=True)
class InstantRecognition:
    """The frame that answered one requested instant, and one read per region in request order."""

    source_pts_ns: int
    reads: tuple[CtcRead, ...]


@dataclass(frozen=True)
class FrameRecognition:
    """Every instant's reads, and how the run ended. The outcome is the recognition pipeline's."""

    instants: tuple[InstantRecognition, ...]
    decoded_frame_count: int
    recognised_region_count: int
    bus_outcome: str
    pipeline_final_state: str
    gstreamer_version: str


class FrameRecogniser(Protocol):
    async def recognise(
        self,
        source_path: Path,
        plan: OcrPlan,
        recogniser: RecogniserSpec,
        timeout_seconds: float,
    ) -> FrameRecognition: ...
