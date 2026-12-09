# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The decisions `run_frame_ocr` makes before and around its pipelines, on a bare host."""

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from media_mcp.composition import frame_ocr_dependencies
from media_mcp.contracts.detections import NormalizedBox
from media_mcp.contracts.ocr import OcrInstant, OcrMode
from media_mcp.pipelines.ctc import CtcAlphabet
from media_mcp.pipelines.gst_ocr import (
    GstFrameRecogniser,
    _configure_recogniser,
    _DecodeRegions,
    _FrameSelector,
)
from media_mcp.pipelines.gst_support import InferenceThreads
from media_mcp.pipelines.models import (
    InstalledProfiles,
    ModelProfile,
    ModelProfileResolver,
    StaticInputShape,
    profiles_directory,
)
from media_mcp.pipelines.ocr import (
    MAX_OCR_CROP_PIXELS,
    MIN_MOSAIC_HEIGHT,
    MIN_MOSAIC_WIDTH,
    AlphabetUnavailable,
    FrameOcrError,
    InstantCursor,
    RecogniserSpec,
    canvas_size,
    mosaic_size,
    pack_canvases,
    pixel_box,
    plan_reads,
    read_region_tensor,
    recognition_alphabet,
    serves_mode,
)
from media_mcp.pipelines.ocr_canvas import grey_canvas


def _box(x_min: float, y_min: float, x_max: float, y_max: float) -> NormalizedBox:
    return NormalizedBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def _model_proc(**converter) -> bytes:
    entry = {"converter": "paddle_ocr_ctc", "character_dict": list("0123456789AB"), "use_space_char": True}
    entry.update(converter)
    return json.dumps({"json_schema_version": "2.2.0", "input_preproc": [], "output_postproc": [entry]}).encode()


def _spec(symbols: str = "0123456789AB", mode: OcrMode = "text") -> RecogniserSpec:
    return RecogniserSpec(
        network_path=Path("model.xml"),
        model_proc_path=Path("model-proc.json"),
        device="CPU",
        preprocessing_backend="ie",
        color_order="BGR",
        input_width=192,
        input_height=48,
        alphabet=CtcAlphabet(symbols=(*symbols, " ")),
        mode=mode,
    )


def test_a_region_is_rounded_to_whole_pixels_of_the_decoded_frame() -> None:
    box = pixel_box(_box(0.05, 0.8805, 0.2, 0.92), 1280, 720)

    assert box is not None
    assert (box.left, box.top, box.right, box.bottom) == (64, 634, 256, 662)
    assert (box.width, box.height) == (192, 28)


def test_a_region_that_rounds_to_no_pixel_has_nothing_to_read() -> None:
    # Area as fractions, none once rounded: the detector's crop would grow it to one pixel, but a
    # region read for text that holds no pixel of the frame is refused rather than invented.
    assert pixel_box(_box(0.5, 0.1, 0.50002, 0.2), 1280, 720) is None
    assert pixel_box(_box(0.1, 0.5, 0.2, 0.5004), 1280, 720) is None
    assert pixel_box(_box(0.0, 0.0, 1.0, 1.0), 1280, 720) is not None


@pytest.mark.security
def test_the_pixels_one_call_holds_are_bounded_before_any_pipeline() -> None:
    # A whole 1080p frame at 33 instants is 68.4 Mpx, just past 64 Mi; 32 is inside.
    whole = {"region_id": "all", "box": _box(0.0, 0.0, 1.0, 1.0).model_dump()}

    def instants(count: int) -> list[OcrInstant]:
        return [OcrInstant.model_validate({"requested_pts_ns": index, "regions": [whole]}) for index in range(count)]

    assert 32 * 1920 * 1080 <= MAX_OCR_CROP_PIXELS < 33 * 1920 * 1080
    assert plan_reads(instants(32), 1920, 1080, input_width=192, input_height=48).region_count == 32
    with pytest.raises(FrameOcrError) as refused:
        plan_reads(instants(33), 1920, 1080, input_width=192, input_height=48)
    assert refused.value.code == "UNSUPPORTED_MEDIA"


def test_the_alphabet_is_the_dictionary_then_the_space_it_declares() -> None:
    alphabet = recognition_alphabet(_model_proc())

    assert alphabet.symbols == (*"0123456789AB", " ")
    assert alphabet.class_count == 14


@pytest.mark.parametrize(
    "converter",
    [
        {"use_space_char": False},
        {"use_space_char": None},
        {"character_dict": [*"0123456789AB", " "]},
        {"character_dict": ["10", "A"]},
        {"converter": "paddle_ocr"},
        {"character_dict": "0123456789"},
    ],
)
def test_a_model_proc_without_a_readable_alphabet_is_refused(converter) -> None:
    # The last class must be declared, never guessed; a space in the dictionary as well would leave
    # one symbol on two classes; a multi-character entry would misalign confidences with the text.
    with pytest.raises(AlphabetUnavailable):
        recognition_alphabet(_model_proc(**converter))


def test_a_model_proc_that_is_not_json_names_no_alphabet() -> None:
    with pytest.raises(AlphabetUnavailable):
        recognition_alphabet(b"\xff not json")


def test_a_region_tensor_decodes_against_the_profile_alphabet() -> None:
    spec = _spec()
    rows = np.zeros((1, 4, spec.alphabet.class_count), dtype=np.float32)
    rows[0, 0, 2], rows[0, 1, 0], rows[0, 2, 11], rows[0, 3, 13] = 1.0, 1.0, 1.0, 1.0

    read = read_region_tensor(rows.ravel(), (1, 4, spec.alphabet.class_count), spec)

    assert (read.status, read.text, read.confidence) == ("read", "1A ", 1.0)


@pytest.mark.parametrize(
    "dims",
    [(1, 4, 13), (2, 4, 14), (4, 14)],
)
def test_a_tensor_that_disagrees_with_its_profile_is_an_unavailable_profile(dims) -> None:
    spec = _spec()
    values = np.full(int(np.prod(dims)), 1.0 / dims[-1], dtype=np.float32)

    with pytest.raises(FrameOcrError) as refused:
        read_region_tensor(values, dims, spec)

    assert refused.value.code == "MODEL_PROFILE_UNAVAILABLE"


def test_logits_rather_than_probabilities_are_an_unavailable_profile() -> None:
    spec = _spec()
    values = np.linspace(-3.0, 3.0, 4 * spec.alphabet.class_count, dtype=np.float32)

    with pytest.raises(FrameOcrError) as refused:
        read_region_tensor(values, (1, 4, spec.alphabet.class_count), spec)

    assert refused.value.code == "MODEL_PROFILE_UNAVAILABLE"


def test_canvases_pack_in_order_on_shelves_without_overlapping() -> None:
    sizes = [(800, 200), (800, 100), (800, 150), (1900, 900), (400, 100)]

    frames = pack_canvases(sizes, 1920, 1080)

    placed = [(frame_index, placement) for frame_index, frame in enumerate(frames) for placement in frame]
    assert [(placement.width, placement.height) for _, placement in placed] == sizes
    assert [(index, p.slot, p.x, p.y) for index, p in placed] == [
        (0, 0, 0, 0),
        (0, 1, 800, 0),
        (0, 2, 0, 200),
        (1, 0, 0, 0),
        (1, 1, 0, 900),
    ]
    for frame in frames:
        for a in frame:
            assert a.x + a.width <= 1920 and a.y + a.height <= 1080
            for b in frame:
                if a.slot < b.slot:
                    apart = (
                        a.x + a.width <= b.x or b.x + b.width <= a.x or a.y + a.height <= b.y or b.y + b.height <= a.y
                    )
                    assert apart, (a, b)


def test_one_synthetic_frame_size_holds_the_largest_canvas_of_the_call() -> None:
    assert mosaic_size([(400, 100)]) == (MIN_MOSAIC_WIDTH, MIN_MOSAIC_HEIGHT)
    # A whole 1080p frame on a 192:48 canvas is 4320 x 1080.
    assert mosaic_size([(400, 100), (4320, 1080)]) == (4320, 1080)
    with pytest.raises(ValueError):
        pack_canvases([(4320, 1080)], MIN_MOSAIC_WIDTH, MIN_MOSAIC_HEIGHT)


def test_each_instant_is_answered_by_the_first_frame_at_or_after_it() -> None:
    cursor = InstantCursor([100, 120, 300, 301])

    # Before the first instant, nothing; one frame may answer two instants; an exact hit answers.
    assert [cursor.take(pts) for pts in (90, 133, 166, 300, 333)] == [(), (0, 1), (), (2,), (3,)]
    assert cursor.done
    assert cursor.take(400) == ()


@pytest.mark.parametrize("width, height", [(1, 1), (30, 40), (192, 48), (210, 38), (1920, 1080), (5, 300)])
def test_the_canvas_size_is_the_canvas_the_crop_is_read_through(width, height) -> None:
    crop = np.zeros((height, width, 3), dtype=np.uint8)

    canvas = grey_canvas(crop, input_width=192, input_height=48)

    assert canvas_size(width, height, 192, 48) == (canvas.shape[1], canvas.shape[0])


#: SHA-256 of `ppocr/utils/ppocr_keys_v1.txt` as published at PaddleOCR v2.7.0, commit
#: 19ad3d9557f2769f9df2984e391e328b441837f7: the PP-OCRv4 release's Chinese dictionary, measured
#: 2026-10-12 by fetching that file. Its 6,623 lines are the dictionary exactly, so joining the
#: vendored entries with newlines must reproduce the file byte for byte.
PADDLEOCR_V2_7_0_KEYS_SHA256 = "28b2362ad4ab2dc38769aa72feb535e3a9ddb3fd2a7585a05920e6393b1dc7f7"


def test_the_committed_recogniser_reads_the_paddleocr_dictionary_and_a_space() -> None:
    document = ModelProfile.model_validate_json(
        (profiles_directory() / "text-recognition-v1.json").read_text(encoding="utf-8")
    )
    assert isinstance(document, ModelProfile) and document.model_proc is not None
    model_proc = (profiles_directory() / document.model_proc.path).read_bytes()
    (converter,) = json.loads(model_proc)["output_postproc"]

    joined = "\n".join(converter["character_dict"]).encode("utf-8")
    assert sha256(joined).hexdigest() == PADDLEOCR_V2_7_0_KEYS_SHA256
    alphabet = recognition_alphabet(model_proc)
    # The width the network's output measured in the pinned image: [1, 24, 6625].
    assert alphabet.class_count == 6625
    assert alphabet.symbols[-1] == " " and set("0123456789") <= set(alphabet.symbols)


def test_the_committed_recogniser_normalises_as_paddleocr_does() -> None:
    # Measured on game 1's overlay lines: (x - 127.5) / 127.5 on BGR read 2,510 of 2,510, the IR's own
    # ImageNet normalisation 2,396. The opencv backend ignores a model-proc range, so the profile names
    # the backend that honours it.
    document = ModelProfile.model_validate_json(
        (profiles_directory() / "text-recognition-v1.json").read_text(encoding="utf-8")
    )
    assert isinstance(document, ModelProfile) and document.model_proc is not None
    model_proc = json.loads((profiles_directory() / document.model_proc.path).read_bytes())

    assert model_proc["input_preproc"] == [
        {"format": "image", "layer_name": "x", "params": {"color_space": "BGR", "range": [-1.0, 1.0]}}
    ]
    assert document.inference.preprocessing_backend == "ie"
    assert isinstance(document.input, StaticInputShape)
    assert (document.input.width, document.input.height, document.input.color_order) == (192, 48, "BGR")


def test_the_decode_probe_passes_the_pre_roll_and_drops_frames_no_instant_wants() -> None:
    selector = _FrameSelector([3_000, 3_200], seeking=True)
    # Before the seek, the pre-roll reaches the sink untouched and is not counted.
    assert selector.passes(0, False) and selector.decoded_frame_count == 0
    selector.reset()
    # After it: the seek's own first frame passes, frames before an instant are dropped, the answering
    # frames pass, and once every instant is answered nothing more is converted.
    verdicts = [
        selector.passes(pts, discont)
        for pts, discont in (
            (1_000, True),
            (2_966, False),
            (3_000, False),
            (3_100, False),
            (3_233, False),
            (3_266, False),
        )
    ]
    assert verdicts == [True, False, True, False, True, False]
    # Frames the decoder reads ahead after the last instant is answered are not counted, because how
    # many arrive before teardown varies between identical runs.
    assert selector.decoded_frame_count == 5 and selector.timing_defect is None
    for pts in (3_300, 3_333, 3_366):
        assert not selector.passes(pts, False)
    assert selector.decoded_frame_count == 5


def test_the_decode_probe_records_a_timing_defect_for_the_pumping_thread() -> None:
    selector = _FrameSelector([100, 300], seeking=False)

    assert selector.passes(100, False)
    assert not selector.passes(100, False)
    assert selector.timing_defect == "The video stream contains a timestamp discontinuity."
    assert not selector.passes(300, False), "a defect stops every later frame"


def test_the_decode_probe_judges_timestamps_from_the_first_instant_as_the_range_tools_do() -> None:
    """A break in the lead a seek decodes before the first instant is not one any read crosses."""
    selector = _FrameSelector([100, 300], seeking=False)

    assert selector.passes(50, False) and not selector.passes(40, False)
    assert selector.passes(100, False) and selector.passes(300, False)
    assert selector.timing_defect is None


def test_an_installed_recognition_profile_wires_run_frame_ocr_with_its_thread_count(tmp_path) -> None:
    path = profiles_directory() / "text-recognition-v1.json"
    committed = ModelProfile.model_validate_json(path.read_text(encoding="utf-8"))
    detector = ModelProfile.model_validate_json(
        (profiles_directory() / "text-detection-v1.json").read_text(encoding="utf-8")
    )
    resolver = ModelProfileResolver(manifest_path=path, cache_root=tmp_path)
    other = ModelProfileResolver(manifest_path=profiles_directory() / "text-detection-v1.json", cache_root=tmp_path)
    threads = InferenceThreads({"text_recognition": 4})

    wired = frame_ocr_dependencies(InstalledProfiles([(committed, resolver), (detector, other)]), threads)

    assert wired is not None
    # A text detector is not a recogniser, however present its bytes are.
    assert dict(wired.profiles) == {("text-recognition-v1", 1): resolver}
    assert isinstance(wired.recogniser, GstFrameRecogniser)
    assert wired.recogniser.inference_threads is threads  # pylint: disable=no-member  # narrowed by the isinstance above
    assert frame_ocr_dependencies(InstalledProfiles([(detector, other)]), threads) is None


def test_a_region_whose_canvas_the_recogniser_cannot_read_is_refused_before_any_pipeline() -> None:
    """Measured in the pinned image: `gvainference` attaches no tensor to a 4x1 canvas and does to 8x2.

    A one-pixel-tall region up to four pixels wide gets the 4x1 canvas at a 192:48 input, so it is
    refused as too small to read once converted to pixels, rather than failing the whole call later as
    a recogniser that returned nothing.
    """

    def one(width_px: int, height_px: int) -> list[OcrInstant]:
        box = _box(0.5, 0.5, 0.5 + width_px / 1920, 0.5 + height_px / 1080)
        normal = _box(0.1, 0.1, 0.2, 0.2)
        return [
            OcrInstant.model_validate(
                {
                    "requested_pts_ns": 0,
                    "regions": [
                        {"region_id": "normal", "box": normal.model_dump()},
                        {"region_id": "strip", "box": box.model_dump()},
                    ],
                }
            )
        ]

    with pytest.raises(FrameOcrError) as refused:
        plan_reads(one(4, 1), 1920, 1080, input_width=192, input_height=48)
    assert refused.value.code == "UNSUPPORTED_MEDIA" and "strip" in str(refused.value)
    assert plan_reads(one(5, 1), 1920, 1080, input_width=192, input_height=48).region_count == 2
    assert plan_reads(one(1, 2), 1920, 1080, input_width=192, input_height=48).region_count == 2


def test_a_timing_defect_recorded_before_the_source_ends_is_reported_rather_than_a_missing_frame() -> None:
    """The probe drops every frame after a defect, so the source then ends with instants unanswered.

    Reported as the defect it is, `UNSUPPORTED_MEDIA`, not as `FRAME_NOT_FOUND`, which would tell the
    caller a frame does not exist when the stream's timestamps are what failed.
    """
    instants = [
        OcrInstant.model_validate(
            {"requested_pts_ns": pts, "regions": [{"region_id": "a", "box": _box(0.1, 0.1, 0.2, 0.2).model_dump()}]}
        )
        for pts in (100, 300)
    ]
    decode = _DecodeRegions(Path("clip.mp4"), plan_reads(instants, 640, 360, input_width=192, input_height=48), "BGR")
    decode.reset()  # the runner's call once the seek has been issued
    assert decode._selector.passes(100, False) and not decode._selector.passes(100, False)

    with pytest.raises(FrameOcrError) as reported:
        decode.end_of_stream()

    assert reported.value.code == "UNSUPPORTED_MEDIA"
    assert "discontinuity" in str(reported.value)


class _RecordingElement:
    def __init__(self) -> None:
        self.properties: dict[str, object] = {}

    def set_property(self, name: str, value: object) -> None:
        self.properties[name] = value


@pytest.mark.parametrize("precision", [None, "bf16", "f32"])
def test_the_recogniser_compiles_with_the_profiles_precision_hint(precision) -> None:
    element = _RecordingElement()

    _configure_recogniser(element, replace(_spec(), inference_precision=precision), InferenceThreads())

    if precision is None:
        # No hint and no thread count: the element is built exactly as before.
        assert "ie-config" not in element.properties
    else:
        assert f"INFERENCE_PRECISION_HINT={precision}" in str(element.properties["ie-config"])


@pytest.mark.parametrize(
    ("symbols", "mode", "served"),
    [
        ("0123456789 ", "digits", True),
        ("0123456789 ", "text", False),
        ("0123456789", "text", False),
        ("0123456789AB ", "text", True),
        ("0123456789AB ", "digits", True),
        ("ABCDEFG0123 ", "digits", False),
    ],
)
def test_a_profile_serves_a_mode_only_where_its_alphabet_can_read_it(symbols, mode, served) -> None:
    """A digits-only alphabet's last class stands for "anything else", which text mode would print as a
    space; and digits mode needs every digit."""
    assert serves_mode(CtcAlphabet(symbols=tuple(symbols)), mode) is served
