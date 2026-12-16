# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`run_frame_ocr` against the real recogniser, in the pinned container.

The committed `text-recognition-v1` profile reads through the real decode graph, the grey canvas, and
`gvainference`, and the reads are decoded here rather than by a DL Streamer converter. What each fixture
should read is its own manifest's record: the omz fixture's ground-truth words, and the drawn fixture's
digits, words and recorded misreads for this profile.
"""

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

import json
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import pytest

from media_mcp.contracts.detections import NormalizedBox
from media_mcp.contracts.ocr import RunFrameOcrRequest, RunFrameOcrResult
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.pipelines import gst_ocr
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.pipelines.gst_ocr import GstFrameRecogniser
from media_mcp.pipelines.models import (
    InstalledProfiles,
    ModelProfileResolver,
    operator_model_proc_path,
    operator_profile_id,
    profiles_directory,
)
from media_mcp.pipelines.ocr import canvas_size, mosaic_size, pack_canvases, pixel_box
from media_mcp.pipelines.run_frame_ocr import (
    FrameOcrDependencies,
    RunFrameOcrService,
    SourceAccess,
)
from media_mcp.sources.workspace import WorkspaceSourceResolver

MEDIA = Path(__file__).parents[1] / "media"
TEXT_FIXTURE = MEDIA / "h264-omz-text-1f.mp4"
DRAWN_FIXTURE = MEDIA / "h264-drawn-digits-2f.mp4"
BFRAME_FIXTURE = MEDIA / "h264-bframes-4s.mp4"
PROFILE_ID = "text-recognition-v1"
PROFILE_VERSION = 1
MODEL_MANIFEST = profiles_directory() / f"{PROFILE_ID}.json"
MODEL_CACHE = Path("/models")
#: Where two of the omz fixture's words sit, in its 984 x 704 pixels, as left, top, width, height.
OMZ_WORD_BOXES = {"pytorch": (489, 26, 244, 68), "openvino": (152, 359, 449, 111)}


def _manifest(fixture: Path) -> dict:
    return json.loads(fixture.with_suffix(".json").read_text(encoding="utf-8"))


def _drawn() -> dict:
    """The drawn fixture's record, checked to be this profile's, so no assertion measures another's."""
    manifest = _manifest(DRAWN_FIXTURE)
    expected = manifest["expected_inference"]
    assert (expected["profile_id"], expected["profile_version"]) == (PROFILE_ID, PROFILE_VERSION)
    return manifest


def _box(pixels: tuple[int, int, int, int] | list[int], width: int, height: int) -> dict:
    """A pixel box, left, top, right and bottom, as fractions of a `width` x `height` frame."""
    left, top, right, bottom = pixels
    return {"x_min": left / width, "y_min": top / height, "x_max": right / width, "y_max": bottom / height}


def _provision(tmp_path: Path, fixture: Path):
    workspace_root = tmp_path / "workspace"
    (workspace_root / "inputs").mkdir(parents=True)
    source = workspace_root / "inputs" / fixture.name
    copyfile(fixture, source)
    assert sha256(source.read_bytes()).hexdigest() == _manifest(fixture)["sha256"]
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"), workspace_root
    )
    return context, sha256(source.read_bytes()).hexdigest()


def _service(context, lifecycle: list[str], profiles=None) -> RunFrameOcrService:
    return RunFrameOcrService(
        execution_context=context,
        source=SourceAccess(resolver=WorkspaceSourceResolver(), discoverer=GstPbutilsMediaDiscoverer()),
        frame_ocr=FrameOcrDependencies(
            profiles=profiles
            or {
                (PROFILE_ID, PROFILE_VERSION): ModelProfileResolver(
                    manifest_path=MODEL_MANIFEST, cache_root=MODEL_CACHE
                )
            },
            recogniser=GstFrameRecogniser(lifecycle.append),
        ),
        idempotency_repository=InMemoryIdempotencyRepository(),
        capacity=MediaOperationCapacity(1),
    )


def _request(context, digest: str, fixture: Path, mode: str, instants: list[dict]) -> RunFrameOcrRequest:
    return RunFrameOcrRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": f"{fixture.stem}-{mode}",
            "source": {"uri": f"workspace://inputs/{fixture.name}", "expected_sha256": digest},
            "options": {
                "recognition_profile_id": PROFILE_ID,
                "recognition_profile_version": PROFILE_VERSION,
                "mode": mode,
                "instants": instants,
            },
            "execution": {"timeout_seconds": 120},
        }
    )


def _assert_torn_down(result: RunFrameOcrResult, lifecycle: list[str]) -> None:
    """Both graphs ran a full cycle and the recogniser's end of stream is the one reported."""
    assert result.metrics.bus_outcome == "eos"
    assert result.metrics.pipeline_final_state == "NULL"
    assert lifecycle == ["PLAYING", "NULL", "PLAYING", "NULL"]


def _texts(result: RunFrameOcrResult) -> list[list[tuple[str, str, str | None]]]:
    assert result.data is not None
    return [
        [(region.region_id, region.status, region.text) for region in instant.regions]
        for instant in result.data.instants
    ]


@pytest.mark.integration
@pytest.mark.anyio
async def test_text_mode_reads_the_fixtures_recorded_words(tmp_path) -> None:
    context, digest = _provision(tmp_path, TEXT_FIXTURE)
    manifest = _manifest(TEXT_FIXTURE)
    width, height = manifest["video"]["width"], manifest["video"]["height"]
    # The words themselves: one the manifest requires, and the true spelling of its recorded misread.
    truth = {"openvino": "OpenVINO", "pytorch": "PyTorch"}
    assert truth["openvino"] in manifest["expected_inference"]["required_text"]
    assert truth["pytorch"] in manifest["expected_inference"]["known_misreads"]
    regions = [
        {"region_id": name, "box": _box((x, y, x + w, y + h), width, height)}
        for name, (x, y, w, h) in OMZ_WORD_BOXES.items()
    ]
    lifecycle: list[str] = []

    result = await _service(context, lifecycle).read(
        _request(context, digest, TEXT_FIXTURE, "text", [{"requested_pts_ns": 0, "regions": regions}])
    )

    assert result.status == "ok", result.error
    assert result.data is not None
    assert _texts(result) == [[(name, "read", truth[name]) for name in OMZ_WORD_BOXES]]
    instant = result.data.instants[0]
    assert (instant.requested_pts_ns, instant.source_pts_ns) == (0, manifest["video"]["source_pts_ns"])
    assert (result.data.frame_width, result.data.frame_height) == (width, height)
    for region in instant.regions:
        assert region.confidence == min(region.character_confidences)
        assert region.text is not None
        assert len(region.character_confidences) == len(region.text)
    lineage = result.lineage
    assert lineage is not None
    assert (lineage.profile_id, lineage.profile_version) == (PROFILE_ID, PROFILE_VERSION)
    assert (lineage.alphabet_size, lineage.input_width, lineage.input_height) == (6624, 192, 48)
    assert (lineage.decoder, lineage.canvas_fill, lineage.device) == ("ctc-greedy-v1", 128, "CPU")
    assert result.pipeline is not None and result.pipeline.gstreamer == "1.28.2"
    assert result.metrics.recognised_region_count == 2
    _assert_torn_down(result, lifecycle)


@pytest.mark.integration
@pytest.mark.anyio
async def test_a_drawn_single_digit_is_read_in_digits_mode(tmp_path) -> None:
    context, digest = _provision(tmp_path, DRAWN_FIXTURE)
    manifest = _drawn()
    width, height = manifest["video"]["width"], manifest["video"]["height"]
    drawn = manifest["drawn"]
    regions = [
        {"region_id": f"cell{index}", "box": _box(box, width, height)} for index, box in enumerate(drawn["cell_boxes"])
    ] + [{"region_id": "pair", "box": _box(drawn["pair_box"], width, height)}]
    frames = drawn["frames"]
    # The second request falls between the frames, so the later frame must answer it.
    requested = [0, (frames[0]["source_pts_ns"] + frames[1]["source_pts_ns"]) // 2]
    lifecycle: list[str] = []

    result = await _service(context, lifecycle).read(
        _request(
            context,
            digest,
            DRAWN_FIXTURE,
            "digits",
            [{"requested_pts_ns": at, "regions": regions} for at in requested],
        )
    )

    assert result.status == "ok", result.error
    assert result.data is not None
    assert [(instant.requested_pts_ns, instant.source_pts_ns) for instant in result.data.instants] == [
        (requested[0], frames[0]["source_pts_ns"]),
        (requested[1], frames[1]["source_pts_ns"]),
    ]
    for instant, frame in zip(result.data.instants, frames, strict=True):
        cells = dict(zip(frame["cells"], instant.regions[:10], strict=True))
        # Recorded in the manifest: the recogniser reads a lone 0 as the letter o, which digits mode
        # refuses rather than reporting a digit it did not read.
        assert (cells["0"].status, cells["0"].text) == ("not_digits", None)
        for digit, region in cells.items():
            if digit != "0":
                assert (region.status, region.text) == ("read", digit), region
                assert region.confidence is not None and region.confidence >= 0.99
        assert (instant.regions[10].status, instant.regions[10].text) == ("read", frame["pair"])
    _assert_torn_down(result, lifecycle)


@pytest.mark.integration
@pytest.mark.anyio
async def test_text_mode_reads_the_drawn_words_and_digits_mode_refuses_a_trailing_space(tmp_path) -> None:
    context, digest = _provision(tmp_path, DRAWN_FIXTURE)
    manifest = _drawn()
    width, height = manifest["video"]["width"], manifest["video"]["height"]
    drawn = manifest["drawn"]
    regions = [
        {"region_id": "word", "box": _box(drawn["word_box"], width, height)},
        {"region_id": "loose", "box": _box(drawn["loose_pair_box"], width, height)},
    ]
    instants = [{"requested_pts_ns": frame["source_pts_ns"], "regions": regions} for frame in drawn["frames"]]
    lifecycle: list[str] = []
    service = _service(context, lifecycle)

    text = await service.read(_request(context, digest, DRAWN_FIXTURE, "text", instants))
    digits = await service.read(_request(context, digest, DRAWN_FIXTURE, "digits", instants))

    assert text.status == "ok" and digits.status == "ok", (text.error, digits.error)
    frames = drawn["frames"]
    assert [row[0] for row in _texts(text)] == [("word", "read", frame["word"]) for frame in frames]
    # The loose box holds the pair with blank paper beside it, which the recogniser reads as a space.
    assert [row[1] for row in _texts(text)] == [("loose", "read", f"{frame['pair']} ") for frame in frames]
    assert [row[1] for row in _texts(digits)] == [("loose", "not_digits", None) for _ in frames]
    assert lifecycle == ["PLAYING", "NULL", "PLAYING", "NULL"] * 2


@pytest.mark.integration
@pytest.mark.anyio
async def test_an_instant_in_a_b_frame_encode_is_answered_by_its_own_frame(tmp_path) -> None:
    """A key-unit seek to an instant would land one composition offset late and drop the frame there.

    The fixture's manifest records both: the frames at 3.000 s and 3.033 s, and the PTS a key-unit seek
    to 3 s decodes first. Both instants are past the seek lead, so the decode graph does seek.
    """
    context, digest = _provision(tmp_path, BFRAME_FIXTURE)
    timing = _manifest(BFRAME_FIXTURE)["timing"]
    frames = sorted(int(pts) for pts in timing["frame_pts_ns"])
    requested = [frames[0], frames[0] + 10_000_000]
    assert timing["key_unit_seek_to_3s_first_pts_ns"] > frames[-1], "the fixture no longer shows the hazard"
    whole = {"region_id": "whole", "box": {"x_min": 0.0, "y_min": 0.0, "x_max": 1.0, "y_max": 1.0}}
    lifecycle: list[str] = []

    result = await _service(context, lifecycle).read(
        _request(
            context,
            digest,
            BFRAME_FIXTURE,
            "text",
            [{"requested_pts_ns": at, "regions": [whole]} for at in requested],
        )
    )

    assert result.status == "ok", result.error
    assert result.data is not None
    assert [(instant.requested_pts_ns, instant.source_pts_ns) for instant in result.data.instants] == list(
        zip(requested, frames, strict=True)
    )
    _assert_torn_down(result, lifecycle)


@pytest.mark.integration
@pytest.mark.anyio
async def test_a_one_pixel_tall_strip_is_refused_before_any_pipeline_and_one_wider_is_read(tmp_path) -> None:
    """The recogniser attaches no tensor to a 4x1 canvas, so a region giving one is refused up front.

    One pixel taller in canvas terms, a 5x1 region's 8x2 canvas, is read beside a normal region: the
    refusal is the element's own limit, not a margin chosen here.
    """
    context, digest = _provision(tmp_path, DRAWN_FIXTURE)
    manifest = _drawn()
    width, height = manifest["video"]["width"], manifest["video"]["height"]
    seven = {"region_id": "seven", "box": _box(manifest["drawn"]["cell_boxes"][7], width, height)}

    def strip(strip_width: int) -> dict:
        return {"region_id": "strip", "box": _box((100, 300, 100 + strip_width, 301), width, height)}

    lifecycle: list[str] = []
    service = _service(context, lifecycle)

    refused = await service.read(
        _request(context, digest, DRAWN_FIXTURE, "digits", [{"requested_pts_ns": 0, "regions": [seven, strip(4)]}])
    )
    assert refused.status == "error" and refused.error is not None
    assert (refused.error.code, refused.error.category) == ("UNSUPPORTED_MEDIA", "media")
    assert lifecycle == [] and refused.metrics.pipeline_final_state is None

    read = await service.read(
        RunFrameOcrRequest.model_validate(
            _request(
                context, digest, DRAWN_FIXTURE, "digits", [{"requested_pts_ns": 0, "regions": [seven, strip(5)]}]
            ).model_dump()
            | {"idempotency_key": "wider-strip"}
        )
    )
    assert read.status == "ok", read.error
    assert read.data is not None
    assert (read.data.instants[0].regions[0].status, read.data.instants[0].regions[0].text) == ("read", "7")
    assert read.data.instants[0].regions[1].status in {"read", "no_text", "not_digits"}
    _assert_torn_down(read, lifecycle)


@pytest.mark.integration
@pytest.mark.anyio
async def test_canvases_spread_over_several_synthetic_frames_each_come_back_to_their_region(tmp_path) -> None:
    """More canvases than one synthetic frame holds, so the side table maps slots across frames."""
    context, digest = _provision(tmp_path, DRAWN_FIXTURE)
    manifest = _drawn()
    width, height = manifest["video"]["width"], manifest["video"]["height"]
    cells = manifest["drawn"]["cell_boxes"]
    regions = [{"region_id": f"r{slot:02d}", "box": _box(cells[slot % 10], width, height)} for slot in range(64)]
    instants = [
        {"requested_pts_ns": frame["source_pts_ns"], "regions": regions} for frame in manifest["drawn"]["frames"]
    ]
    sizes = _canvas_sizes(instants, width, height)
    assert len(pack_canvases(sizes, *mosaic_size(sizes))) > 1, "the regions no longer need two frames"
    lifecycle: list[str] = []

    result = await _service(context, lifecycle).read(_request(context, digest, DRAWN_FIXTURE, "digits", instants))

    assert result.status == "ok", result.error
    assert result.data is not None and result.metrics.recognised_region_count == 128
    for instant, frame in zip(result.data.instants, manifest["drawn"]["frames"], strict=True):
        for slot, region in enumerate(instant.regions):
            digit = frame["cells"][slot % 10]
            expected = ("not_digits", None) if digit == "0" else ("read", digit)
            assert (region.region_id, region.status, region.text) == (f"r{slot:02d}", *expected)
    _assert_torn_down(result, lifecycle)


@pytest.mark.integration
@pytest.mark.anyio
async def test_identical_reads_report_the_same_decoded_frame_count(tmp_path) -> None:
    """Frames the decoder reads ahead after the last instant are not counted, so the metric is stable."""
    context, digest = _provision(tmp_path, BFRAME_FIXTURE)
    whole = {"region_id": "whole", "box": {"x_min": 0.0, "y_min": 0.0, "x_max": 1.0, "y_max": 1.0}}
    instants = [{"requested_pts_ns": at, "regions": [whole]} for at in (1_000_000_000, 3_000_000_000)]
    service = _service(context, [])
    counts = []
    for attempt in range(3):
        request = _request(context, digest, BFRAME_FIXTURE, "text", instants)
        result = await service.read(
            RunFrameOcrRequest.model_validate(request.model_dump() | {"idempotency_key": f"same-{attempt}"})
        )
        assert result.status == "ok", result.error
        counts.append(result.metrics.decoded_frame_count)

    assert len(set(counts)) == 1 and counts[0] > 0, counts


def _canvas_sizes(instants: list[dict], width: int, height: int):
    """The recogniser canvas each region needs, in request order."""
    sizes = []
    for instant in instants:
        for region in instant["regions"]:
            box = pixel_box(NormalizedBox.model_validate(region["box"]), width, height)
            assert box is not None, "the region holds no whole pixel"
            sizes.append(canvas_size(box.width, box.height, 192, 48))
    return sizes


def _gstgva_metadata_path():
    """The reference: the region metadata written by `gstgva.VideoFrame.add_region`, read by `regions()`.

    It is the path the adapter took before it wrote and read the metadata itself, kept here so the
    adapter's own path is held to the wrapper's results rather than to numbers recorded on one host.
    """
    # Imported here: gi and gstgva are importable only in the pinned image, and this module is collected anywhere.
    # pylint: disable=import-outside-toplevel
    import gi

    gi.require_version("GstVideo", "1.0")
    import gstgva
    from gi.repository import GstVideo

    def add_regions(_gst, buffer, placements, frame_width: int, frame_height: int) -> None:
        info = GstVideo.VideoInfo.new()
        info.set_format(GstVideo.VideoFormat.BGR, frame_width, frame_height)
        frame = gstgva.VideoFrame(buffer, video_info=info)
        for placement in placements:
            frame.add_region(placement.x, placement.y, placement.width, placement.height, label=str(placement.slot))

    def region_outputs(buffer) -> list:
        outputs = []
        for region in gstgva.VideoFrame(buffer).regions():
            (tensor,) = [tensor for tensor in region.tensors() if not tensor.is_detection()]
            outputs.append((region.label(), tensor.data(), list(tensor.dims())))
        return outputs

    return add_regions, region_outputs


def _raw(outputs: list) -> list[tuple[str, list[int], bytes]]:
    """Each region's label, dims and output tensor bytes, by label: a bit-for-bit comparable form."""
    return sorted((label, list(dims), values.tobytes()) for label, values, dims in outputs)


@pytest.mark.integration
@pytest.mark.anyio
async def test_the_adapters_own_metadata_path_reads_exactly_what_gstgva_reads(tmp_path, monkeypatch) -> None:
    """Every read, confidence and character confidence is bit-identical to the gstgva reference path.

    Two claims. On each recognised buffer, the adapter's own read returns the same tensor bytes as
    gstgva's `regions()` reading that same buffer. And a whole call through gstgva's `add_region` and
    `regions()` returns the same result as one through the adapter's path, so the regions it marks
    are read exactly as the wrapper's were. 128 regions span several synthetic frames and two instants.
    """
    context, digest = _provision(tmp_path, DRAWN_FIXTURE)
    manifest = _drawn()
    width, height = manifest["video"]["width"], manifest["video"]["height"]
    cells = manifest["drawn"]["cell_boxes"]
    regions = [{"region_id": f"r{slot:02d}", "box": _box(cells[slot % 10], width, height)} for slot in range(64)]
    instants = [
        {"requested_pts_ns": frame["source_pts_ns"], "regions": regions} for frame in manifest["drawn"]["frames"]
    ]
    sizes = _canvas_sizes(instants, width, height)
    assert len(pack_canvases(sizes, *mosaic_size(sizes))) > 1, "the regions no longer need two frames"
    add_regions, region_outputs = _gstgva_metadata_path()
    service = _service(context, [])
    own_read = gst_ocr._region_outputs
    mismatched: list[int] = []

    def compared(buffer) -> list:
        outputs = own_read(buffer)
        if _raw(outputs) != _raw(region_outputs(buffer)):
            mismatched.append(int(buffer.pts))
        return outputs

    monkeypatch.setattr(gst_ocr, "_region_outputs", compared)
    own = await service.read(_request(context, digest, DRAWN_FIXTURE, "text", instants))
    monkeypatch.setattr(gst_ocr, "_add_regions", add_regions)
    monkeypatch.setattr(gst_ocr, "_region_outputs", region_outputs)
    reference = await service.read(
        RunFrameOcrRequest.model_validate(
            _request(context, digest, DRAWN_FIXTURE, "text", instants).model_dump() | {"idempotency_key": "gstgva"}
        )
    )

    assert own.status == "ok" and reference.status == "ok", (own.error, reference.error)
    assert own.data is not None and reference.data is not None
    assert mismatched == []
    assert own.metrics.recognised_region_count == reference.metrics.recognised_region_count == 128
    # Pydantic compares the floats exactly, so this is the bit-for-bit claim for every value returned.
    assert own.data.model_dump() == reference.data.model_dump()
    assert {region.status for instant in own.data.instants for region in instant.regions} >= {"read"}


@pytest.mark.integration
@pytest.mark.anyio
async def test_an_operator_profile_over_the_committed_bytes_reads_as_the_committed_one_does(
    tmp_path,
) -> None:
    """A deployment's own recogniser reaches the real one through the operator tier.

    The operator document is the committed recogniser's, re-identified as an operator one with its
    model-proc stored under its own digest, so the expected words are the ones the committed profile
    reads. What this proves is the path, discovery from an operator root to a real recognition run.
    """
    document = json.loads(MODEL_MANIFEST.read_text(encoding="utf-8"))
    model_proc = (profiles_directory() / document["model_proc"]["path"]).read_bytes()
    digest_hex = sha256(model_proc).hexdigest()
    operator_root = tmp_path / "operator"
    stored = operator_root / operator_model_proc_path(digest_hex)
    stored.parent.mkdir(parents=True)
    stored.write_bytes(model_proc)
    document["model_proc"] = {"path": operator_model_proc_path(digest_hex), "sha256": digest_hex}
    document["pin"] = "operator_supplied"
    document["profile_id"] = operator_profile_id("ocr-copy", document)
    (operator_root / f"{document['profile_id']}.json").write_text(json.dumps(document), encoding="utf-8")
    key = (document["profile_id"], document["profile_version"])
    resolvers = InstalledProfiles.discover(MODEL_CACHE, operator_root=operator_root).resolvers_for_role(
        "text_recognition"
    )
    assert key in resolvers, sorted(resolvers)

    context, fixture_digest = _provision(tmp_path, TEXT_FIXTURE)
    manifest = _manifest(TEXT_FIXTURE)
    width, height = manifest["video"]["width"], manifest["video"]["height"]
    regions = [
        {"region_id": name, "box": _box((x, y, x + w, y + h), width, height)}
        for name, (x, y, w, h) in OMZ_WORD_BOXES.items()
    ]
    request = _request(context, fixture_digest, TEXT_FIXTURE, "text", [{"requested_pts_ns": 0, "regions": regions}])
    request = request.model_copy(
        update={
            "options": request.options.model_copy(
                update={"recognition_profile_id": key[0], "recognition_profile_version": key[1]}
            )
        }
    )
    lifecycle: list[str] = []

    result = await _service(context, lifecycle, profiles={key: resolvers[key]}).read(request)

    assert result.status == "ok", result.error
    assert _texts(result) == [[("pytorch", "read", "PyTorch"), ("openvino", "read", "OpenVINO")]]
    assert result.lineage is not None
    assert (result.lineage.profile_id, result.lineage.profile_version) == key
    assert result.lineage.alphabet_size == 6624
    _assert_torn_down(result, lifecycle)
