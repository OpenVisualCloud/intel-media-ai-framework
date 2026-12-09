# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import gc
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import pytest
from mcp import Client

from media_mcp.artifacts.workspace import WorkspaceArtifactStore
from media_mcp.contracts.frames import SampleFramesResult
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.mcp.server import PROTOCOL_VERSION, MediaAdapters, create_server
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.pipelines.gst_frames import GstFrameSampler
from media_mcp.sources.workspace import WorkspaceSourceResolver

MEDIA_ROOT = Path(__file__).parents[1] / "media"
FIXTURE = MEDIA_ROOT / "h264-aac-2s.mp4"
VFR_FIXTURE = MEDIA_ROOT / "h264-vfr-2s.mp4"
ANAMORPHIC_FIXTURE = MEDIA_ROOT / "h264-anamorphic-1s.mp4"
AUDIO_ONLY_FIXTURE = MEDIA_ROOT / "aac-audio-only-2s.mp4"


async def _sample_fixture(
    tmp_path,
    fixture: Path,
    *,
    key: str,
    options: dict[str, object],
    source_bytes: bytes | None = None,
    observer: Callable[[str], None] | None = None,
) -> tuple[SampleFramesResult, Path]:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / fixture.name
    if source_bytes is None:
        copyfile(fixture, source_path)
    else:
        source_path.write_bytes(source_bytes)
    digest = sha256(source_path.read_bytes()).hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        media_discoverer=GstPbutilsMediaDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(frame_sampler=GstFrameSampler(observer)),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "sample_frames",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": key,
                "source": {
                    "uri": f"workspace://inputs/{fixture.name}",
                    "expected_sha256": digest,
                },
                "options": options,
                "execution": {"timeout_seconds": 10},
            },
        )

    assert response.structured_content is not None, response.content
    return SampleFramesResult.model_validate(response.structured_content), workspace_root


def _jpeg_dimensions(data: bytes) -> tuple[int, int]:
    assert data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")
    offset = 2
    start_of_frame_markers = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7}
    while offset + 9 <= len(data):
        if data[offset] != 0xFF:
            offset += 1
            continue
        marker = data[offset + 1]
        if marker in start_of_frame_markers:
            height = int.from_bytes(data[offset + 5 : offset + 7])
            width = int.from_bytes(data[offset + 7 : offset + 9])
            return width, height
        if marker in {0xD8, 0xD9}:
            offset += 2
            continue
        segment_length = int.from_bytes(data[offset + 2 : offset + 4])
        offset += 2 + segment_length
    raise AssertionError("JPEG dimensions were not found")


def _alignment(caps) -> str | None:
    if caps is None or caps.get_size() == 0:
        return None
    return caps.get_structure(0).get_string("alignment")


def _keyframe_alignment_at_the_parser() -> tuple[str | None, str | None]:
    """What the running keyframe graph *pins* downstream of its parser, and what it negotiated.

    Both, because the negotiated value alone cannot tell a pinned alignment from an inherited one:
    measured in the pinned image, `h264parse ! decodebin3` with nothing pinned also negotiated
    `alignment=(string)au`, and the same parser will negotiate `alignment=nal` when whatever is
    downstream asks for it. Under NAL alignment each buffer is one NAL rather than one access unit,
    so several buffers carry one frame's timestamp and the access-point flag stops identifying a
    frame — which is why the bitstream-IRAP guarantee is conditioned on access-unit alignment and
    the graph pins it.

    The lifecycle observer is handed a state name rather than the pipeline, so `gc` is the available
    handle — the same route `tests/fault/test_sample_frames_cleanup.py` takes to reach a running
    pipeline. Filtering on the running state picks out the one this operation owns.
    """
    # Imported here: gi is importable only in the pinned image, and this module is collected anywhere.
    # pylint: disable=import-outside-toplevel
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    gc.collect()
    running = [
        pipeline
        for pipeline in gc.get_objects()
        if isinstance(pipeline, Gst.Pipeline) and pipeline.current_state == Gst.State.PLAYING
    ]
    assert len(running) == 1
    pinned = running[0].get_by_name("parser_caps")
    parser = running[0].get_by_name("parser")
    assert parser is not None
    return (
        None if pinned is None else _alignment(pinned.get_property("caps")),
        _alignment(parser.get_static_pad("src").get_current_caps()),
    )


@pytest.mark.integration
@pytest.mark.anyio
async def test_sample_frames_returns_expected_source_times(tmp_path) -> None:
    result, _ = await _sample_fixture(
        tmp_path,
        FIXTURE,
        key="sample-frames-source-times",
        options={
            "source_range": {"start_ns": 0, "end_ns": 2_000_000_000},
            "interval_ns": 500_000_000,
            "max_frames": 4,
        },
    )

    assert result.status == "ok"
    assert result.data is not None
    assert result.data.requested_source_range.start_ns == 0
    assert result.data.requested_source_range.end_ns == 2_000_000_000
    assert [frame.target_pts_ns for frame in result.data.frames] == [
        0,
        500_000_000,
        1_000_000_000,
        1_500_000_000,
    ]
    assert [frame.source_pts_ns for frame in result.data.frames] == [
        0,
        500_000_000,
        1_000_000_000,
        1_500_000_000,
    ]
    assert all(
        frame.target_pts_ns is not None and frame.target_pts_ns <= frame.source_pts_ns < 2_000_000_000
        for frame in result.data.frames
    )
    assert result.metrics.bus_outcome == "eos"
    assert result.metrics.pipeline_final_state == "NULL"


@pytest.mark.integration
@pytest.mark.anyio
async def test_sample_frames_uses_pts_for_variable_frame_rate(tmp_path) -> None:
    result, _ = await _sample_fixture(
        tmp_path,
        VFR_FIXTURE,
        key="sample-frames-vfr",
        options={
            "source_range": {
                "start_ns": 1_010_000_000,
                "end_ns": 1_410_000_000,
            },
            "interval_ns": 100_000_000,
            "max_frames": 4,
        },
    )

    assert result.status == "ok"
    assert result.data is not None
    assert [frame.target_pts_ns for frame in result.data.frames] == [
        1_010_000_000,
        1_110_000_000,
        1_210_000_000,
        1_310_000_000,
    ]
    assert [frame.source_pts_ns for frame in result.data.frames] == [
        1_066_666_666,
        1_133_333_333,
        1_266_666_666,
        1_333_333_333,
    ]


@pytest.mark.integration
@pytest.mark.anyio
async def test_sample_frames_preserves_anamorphic_display_aspect(tmp_path) -> None:
    result, workspace_root = await _sample_fixture(
        tmp_path,
        ANAMORPHIC_FIXTURE,
        key="sample-frames-anamorphic",
        options={
            "source_range": {"start_ns": 0, "end_ns": 1_000_000_000},
            "interval_ns": 1_000_000_000,
            "max_frames": 1,
        },
    )

    assert result.status == "ok"
    assert result.data is not None
    assert len(result.data.frames) == 1
    frame = result.data.frames[0]
    artifact_path = workspace_root / "artifacts" / frame.artifact.uri.removeprefix("workspace://artifacts/")
    assert (frame.width, frame.height) == (720, 540)
    assert _jpeg_dimensions(artifact_path.read_bytes()) == (720, 540)


@pytest.mark.integration
@pytest.mark.anyio
async def test_sampled_frames_have_checksums_and_source_evidence(tmp_path) -> None:
    result, workspace_root = await _sample_fixture(
        tmp_path,
        FIXTURE,
        key="sample-frames-evidence",
        options={
            "source_range": {"start_ns": 0, "end_ns": 2_000_000_000},
            "interval_ns": 750_000_000,
            "max_frames": 3,
        },
    )

    assert result.status == "ok"
    assert result.data is not None
    assert result.source is not None
    assert result.execution.tool_contract == "sample_frames@0.1.0"
    assert result.pipeline is not None
    assert result.pipeline.gstreamer == "1.28.2"
    # Interval mode's graph is untouched by the second selection mode. `h264parse` is absent here
    # and present in keyframe mode's lineage, because the result names the graph that actually ran —
    # and because putting the parser in this graph turns a truncated source's stable MEDIA_CORRUPT
    # into a retryable deadline for a caller who asked for nothing new.
    assert result.pipeline.elements == [
        "filesrc",
        "qtdemux",
        "decodebin3",
        "videoconvert",
        "videoscale",
        "capsfilter",
        "videoconvert",
        "capsfilter",
        "appsink",
    ]
    assert result.data.mode == "interval"
    assert result.data.interval_ns == 750_000_000
    assert result.data.truncated is False
    # Interval selection never read the access-point flag, and says so with a null rather than a
    # false a caller would read as "this frame is not seekable".
    assert all(frame.is_access_point is None for frame in result.data.frames)
    assert all(frame.target_pts_ns is not None for frame in result.data.frames)
    assert result.metrics.selected_frame_count == len(result.data.frames) == 3
    assert result.artifacts == [frame.artifact for frame in result.data.frames]
    for frame in result.data.frames:
        artifact = frame.artifact
        artifact_path = workspace_root / "artifacts" / artifact.uri.removeprefix("workspace://artifacts/")
        artifact_bytes = artifact_path.read_bytes()
        assert artifact.media_type == "image/jpeg"
        assert artifact.size_bytes == len(artifact_bytes) <= 2 * 1024 * 1024
        assert artifact.sha256 == f"sha256:{sha256(artifact_bytes).hexdigest()}"
        assert artifact.source_range.start_ns == frame.source_pts_ns
        assert artifact.source_range.end_ns == (frame.source_pts_ns + frame.source_duration_ns)
        assert frame.evidence.source_id == result.source.source_id
        assert frame.evidence.artifact_id == artifact.artifact_id == frame.frame_id
        assert frame.evidence.source_pts_ns == frame.source_pts_ns
        assert _jpeg_dimensions(artifact_bytes) == (frame.width, frame.height)
        assert frame.width <= 1280 and frame.height <= 720


@pytest.mark.security
@pytest.mark.integration
@pytest.mark.anyio
@pytest.mark.parametrize("max_frames", [1, 2, 7, 32])
async def test_sample_frames_never_exceeds_maximum(tmp_path, max_frames) -> None:
    result, _ = await _sample_fixture(
        tmp_path,
        FIXTURE,
        key=f"sample-frames-maximum-{max_frames}",
        options={
            "source_range": {"start_ns": 0, "end_ns": 2_000_000_000},
            "interval_ns": 1,
            "max_frames": max_frames,
        },
    )

    assert result.status == "ok"
    assert result.data is not None
    assert 1 <= len(result.data.frames) <= max_frames
    assert result.metrics.selected_frame_count == len(result.data.frames)


@pytest.mark.integration
@pytest.mark.anyio
async def test_sample_frames_publishes_one_artifact_per_duplicate_target(tmp_path) -> None:
    """Several targets resolving to one decoded frame still publish one artifact each.

    `docs/using/contract-semantics.md` settles this: duplicates are permitted, every satisfied target
    gets its own record, and the artifact identity hashes the target PTS alongside the actual one,
    so the duplicated records stay distinct and individually addressable. An interval of one
    nanosecond is far shorter than a decoded frame, so most targets share a decoded frame — and a
    count of satisfied targets is therefore not a count of decoded frames.
    """

    result, workspace_root = await _sample_fixture(
        tmp_path,
        FIXTURE,
        key="sample-frames-duplicate-targets",
        options={
            "source_range": {"start_ns": 0, "end_ns": 2_000_000_000},
            "interval_ns": 1,
            "max_frames": 32,
        },
    )

    assert result.status == "ok"
    assert result.data is not None
    frames = result.data.frames
    assert [frame.target_pts_ns for frame in frames] == list(range(32))
    # Two seconds of one-nanosecond targets against a ceiling of 32: interval mode's own arithmetic
    # already knows the list is a prefix, without the run reporting anything.
    assert result.data.truncated is True
    assert len({frame.frame_id for frame in frames}) == 32
    assert len({frame.artifact.artifact_id for frame in frames}) == 32
    assert len({frame.artifact.uri for frame in frames}) == 32
    assert result.artifacts == [frame.artifact for frame in frames]
    assert result.metrics.selected_frame_count == 32

    # Duplicates are real: targets sharing a decoded frame publish identical bytes under
    # distinct ids, and never more distinct payloads than decoded frames they came from.
    decoded_times = {frame.source_pts_ns for frame in frames}
    assert 1 < len(decoded_times) < 32
    assert len({frame.artifact.sha256 for frame in frames}) == len(decoded_times)
    for decoded_time in decoded_times:
        sharing = [frame for frame in frames if frame.source_pts_ns == decoded_time]
        assert len({frame.artifact.sha256 for frame in sharing}) == 1
    assert result.metrics.decoded_frame_count >= len(decoded_times)

    artifact_root = workspace_root / "artifacts"
    written = sorted(artifact_root.rglob("*.jpg"))
    assert len(written) == 32
    assert len({path.read_bytes() for path in written}) == len(decoded_times)
    assert not list(artifact_root.rglob("*.partial"))


@pytest.mark.integration
@pytest.mark.anyio
async def test_keyframe_mode_returns_an_image_at_every_access_point(tmp_path) -> None:
    """One image per codec access point in the range, and nothing else.

    The fixture is encoded with `gop-size=30` at 30 frames a second, so its 60 frames hold exactly
    two access points, at 0 and at one second. Sixty frames decode and two are kept — which is the
    point of the mode: it selects on a property of the encode rather than on instants a caller named,
    so `target_pts_ns` is null and `is_access_point` is the fact being asserted.
    """
    result, workspace_root = await _sample_fixture(
        tmp_path,
        FIXTURE,
        key="keyframe-mode-access-points",
        options={
            "source_range": {"start_ns": 0, "end_ns": 2_000_000_000},
            "mode": "keyframe",
            "max_frames": 4,
        },
    )

    assert result.status == "ok"
    assert result.data is not None
    assert result.data.mode == "keyframe"
    assert result.data.interval_ns is None
    assert result.data.truncated is False
    assert result.data.max_frames == 4
    assert [frame.source_pts_ns for frame in result.data.frames] == [0, 1_000_000_000]
    assert [frame.target_pts_ns for frame in result.data.frames] == [None, None]
    assert [frame.is_access_point for frame in result.data.frames] == [True, True]
    assert result.data.actual_source_range.start_ns == 0
    assert result.metrics.selected_frame_count == 2
    # The whole range still decodes: the ceiling bounds the reply, not the work.
    assert result.metrics.decoded_frame_count == 60
    assert result.metrics.bus_outcome == "eos"
    assert result.metrics.pipeline_final_state == "NULL"
    assert result.pipeline is not None
    # The pinned parser is the element that supplied the access-point flag, so it is named here and
    # nowhere else: the reported lineage is the graph that ran, not a superset covering both modes.
    # The `capsfilter` behind it pins the alignment that flag is read under — see
    # `test_keyframe_mode_pins_the_alignment_it_reads_the_flag_under`.
    assert result.pipeline.elements == [
        "filesrc",
        "qtdemux",
        "h264parse",
        "capsfilter",
        "decodebin3",
        "videoconvert",
        "videoscale",
        "capsfilter",
        "videoconvert",
        "capsfilter",
        "appsink",
    ]
    assert result.artifacts == [frame.artifact for frame in result.data.frames]

    # Two access points are two distinct images, not one artifact reported twice.
    for frame in result.data.frames:
        artifact_path = workspace_root / "artifacts" / frame.artifact.uri.removeprefix("workspace://artifacts/")
        artifact_bytes = artifact_path.read_bytes()
        assert frame.artifact.sha256 == f"sha256:{sha256(artifact_bytes).hexdigest()}"
        assert frame.artifact.source_range.start_ns == frame.source_pts_ns
        assert frame.evidence.source_pts_ns == frame.source_pts_ns
        assert _jpeg_dimensions(artifact_bytes) == (frame.width, frame.height) == (320, 240)
    assert len({frame.artifact.sha256 for frame in result.data.frames}) == 2
    assert len(list((workspace_root / "artifacts").rglob("*.jpg"))) == 2
    assert not list((workspace_root / "artifacts").rglob("*.partial"))


@pytest.mark.integration
@pytest.mark.anyio
async def test_keyframe_mode_pins_the_alignment_it_reads_the_flag_under(tmp_path) -> None:
    """The alignment the flag is read under is pinned by this graph, not inherited from a decoder.

    `h264parse` links into `decodebin3`, so without a capsfilter the alignment is whatever the
    auto-plugged decoder negotiates — and one buffer being one access unit is the premise of the
    whole timestamp join, not a detail. So the graph states it, and this reads both the imposed and
    the negotiated value off the running pipeline rather than trusting the element list.
    """
    observed: list[tuple[str | None, str | None]] = []

    def observe(state: str) -> None:
        if state == "PLAYING":
            observed.append(_keyframe_alignment_at_the_parser())

    result, _ = await _sample_fixture(
        tmp_path,
        FIXTURE,
        key="keyframe-mode-alignment",
        options={
            "source_range": {"start_ns": 0, "end_ns": 2_000_000_000},
            "mode": "keyframe",
            "max_frames": 4,
        },
        observer=observe,
    )

    assert result.status == "ok"
    assert result.data is not None
    assert [frame.is_access_point for frame in result.data.frames] == [True, True]
    assert observed == [("au", "au")]


@pytest.mark.integration
@pytest.mark.anyio
@pytest.mark.parametrize(
    ("max_frames", "expected_pts", "expected_truncated"),
    [
        pytest.param(1, [0], True, id="one-short"),
        pytest.param(2, [0, 1_000_000_000], False, id="exactly-enough"),
    ],
)
async def test_keyframe_mode_reports_a_prefix_rather_than_silently_stopping(
    tmp_path, max_frames, expected_pts, expected_truncated
) -> None:
    """A ceiling that cut the list says so, and a ceiling that did not must not claim it did.

    How many access points a range holds is a property of the encode, so a caller cannot compute it
    before the run and a short list is indistinguishable from a complete one without this flag. Both
    halves are asserted together: a `truncated` that were always true would look correct on the first
    case alone.
    """
    result, _ = await _sample_fixture(
        tmp_path,
        FIXTURE,
        key=f"keyframe-mode-prefix-{max_frames}",
        options={
            "source_range": {"start_ns": 0, "end_ns": 2_000_000_000},
            "mode": "keyframe",
            "max_frames": max_frames,
        },
    )

    assert result.status == "ok"
    assert result.data is not None
    assert [frame.source_pts_ns for frame in result.data.frames] == expected_pts
    assert result.data.truncated is expected_truncated
    assert result.metrics.selected_frame_count == len(expected_pts) <= max_frames
    assert result.metrics.bus_outcome == "eos"
    assert result.metrics.pipeline_final_state == "NULL"


@pytest.mark.integration
@pytest.mark.anyio
async def test_keyframe_mode_refuses_a_range_holding_no_access_point(tmp_path) -> None:
    """A range between two access points yields nothing, and that is a named failure.

    Never an empty frame list: the result envelope has no way to say "success, but nothing here",
    so the honest answer is the same code an interval target that was never reached returns.
    """
    lifecycle: list[str] = []
    result, workspace_root = await _sample_fixture(
        tmp_path,
        FIXTURE,
        key="keyframe-mode-no-access-point",
        options={
            "source_range": {"start_ns": 1_100_000_000, "end_ns": 1_500_000_000},
            "mode": "keyframe",
            "max_frames": 4,
        },
        observer=lifecycle.append,
    )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "FRAME_NOT_FOUND"
    assert result.data is None
    assert result.artifacts == []
    assert result.metrics.bus_outcome == "eos"
    assert result.metrics.pipeline_final_state == "NULL"
    assert lifecycle == ["PLAYING", "NULL"]
    artifact_root = workspace_root / "artifacts"
    assert not list(artifact_root.rglob("*.jpg"))
    assert not list(artifact_root.rglob("*.partial"))


@pytest.mark.integration
@pytest.mark.anyio
async def test_sample_frames_rejects_incomplete_target_set(tmp_path) -> None:
    lifecycle: list[str] = []
    result, workspace_root = await _sample_fixture(
        tmp_path,
        FIXTURE,
        key="sample-frames-incomplete-targets",
        options={
            "source_range": {
                "start_ns": 1_500_000_000,
                "end_ns": 2_000_000_000,
            },
            "interval_ns": 490_000_000,
            "max_frames": 2,
        },
        observer=lifecycle.append,
    )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "FRAME_NOT_FOUND"
    assert result.artifacts == []
    assert result.metrics.bus_outcome == "eos"
    assert result.metrics.pipeline_final_state == "NULL"
    assert lifecycle == ["PLAYING", "NULL"]
    artifact_root = workspace_root / "artifacts"
    assert not list(artifact_root.rglob("*.jpg"))
    assert not list(artifact_root.rglob("*.partial"))


@pytest.mark.integration
@pytest.mark.anyio
async def test_sample_frames_fails_cleanly_without_video(tmp_path) -> None:
    lifecycle: list[str] = []
    result, workspace_root = await _sample_fixture(
        tmp_path,
        AUDIO_ONLY_FIXTURE,
        key="sample-frames-no-video",
        options={
            "source_range": {"start_ns": 0, "end_ns": 1_000_000_000},
            "interval_ns": 500_000_000,
            "max_frames": 2,
        },
        observer=lifecycle.append,
    )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "NO_VIDEO_STREAM"
    assert result.artifacts == []
    assert result.pipeline is None
    assert result.metrics.pipeline_final_state is None
    assert not lifecycle
    artifact_root = workspace_root / "artifacts"
    assert not artifact_root.exists() or not any(artifact_root.rglob("*.jpg"))


@pytest.mark.security
@pytest.mark.integration
@pytest.mark.anyio
async def test_sample_frames_returns_stable_corrupt_media_error(tmp_path) -> None:
    lifecycle: list[str] = []
    result, workspace_root = await _sample_fixture(
        tmp_path,
        FIXTURE,
        key="sample-frames-corrupt",
        options={
            "source_range": {"start_ns": 0, "end_ns": 1_000_000_000},
            "interval_ns": 500_000_000,
            "max_frames": 2,
        },
        source_bytes=FIXTURE.read_bytes()[:256],
        observer=lifecycle.append,
    )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "MEDIA_CORRUPT"
    assert result.artifacts == []
    assert result.pipeline is None
    assert result.metrics.pipeline_final_state is None
    assert not lifecycle
    artifact_root = workspace_root / "artifacts"
    assert not artifact_root.exists() or not any(artifact_root.rglob("*.jpg"))
