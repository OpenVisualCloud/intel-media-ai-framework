# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
"""`clip_video` against real media, where the artifact is proved by opening it.

**A muxed file is only produced once something reads it back.** Every assertion about a clip here
goes through `GstPbutilsMediaDiscoverer` — the same prober `probe_video` ships — and requires a
duration, a video stream, and no audio stream. A size or first-bytes check is not an acceptable
substitute: three broken-seek placements were measured that
write a plausible file of about 94 kB with a clean bus, and two of the three keep a valid-looking
`ftyp` header. The keyframe clip this file asserts on is itself 94382 bytes, exactly the size of one
of those broken files, which is what a byte-count gate would have called a pass.
"""

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import pytest
from mcp import Client

from media_mcp.artifacts.workspace import WorkspaceArtifactStore
from media_mcp.contracts.clip import ClipVideoResult
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.mcp.server import PROTOCOL_VERSION, MediaAdapters, create_server
from media_mcp.pipelines.discover import DiscoveredMedia
from media_mcp.pipelines.gst_clip import GstVideoClipper
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.sources.workspace import WorkspaceSourceResolver

MEDIA_ROOT = Path(__file__).parents[1] / "media"
FIXTURE = MEDIA_ROOT / "h264-aac-2s.mp4"
AUDIO_ONLY_FIXTURE = MEDIA_ROOT / "aac-audio-only-2s.mp4"
# The variable-rate fixture: 30 frames at 30 fps then 15 at 15 fps, with access points at 0 and 1 s.
# It is the only committed source whose frame boundaries fall between the round request values a
# caller uses, which is what makes the end-of-range semantics observable on real media.
VFR_FIXTURE = MEDIA_ROOT / "h264-vfr-2s.mp4"
# Measured in the pinned image on 2026-08-20: the container's stored video bitrate of the fixture,
# which is what a frame-exact clip re-encodes at rather than at a figure this repository invented.
FIXTURE_VIDEO_BITRATE_BPS = 500_432


def _provision(tmp_path, fixture: Path):
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / fixture.name
    copyfile(fixture, source_path)
    digest = sha256(source_path.read_bytes()).hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    return workspace_root, context, digest


def _server(context, lifecycle: list[str] | None = None):
    return create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        media_discoverer=GstPbutilsMediaDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(video_clipper=GstVideoClipper(None if lifecycle is None else lifecycle.append)),
    )


def _payload(context, digest, fixture: Path, **options) -> dict[str, object]:
    return {
        "workspace_id": context.workspace_handle.workspace_id,
        "idempotency_key": f"clip-{options.get('start_alignment', 'keyframe')}-"
        f"{options.get('source_range', {}).get('start_ns', 0)}",
        "source": {
            "uri": f"workspace://inputs/{fixture.name}",
            "expected_sha256": digest,
        },
        "options": options,
        "execution": {"timeout_seconds": 30},
    }


def _artifact_path(workspace_root: Path, result: ClipVideoResult) -> Path:
    return workspace_root / "artifacts" / result.artifacts[0].uri.removeprefix("workspace://artifacts/")


async def _open_clip(path: Path) -> DiscoveredMedia:
    """Open the written file and report what it contains, or raise.

    This is the artifact assertion. `GstPbutilsMediaDiscoverer` raises `MEDIA_CORRUPT` for a file
    with no playable stream and for one whose type cannot be determined, so reaching a duration here
    is positive evidence that the container is intact rather than merely plausible.
    """

    return await GstPbutilsMediaDiscoverer().discover(path, 20)


@pytest.mark.integration
@pytest.mark.anyio
async def test_clip_is_independently_playable_video_only_h264_mp4(tmp_path) -> None:
    workspace_root, context, digest = _provision(tmp_path, FIXTURE)
    lifecycle: list[str] = []
    server = _server(context, lifecycle)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "clip_video",
            _payload(
                context,
                digest,
                FIXTURE,
                source_range={"start_ns": 500_000_000, "end_ns": 1_500_000_000},
            ),
        )

    result = ClipVideoResult.model_validate(response.structured_content)
    assert response.result_type == "complete"
    assert result.status == "ok"
    assert result.data is not None
    assert result.data.start_alignment == "keyframe"
    assert result.data.re_encoded is False
    # The source's only access points are at 0 s and 1 s, so a request at 0.5 s snaps back to zero
    # and the result says so rather than echoing the request.
    assert result.data.requested_source_range.start_ns == 500_000_000
    assert result.data.actual_source_range.start_ns == 0
    assert result.data.actual_source_range.end_ns == 1_500_000_000
    assert result.data.start_drift_ns == -500_000_000
    assert result.data.frame_count == 45

    artifact = result.artifacts[0]
    artifact_path = _artifact_path(workspace_root, result)
    artifact_bytes = artifact_path.read_bytes()
    assert artifact.size_bytes == len(artifact_bytes)
    assert artifact.sha256 == f"sha256:{sha256(artifact_bytes).hexdigest()}"
    assert artifact.source_range == result.data.actual_source_range

    clip = await _open_clip(artifact_path)
    assert clip.container is not None
    assert "video/quicktime" in clip.container
    assert clip.duration_ns == (result.data.actual_source_range.end_ns - result.data.actual_source_range.start_ns)
    assert len(clip.video_streams) == 1
    assert "video/x-h264" in clip.video_streams[0].codec
    assert clip.video_streams[0].width == 320
    assert clip.video_streams[0].height == 240
    # The source carries an AAC track and the clip carries none: `clip_video` cuts video only.
    assert clip.audio_streams == ()

    assert result.metrics.bus_outcome == "eos"
    assert result.metrics.pipeline_final_state == "NULL"
    assert result.pipeline is not None
    assert result.pipeline.gstreamer == "1.28.2"
    assert result.pipeline.encoder is None
    # Two cycles, because a remux resolves the access point it may open at in a seeked, muxer-free
    # pass first and only then copies. Each pipeline reached its terminal state before the next
    # began, which is what keeps one clip to one live pipeline.
    assert lifecycle == ["PLAYING", "NULL", "PLAYING", "NULL"]


@pytest.mark.integration
@pytest.mark.anyio
async def test_a_keyframe_clip_starting_on_an_access_point_has_no_drift(tmp_path) -> None:
    """The drift is a measurement, not a constant: a request on an access point reports zero."""

    workspace_root, context, digest = _provision(tmp_path, FIXTURE)
    server = _server(context)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "clip_video",
            _payload(
                context,
                digest,
                FIXTURE,
                source_range={"start_ns": 1_000_000_000, "end_ns": 2_000_000_000},
            ),
        )

    result = ClipVideoResult.model_validate(response.structured_content)
    assert result.status == "ok"
    assert result.data is not None
    assert result.data.actual_source_range.start_ns == 1_000_000_000
    assert result.data.start_drift_ns == 0

    clip = await _open_clip(_artifact_path(workspace_root, result))
    assert clip.duration_ns == (result.data.actual_source_range.end_ns - result.data.actual_source_range.start_ns)
    assert clip.audio_streams == ()


@pytest.mark.integration
@pytest.mark.anyio
async def test_a_mid_group_request_snaps_back_to_the_preceding_access_point_only(
    tmp_path,
) -> None:
    """The drift is one group of pictures, not the whole prefix of the source.

    The distinction is the reason a remux resolves its start in a separate seeked pass. A pad gate
    deciding per buffer opens at the *first* access point at or before the request, which for this
    request is the one at zero: measured before the two-pass design existed, the same call returned a
    clip starting at 0 covering 1.8 s. What a caller needs is the preceding access point, so a
    six-second clip of a long source stays a six-second clip.
    """

    workspace_root, context, digest = _provision(tmp_path, FIXTURE)
    server = _server(context)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "clip_video",
            _payload(
                context,
                digest,
                FIXTURE,
                source_range={"start_ns": 1_200_000_000, "end_ns": 1_800_000_000},
            ),
        )

    result = ClipVideoResult.model_validate(response.structured_content)
    assert result.status == "ok"
    assert result.data is not None
    assert result.data.actual_source_range.start_ns == 1_000_000_000
    assert result.data.actual_source_range.end_ns == 1_800_000_000
    assert result.data.start_drift_ns == -200_000_000
    assert result.data.frame_count == 24

    clip = await _open_clip(_artifact_path(workspace_root, result))
    assert clip.duration_ns == 800_000_000
    assert clip.audio_streams == ()


@pytest.mark.integration
@pytest.mark.anyio
async def test_a_request_ending_mid_frame_reports_the_extent_of_the_bytes(tmp_path) -> None:
    """The actual end describes the copied bytes, so it may fall after the requested end.

    `h264-vfr-2s.mp4` is the one fixture whose timing reaches this boundary: its second half runs at
    15 fps, so a request ending at 1.5 s ends 33 ms inside a 66.7 ms frame. That frame presents
    before the requested end and therefore belongs in the clip, and the file then runs to 1.533 s.
    Clamping the reported end to 1.5 s published a 500 ms range for a file measured here at
    533.3 ms — a 33 ms discrepancy in the direction that matters, since a caller trusting the range
    would stop reading before the end of what it was given.

    **The container is the reason the two are not identical to the nanosecond.** `mp4mux` writes
    sample durations in the track's own timescale, measured at 100 µs here, so the 533333333 ns
    extent of the copied access units is stored as 533300000 ns. Both numbers are asserted exactly
    rather than compared with a tolerance: the reported range is source time as the source stamped
    it, and the file's duration is that time re-quantized by the container.
    """

    workspace_root, context, digest = _provision(tmp_path, VFR_FIXTURE)
    server = _server(context)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "clip_video",
            _payload(
                context,
                digest,
                VFR_FIXTURE,
                source_range={"start_ns": 1_200_000_000, "end_ns": 1_500_000_000},
            ),
        )

    result = ClipVideoResult.model_validate(response.structured_content)
    assert result.status == "ok"
    assert result.data is not None
    # The access points are at 0 and 1 s, so the start snaps back one group of pictures.
    assert result.data.actual_source_range.start_ns == 1_000_000_000
    assert result.data.start_drift_ns == -200_000_000
    # Eight frames of the 15 fps segment, the last presenting at 1.4667 s for 66.7 ms.
    assert result.data.frame_count == 8
    assert result.data.actual_source_range.end_ns == 1_533_333_333
    assert result.data.actual_source_range.end_ns > 1_500_000_000
    # A stream in presentation order with no gap in it, checked rather than assumed.
    assert result.data.actual_source_range.discontinuity is False

    artifact_path = _artifact_path(workspace_root, result)
    clip = await _open_clip(artifact_path)
    # Measured in the pinned image: the extent above stored in the track's 100 µs timescale.
    assert clip.duration_ns == 533_300_000
    # The claim this node exists for: the bytes really do run past the requested end, and the
    # reported range says so instead of stopping at the request.
    assert clip.duration_ns > 1_500_000_000 - 1_000_000_000
    # The artifact's applicable range is the actual one, so the two agree on the overrun too.
    assert result.artifacts[0].source_range == result.data.actual_source_range


@pytest.mark.integration
@pytest.mark.anyio
async def test_an_exact_clip_starts_on_the_requested_nanosecond(tmp_path) -> None:
    """The remedy for drift: decode, drop, and re-encode from the requested start.

    It claims exactness and nothing else — these bytes came out of `openh264enc`, so no visual
    equivalence with the source is asserted here or promised to a caller.
    """

    workspace_root, context, digest = _provision(tmp_path, FIXTURE)
    server = _server(context)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "clip_video",
            _payload(
                context,
                digest,
                FIXTURE,
                source_range={"start_ns": 1_200_000_000, "end_ns": 1_800_000_000},
                start_alignment="exact",
            ),
        )

    result = ClipVideoResult.model_validate(response.structured_content)
    assert result.status == "ok"
    assert result.data is not None
    assert result.data.re_encoded is True
    assert result.data.actual_source_range.start_ns == 1_200_000_000
    assert result.data.actual_source_range.end_ns == 1_800_000_000
    assert result.data.start_drift_ns == 0
    assert result.data.frame_count == 18
    assert result.pipeline is not None
    assert result.pipeline.encoder is not None
    assert result.pipeline.encoder.element == "openh264enc"
    # Matched to the source rather than to a fixed target this repository chose.
    assert result.pipeline.encoder.bitrate_bps == FIXTURE_VIDEO_BITRATE_BPS

    clip = await _open_clip(_artifact_path(workspace_root, result))
    assert clip.duration_ns == 600_000_000
    assert len(clip.video_streams) == 1
    assert "video/x-h264" in clip.video_streams[0].codec
    assert clip.audio_streams == ()


@pytest.mark.integration
@pytest.mark.anyio
async def test_the_two_alignments_of_one_range_are_different_artifacts(tmp_path) -> None:
    """Copied bytes and re-encoded bytes never share an artifact id, and never the same bytes."""

    workspace_root, context, digest = _provision(tmp_path, FIXTURE)
    server = _server(context)
    source_range = {"start_ns": 1_000_000_000, "end_ns": 2_000_000_000}

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        keyframe_response = await client.call_tool(
            "clip_video",
            _payload(context, digest, FIXTURE, source_range=source_range),
        )
        exact_response = await client.call_tool(
            "clip_video",
            _payload(
                context,
                digest,
                FIXTURE,
                source_range=source_range,
                start_alignment="exact",
            ),
        )

    keyframe = ClipVideoResult.model_validate(keyframe_response.structured_content)
    exact = ClipVideoResult.model_validate(exact_response.structured_content)
    assert keyframe.data is not None
    assert exact.data is not None
    assert keyframe.data.actual_source_range == exact.data.actual_source_range
    assert keyframe.artifacts[0].artifact_id != exact.artifacts[0].artifact_id
    assert keyframe.artifacts[0].sha256 != exact.artifacts[0].sha256
    for result in (keyframe, exact):
        clip = await _open_clip(_artifact_path(workspace_root, result))
        assert clip.duration_ns == 1_000_000_000


@pytest.mark.integration
@pytest.mark.anyio
async def test_clip_refuses_a_source_with_no_video_stream(tmp_path) -> None:
    workspace_root, context, digest = _provision(tmp_path, AUDIO_ONLY_FIXTURE)
    lifecycle: list[str] = []
    server = _server(context, lifecycle)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "clip_video",
            _payload(
                context,
                digest,
                AUDIO_ONLY_FIXTURE,
                source_range={"start_ns": 0, "end_ns": 1_000_000_000},
            ),
        )

    result = ClipVideoResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.data is None
    assert result.artifacts == []
    assert result.error is not None
    assert result.error.code == "NO_VIDEO_STREAM"
    assert result.error.category == "media"
    assert result.metrics.bus_outcome is None
    assert result.metrics.pipeline_final_state is None
    assert lifecycle == []
    artifact_root = workspace_root / "artifacts"
    assert not artifact_root.exists() or not any(artifact_root.rglob("*.*"))


@pytest.mark.security
@pytest.mark.integration
@pytest.mark.anyio
async def test_clip_returns_a_stable_corrupt_media_error(tmp_path) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / "truncated.mp4"
    source_path.write_bytes(FIXTURE.read_bytes()[:256])
    digest = sha256(source_path.read_bytes()).hexdigest()
    lifecycle: list[str] = []
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = _server(context, lifecycle)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "clip_video",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "clip-corrupt",
                "source": {
                    "uri": "workspace://inputs/truncated.mp4",
                    "expected_sha256": digest,
                },
                "options": {"source_range": {"start_ns": 0, "end_ns": 1_000_000_000}},
                "execution": {"timeout_seconds": 30},
            },
        )

    result = ClipVideoResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "MEDIA_CORRUPT"
    assert result.artifacts == []
    assert lifecycle == []
    assert not (workspace_root / "artifacts").exists()
