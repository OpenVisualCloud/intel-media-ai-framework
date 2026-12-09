# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import pytest
from mcp import Client

from media_mcp.contracts.probe import ProbeVideoResult
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.mcp.server import PROTOCOL_VERSION, create_server
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.sources.workspace import WorkspaceSourceResolver

FIXTURE = Path(__file__).parents[1] / "media" / "h264-aac-2s.mp4"
VIDEO_ONLY_FIXTURE = Path(__file__).parents[1] / "media" / "h264-video-only-2s.mp4"
AUDIO_ONLY_FIXTURE = Path(__file__).parents[1] / "media" / "aac-audio-only-2s.mp4"
VFR_FIXTURE = Path(__file__).parents[1] / "media" / "h264-vfr-2s.mp4"


@pytest.mark.integration
@pytest.mark.anyio
async def test_probe_video_reports_known_mp4_streams(tmp_path) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / FIXTURE.name
    copyfile(FIXTURE, source_path)
    digest = sha256(source_path.read_bytes()).hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        media_discoverer=GstPbutilsMediaDiscoverer(),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "probe_video",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "source": {
                    "uri": f"workspace://inputs/{FIXTURE.name}",
                    "expected_sha256": digest,
                },
                "execution": {"timeout_seconds": 10},
            },
        )

    result = ProbeVideoResult.model_validate(response.structured_content)
    assert response.result_type == "complete"
    assert result.status == "ok"
    assert result.data is not None
    assert result.data.container is not None
    assert "video/quicktime" in result.data.container
    assert result.data.duration_ns is not None
    assert 1_950_000_000 <= result.data.duration_ns <= 2_100_000_000
    assert result.data.seekable is True
    assert len(result.data.video_streams) == 1
    assert len(result.data.audio_streams) == 1

    # Stream indexes are per media type and zero-based, so this fixture's single
    # audio stream is index 0 rather than a container-wide position after the video.
    video = result.data.video_streams[0]
    assert video.index == 0
    assert "video/x-h264" in video.codec
    assert (video.width, video.height) == (320, 240)
    assert (video.frame_rate_numerator, video.frame_rate_denominator) == (30, 1)

    audio = result.data.audio_streams[0]
    assert audio.index == 0
    assert "audio/mpeg" in audio.codec
    assert "mpegversion=(int)4" in audio.codec
    assert audio.channels == 2
    assert audio.sample_rate_hz == 48_000


@pytest.mark.security
@pytest.mark.integration
@pytest.mark.anyio
async def test_probe_video_discovers_verified_bytes_when_workspace_path_is_replaced(
    tmp_path,
) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / FIXTURE.name
    copyfile(FIXTURE, source_path)
    digest = sha256(source_path.read_bytes()).hexdigest()
    replacement_path = input_root / "replacement.bin"
    replacement_path.write_bytes(b"not the verified media bytes")

    verified_path = source_path

    class ReplacingDiscoverer:
        async def discover(self, source_path: Path, timeout_seconds: float):
            replacement_path.replace(verified_path)
            return await GstPbutilsMediaDiscoverer().discover(source_path, timeout_seconds)

    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        media_discoverer=ReplacingDiscoverer(),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "probe_video",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "source": {
                    "uri": f"workspace://inputs/{FIXTURE.name}",
                    "expected_sha256": digest,
                },
                "execution": {"timeout_seconds": 10},
            },
        )

    result = ProbeVideoResult.model_validate(response.structured_content)
    assert result.status == "ok"
    assert result.source is not None
    assert result.source.sha256 == digest
    assert result.data is not None
    assert len(result.data.video_streams) == 1
    assert len(result.data.audio_streams) == 1


@pytest.mark.integration
@pytest.mark.anyio
async def test_probe_video_reports_video_without_audio(tmp_path) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / VIDEO_ONLY_FIXTURE.name
    copyfile(VIDEO_ONLY_FIXTURE, source_path)
    digest = sha256(source_path.read_bytes()).hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        media_discoverer=GstPbutilsMediaDiscoverer(),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "probe_video",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "source": {
                    "uri": f"workspace://inputs/{VIDEO_ONLY_FIXTURE.name}",
                    "expected_sha256": digest,
                },
                "execution": {"timeout_seconds": 10},
            },
        )

    result = ProbeVideoResult.model_validate(response.structured_content)
    assert response.result_type == "complete"
    assert result.status == "ok"
    assert result.data is not None
    assert result.data.has_audio is False
    assert len(result.data.video_streams) == 1
    assert result.data.audio_streams == []


@pytest.mark.integration
@pytest.mark.anyio
async def test_probe_video_preserves_variable_frame_rate_metadata(tmp_path) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / VFR_FIXTURE.name
    copyfile(VFR_FIXTURE, source_path)
    digest = sha256(source_path.read_bytes()).hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        media_discoverer=GstPbutilsMediaDiscoverer(),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "probe_video",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "source": {
                    "uri": f"workspace://inputs/{VFR_FIXTURE.name}",
                    "expected_sha256": digest,
                },
                "execution": {"timeout_seconds": 10},
            },
        )

    result = ProbeVideoResult.model_validate(response.structured_content)
    assert response.result_type == "complete"
    assert result.status == "ok"
    assert result.data is not None
    assert result.data.duration_ns == 2_000_000_000
    assert len(result.data.video_streams) == 1
    video = result.data.video_streams[0]
    assert video.variable_frame_rate is True
    assert video.frame_rate_numerator is None
    assert video.frame_rate_denominator is None


@pytest.mark.integration
@pytest.mark.anyio
async def test_probe_video_rejects_media_without_video(tmp_path) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / AUDIO_ONLY_FIXTURE.name
    copyfile(AUDIO_ONLY_FIXTURE, source_path)
    digest = sha256(source_path.read_bytes()).hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        media_discoverer=GstPbutilsMediaDiscoverer(),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "probe_video",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "source": {
                    "uri": f"workspace://inputs/{AUDIO_ONLY_FIXTURE.name}",
                    "expected_sha256": digest,
                },
                "execution": {"timeout_seconds": 10},
            },
        )

    result = ProbeVideoResult.model_validate(response.structured_content)
    assert response.result_type == "complete"
    assert result.status == "error"
    assert result.source is not None
    assert result.source.sha256 == digest
    assert result.data is None
    assert result.error is not None
    assert result.error.code == "NO_VIDEO_STREAM"
    assert result.error.category == "media"
    assert result.error.retryable is False


@pytest.mark.security
@pytest.mark.integration
@pytest.mark.anyio
async def test_probe_video_returns_stable_corrupt_media_error(tmp_path) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / "truncated.mp4"
    source_path.write_bytes(FIXTURE.read_bytes()[:256])
    digest = sha256(source_path.read_bytes()).hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        media_discoverer=GstPbutilsMediaDiscoverer(),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "probe_video",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "source": {
                    "uri": "workspace://inputs/truncated.mp4",
                    "expected_sha256": digest,
                },
                "execution": {"timeout_seconds": 10},
            },
        )

    result = ProbeVideoResult.model_validate(response.structured_content)
    assert response.result_type == "complete"
    assert result.status == "error"
    assert result.data is None
    assert result.error is not None
    assert result.error.code == "MEDIA_CORRUPT"
    assert result.error.category == "media"
    assert result.error.retryable is False
