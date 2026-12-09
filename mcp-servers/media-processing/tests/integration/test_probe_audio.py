# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`probe_audio` against real audio-only media in the pinned container.

The claim here is the one no fake can make: that `GstPbutils.Discoverer` reads a standalone audio
file's own container metadata — duration, format, sample rate, channels, and bitrate — and that a
source carrying no audio stream is refused rather than reported as empty.
"""

import json
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import pytest
from mcp import Client

from media_mcp.contracts.probe import ProbeAudioResult
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.mcp.server import PROTOCOL_VERSION, create_server
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.sources.workspace import WorkspaceSourceResolver

MEDIA_ROOT = Path(__file__).parents[1] / "media"
AUDIO_ONLY_FIXTURE = MEDIA_ROOT / "aac-audio-only-2s.mp4"
VIDEO_ONLY_FIXTURE = MEDIA_ROOT / "h264-video-only-2s.mp4"


def _manifest(fixture: Path) -> dict:
    return json.loads(fixture.with_suffix(".json").read_text(encoding="utf-8"))


def _server_over(fixture: Path, tmp_path: Path) -> tuple[object, str, object]:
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
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        media_discoverer=GstPbutilsMediaDiscoverer(),
    )
    return server, digest, context


async def _probe(server, context, fixture: Path, digest: str) -> ProbeAudioResult:
    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "probe_audio",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "source": {
                    "uri": f"workspace://inputs/{fixture.name}",
                    "expected_sha256": digest,
                },
                "execution": {"timeout_seconds": 10},
            },
        )
    assert response.result_type == "complete"
    return ProbeAudioResult.model_validate(response.structured_content)


@pytest.mark.integration
@pytest.mark.anyio
async def test_reports_supported_audio_stream(tmp_path) -> None:
    manifest = _manifest(AUDIO_ONLY_FIXTURE)
    server, digest, context = _server_over(AUDIO_ONLY_FIXTURE, tmp_path)

    result = await _probe(server, context, AUDIO_ONLY_FIXTURE, digest)

    assert result.status == "ok"
    assert result.source is not None
    # The digest is computed from the bytes under test rather than pasted, and the manifest is
    # what says those are the bytes we committed.
    assert result.source.sha256 == digest == manifest["sha256"]
    assert result.data is not None
    assert result.data.container is not None
    assert "video/quicktime" in result.data.container
    assert result.data.duration_ns == manifest["duration_ns"]
    assert result.data.seekable is manifest["seekable"]
    # A standalone audio file, which is the discrimination this tool exists for.
    assert result.data.has_video is False
    assert len(result.data.audio_streams) == 1

    audio = result.data.audio_streams[0]
    expected = manifest["audio"]
    assert audio.index == 0
    assert expected["codec_caps"] in audio.codec
    assert audio.channels == expected["channels"]
    assert audio.sample_rate_hz == expected["sample_rate_hz"]
    # The container reports the encoder's own bitrate, so this is a read rather than an estimate
    # from the file size.
    assert audio.bitrate_bps == manifest["audio"]["bitrate_bps"]
    assert result.execution.tool_contract == "probe_audio@0.1.0"
    assert result.execution.reproducibility == "deterministic"


@pytest.mark.integration
@pytest.mark.anyio
async def test_probe_audio_rejects_media_without_audio(tmp_path) -> None:
    server, digest, context = _server_over(VIDEO_ONLY_FIXTURE, tmp_path)

    result = await _probe(server, context, VIDEO_ONLY_FIXTURE, digest)

    assert result.status == "error"
    assert result.source is not None
    assert result.source.sha256 == digest
    assert result.data is None
    assert result.error is not None
    assert result.error.code == "NO_AUDIO_STREAM"
    assert result.error.category == "media"
    assert result.error.retryable is False


@pytest.mark.security
@pytest.mark.integration
@pytest.mark.anyio
async def test_probe_audio_returns_stable_corrupt_media_error(tmp_path) -> None:
    """A truncated container is a media failure, not an absent audio stream.

    Both answers leave `audio_streams` empty, so this is the case that proves the tool
    discriminates on the discoverer's own result rather than on the emptiness of the list.
    """

    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    truncated = input_root / "truncated.m4a"
    truncated.write_bytes(AUDIO_ONLY_FIXTURE.read_bytes()[:256])
    digest = sha256(truncated.read_bytes()).hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        media_discoverer=GstPbutilsMediaDiscoverer(),
    )

    result = await _probe(server, context, truncated, digest)

    assert result.status == "error"
    assert result.data is None
    assert result.error is not None
    assert result.error.code == "MEDIA_CORRUPT"
    assert result.error.category == "media"
    assert result.error.retryable is False
