# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
"""`chunk_video` against real media, where every chunk is proved by opening it.

**A muxed file is only produced once something reads it back.** Every assertion about a chunk here
goes through `GstPbutilsMediaDiscoverer` — the same prober `probe_video` ships — and requires a
duration and a video stream. A size or first-bytes check is not an acceptable substitute:
`clip_video` was measured at three broken-seek placements that write a
plausible file with a clean bus, two of which keep a valid-looking `ftyp` header, and one of which
weighs exactly what a healthy clip of the same range weighs.

**The trap this file exists to hold shut is the split itself.** `splitmuxsink` produces exactly one
segment unless it is told a threshold and a destination, and a single segment still opens and still
reports a plausible duration — so a run that silently stopped splitting would pass every cheap check.
The chunk *count* is therefore asserted exactly, on a fixture whose access points are known.

Measured in the pinned image on 2026-08-20: `h264-aac-2s.mp4` has access points at exactly 0 and
1_000_000_000 ns and a video extent of 2_000_000_000 ns, against a container duration of
2_021_333_333 ns — its audio track outlasts its video. That difference is what makes the covered
extent a measurement here rather than a copy of the source duration.
"""

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from typing import cast

import pytest
from mcp import Client

from media_mcp.artifacts.workspace import WorkspaceArtifactStore
from media_mcp.contracts.chunk import ChunkVideoResult
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.mcp.server import PROTOCOL_VERSION, MediaAdapters, create_server
from media_mcp.pipelines.discover import DiscoveredMedia
from media_mcp.pipelines.gst_chunk import GstVideoChunker
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.sources.workspace import WorkspaceSourceResolver

MEDIA_ROOT = Path(__file__).parents[1] / "media"
FIXTURE = MEDIA_ROOT / "h264-aac-2s.mp4"
AUDIO_ONLY_FIXTURE = MEDIA_ROOT / "aac-audio-only-2s.mp4"
SECOND = 1_000_000_000
SOURCE_DURATION_NS = 2_021_333_333
VIDEO_EXTENT_NS = 2 * SECOND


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
        media_adapters=MediaAdapters(video_chunker=GstVideoChunker(None if lifecycle is None else lifecycle.append)),
    )


def _payload(context, digest, fixture: Path, chunk_duration_ns: int) -> dict[str, object]:
    return {
        "workspace_id": context.workspace_handle.workspace_id,
        "idempotency_key": f"chunk-{fixture.stem}-{chunk_duration_ns}",
        "source": {
            "uri": f"workspace://inputs/{fixture.name}",
            "expected_sha256": digest,
        },
        "options": {"target_chunk_duration_ns": chunk_duration_ns},
        "execution": {"timeout_seconds": 30},
    }


def _artifact_path(workspace_root: Path, uri: str) -> Path:
    return workspace_root / "artifacts" / uri.removeprefix("workspace://artifacts/")


async def _open_chunk(path: Path) -> DiscoveredMedia:
    """Open a written chunk and report what it contains, or raise.

    This is the artifact assertion. `GstPbutilsMediaDiscoverer` raises `MEDIA_CORRUPT` for a file
    with no playable stream and for one whose type cannot be determined, so reaching a duration here
    is positive evidence that the container is intact rather than merely plausible.
    """

    return await GstPbutilsMediaDiscoverer().discover(path, 20)


@pytest.mark.integration
@pytest.mark.anyio
async def test_chunks_are_independently_decodable(tmp_path) -> None:
    """Every published chunk opens on its own as H.264 MP4, and there is more than one of them.

    **Video only**, which is what this tool copies: the source carries an AAC track and no chunk
    does, so an H.264/AAC pairing is not what lands here and no chunk is claimed to
    hold audio.
    """

    workspace_root, context, digest = _provision(tmp_path, FIXTURE)
    lifecycle: list[str] = []
    server = _server(context, lifecycle)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("chunk_video", _payload(context, digest, FIXTURE, SECOND))

    result = ChunkVideoResult.model_validate(response.structured_content)
    assert response.result_type == "complete"
    assert result.status == "ok"
    assert result.data is not None
    # The claim the whole tool rests on, and the one a broken split configuration would lose while
    # still writing an openable file.
    assert result.data.chunk_count == 2
    assert result.data.re_encoded is False
    assert result.data.audio_included is False

    for chunk in result.data.chunks:
        artifact_path = _artifact_path(workspace_root, chunk.artifact.uri)
        artifact_bytes = artifact_path.read_bytes()
        assert chunk.artifact.size_bytes == len(artifact_bytes)
        assert chunk.artifact.sha256 == f"sha256:{sha256(artifact_bytes).hexdigest()}"
        assert chunk.artifact.source_range == chunk.source_range
        assert chunk.artifact.uri.startswith("workspace://artifacts/chunks/")

        opened = await _open_chunk(artifact_path)
        assert opened.container is not None
        assert "video/quicktime" in opened.container
        assert len(opened.video_streams) == 1
        assert "video/x-h264" in opened.video_streams[0].codec
        assert opened.video_streams[0].width == 320
        assert opened.video_streams[0].height == 240
        # No encoder ran, so each chunk carries the source's own compressed frames.
        assert opened.audio_streams == ()
        # The reported range is the file's own extent, not the interval the request assigned it.
        assert opened.duration_ns == (chunk.source_range.end_ns - chunk.source_range.start_ns)

    # Two distinct artifacts, so no chunk can be mistaken for another.
    assert len({chunk.chunk_id for chunk in result.data.chunks}) == 2
    assert len({chunk.artifact.sha256 for chunk in result.data.chunks}) == 2

    assert result.metrics.bus_outcome == "eos"
    assert result.metrics.pipeline_final_state == "NULL"
    assert result.metrics.chunk_count == 2
    assert result.pipeline is not None
    assert result.pipeline.gstreamer == "1.28.2"
    assert "splitmuxsink" in result.pipeline.elements
    # One pipeline for the whole set, however many fragments it wrote.
    assert lifecycle == ["PLAYING", "NULL"]


@pytest.mark.integration
@pytest.mark.anyio
async def test_chunk_ranges_cover_source_without_gap_or_overlap(tmp_path) -> None:
    """The chunks cover the video once, and the boundary between them is a measurement.

    Both boundaries here come off the pipeline: the second chunk's start is the presentation
    timestamp of the access unit the muxer opened it with, and the first chunk's end is the extent of
    its own last frame. They are equal because the bytes really do meet, not because either was
    derived from the other.

    The requested extent and the covered extent differ by 21.3 ms on this fixture, because its audio
    track outlasts its video and this tool copies video. A result that echoed the source duration
    would have reported that time as covered by a chunk.
    """

    workspace_root, context, digest = _provision(tmp_path, FIXTURE)
    server = _server(context)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("chunk_video", _payload(context, digest, FIXTURE, SECOND))

    result = ChunkVideoResult.model_validate(response.structured_content)
    assert result.status == "ok"
    assert result.data is not None
    first, second = result.data.chunks
    assert first.source_range.start_ns == 0
    assert first.source_range.end_ns == SECOND
    assert second.source_range.start_ns == SECOND
    assert second.source_range.end_ns == VIDEO_EXTENT_NS
    assert first.frame_count == second.frame_count == 30
    assert result.data.requested_source_range.end_ns == SOURCE_DURATION_NS
    assert result.data.actual_source_range.start_ns == 0
    assert result.data.actual_source_range.end_ns == VIDEO_EXTENT_NS
    assert result.data.actual_source_range.end_ns < SOURCE_DURATION_NS
    # Each chunk is exactly the requested second here, because the source's access points are a
    # second apart — so the tail is not short and the result says so.
    assert result.data.final_chunk_is_short is False
    # Measured from the buffer flag and from decode timestamps, not assumed.
    assert first.source_range.discontinuity is False
    assert second.source_range.discontinuity is False

    durations = [
        (await _open_chunk(_artifact_path(workspace_root, chunk.artifact.uri))).duration_ns
        for chunk in result.data.chunks
    ]
    # The two files together really do hold the covered extent, with nothing counted twice.
    assert None not in durations
    assert sum(cast(list[int], durations)) == VIDEO_EXTENT_NS


@pytest.mark.integration
@pytest.mark.anyio
async def test_a_requested_duration_the_source_cannot_serve_is_reported_as_measured(
    tmp_path,
) -> None:
    """A requested duration is a maximum; the achieved boundary is a measurement.

    Measured in the pinned image: this fixture's access points are a second apart, so a request of
    1.9 s is served by **two one-second chunks** — a second group of pictures would take a chunk past
    the maximum. Every chunk here is therefore shorter than what was asked for, and the result reports
    what the muxer did rather than the arithmetic. Thresholds of 0.5, 1.0, 1.1, 1.2 and 1.9 s all
    produce this same pair, and only 2.0 s or more produces one chunk.

    The second call asks for more than the source holds and gets one chunk that *is* shorter than the
    request, which is the envelope's short-final-range case reached on real media.
    """

    workspace_root, context, digest = _provision(tmp_path, FIXTURE)
    server = _server(context)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        coarse = await client.call_tool("chunk_video", _payload(context, digest, FIXTURE, 1_900_000_000))
        longer_than_source = await client.call_tool("chunk_video", _payload(context, digest, FIXTURE, 3 * SECOND))

    result = ChunkVideoResult.model_validate(coarse.structured_content)
    assert result.status == "ok"
    assert result.data is not None
    assert result.data.requested_chunk_duration_ns == 1_900_000_000
    assert result.data.chunk_count == 2
    assert [chunk.source_range.end_ns for chunk in result.data.chunks] == [
        SECOND,
        VIDEO_EXTENT_NS,
    ]
    # Shorter than the request, which is what a maximum means.
    for chunk in result.data.chunks:
        assert chunk.source_range.end_ns - chunk.source_range.start_ns == SECOND
        opened = await _open_chunk(_artifact_path(workspace_root, chunk.artifact.uri))
        assert opened.duration_ns == SECOND
    assert result.data.final_chunk_is_short is True

    short = ChunkVideoResult.model_validate(longer_than_source.structured_content)
    assert short.data is not None
    assert short.data.chunk_count == 1
    assert short.data.final_chunk_is_short is True
    assert short.data.chunks[0].source_range.end_ns == VIDEO_EXTENT_NS
    # A short final chunk is published rather than dropped or padded, so the tail of the source is
    # still covered.
    short_opened = await _open_chunk(_artifact_path(workspace_root, short.data.chunks[0].artifact.uri))
    assert short_opened.duration_ns == VIDEO_EXTENT_NS
    # The requested duration takes part in artifact identity, so the same bytes under a different
    # request are a different artifact rather than one artifact with two histories.
    assert short.data.chunks[0].chunk_id != result.data.chunks[0].chunk_id
    assert short.data.chunks[0].artifact.uri != result.data.chunks[0].artifact.uri


@pytest.mark.integration
@pytest.mark.anyio
async def test_chunking_refuses_a_source_with_no_video_stream(tmp_path) -> None:
    workspace_root, context, digest = _provision(tmp_path, AUDIO_ONLY_FIXTURE)
    lifecycle: list[str] = []
    server = _server(context, lifecycle)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("chunk_video", _payload(context, digest, AUDIO_ONLY_FIXTURE, SECOND))

    result = ChunkVideoResult.model_validate(response.structured_content)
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
async def test_chunking_returns_a_stable_corrupt_media_error(tmp_path) -> None:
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
            "chunk_video",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "chunk-corrupt",
                "source": {
                    "uri": "workspace://inputs/truncated.mp4",
                    "expected_sha256": digest,
                },
                "options": {"target_chunk_duration_ns": SECOND},
                "execution": {"timeout_seconds": 30},
            },
        )

    result = ChunkVideoResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "MEDIA_CORRUPT"
    assert result.artifacts == []
    assert lifecycle == []
    assert not (workspace_root / "artifacts").exists()
