# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
from hashlib import sha256
from pathlib import Path

import pytest
from mcp import Client

from media_mcp.artifacts.workspace import WorkspaceArtifactStore
from media_mcp.contracts.chunk import (
    MAX_CHUNKS_PER_REQUEST,
    ChunkVideoRequest,
    ChunkVideoResult,
)
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.mcp.server import PROTOCOL_VERSION, MediaAdapters, create_server
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.chunk import ChunkPlan, ObservedChunk, VideoChunking
from media_mcp.pipelines.chunk_video import ChunkVideoService
from media_mcp.pipelines.discover import DiscoveredMedia, DiscoveredVideoStream
from media_mcp.sources.workspace import WorkspaceSourceResolver

SOURCE_DURATION_NS = 2_021_333_333
# The video track ends before the container does, which is what makes the covered extent a
# measurement rather than a copy of the source duration.
VIDEO_EXTENT_NS = 2_000_000_000
ACCESS_POINT_INTERVAL_NS = 1_000_000_000


def _video_stream(**overrides) -> DiscoveredVideoStream:
    fields = {
        "index": 0,
        "codec": "video/x-h264",
        "width": 320,
        "height": 240,
        "frame_rate_numerator": 30,
        "frame_rate_denominator": 1,
        "pixel_aspect_ratio_numerator": 1,
        "pixel_aspect_ratio_denominator": 1,
    }
    return DiscoveredVideoStream(**(fields | overrides))


class FakeVideoDiscoverer:
    def __init__(
        self,
        *,
        video_streams: tuple[DiscoveredVideoStream, ...] | None = None,
        duration_ns: int | None = SOURCE_DURATION_NS,
        container: str | None = "video/quicktime, variant=iso",
    ) -> None:
        self.calls = 0
        self.duration_ns = duration_ns
        self.container = container
        self.video_streams = (_video_stream(),) if video_streams is None else video_streams

    async def discover(self, source_path: Path, timeout_seconds: float) -> DiscoveredMedia:
        self.calls += 1
        return DiscoveredMedia(
            container=self.container,
            duration_ns=self.duration_ns,
            seekable=True,
            video_streams=self.video_streams,
            audio_streams=(),
        )


class FakeVideoChunker:
    """Writes controlled bytes per fragment and reports where a real remux would have cut.

    It emulates the one mechanical property that makes a chunk boundary a measurement, as measured in
    the pinned image: the requested duration is a **maximum**, and a fragment packs whole groups of
    pictures while they fit inside it and never fewer than one. So a source with access points every
    second serves a request of 1.9 s with one-second chunks. Nothing here proves the media claim —
    `tests/integration/test_chunk_video.py` owns that, by opening what the real pipeline wrote.
    """

    def __init__(self) -> None:
        self.calls = 0
        self.plans: list[ChunkPlan] = []

    async def chunk(self, plan: ChunkPlan) -> VideoChunking:
        self.calls += 1
        self.plans.append(plan)
        groups_per_chunk = max(1, plan.requested_chunk_duration_ns // ACCESS_POINT_INTERVAL_NS)
        step_ns = groups_per_chunk * ACCESS_POINT_INTERVAL_NS
        chunks = []
        start_ns = 0
        while start_ns < VIDEO_EXTENT_NS:
            end_ns = min(start_ns + step_ns, VIDEO_EXTENT_NS)
            index = len(chunks)
            plan.output_paths[index].write_bytes(b"\x00\x00\x00\x18ftypisom" + f"controlled-chunk-{index}".encode())
            chunks.append(
                ObservedChunk(
                    output_index=index,
                    start_ns=start_ns,
                    end_ns=end_ns,
                    frame_count=(end_ns - start_ns) * 30 // 1_000_000_000,
                    discontinuous=False,
                )
            )
            start_ns = end_ns
        return VideoChunking(
            chunks=tuple(chunks),
            bus_outcome="eos",
            pipeline_final_state="NULL",
            gstreamer_version="1.28.2",
        )


def _provision(tmp_path):
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / "chunk.mp4"
    source_path.write_bytes(b"controlled media")
    digest = sha256(source_path.read_bytes()).hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    return workspace_root, context, digest


def _request(context, digest, **overrides) -> dict[str, object]:
    payload: dict[str, object] = {
        "workspace_id": context.workspace_handle.workspace_id,
        "idempotency_key": "chunk-operation",
        "source": {"uri": "workspace://inputs/chunk.mp4", "expected_sha256": digest},
        "options": {"target_chunk_duration_ns": 10_000_000_000},
        "execution": {"timeout_seconds": 10},
    }
    return payload | overrides


def _server(context, discoverer, chunker, artifact_store=None):
    return create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=discoverer,
        artifact_store=artifact_store or WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(video_chunker=chunker),
    )


@pytest.mark.anyio
async def test_chunk_video_service_and_mcp_results_match(tmp_path) -> None:
    """Nothing is dropped in translation: status, chunks, artifacts, lineage, and diagnostics."""

    _, context, digest = _provision(tmp_path)
    source_resolver = WorkspaceSourceResolver(max_source_bytes=1024)
    discoverer = FakeVideoDiscoverer()
    chunker = FakeVideoChunker()
    artifact_store = WorkspaceArtifactStore()
    direct_service = ChunkVideoService(
        execution_context=context,
        source_resolver=source_resolver,
        discoverer=discoverer,
        artifact_store=artifact_store,
        idempotency_repository=InMemoryIdempotencyRepository(),
        video_chunker=chunker,
        capacity=MediaOperationCapacity(1),
    )
    payload = _request(context, digest, idempotency_key="direct-call")
    direct = await direct_service.chunk(ChunkVideoRequest.model_validate(payload))
    server = create_server(
        execution_context=context,
        source_resolver=source_resolver,
        media_discoverer=discoverer,
        artifact_store=artifact_store,
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(video_chunker=chunker),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("chunk_video", _request(context, digest, idempotency_key="mcp-call"))

    through_mcp = ChunkVideoResult.model_validate(response.structured_content)
    assert response.result_type == "complete"
    assert response.is_error is False
    assert through_mcp.model_dump(exclude={"operation_id", "metrics"}) == (
        direct.model_dump(exclude={"operation_id", "metrics"})
    )
    assert through_mcp.metrics.bus_outcome == direct.metrics.bus_outcome == "eos"
    assert through_mcp.metrics.pipeline_final_state == "NULL"
    assert through_mcp.metrics.chunk_count == direct.metrics.chunk_count


@pytest.mark.anyio
async def test_a_requested_duration_is_a_maximum_and_the_chunks_may_be_shorter(
    tmp_path,
) -> None:
    """The request is a maximum: a source cannot be cut between its own access points.

    Two one-second chunks for a request of 1.9 s, because a second group of pictures would take the
    chunk past the maximum — so every chunk here is shorter than what was asked for, and each says
    which interval it really covers rather than the interval the arithmetic would have assigned it.
    """

    _, context, digest = _provision(tmp_path)
    chunker = FakeVideoChunker()
    server = _server(context, FakeVideoDiscoverer(), chunker)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "chunk_video",
            _request(context, digest, options={"target_chunk_duration_ns": 1_900_000_000}),
        )

    result = ChunkVideoResult.model_validate(response.structured_content)
    assert result.status == "ok"
    assert result.data is not None
    assert result.data.requested_chunk_duration_ns == 1_900_000_000
    assert result.data.chunk_count == 2
    assert [chunk.source_range.end_ns for chunk in result.data.chunks] == [
        1_000_000_000,
        VIDEO_EXTENT_NS,
    ]
    assert result.data.final_chunk_is_short is True
    assert chunker.plans[0].requested_chunk_duration_ns == 1_900_000_000


@pytest.mark.anyio
async def test_every_chunk_of_one_run_gets_its_own_identity_and_uri(tmp_path) -> None:
    """Two chunks of one source must never collide, whatever they contain."""

    _, context, digest = _provision(tmp_path)
    server = _server(context, FakeVideoDiscoverer(), FakeVideoChunker())

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "chunk_video",
            _request(context, digest, options={"target_chunk_duration_ns": 1_000_000_000}),
        )

    result = ChunkVideoResult.model_validate(response.structured_content)
    assert result.data is not None
    assert result.data.chunk_count == 2
    identities = [chunk.chunk_id for chunk in result.data.chunks]
    assert len(set(identities)) == 2
    assert len({artifact.uri for artifact in result.artifacts}) == 2
    assert [chunk.source_range.start_ns for chunk in result.data.chunks] == [
        0,
        1_000_000_000,
    ]
    assert result.data.final_chunk_is_short is False


@pytest.mark.anyio
async def test_the_requested_duration_takes_part_in_chunk_identity(tmp_path) -> None:
    """`chunk_id` names the request that made the bytes, not the bytes, and it says so.

    The requested duration is a maximum quantized to the source's own access points, so a request of
    1.0 s and one of 1.9 s over a source with one-second access points both yield the same two
    one-second chunks — byte-identical output under different identifiers, because the requested
    duration takes part in the identity. A consumer keying a dedupe table on `chunk_id` would store
    those bytes twice, which is why the field's description enumerates that input and points at the
    artifact's checksum for content identity instead.
    """

    async def identities(requested_ns: int, key: str):
        _, context, digest = _provision(tmp_path / str(requested_ns))
        server = _server(context, FakeVideoDiscoverer(), FakeVideoChunker())
        async with Client(server, mode=PROTOCOL_VERSION) as client:
            response = await client.call_tool(
                "chunk_video",
                _request(
                    context,
                    digest,
                    idempotency_key=key,
                    options={"target_chunk_duration_ns": requested_ns},
                ),
            )
        result = ChunkVideoResult.model_validate(response.structured_content)
        assert result.data is not None
        return (
            [chunk.chunk_id for chunk in result.data.chunks],
            [chunk.artifact.sha256 for chunk in result.data.chunks],
            [chunk.source_range.start_ns for chunk in result.data.chunks],
        )

    exact_ids, exact_digests, exact_bounds = await identities(1_000_000_000, "exact")
    over_ids, over_digests, over_bounds = await identities(1_900_000_000, "over")

    assert exact_bounds == over_bounds == [0, 1_000_000_000]
    assert exact_digests == over_digests, "this test is vacuous unless the bytes match"
    assert exact_ids != over_ids


@pytest.mark.anyio
async def test_chunk_video_stages_a_path_for_every_chunk_it_could_publish(
    tmp_path,
) -> None:
    """The muxer never chooses a path: every fragment lands in a staged file.

    The count is the contract's maximum rather than `ceil(duration / requested)`, because the
    requested duration is a maximum and the fragment count follows the source's own group-of-pictures
    structure — which no discovered metadata reports. A fragment past the staged set is refused
    rather than written where the store cannot see it.
    """

    _, context, digest = _provision(tmp_path)
    chunker = FakeVideoChunker()
    server = _server(context, FakeVideoDiscoverer(), chunker)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        await client.call_tool(
            "chunk_video",
            _request(context, digest, options={"target_chunk_duration_ns": 1_000_000_000}),
        )

    assert len(chunker.plans[0].output_paths) == MAX_CHUNKS_PER_REQUEST
    assert all(path.parent.name == ".staging" for path in chunker.plans[0].output_paths)
    assert len(set(chunker.plans[0].output_paths)) == MAX_CHUNKS_PER_REQUEST


@pytest.mark.security
@pytest.mark.anyio
async def test_chunk_video_refuses_a_duration_that_would_overflow_one_response(
    tmp_path,
) -> None:
    """A count the response ceiling cannot carry is refused before any pipeline exists."""

    _, context, digest = _provision(tmp_path)
    chunker = FakeVideoChunker()
    server = _server(
        context,
        FakeVideoDiscoverer(duration_ns=15 * 60 * 1_000_000_000),
        chunker,
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "chunk_video",
            _request(context, digest, options={"target_chunk_duration_ns": 1_000_000_000}),
        )

    result = ChunkVideoResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "UNSUPPORTED_MEDIA"
    assert result.error.category == "media"
    assert chunker.calls == 0
    assert result.metrics.pipeline_final_state is None


@pytest.mark.security
@pytest.mark.anyio
async def test_chunk_video_checks_authorization_before_any_media_work(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    discoverer = FakeVideoDiscoverer()
    chunker = FakeVideoChunker()
    server = _server(context, discoverer, chunker)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "chunk_video",
            _request(context, digest, workspace_id="unauthorized-workspace"),
        )

    result = ChunkVideoResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "SOURCE_UNAVAILABLE"
    assert discoverer.calls == 0
    assert chunker.calls == 0


@pytest.mark.anyio
async def test_chunk_video_refuses_a_source_with_no_video_stream(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    chunker = FakeVideoChunker()
    server = _server(context, FakeVideoDiscoverer(video_streams=()), chunker)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("chunk_video", _request(context, digest))

    result = ChunkVideoResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "NO_VIDEO_STREAM"
    assert result.error.category == "media"
    assert chunker.calls == 0


@pytest.mark.anyio
async def test_chunk_video_rejects_video_outside_the_operating_envelope(
    tmp_path,
) -> None:
    """The shared envelope check, which is a property of the source and not of the output."""

    _, context, digest = _provision(tmp_path)
    chunker = FakeVideoChunker()
    server = _server(
        context,
        FakeVideoDiscoverer(video_streams=(_video_stream(width=4096, height=2160),)),
        chunker,
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("chunk_video", _request(context, digest))

    result = ChunkVideoResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "UNSUPPORTED_MEDIA"
    assert chunker.calls == 0


@pytest.mark.security
@pytest.mark.anyio
async def test_chunk_video_rejects_a_source_past_the_duration_ceiling(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    chunker = FakeVideoChunker()
    server = _server(
        context,
        FakeVideoDiscoverer(duration_ns=16 * 60 * 1_000_000_000),
        chunker,
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("chunk_video", _request(context, digest))

    result = ChunkVideoResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "SOURCE_LIMIT_EXCEEDED"
    assert result.error.category == "source"
    assert chunker.calls == 0


@pytest.mark.anyio
async def test_chunk_video_replays_and_rejects_a_conflicting_request(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    discoverer = FakeVideoDiscoverer()
    chunker = FakeVideoChunker()
    server = _server(context, discoverer, chunker)
    request = _request(context, digest, idempotency_key="stable-key")

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        first_response = await client.call_tool("chunk_video", request)
        replay_response = await client.call_tool("chunk_video", request)
        conflict_response = await client.call_tool(
            "chunk_video",
            request | {"options": {"target_chunk_duration_ns": 1_000_000_000}},
        )

    first = ChunkVideoResult.model_validate(first_response.structured_content)
    replay = ChunkVideoResult.model_validate(replay_response.structured_content)
    conflict = ChunkVideoResult.model_validate(conflict_response.structured_content)
    assert replay == first
    assert discoverer.calls == 1
    assert chunker.calls == 1
    assert conflict.status == "error"
    assert conflict.error is not None
    assert conflict.error.code == "IDEMPOTENCY_CONFLICT"


@pytest.mark.anyio
async def test_chunk_video_schema_defaults_the_duration_and_marks_artifact_write(
    tmp_path,
) -> None:
    _, context, _ = _provision(tmp_path)
    server = _server(context, FakeVideoDiscoverer(), FakeVideoChunker())

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    tool = tools["chunk_video"]
    assert "idempotency_key" in tool.input_schema["required"]
    # The whole source at the frozen five-minute chunk is the default, so `options` is optional.
    assert "options" not in tool.input_schema["required"]
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is False
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.idempotent_hint is True
    assert tool.annotations.open_world_hint is False
    # Tool selection happens from the description alone, so the two facts a caller would otherwise
    # meet as a surprise belong there: no audio track, and the duration is a maximum.
    assert tool.description is not None
    assert "video-only" in tool.description
    assert "extract_audio" in tool.description
    assert "maximum" in tool.description
    # The response ceiling is what refuses an otherwise ordinary request, so it has to be advertised
    # rather than discovered through a failure.
    duration = tool.input_schema["$defs"]["ChunkVideoOptions"]["properties"]["target_chunk_duration_ns"]
    assert "128" in duration["description"]


@pytest.mark.anyio
async def test_chunk_video_reports_monotonic_request_progress(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    server = _server(context, FakeVideoDiscoverer(), FakeVideoChunker())
    updates: list[tuple[float, float | None, str | None]] = []

    async def record_progress(progress: float, total: float | None, message: str | None) -> None:
        updates.append((progress, total, message))

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "chunk_video",
            _request(context, digest),
            progress_callback=record_progress,
        )

    result = ChunkVideoResult.model_validate(response.structured_content)
    assert result.status == "ok"
    assert [progress for progress, _, _ in updates] == [0, 25, 40, 90, 100]
    assert all(total == 100 for _, total, _ in updates)


@pytest.mark.anyio
async def test_chunk_video_is_not_registered_without_a_chunker(tmp_path) -> None:
    _, context, _ = _provision(tmp_path)
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=FakeVideoDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        names = [tool.name for tool in (await client.list_tools()).tools]

    assert "chunk_video" not in names


def test_chunk_video_requires_its_artifact_dependencies_together(tmp_path) -> None:
    _, context, _ = _provision(tmp_path)

    with pytest.raises(ValueError):
        create_server(
            execution_context=context,
            source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
            media_discoverer=FakeVideoDiscoverer(),
            idempotency_repository=InMemoryIdempotencyRepository(),
            media_adapters=MediaAdapters(video_chunker=FakeVideoChunker()),
        )


@pytest.mark.anyio
async def test_chunk_video_publishes_one_artifact_per_measured_chunk(tmp_path) -> None:
    """Every chunk is published with the boundary the pipeline reported, not the one requested."""

    _, context, digest = _provision(tmp_path)
    chunker = FakeVideoChunker()
    server = _server(context, FakeVideoDiscoverer(), chunker)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "chunk_video",
            _request(context, digest, options={"target_chunk_duration_ns": 10_000_000_000}),
        )

    result = ChunkVideoResult.model_validate(response.structured_content)
    assert response.result_type == "complete"
    assert response.is_error is False
    assert result.status == "ok"
    assert result.data is not None
    # Access points every second, so a ten-second request is served by one chunk covering the
    # whole video extent — and it is reported as short, because it is.
    assert result.data.chunk_count == 1
    assert result.data.chunks[0].source_range.start_ns == 0
    assert result.data.chunks[0].source_range.end_ns == VIDEO_EXTENT_NS
    assert result.data.final_chunk_is_short is True
    # The requested extent is the whole source; the covered extent is what the video track holds.
    assert result.data.requested_source_range.end_ns == SOURCE_DURATION_NS
    assert result.data.actual_source_range.end_ns == VIDEO_EXTENT_NS
    assert len(result.artifacts) == 1
    assert result.artifacts[0].media_type == "video/mp4"
    assert result.artifacts[0].source_range == result.data.chunks[0].source_range
