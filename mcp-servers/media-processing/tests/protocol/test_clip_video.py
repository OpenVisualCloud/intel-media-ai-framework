# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
from hashlib import sha256
from pathlib import Path

import pytest
from mcp import Client

from media_mcp.artifacts.workspace import WorkspaceArtifactStore
from media_mcp.contracts.clip import ClipVideoRequest, ClipVideoResult
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.mcp.server import PROTOCOL_VERSION, MediaAdapters, create_server
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.clip import ClipPlan, VideoClip
from media_mcp.pipelines.clip_video import ClipVideoService
from media_mcp.pipelines.discover import DiscoveredMedia, DiscoveredVideoStream
from media_mcp.sources.workspace import WorkspaceSourceResolver

SOURCE_BITRATE_BPS = 500_432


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
        "bitrate_bps": SOURCE_BITRATE_BPS,
    }
    return DiscoveredVideoStream(**(fields | overrides))


class FakeVideoDiscoverer:
    def __init__(self, *, video_streams: tuple[DiscoveredVideoStream, ...] | None = None) -> None:
        self.calls = 0
        self.video_streams = (_video_stream(),) if video_streams is None else video_streams

    async def discover(self, source_path: Path, timeout_seconds: float) -> DiscoveredMedia:
        self.calls += 1
        return DiscoveredMedia(
            container="video/quicktime, variant=iso",
            duration_ns=2_000_000_000,
            seekable=True,
            video_streams=self.video_streams,
            audio_streams=(),
        )


class FakeVideoClipper:
    """Writes controlled bytes and reports the range a real remux would have produced.

    The keyframe-aligned start snaps back to the second boundary at or before the request, which is
    what the fixture's one-second `gop-size` does in the pinned runtime; the frame-exact start is
    the request itself. Nothing here proves the media claim — `tests/integration/test_clip_video.py`
    owns that, by opening the file the real pipeline wrote.
    """

    def __init__(self) -> None:
        self.calls = 0
        self.plans: list[ClipPlan] = []

    async def clip(self, plan: ClipPlan) -> VideoClip:
        self.calls += 1
        self.plans.append(plan)
        plan.output_path.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"controlled-mp4")
        window = plan.window
        actual_start_ns = (
            window.start_ns // 1_000_000_000 * 1_000_000_000 if window.align_start_to_access_point else window.start_ns
        )
        return VideoClip(
            frame_count=(window.stop_ns - actual_start_ns) * 30 // 1_000_000_000,
            actual_start_ns=actual_start_ns,
            actual_end_ns=window.stop_ns,
            discontinuous=False,
            bus_outcome="eos",
            pipeline_final_state="NULL",
            gstreamer_version="1.28.2",
        )


def _provision(tmp_path):
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / "clip.mp4"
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
        "idempotency_key": "clip-operation",
        "source": {"uri": "workspace://inputs/clip.mp4", "expected_sha256": digest},
        "options": {"source_range": {"start_ns": 1_200_000_000, "end_ns": 1_800_000_000}},
        "execution": {"timeout_seconds": 10},
    }
    return payload | overrides


def _server(context, discoverer, clipper, artifact_store=None):
    return create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=discoverer,
        artifact_store=artifact_store or WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(video_clipper=clipper),
    )


@pytest.mark.anyio
async def test_clip_video_service_and_mcp_results_match(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    source_resolver = WorkspaceSourceResolver(max_source_bytes=1024)
    discoverer = FakeVideoDiscoverer()
    clipper = FakeVideoClipper()
    artifact_store = WorkspaceArtifactStore()
    direct_service = ClipVideoService(
        execution_context=context,
        source_resolver=source_resolver,
        discoverer=discoverer,
        artifact_store=artifact_store,
        idempotency_repository=InMemoryIdempotencyRepository(),
        video_clipper=clipper,
        capacity=MediaOperationCapacity(1),
    )
    payload = _request(context, digest, idempotency_key="direct-call")
    direct = await direct_service.clip(ClipVideoRequest.model_validate(payload))
    server = create_server(
        execution_context=context,
        source_resolver=source_resolver,
        media_discoverer=discoverer,
        artifact_store=artifact_store,
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(video_clipper=clipper),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("clip_video", _request(context, digest, idempotency_key="mcp-call"))

    through_mcp = ClipVideoResult.model_validate(response.structured_content)
    assert response.result_type == "complete"
    assert response.is_error is False
    assert through_mcp.model_dump(exclude={"operation_id", "metrics"}) == (
        direct.model_dump(exclude={"operation_id", "metrics"})
    )
    assert through_mcp.metrics.bus_outcome == direct.metrics.bus_outcome == "eos"
    assert through_mcp.metrics.pipeline_final_state == "NULL"


@pytest.mark.anyio
async def test_clip_video_defaults_to_keyframe_alignment_and_reports_the_drift(
    tmp_path,
) -> None:
    """The default is the lossless remux, and the start it really produced is a separate fact."""

    _, context, digest = _provision(tmp_path)
    clipper = FakeVideoClipper()
    server = _server(context, FakeVideoDiscoverer(), clipper)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("clip_video", _request(context, digest))

    result = ClipVideoResult.model_validate(response.structured_content)
    assert result.status == "ok"
    assert result.data is not None
    assert result.data.start_alignment == "keyframe"
    assert result.data.re_encoded is False
    assert result.data.requested_source_range.start_ns == 1_200_000_000
    assert result.data.actual_source_range.start_ns == 1_000_000_000
    assert result.data.start_drift_ns == -200_000_000
    assert result.data.audio_included is False
    assert clipper.plans[0].window.align_start_to_access_point is True
    assert clipper.plans[0].encoder is None
    assert result.pipeline is not None
    assert result.pipeline.encoder is None
    # Both passes are named, `fakesink` included: the lineage is what ran, not what wrote bytes.
    assert result.pipeline.elements == [
        "filesrc",
        "qtdemux",
        "h264parse",
        "fakesink",
        "mp4mux",
        "filesink",
    ]
    assert result.execution.configuration == ("h264-remux-video-only-mp4-keyframe-start-finite-video-poc-v1")
    # The artifact's applicable range is the range the bytes cover, not the one asked for.
    assert result.artifacts[0].source_range == result.data.actual_source_range
    assert result.artifacts[0].media_type == "video/mp4"


@pytest.mark.anyio
async def test_an_exact_clip_re_encodes_at_the_source_bitrate_and_says_so(
    tmp_path,
) -> None:
    """The encoder and its one setting travel in lineage, so re-encoded bytes are identifiable."""

    _, context, digest = _provision(tmp_path)
    clipper = FakeVideoClipper()
    server = _server(context, FakeVideoDiscoverer(), clipper)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "clip_video",
            _request(
                context,
                digest,
                options={
                    "source_range": {
                        "start_ns": 1_200_000_000,
                        "end_ns": 1_800_000_000,
                    },
                    "start_alignment": "exact",
                },
            ),
        )

    result = ClipVideoResult.model_validate(response.structured_content)
    assert result.status == "ok"
    assert result.data is not None
    assert result.data.start_alignment == "exact"
    assert result.data.re_encoded is True
    assert result.data.actual_source_range.start_ns == 1_200_000_000
    assert result.data.start_drift_ns == 0
    assert clipper.plans[0].encoder is not None
    assert clipper.plans[0].encoder.element == "openh264enc"
    assert clipper.plans[0].encoder.bitrate_bps == SOURCE_BITRATE_BPS
    assert result.pipeline is not None
    assert result.pipeline.encoder is not None
    assert result.pipeline.encoder.bitrate_bps == SOURCE_BITRATE_BPS
    assert "openh264enc" in result.pipeline.elements
    assert result.execution.configuration == (
        "openh264enc-source-bitrate-video-only-mp4-exact-start-finite-video-poc-v1"
    )


@pytest.mark.anyio
async def test_the_two_alignments_publish_different_artifacts_for_one_range(
    tmp_path,
) -> None:
    """Copied bytes and re-encoded bytes are never the same artifact."""

    _, context, digest = _provision(tmp_path)
    clipper = FakeVideoClipper()
    server = _server(context, FakeVideoDiscoverer(), clipper)
    exact_options = {
        "source_range": {"start_ns": 1_000_000_000, "end_ns": 1_800_000_000},
        "start_alignment": "exact",
    }
    keyframe_options = exact_options | {"start_alignment": "keyframe"}

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        keyframe_response = await client.call_tool(
            "clip_video",
            _request(context, digest, idempotency_key="keyframe", options=keyframe_options),
        )
        exact_response = await client.call_tool(
            "clip_video",
            _request(context, digest, idempotency_key="exact", options=exact_options),
        )

    keyframe = ClipVideoResult.model_validate(keyframe_response.structured_content)
    exact = ClipVideoResult.model_validate(exact_response.structured_content)
    # Identical requested and actual ranges — the alignment, the configuration, and the encoder are
    # the only differences, and they are enough to make the identity differ.
    assert keyframe.data is not None
    assert exact.data is not None
    assert keyframe.data.actual_source_range == exact.data.actual_source_range
    assert keyframe.artifacts[0].artifact_id != exact.artifacts[0].artifact_id
    assert keyframe.artifacts[0].uri != exact.artifacts[0].uri


@pytest.mark.anyio
async def test_an_exact_clip_is_refused_when_the_source_reports_no_bitrate(
    tmp_path,
) -> None:
    """A missing bitrate is not a bitrate, so nothing is encoded at an invented default."""

    _, context, digest = _provision(tmp_path)
    clipper = FakeVideoClipper()
    server = _server(
        context,
        FakeVideoDiscoverer(video_streams=(_video_stream(bitrate_bps=None),)),
        clipper,
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "clip_video",
            _request(
                context,
                digest,
                options={
                    "source_range": {"start_ns": 0, "end_ns": 1_000_000_000},
                    "start_alignment": "exact",
                },
            ),
        )

    result = ClipVideoResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "UNSUPPORTED_MEDIA"
    assert result.error.category == "media"
    assert clipper.calls == 0
    assert result.metrics.pipeline_final_state is None


@pytest.mark.anyio
async def test_a_keyframe_clip_needs_no_bitrate(tmp_path) -> None:
    """A remux encodes nothing, so an unreported source bitrate is irrelevant to it."""

    _, context, digest = _provision(tmp_path)
    clipper = FakeVideoClipper()
    server = _server(
        context,
        FakeVideoDiscoverer(video_streams=(_video_stream(bitrate_bps=None),)),
        clipper,
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("clip_video", _request(context, digest))

    result = ClipVideoResult.model_validate(response.structured_content)
    assert result.status == "ok"
    assert clipper.calls == 1


@pytest.mark.security
@pytest.mark.anyio
async def test_clip_video_checks_authorization_before_any_media_work(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    discoverer = FakeVideoDiscoverer()
    clipper = FakeVideoClipper()
    server = _server(context, discoverer, clipper)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "clip_video",
            _request(context, digest, workspace_id="unauthorized-workspace"),
        )

    result = ClipVideoResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "SOURCE_UNAVAILABLE"
    assert discoverer.calls == 0
    assert clipper.calls == 0


@pytest.mark.anyio
async def test_clip_video_rejects_a_range_past_the_source_duration(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    clipper = FakeVideoClipper()
    server = _server(context, FakeVideoDiscoverer(), clipper)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "clip_video",
            _request(
                context,
                digest,
                options={"source_range": {"start_ns": 0, "end_ns": 3_000_000_000}},
            ),
        )

    result = ClipVideoResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "UNSUPPORTED_MEDIA"
    assert clipper.calls == 0


@pytest.mark.anyio
async def test_clip_video_refuses_a_source_with_no_video_stream(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    clipper = FakeVideoClipper()
    server = _server(context, FakeVideoDiscoverer(video_streams=()), clipper)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("clip_video", _request(context, digest))

    result = ClipVideoResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "NO_VIDEO_STREAM"
    assert result.error.category == "media"
    assert clipper.calls == 0


@pytest.mark.anyio
async def test_clip_video_rejects_video_outside_the_operating_envelope(
    tmp_path,
) -> None:
    _, context, digest = _provision(tmp_path)
    clipper = FakeVideoClipper()
    server = _server(
        context,
        FakeVideoDiscoverer(video_streams=(_video_stream(width=4096, height=2160),)),
        clipper,
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("clip_video", _request(context, digest))

    result = ClipVideoResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "UNSUPPORTED_MEDIA"
    assert clipper.calls == 0


@pytest.mark.anyio
async def test_clip_video_replays_and_rejects_a_conflicting_request(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    discoverer = FakeVideoDiscoverer()
    clipper = FakeVideoClipper()
    server = _server(context, discoverer, clipper)
    request = _request(context, digest, idempotency_key="stable-key")

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        first_response = await client.call_tool("clip_video", request)
        replay_response = await client.call_tool("clip_video", request)
        conflict_response = await client.call_tool(
            "clip_video",
            request
            | {
                "options": {
                    "source_range": {
                        "start_ns": 1_200_000_000,
                        "end_ns": 1_800_000_000,
                    },
                    "start_alignment": "exact",
                }
            },
        )

    first = ClipVideoResult.model_validate(first_response.structured_content)
    replay = ClipVideoResult.model_validate(replay_response.structured_content)
    conflict = ClipVideoResult.model_validate(conflict_response.structured_content)
    assert replay == first
    assert discoverer.calls == 1
    assert clipper.calls == 1
    assert conflict.status == "error"
    assert conflict.error is not None
    assert conflict.error.code == "IDEMPOTENCY_CONFLICT"


@pytest.mark.anyio
async def test_clip_video_schema_requires_a_range_and_marks_artifact_write(
    tmp_path,
) -> None:
    _, context, _ = _provision(tmp_path)
    server = _server(context, FakeVideoDiscoverer(), FakeVideoClipper())

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    tool = tools["clip_video"]
    assert "idempotency_key" in tool.input_schema["required"]
    assert "options" in tool.input_schema["required"]
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is False
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.idempotent_hint is True
    assert tool.annotations.open_world_hint is False
    # A caller chooses a tool from its name and description alone, so the two facts it would
    # otherwise discover by being surprised have to be in that string: the artifact carries no
    # audio, and the default alignment returns more footage than was asked for.
    assert tool.description is not None
    assert "video-only" in tool.description
    assert "extract_audio" in tool.description
    # `StartAlignment`'s docstring sits after a `Literal` assignment, where the model cannot see it,
    # so the choice must be described on the field or it never reaches the caller.
    alignment = tool.input_schema["$defs"]["ClipVideoOptions"]["properties"]["start_alignment"]
    assert "keyframe" in alignment["description"]
    assert "re-encod" in alignment["description"]


@pytest.mark.anyio
async def test_clip_video_reports_monotonic_request_progress(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    server = _server(context, FakeVideoDiscoverer(), FakeVideoClipper())
    updates: list[tuple[float, float | None, str | None]] = []

    async def record_progress(progress: float, total: float | None, message: str | None) -> None:
        updates.append((progress, total, message))

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "clip_video",
            _request(context, digest),
            progress_callback=record_progress,
        )

    result = ClipVideoResult.model_validate(response.structured_content)
    assert result.status == "ok"
    assert [progress for progress, _, _ in updates] == [0, 25, 40, 90, 100]
    assert all(total == 100 for _, total, _ in updates)


@pytest.mark.anyio
async def test_clip_video_is_not_registered_without_a_clipper(tmp_path) -> None:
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

    assert "clip_video" not in names


def test_clip_video_requires_its_artifact_dependencies_together(tmp_path) -> None:
    _, context, _ = _provision(tmp_path)

    with pytest.raises(ValueError):
        create_server(
            execution_context=context,
            source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
            media_discoverer=FakeVideoDiscoverer(),
            idempotency_repository=InMemoryIdempotencyRepository(),
            media_adapters=MediaAdapters(video_clipper=FakeVideoClipper()),
        )
