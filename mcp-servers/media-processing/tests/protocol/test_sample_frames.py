# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

from hashlib import sha256
from pathlib import Path

import anyio
import pytest
from mcp import Client

from media_mcp.artifacts.read import WorkspaceArtifactReader
from media_mcp.artifacts.workspace import ArtifactStoreError, WorkspaceArtifactStore
from media_mcp.contracts.frames import SampleFramesRequest, SampleFramesResult
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.mcp.server import PROTOCOL_VERSION, MediaAdapters, create_server
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.discover import DiscoveredMedia, DiscoveredVideoStream
from media_mcp.pipelines.frames import (
    FrameSampling,
    FrameSamplingCancelled,
    FrameSamplingError,
    FrameSelection,
    SampledFrameOutput,
)
from media_mcp.pipelines.sample_frames import SampleFramesService
from media_mcp.sources.workspace import WorkspaceSourceResolver


class FakeVideoDiscoverer:
    def __init__(
        self,
        *,
        video_streams: tuple[DiscoveredVideoStream, ...] | None = None,
    ) -> None:
        self.calls = 0
        self.video_streams = video_streams or (
            DiscoveredVideoStream(
                index=0,
                codec="video/x-h264",
                width=320,
                height=240,
                frame_rate_numerator=30,
                frame_rate_denominator=1,
                pixel_aspect_ratio_numerator=1,
                pixel_aspect_ratio_denominator=1,
            ),
        )

    async def discover(self, source_path: Path, timeout_seconds: float) -> DiscoveredMedia:
        self.calls += 1
        return DiscoveredMedia(
            container="video/quicktime, variant=iso",
            duration_ns=2_000_000_000,
            seekable=True,
            video_streams=self.video_streams,
            audio_streams=(),
        )


class FakeFrameSampler:
    """Answers the selection it was handed, so the service's own mode dispatch is what is under test.

    Interval mode reaches every requested instant exactly. Keyframe mode is told which timestamps to
    treat as access points, and reports the prefix and the truncation an adapter would.
    """

    def __init__(self, access_points_ns: tuple[int, ...] = (0, 1_000_000_000)) -> None:
        self.calls = 0
        self.selections: list[FrameSelection] = []
        self._access_points_ns = access_points_ns

    async def sample(
        self,
        source_path: Path,
        output_paths: tuple[Path, ...],
        selection: FrameSelection,
        stream_index: int,
        output_width: int,
        output_height: int,
        timeout_seconds: float,
    ) -> FrameSampling:
        self.calls += 1
        self.selections.append(selection)
        chosen = (
            [(target_ns, target_ns, None) for target_ns in selection.targets_ns]
            if selection.mode == "interval"
            else [
                (None, pts_ns, True)
                for pts_ns in self._access_points_ns
                if selection.start_ns <= pts_ns < selection.end_ns
            ]
        )
        truncated = len(chosen) > selection.max_frames
        frames = []
        for index, (target_ns, source_ns, access_point) in enumerate(chosen[: selection.max_frames]):
            output_paths[index].write_bytes(b"\xff\xd8controlled-jpeg-" + str(index).encode() + b"\xff\xd9")
            frames.append(
                SampledFrameOutput(
                    target_pts_ns=target_ns,
                    source_pts_ns=source_ns,
                    source_duration_ns=33_333_333,
                    width=output_width,
                    height=output_height,
                    output_index=index,
                    is_access_point=access_point,
                )
            )
        return FrameSampling(
            frames=tuple(frames),
            decoded_frame_count=len(frames),
            bus_outcome="eos",
            pipeline_final_state="NULL",
            gstreamer_version="1.28.2",
            truncated=truncated,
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


def _request_payload(workspace_id: str, digest: str, key: str) -> dict[str, object]:
    return {
        "workspace_id": workspace_id,
        "idempotency_key": key,
        "source": {
            "uri": "workspace://inputs/clip.mp4",
            "expected_sha256": digest,
        },
        "options": {
            "source_range": {"start_ns": 0, "end_ns": 1_000_000_000},
            "interval_ns": 500_000_000,
            "max_frames": 2,
        },
        "execution": {"timeout_seconds": 10},
    }


def _service(context, discoverer, sampler, repository=None, capacity=None) -> SampleFramesService:
    return SampleFramesService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=discoverer,
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=repository or InMemoryIdempotencyRepository(),
        frame_sampler=sampler,
        capacity=capacity or MediaOperationCapacity(1),
    )


def _server(context, discoverer, sampler, repository=None):
    return create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=discoverer,
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=repository or InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(frame_sampler=sampler),
    )


@pytest.mark.anyio
async def test_sample_frames_service_and_mcp_results_match(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    discoverer = FakeVideoDiscoverer()
    sampler = FakeFrameSampler()
    direct_payload = _request_payload(context.workspace_handle.workspace_id, digest, "direct-call")
    direct = await _service(context, discoverer, sampler).sample(SampleFramesRequest.model_validate(direct_payload))
    mcp_payload = _request_payload(context.workspace_handle.workspace_id, digest, "mcp-call")

    async with Client(_server(context, discoverer, sampler), mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("sample_frames", mcp_payload)

    through_mcp = SampleFramesResult.model_validate(response.structured_content)
    assert response.result_type == "complete"
    assert response.is_error is False
    assert through_mcp.model_dump(exclude={"operation_id", "metrics"}) == (
        direct.model_dump(exclude={"operation_id", "metrics"})
    )
    assert through_mcp.metrics.bus_outcome == direct.metrics.bus_outcome == "eos"
    assert through_mcp.metrics.pipeline_final_state == (direct.metrics.pipeline_final_state) == "NULL"


@pytest.mark.anyio
async def test_keyframe_mode_results_survive_translation_to_the_caller(tmp_path) -> None:
    """The nulls and the prefix flag reach the caller, through the handler and the result schema.

    Every field this mode changed is one the advertised output schema re-validates on the way out, so
    a nullable field the model widened but the schema did not would fail here as a tool error rather
    than as a schema complaint. The direct call is compared against the dispatched one because that
    equivalence is where a translation dropping a mode, an interval, or the truncation shows up.
    """
    _, context, digest = _provision(tmp_path)
    discoverer = FakeVideoDiscoverer()
    sampler = FakeFrameSampler()

    def keyframe_payload(key: str, max_frames: int) -> dict[str, object]:
        payload = _request_payload(context.workspace_handle.workspace_id, digest, key)
        options = payload["options"]
        assert isinstance(options, dict)
        options["mode"] = "keyframe"
        options.pop("interval_ns")
        options["max_frames"] = max_frames
        options["source_range"] = {"start_ns": 0, "end_ns": 2_000_000_000}
        return payload

    direct = await _service(context, discoverer, sampler).sample(
        SampleFramesRequest.model_validate(keyframe_payload("direct-keyframe", 4))
    )
    async with Client(_server(context, discoverer, sampler), mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("sample_frames", keyframe_payload("mcp-keyframe", 4))
        cut_response = await client.call_tool("sample_frames", keyframe_payload("mcp-keyframe-cut", 1))

    through_mcp = SampleFramesResult.model_validate(response.structured_content)
    cut = SampleFramesResult.model_validate(cut_response.structured_content)
    assert through_mcp.model_dump(exclude={"operation_id", "metrics"}) == (
        direct.model_dump(exclude={"operation_id", "metrics"})
    )
    assert through_mcp.data is not None
    assert through_mcp.data.mode == "keyframe"
    assert through_mcp.data.interval_ns is None
    assert through_mcp.data.truncated is False
    assert [frame.target_pts_ns for frame in through_mcp.data.frames] == [None, None]
    assert [frame.is_access_point for frame in through_mcp.data.frames] == [True, True]
    assert [frame.source_pts_ns for frame in through_mcp.data.frames] == [
        0,
        1_000_000_000,
    ]
    # The ceiling cut the second access point off, and the reply says so rather than looking
    # complete. The service stages room for the whole ceiling because the count is the source's.
    assert cut.data is not None
    assert cut.data.truncated is True
    assert [frame.source_pts_ns for frame in cut.data.frames] == [0]
    assert [selection.output_count for selection in sampler.selections] == [4, 4, 1]
    assert [selection.targets_ns for selection in sampler.selections] == [(), (), ()]


@pytest.mark.anyio
async def test_provenance_round_trips_to_the_producing_reference(tmp_path) -> None:
    """Every frame this tool published reads back as the exact reference it returned.

    The round trip is what makes a downstream tool's evidence trustworthy: the reader rebuilds the
    reference from what publication recorded, so if `sample_frames` declared the wrong range, the
    wrong media type, or the wrong identity, the two sides disagree here. Comparing the whole model
    rather than a field is deliberate — a new field on `ArtifactRef` that publication forgets to
    record must fail this test rather than slip through.
    """
    _, context, digest = _provision(tmp_path)
    result = await _service(context, FakeVideoDiscoverer(), FakeFrameSampler()).sample(
        SampleFramesRequest.model_validate(_request_payload(context.workspace_handle.workspace_id, digest, "publish"))
    )
    assert result.status == "ok"
    assert result.data is not None
    reader = WorkspaceArtifactReader()

    assert result.source is not None
    for frame in result.data.frames:
        async with reader.lease(
            context,
            artifact_uri=frame.artifact.uri,
            expected_sha256=frame.artifact.sha256,
        ) as resolved:
            assert resolved.reference == frame.artifact
            assert len(resolved.path.read_bytes()) == frame.artifact.size_bytes
            # The frame's own evidence and the record agree about which instant these bytes show,
            # which is the property a captioning or detection result will cite.
            assert resolved.provenance.source_range.start_ns == frame.source_pts_ns
            assert resolved.provenance.source.source_id == result.source.source_id
            assert resolved.provenance.tool_contract == "sample_frames@0.1.0"


@pytest.mark.anyio
async def test_sample_frames_listing_is_deterministic_and_conservative(tmp_path) -> None:
    _, context, _ = _provision(tmp_path)
    server = _server(context, FakeVideoDiscoverer(), FakeFrameSampler())

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        first = await client.list_tools()
        second = await client.list_tools()

    assert [tool.name for tool in first.tools] == [tool.name for tool in second.tools]
    tools = {tool.name: tool for tool in first.tools}
    assert list(tools) == [
        "list_workspace_inputs",
        "probe_video",
        "probe_audio",
        "sample_frames",
    ]
    tool = tools["sample_frames"]
    assert {"idempotency_key", "source", "options"} <= set(tool.input_schema["required"])
    # The workspace is advertised and not required: a server serves exactly one, and an agent that can
    # only read the tool list has no way to discover its identifier.
    assert "workspace_id" not in tool.input_schema["required"]
    assert "workspace_id" in tool.input_schema["properties"]
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is False
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.idempotent_hint is True
    assert tool.annotations.open_world_hint is False
    assert "representative" not in (tool.description or "").lower()
    assert "scene" not in (tool.description or "").lower()
    # Tool selection happens from the description alone, and this tool's cost model is the fact a
    # caller otherwise meets as a thirty-second call for one image. The generated block in
    # docs/using/tool-api.md is this same string, so stating it here states it everywhere.
    assert tool.description is not None
    assert "range rather than the number of images" in tool.description
    assert "1280x720" in tool.description
    # The second selection mode is only discoverable from this string, and a caller who reads
    # "keyframe" here must not read it as a scene or representative-frame claim.
    assert "codec access point" in tool.description
    assert {"interval", "keyframe"} == set(
        tool.input_schema["$defs"]["SampleFramesOptions"]["properties"]["mode"]["enum"]
    )


@pytest.mark.security
@pytest.mark.anyio
async def test_sample_frames_authorizes_and_checksums_before_backend(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    discoverer = FakeVideoDiscoverer()
    sampler = FakeFrameSampler()
    server = _server(context, discoverer, sampler)

    denied_payload = _request_payload("unauthorized-workspace", digest, "denied")
    checksum_payload = _request_payload(context.workspace_handle.workspace_id, "0" * 64, "checksum")
    async with Client(server, mode=PROTOCOL_VERSION) as client:
        denied_response = await client.call_tool("sample_frames", denied_payload)
        checksum_response = await client.call_tool("sample_frames", checksum_payload)

    denied = SampleFramesResult.model_validate(denied_response.structured_content)
    checksum = SampleFramesResult.model_validate(checksum_response.structured_content)
    assert denied.error is not None and denied.error.code == "SOURCE_UNAVAILABLE"
    assert checksum.error is not None
    assert checksum.error.code == "SOURCE_CHECKSUM_MISMATCH"
    assert discoverer.calls == 0
    assert sampler.calls == 0


@pytest.mark.anyio
async def test_sample_frames_rejects_stream_and_profile_before_pipeline(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    oversized_stream = DiscoveredVideoStream(
        index=0,
        codec="video/x-h264",
        width=3840,
        height=2160,
        frame_rate_numerator=30,
        frame_rate_denominator=1,
        pixel_aspect_ratio_numerator=1,
        pixel_aspect_ratio_denominator=1,
    )
    sampler = FakeFrameSampler()
    oversized_payload = _request_payload(context.workspace_handle.workspace_id, digest, "oversized")
    oversized_result = await _service(
        context,
        FakeVideoDiscoverer(video_streams=(oversized_stream,)),
        sampler,
    ).sample(SampleFramesRequest.model_validate(oversized_payload))

    invalid_stream_payload = _request_payload(context.workspace_handle.workspace_id, digest, "invalid-stream")
    options = invalid_stream_payload["options"]
    assert isinstance(options, dict)
    options["stream_index"] = 1
    invalid_stream_result = await _service(context, FakeVideoDiscoverer(), sampler).sample(
        SampleFramesRequest.model_validate(invalid_stream_payload)
    )

    assert oversized_result.error is not None
    assert oversized_result.error.code == "UNSUPPORTED_MEDIA"
    assert invalid_stream_result.error is not None
    assert invalid_stream_result.error.code == "NO_VIDEO_STREAM"
    assert sampler.calls == 0


@pytest.mark.anyio
async def test_sample_frames_rejects_unproven_nonzero_stream_selection(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    streams = tuple(
        DiscoveredVideoStream(
            index=index,
            codec="video/x-h264",
            width=320,
            height=240,
            frame_rate_numerator=30,
            frame_rate_denominator=1,
            pixel_aspect_ratio_numerator=1,
            pixel_aspect_ratio_denominator=1,
        )
        for index in range(2)
    )
    sampler = FakeFrameSampler()
    payload = _request_payload(context.workspace_handle.workspace_id, digest, "nonzero-stream")
    options = payload["options"]
    assert isinstance(options, dict)
    options["stream_index"] = 1

    result = await _service(
        context,
        FakeVideoDiscoverer(video_streams=streams),
        sampler,
    ).sample(SampleFramesRequest.model_validate(payload))

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "UNSUPPORTED_MEDIA"
    assert sampler.calls == 0


@pytest.mark.anyio
async def test_sample_frames_reports_monotonic_request_progress(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    updates: list[tuple[float, float | None, str | None]] = []

    async def record_progress(progress: float, total: float | None, message: str | None) -> None:
        updates.append((progress, total, message))

    async with Client(
        _server(context, FakeVideoDiscoverer(), FakeFrameSampler()),
        mode=PROTOCOL_VERSION,
    ) as client:
        response = await client.call_tool(
            "sample_frames",
            _request_payload(context.workspace_handle.workspace_id, digest, "progress"),
            progress_callback=record_progress,
        )

    result = SampleFramesResult.model_validate(response.structured_content)
    assert result.status == "ok"
    assert [progress for progress, _, _ in updates] == [0, 25, 40, 90, 100]
    assert all(total == 100 for _, total, _ in updates)


@pytest.mark.anyio
async def test_sample_frames_replays_and_rejects_conflicting_request(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    discoverer = FakeVideoDiscoverer()
    sampler = FakeFrameSampler()
    server = _server(context, discoverer, sampler)
    payload = _request_payload(context.workspace_handle.workspace_id, digest, "stable-key")

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        first_response = await client.call_tool("sample_frames", payload)
        replay_response = await client.call_tool("sample_frames", payload)
        conflict_payload = _request_payload(context.workspace_handle.workspace_id, digest, "stable-key")
        options = conflict_payload["options"]
        assert isinstance(options, dict)
        options["interval_ns"] = 250_000_000
        conflict_response = await client.call_tool("sample_frames", conflict_payload)

    first = SampleFramesResult.model_validate(first_response.structured_content)
    replay = SampleFramesResult.model_validate(replay_response.structured_content)
    conflict = SampleFramesResult.model_validate(conflict_response.structured_content)
    assert replay == first
    assert discoverer.calls == 1
    assert sampler.calls == 1
    assert conflict.status == "error"
    assert conflict.operation_id == first.operation_id
    assert conflict.error is not None
    assert conflict.error.code == "IDEMPOTENCY_CONFLICT"
    assert conflict.source is None


@pytest.mark.anyio
async def test_sample_frames_batch_failure_exposes_no_artifacts(tmp_path) -> None:
    class FailingBatchStore(WorkspaceArtifactStore):
        async def finalize_many(self, context, artifacts):
            raise ArtifactStoreError("injected batch finalization failure")

    workspace_root, context, digest = _provision(tmp_path)
    service = SampleFramesService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(),
        artifact_store=FailingBatchStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        frame_sampler=FakeFrameSampler(),
        capacity=MediaOperationCapacity(1),
    )
    result = await service.sample(
        SampleFramesRequest.model_validate(
            _request_payload(context.workspace_handle.workspace_id, digest, "batch-failure")
        )
    )

    assert result.status == "error"
    assert result.data is None
    assert result.artifacts == []
    assert result.error is not None
    assert result.error.code == "ARTIFACT_WRITE_FAILED"
    assert result.metrics.bus_outcome == "eos"
    assert result.metrics.pipeline_final_state == "NULL"
    artifact_root = workspace_root / "artifacts"
    assert list(artifact_root.rglob("*.jpg")) == []
    assert list(artifact_root.rglob("*.partial")) == []


@pytest.mark.anyio
async def test_sample_frames_concurrent_same_key_shares_one_execution(tmp_path) -> None:
    class CoordinatedRepository(InMemoryIdempotencyRepository):
        def __init__(self) -> None:
            super().__init__()
            self.waiter_reserved = anyio.Event()

        async def reserve(self, scope, request_hash, operation_id):
            reservation = await super().reserve(scope, request_hash, operation_id)
            if not reservation.owner:
                self.waiter_reserved.set()
            return reservation

    class CoordinatedSampler(FakeFrameSampler):
        def __init__(self) -> None:
            super().__init__()
            self.started = anyio.Event()
            self.release = anyio.Event()

        async def sample(self, *args, **kwargs):
            self.started.set()
            await self.release.wait()
            return await super().sample(*args, **kwargs)

    _, context, digest = _provision(tmp_path)
    sampler = CoordinatedSampler()
    repository = CoordinatedRepository()
    service = _service(context, FakeVideoDiscoverer(), sampler, repository)
    request = SampleFramesRequest.model_validate(
        _request_payload(context.workspace_handle.workspace_id, digest, "concurrent-operation")
    )
    results: list[SampleFramesResult] = []

    async def run_sampling() -> None:
        results.append(await service.sample(request))

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run_sampling)
        await sampler.started.wait()
        task_group.start_soon(run_sampling)
        await repository.waiter_reserved.wait()
        sampler.release.set()

    assert sampler.calls == 1
    assert len(results) == 2
    assert results[0] == results[1]
    assert results[0].status == "ok"


@pytest.mark.security
@pytest.mark.anyio
async def test_sample_frames_rejects_excess_capacity_and_releases_slot(tmp_path) -> None:
    class BlockingSampler(FakeFrameSampler):
        def __init__(self) -> None:
            super().__init__()
            self.started = anyio.Event()
            self.release = anyio.Event()

        async def sample(self, *args, **kwargs):
            self.started.set()
            await self.release.wait()
            return await super().sample(*args, **kwargs)

    _, context, digest = _provision(tmp_path)
    sampler = BlockingSampler()
    service = _service(
        context,
        FakeVideoDiscoverer(),
        sampler,
        capacity=MediaOperationCapacity(1),
    )
    active_request = SampleFramesRequest.model_validate(
        _request_payload(context.workspace_handle.workspace_id, digest, "active")
    )
    excess_request = SampleFramesRequest.model_validate(
        _request_payload(context.workspace_handle.workspace_id, digest, "excess")
    )
    follow_up_request = SampleFramesRequest.model_validate(
        _request_payload(context.workspace_handle.workspace_id, digest, "follow-up")
    )

    excess = None
    async with anyio.create_task_group() as task_group:
        task_group.start_soon(
            lambda: service.sample(active_request),
        )
        await sampler.started.wait()
        excess = await service.sample(excess_request)
        sampler.release.set()

    assert excess is not None
    assert excess.status == "error"
    assert excess.error is not None
    assert excess.error.code == "CAPACITY_EXCEEDED"
    assert excess.error.retryable is True
    assert sampler.calls == 1

    healthy = await service.sample(follow_up_request)
    assert healthy.status == "ok"
    assert sampler.calls == 2


@pytest.mark.anyio
async def test_sample_frames_owner_failure_does_not_strand_waiter(tmp_path) -> None:
    class CoordinatedRepository(InMemoryIdempotencyRepository):
        def __init__(self) -> None:
            super().__init__()
            self.waiter_reserved = anyio.Event()

        async def reserve(self, scope, request_hash, operation_id):
            reservation = await super().reserve(scope, request_hash, operation_id)
            if not reservation.owner:
                self.waiter_reserved.set()
            return reservation

    class FailOnceSampler(FakeFrameSampler):
        def __init__(self) -> None:
            super().__init__()
            self.attempts = 0
            self.started = anyio.Event()
            self.release = anyio.Event()

        async def sample(self, *args, **kwargs):
            self.attempts += 1
            if self.attempts == 1:
                self.started.set()
                await self.release.wait()
                raise RuntimeError("injected owner failure")
            return await super().sample(*args, **kwargs)

    _, context, digest = _provision(tmp_path)
    sampler = FailOnceSampler()
    repository = CoordinatedRepository()
    service = _service(context, FakeVideoDiscoverer(), sampler, repository)
    request = SampleFramesRequest.model_validate(
        _request_payload(context.workspace_handle.workspace_id, digest, "owner-failure")
    )
    results: list[SampleFramesResult] = []
    failures: list[RuntimeError] = []

    async def run_sampling() -> None:
        try:
            results.append(await service.sample(request))
        except RuntimeError as error:
            failures.append(error)

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run_sampling)
        await sampler.started.wait()
        task_group.start_soon(run_sampling)
        await repository.waiter_reserved.wait()
        sampler.release.set()

    replay = await service.sample(request)
    assert len(failures) == 1
    assert len(results) == 1
    assert results[0].status == "ok"
    assert replay == results[0]
    assert sampler.attempts == 2
    assert sampler.calls == 1


@pytest.mark.anyio
async def test_sample_frames_unexpected_owner_failure_retries_waiter_and_replays(
    tmp_path,
) -> None:
    class CoordinatedRepository(InMemoryIdempotencyRepository):
        def __init__(self) -> None:
            super().__init__()
            self.waiter_reserved = anyio.Event()
            self.reservations: list[bool] = []

        async def reserve(self, scope, request_hash, operation_id):
            reservation = await super().reserve(scope, request_hash, operation_id)
            self.reservations.append(reservation.owner)
            if not reservation.owner:
                self.waiter_reserved.set()
            return reservation

    class FailOnceFrameSampler(FakeFrameSampler):
        def __init__(self) -> None:
            super().__init__()
            self.attempts = 0
            self.started = anyio.Event()
            self.release = anyio.Event()

        async def sample(self, *args, **kwargs):
            self.attempts += 1
            if self.attempts == 1:
                self.started.set()
                await self.release.wait()
                raise RuntimeError("injected unexpected sampler failure")
            return await super().sample(*args, **kwargs)

    _, context, digest = _provision(tmp_path)
    sampler = FailOnceFrameSampler()
    repository = CoordinatedRepository()
    service = _service(context, FakeVideoDiscoverer(), sampler, repository)
    request = SampleFramesRequest.model_validate(
        _request_payload(context.workspace_handle.workspace_id, digest, "unexpected-owner-failure")
    )
    owner_errors: list[RuntimeError] = []
    waiter_results: list[SampleFramesResult] = []

    async def run_owner() -> None:
        try:
            await service.sample(request)
        except RuntimeError as error:
            owner_errors.append(error)

    async def run_waiter() -> None:
        waiter_results.append(await service.sample(request))

    with anyio.fail_after(5):
        async with anyio.create_task_group() as task_group:
            task_group.start_soon(run_owner)
            await sampler.started.wait()
            task_group.start_soon(run_waiter)
            await repository.waiter_reserved.wait()
            sampler.release.set()

    replay = await service.sample(request)
    assert [str(error) for error in owner_errors] == ["injected unexpected sampler failure"]
    assert len(waiter_results) == 1
    assert waiter_results[0].status == "ok"
    assert replay == waiter_results[0]
    assert sampler.attempts == 2
    assert sampler.calls == 1
    # Owner, waiter, the waiter's retry as owner after the abandoned reservation was
    # retried rather than inherited, and the replay as a waiter on the stored result.
    assert repository.reservations == [True, False, True, False]


@pytest.mark.security
@pytest.mark.anyio
async def test_sample_frames_timeout_replays_cleanup_and_allows_follow_up(
    tmp_path,
) -> None:
    class TimeoutOnceSampler(FakeFrameSampler):
        def __init__(self) -> None:
            super().__init__()
            self.attempts = 0

        async def sample(self, *args, **kwargs):
            self.attempts += 1
            if self.attempts == 1:
                output_paths = args[1]
                output_paths[0].write_bytes(b"incomplete-jpeg")
                raise FrameSamplingError(
                    "DEADLINE_EXCEEDED",
                    "Frame sampling exceeded its deadline.",
                    retryable=True,
                    pipeline_final_state="NULL",
                    gstreamer_version="1.28.2",
                )
            return await super().sample(*args, **kwargs)

    workspace_root, context, digest = _provision(tmp_path)
    sampler = TimeoutOnceSampler()
    service = _service(context, FakeVideoDiscoverer(), sampler)
    timed_out_request = SampleFramesRequest.model_validate(
        _request_payload(context.workspace_handle.workspace_id, digest, "timeout")
    )

    timed_out = await service.sample(timed_out_request)
    replay = await service.sample(timed_out_request)

    assert timed_out.status == "error"
    assert timed_out.error is not None
    assert timed_out.error.code == "DEADLINE_EXCEEDED"
    assert timed_out.artifacts == []
    assert timed_out.metrics.pipeline_final_state == "NULL"
    assert timed_out.pipeline is not None
    assert replay == timed_out
    artifact_root = workspace_root / "artifacts"
    assert list(artifact_root.rglob("*.jpg")) == []
    assert list(artifact_root.rglob("*.partial")) == []

    healthy_request = SampleFramesRequest.model_validate(
        _request_payload(context.workspace_handle.workspace_id, digest, "after-timeout")
    )
    healthy = await service.sample(healthy_request)
    assert healthy.status == "ok"
    assert sampler.attempts == 2


@pytest.mark.anyio
async def test_sample_frames_cancellation_replays_cleanup_and_allows_follow_up(
    tmp_path,
) -> None:
    class CancelOnceSampler(FakeFrameSampler):
        def __init__(self) -> None:
            super().__init__()
            self.attempts = 0
            self.started = anyio.Event()

        async def sample(self, *args, **kwargs):
            self.attempts += 1
            if self.attempts == 1:
                output_paths = args[1]
                output_paths[0].write_bytes(b"incomplete-jpeg")
                self.started.set()
                try:
                    await anyio.sleep_forever()
                except anyio.get_cancelled_exc_class() as cancelled:
                    raise FrameSamplingCancelled(
                        cancelled,
                        pipeline_final_state="NULL",
                        gstreamer_version="1.28.2",
                    ) from cancelled
            return await super().sample(*args, **kwargs)

    workspace_root, context, digest = _provision(tmp_path)
    sampler = CancelOnceSampler()
    service = _service(context, FakeVideoDiscoverer(), sampler)
    cancelled_request = SampleFramesRequest.model_validate(
        _request_payload(context.workspace_handle.workspace_id, digest, "cancelled")
    )
    scope_ready = anyio.Event()
    finished = anyio.Event()
    cancel_scope: anyio.CancelScope | None = None

    async def run_sampling() -> None:
        nonlocal cancel_scope
        with anyio.CancelScope() as scope:
            cancel_scope = scope
            scope_ready.set()
            await service.sample(cancelled_request)
        finished.set()

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run_sampling)
        await scope_ready.wait()
        await sampler.started.wait()
        assert cancel_scope is not None
        cancel_scope.cancel()
        await finished.wait()

    replay = await service.sample(cancelled_request)
    assert replay.status == "cancelled"
    assert replay.error is not None
    assert replay.error.code is None
    assert replay.artifacts == []
    assert replay.metrics.pipeline_final_state == "NULL"
    assert replay.pipeline is not None
    artifact_root = workspace_root / "artifacts"
    assert list(artifact_root.rglob("*.jpg")) == []
    assert list(artifact_root.rglob("*.partial")) == []

    healthy_request = SampleFramesRequest.model_validate(
        _request_payload(context.workspace_handle.workspace_id, digest, "after-cancellation")
    )
    healthy = await service.sample(healthy_request)
    assert healthy.status == "ok"
    assert sampler.attempts == 2


@pytest.mark.anyio
async def test_a_client_abandoning_a_call_cancels_the_operation_it_started(tmp_path) -> None:
    """Cancellation entering through the client API, across the handler and result translation.

    Every other cancellation test here drives the service directly, so none covers the handler, the
    result translation, or what the caller receives. This one does, and the replay is the observable:
    a cancelled call returns nothing by design, so the recorded result is the only evidence the
    operation ended as a cancellation rather than being dropped, and it is what a later call with the
    same key must return.

    **It proves nothing about the wire.** The in-process client uses the SDK's `DirectDispatcher`,
    which invokes the handler in the caller's own task, so cancelling here cancels the handler
    directly and no `notifications/cancelled` is ever sent. Seeding the SDK's peer-cancel mode to
    `signal` leaves this test passing, which is how that was established. Whether a client can cancel
    an in-flight call over stdio is unproven.
    """

    class BlockingSampler(FakeFrameSampler):
        def __init__(self) -> None:
            super().__init__()
            self.started = anyio.Event()

        async def sample(self, *args, **kwargs) -> FrameSampling:  # pyright: ignore[reportReturnType]  # only a cancellation ends it, and that raises
            self.started.set()
            try:
                await anyio.sleep_forever()
            except anyio.get_cancelled_exc_class() as cancelled:
                raise FrameSamplingCancelled(
                    cancelled,
                    pipeline_final_state="NULL",
                    gstreamer_version="1.28.2",
                ) from cancelled

    class RecordingRepository(InMemoryIdempotencyRepository):
        """Signals when a terminal result lands, so the replay below is not a race."""

        def __init__(self) -> None:
            super().__init__()
            self.recorded = anyio.Event()

        async def complete(self, reservation, result) -> None:
            await super().complete(reservation, result)
            self.recorded.set()

    workspace_root, context, digest = _provision(tmp_path)
    sampler = BlockingSampler()
    repository = RecordingRepository()
    payload = _request_payload(context.workspace_handle.workspace_id, digest, "client-abandoned")
    server = _server(context, FakeVideoDiscoverer(), sampler, repository)
    returned: list[object] = []

    async with Client(server, mode=PROTOCOL_VERSION) as client:

        async def call() -> None:
            returned.append(await client.call_tool("sample_frames", payload))

        async with anyio.create_task_group() as calls:
            calls.start_soon(call)
            await sampler.started.wait()
            calls.cancel_scope.cancel()

        # A generous deadlock breaker, not a timing assertion: if the abandon ever stops reaching
        # the handler, this fails at a named node instead of hanging the suite.
        with anyio.fail_after(10):
            await repository.recorded.wait()
        replay_response = await client.call_tool("sample_frames", payload)

    assert returned == [], "an abandoned call delivers no payload to its caller"

    replay = SampleFramesResult.model_validate(replay_response.structured_content)
    assert replay.status == "cancelled"
    assert replay.error is not None and replay.error.code is None
    assert replay.artifacts == []
    assert replay.metrics.pipeline_final_state == "NULL"
    assert replay_response.is_error is True
    assert replay_response.result_type == "complete"
    artifact_root = workspace_root / "artifacts"
    assert list(artifact_root.rglob("*.jpg")) == []
    assert list(artifact_root.rglob("*.partial")) == []
