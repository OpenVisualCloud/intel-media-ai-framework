# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
"""What a failed or cancelled chunking run leaves behind, which must be nothing at all.

Four things are asserted for every abnormal path, because each catches a different failure: the bus
outcome, the terminal pipeline state, the lifecycle callback sequence, and the absence of a staged or
final artifact. All four are reported by the controller under test, so one observation it cannot
author is added — the native state of every pipeline still alive after a forced collection.

**Publication is all or nothing, and that is the claim here.** The muxer writes every fragment into a
private staging file and the store gives the whole set workspace URIs in one transaction, so a run
that fails after writing real bytes for two chunks publishes neither. A retry under the same
idempotency key repeats the whole operation; there is no per-chunk resumption, and nothing in a
result pretends otherwise.
"""

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison
# `gi.require_version` has to run before each `gi.repository` import, so the imports sit in the
# helpers that need them.
# pylint: disable=import-outside-toplevel

import gc
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from threading import Event

import anyio
import pytest
from anyio import to_thread

from media_mcp.artifacts.workspace import ArtifactStoreError, WorkspaceArtifactStore
from media_mcp.contracts.chunk import ChunkVideoRequest
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.chunk import ChunkPlan, VideoChunking, VideoChunkingError
from media_mcp.pipelines.chunk_video import ChunkVideoService
from media_mcp.pipelines.gst_chunk import GstVideoChunker
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.sources.workspace import WorkspaceSourceResolver

FIXTURE = Path(__file__).parents[1] / "media" / "h264-aac-2s.mp4"
SECOND = 1_000_000_000


def _live_pipeline_states() -> list[str]:
    """Reads the actual state off every pipeline object still alive in this process.

    Everything else this file asserts about teardown comes from the lifecycle controller's own
    report, and a report announced without the transition behind it would leave all of those
    passing while the pipelines stayed alive.
    """
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    gc.collect()
    return [pipeline.current_state.value_nick for pipeline in gc.get_objects() if isinstance(pipeline, Gst.Pipeline)]


def _provision(tmp_path, chunker, idempotency_key: str, artifact_store=None):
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
    service = ChunkVideoService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        discoverer=GstPbutilsMediaDiscoverer(),
        artifact_store=artifact_store or WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        video_chunker=chunker,
        capacity=MediaOperationCapacity(1),
    )
    request = ChunkVideoRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": idempotency_key,
            "source": {
                "uri": f"workspace://inputs/{FIXTURE.name}",
                "expected_sha256": digest,
            },
            "options": {"target_chunk_duration_ns": SECOND},
            "execution": {"timeout_seconds": 30},
        }
    )
    return workspace_root, service, request


def _no_artifact_survives(workspace_root: Path) -> None:
    artifact_root = workspace_root / "artifacts"
    assert list(artifact_root.rglob("*.mp4")) == []
    assert list(artifact_root.rglob("*.partial")) == []


def _plan(tmp_path, name: str) -> ChunkPlan:
    return ChunkPlan(
        source_path=FIXTURE,
        output_paths=(
            tmp_path / f"{name}-0.mp4",
            tmp_path / f"{name}-1.mp4",
            tmp_path / f"{name}-2.mp4",
        ),
        requested_chunk_duration_ns=SECOND,
        timeout_seconds=30,
    )


async def _opens_as_chunks(plan: ChunkPlan, chunking: VideoChunking) -> None:
    """The positive open a recovery run needs, because the cheap signature cannot carry it.

    `pipeline_final_state`, `bus_outcome`, and a chunk count are the *identical* signature a file
    written by a seeked muxing graph produces, and that file will not open. The siblings in this
    layer get away with the cheap
    signature because their outputs are WAV and JPEG; a container's corruption is invisible to it.
    """

    assert chunking.chunks
    for chunk in chunking.chunks:
        opened = await GstPbutilsMediaDiscoverer().discover(plan.output_paths[chunk.output_index], 20)
        assert opened.container is not None
        assert "video/quicktime" in opened.container
        assert len(opened.video_streams) == 1
        assert opened.duration_ns == chunk.end_ns - chunk.start_ns


@pytest.mark.integration
@pytest.mark.anyio
async def test_failed_or_cancelled_chunking_publishes_no_chunk(tmp_path) -> None:  # pylint: disable=too-many-statements  # one node walks every abnormal exit in order, each followed by a healthy run
    """A write failure and a cancellation, each leaving `NULL`, no staging file, and no chunk.

    The two share one node because they share the claim: the muxer really did write bytes into the
    staging files in both cases, and neither path may let those bytes acquire a workspace URI. A
    healthy run follows each one in the same process, because native state crosses test boundaries
    and a node that reports success before the next one hangs has proved nothing about its cleanup.
    """

    class FailingFinalizeStore(WorkspaceArtifactStore):
        async def finalize_many(self, context, artifacts):
            raise ArtifactStoreError("injected finalization failure")

    write_lifecycle: list[str] = []
    workspace_root, service, request = _provision(
        tmp_path,
        GstVideoChunker(write_lifecycle.append),
        "chunk-write-failure",
        artifact_store=FailingFinalizeStore(),
    )

    write_failure = await service.chunk(request)

    assert write_failure.status == "error"
    assert write_failure.data is None
    assert write_failure.artifacts == []
    assert write_failure.error is not None
    assert write_failure.error.code == "ARTIFACT_WRITE_FAILED"
    assert write_failure.error.category == "artifact"
    # The run itself succeeded, so its diagnostics survive on the failure the caller receives.
    assert write_failure.metrics.bus_outcome == "eos"
    assert write_failure.metrics.pipeline_final_state == "NULL"
    assert write_lifecycle == ["PLAYING", "NULL"]
    _no_artifact_survives(workspace_root)

    healthy_plan = _plan(tmp_path, "after-write-failure")
    healthy_after_write_failure = await GstVideoChunker().chunk(healthy_plan)
    assert healthy_after_write_failure.pipeline_final_state == "NULL"
    assert len(healthy_after_write_failure.chunks) == 2
    await _opens_as_chunks(healthy_plan, healthy_after_write_failure)

    started = Event()
    release_after_cancellation = Event()
    cancel_lifecycle: list[str] = []

    def observe_cancellation(state: str) -> None:
        cancel_lifecycle.append(state)
        if state == "PLAYING":
            started.set()
            release_after_cancellation.wait()

    cancelled_root, cancelled_service, cancelled_request = _provision(
        tmp_path / "cancelled",
        GstVideoChunker(observe_cancellation),
        "chunk-cancellation",
    )
    scope_ready = anyio.Event()
    finished = anyio.Event()
    cancel_scope: anyio.CancelScope | None = None

    async def run_chunking() -> None:
        nonlocal cancel_scope
        with anyio.CancelScope() as scope:
            cancel_scope = scope
            scope_ready.set()
            await cancelled_service.chunk(cancelled_request)
        finished.set()

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run_chunking)
        try:
            await scope_ready.wait()
            # A generous deadline is a deadlock breaker, not a promptness bound: `started` is set
            # only from the PLAYING callback, so a pipeline that never starts would otherwise block
            # this thread forever and the task group could never unwind.
            assert await to_thread.run_sync(started.wait, 30)
            assert cancel_scope is not None
            cancel_scope.cancel()
        finally:
            # The observer blocks inside the native worker thread, so the release has to happen even
            # when an assertion above fails; otherwise the failure becomes a hang.
            release_after_cancellation.set()
        await finished.wait()

    replay = await cancelled_service.chunk(cancelled_request)
    assert replay.status == "cancelled"
    assert replay.error is not None
    assert replay.error.code is None
    assert replay.data is None
    assert replay.artifacts == []
    assert replay.metrics.bus_outcome is None
    assert replay.metrics.pipeline_final_state == "NULL"
    assert replay.pipeline is not None
    assert cancel_lifecycle == ["PLAYING", "NULL"]
    _no_artifact_survives(cancelled_root)

    recovery_plan = _plan(tmp_path, "after-cancellation")
    healthy_after_cancellation = await GstVideoChunker().chunk(recovery_plan)
    assert healthy_after_cancellation.pipeline_final_state == "NULL"
    assert healthy_after_cancellation.bus_outcome == "eos"
    await _opens_as_chunks(recovery_plan, healthy_after_cancellation)

    # One observation the controller under test cannot author. Every failure above became a typed
    # result, and a typed result deliberately holds no pipeline reference, so the honest assertion
    # here is that **no** pipeline object survives these calls at all.
    assert _live_pipeline_states() == []


@pytest.mark.integration
@pytest.mark.anyio
async def test_a_fragment_with_no_staged_path_is_refused_and_written_nowhere_else(
    tmp_path,
) -> None:
    """The adapter's own bound, reached with fewer destinations than the source needs.

    The service allocates one staged path per chunk a response can carry, so this is the state a
    source reaches when its groups of pictures force more chunks than that. The claim worth proving
    against the real element is the *negative* one: withholding a destination must not make the muxer
    fall back to a path of its own choosing, because those bytes would sit outside the staging area
    where nothing removes them and no checksum covers them.
    """

    output_path = tmp_path / "only-one.mp4"
    lifecycle: list[str] = []

    with pytest.raises(VideoChunkingError) as refusal:
        await GstVideoChunker(lifecycle.append).chunk(
            ChunkPlan(
                source_path=FIXTURE,
                output_paths=(output_path,),
                # The fixture holds two one-second groups of pictures, so a one-second maximum needs
                # two destinations and is given one.
                requested_chunk_duration_ns=SECOND,
                timeout_seconds=30,
            )
        )

    assert refusal.value.code == "UNSUPPORTED_MEDIA"
    assert "more chunks than one response can carry" in str(refusal.value)
    # Measured in the pinned image: the run still ends cleanly, which is why the refusal comes from
    # the completeness check rather than from the bus.
    assert refusal.value.bus_outcome == "eos"
    assert refusal.value.pipeline_final_state == "NULL"
    assert lifecycle == ["PLAYING", "NULL"]
    assert sorted(path.name for path in tmp_path.iterdir()) == [output_path.name]

    # A failure clears its traceback frames on the worker thread (`gst_support.run_native`), so no
    # pipeline outlives its call: the native state machine shows none left alive at all.
    assert _live_pipeline_states() == []


@pytest.mark.security
@pytest.mark.integration
@pytest.mark.anyio
async def test_a_deadline_while_chunking_reports_null_and_leaves_nothing_behind(
    tmp_path,
) -> None:
    """The deadline is proved by injecting the clock, not by waiting one out.

    The clock is advanced from the running state, so the budget expires inside the pipeline that is
    writing fragments — with real bytes already in the staging files, none of which may survive.
    """

    now_ns = 0
    lifecycle: list[str] = []

    def clock() -> int:
        return now_ns

    def observe_lifecycle(state: str) -> None:
        nonlocal now_ns
        lifecycle.append(state)
        if state == "PLAYING":
            now_ns = 60_000_000_000

    workspace_root, service, request = _provision(
        tmp_path,
        GstVideoChunker(observe_lifecycle, clock=clock),
        "chunk-deadline",
    )

    result = await service.chunk(request)
    replay = await service.chunk(request)

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "DEADLINE_EXCEEDED"
    assert result.error.retryable is True
    assert result.metrics.bus_outcome is None
    assert result.metrics.pipeline_final_state == "NULL"
    assert replay == result
    assert lifecycle == ["PLAYING", "NULL"]
    _no_artifact_survives(workspace_root)
