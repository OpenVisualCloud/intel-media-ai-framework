# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
"""What a failed or cancelled clip leaves behind, which must be nothing.

Four things are asserted for every abnormal path, because each catches a different failure: the bus
outcome, the terminal pipeline state, the lifecycle callback sequence, and the absence of a staged or
final artifact. All four are reported by the controller under test, so one observation it cannot
author is added — the native state of every pipeline still alive after a forced collection.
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
from media_mcp.contracts.clip import ClipVideoRequest
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.clip import ClipPlan, ClipWindow, VideoClip, VideoClipError
from media_mcp.pipelines.clip_video import ClipVideoService
from media_mcp.pipelines.gst_clip import GstVideoClipper
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.sources.workspace import WorkspaceSourceResolver

FIXTURE = Path(__file__).parents[1] / "media" / "h264-aac-2s.mp4"
CLIP_RANGE = {"start_ns": 1_000_000_000, "end_ns": 2_000_000_000}


def _live_pipeline_states() -> list[str]:
    """Reads the actual state off every pipeline object still alive in this process.

    Everything else this file asserts about teardown comes from the lifecycle controller's own
    report, and a report announced without the transition behind it would leave all of those
    passing while the pipelines stayed alive. Each failure still held here keeps its pipeline
    reachable through its traceback, which is what makes this list non-empty.
    """
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    gc.collect()
    return [pipeline.current_state.value_nick for pipeline in gc.get_objects() if isinstance(pipeline, Gst.Pipeline)]


def _provision(tmp_path, clipper, idempotency_key: str, artifact_store=None):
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
    service = ClipVideoService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        discoverer=GstPbutilsMediaDiscoverer(),
        artifact_store=artifact_store or WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        video_clipper=clipper,
        capacity=MediaOperationCapacity(1),
    )
    request = ClipVideoRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": idempotency_key,
            "source": {
                "uri": f"workspace://inputs/{FIXTURE.name}",
                "expected_sha256": digest,
            },
            "options": {"source_range": CLIP_RANGE},
            "execution": {"timeout_seconds": 30},
        }
    )
    return workspace_root, service, request


def _no_artifact_survives(workspace_root: Path) -> None:
    artifact_root = workspace_root / "artifacts"
    assert list(artifact_root.rglob("*.mp4")) == []
    assert list(artifact_root.rglob("*.partial")) == []


async def _opens_as_a_clip(path: Path, clipped: VideoClip) -> None:
    """The positive open the recovery clips above were missing.

    `pipeline_final_state`, `bus_outcome`, and a frame count are the *identical* signature a clip
    written by a seeked muxing graph produces, and that file will not open. The siblings in this
    layer get away with the cheap
    signature because their outputs are WAV and JPEG; a container's corruption is invisible to it.
    So the recovery clip is opened through the shipped prober, and its duration is required to be
    the range the clip reported for itself.
    """

    opened = await GstPbutilsMediaDiscoverer().discover(path, 20)
    assert opened.container is not None
    assert "video/quicktime" in opened.container
    assert len(opened.video_streams) == 1
    assert opened.duration_ns == clipped.actual_end_ns - clipped.actual_start_ns


def _plan(tmp_path, name: str) -> ClipPlan:
    return ClipPlan(
        source_path=FIXTURE,
        output_path=tmp_path / name,
        window=ClipWindow(
            start_ns=1_000_000_000,
            stop_ns=2_000_000_000,
            align_start_to_access_point=True,
        ),
        encoder=None,
        timeout_seconds=30,
    )


@pytest.mark.integration
@pytest.mark.anyio
async def test_failed_or_cancelled_clip_publishes_no_final_artifact(tmp_path) -> None:  # pylint: disable=too-many-statements  # one node walks every abnormal exit in order, each followed by a healthy run
    """A write failure and a cancellation, each leaving `NULL`, no staging file, and no clip.

    The two share one node because they share the claim: the muxer really did write bytes into the
    staging file in both cases, and neither path may let those bytes acquire a workspace URI. A
    healthy clip follows each one in the same process, because native state crosses test boundaries
    and a node that reports success before the next one hangs has proved nothing about its cleanup.
    """

    class FailingFinalizeStore(WorkspaceArtifactStore):
        async def finalize(self, context, staged, relative_path, origin):
            raise ArtifactStoreError("injected finalization failure")

    write_lifecycle: list[str] = []
    workspace_root, service, request = _provision(
        tmp_path,
        GstVideoClipper(write_lifecycle.append),
        "clip-write-failure",
        artifact_store=FailingFinalizeStore(),
    )

    write_failure = await service.clip(request)

    assert write_failure.status == "error"
    assert write_failure.data is None
    assert write_failure.artifacts == []
    assert write_failure.error is not None
    assert write_failure.error.code == "ARTIFACT_WRITE_FAILED"
    assert write_failure.error.category == "artifact"
    # The clip itself succeeded, so its diagnostics survive on the failure the caller receives.
    assert write_failure.metrics.bus_outcome == "eos"
    assert write_failure.metrics.pipeline_final_state == "NULL"
    # Two cycles for a keyframe-aligned clip: the seeked pass that resolves the access point, then
    # the muxing pass. Both reached their terminal state.
    assert write_lifecycle == ["PLAYING", "NULL", "PLAYING", "NULL"]
    _no_artifact_survives(workspace_root)

    healthy_after_write_failure = await GstVideoClipper().clip(_plan(tmp_path, "after-write-failure.mp4"))
    assert healthy_after_write_failure.pipeline_final_state == "NULL"
    assert healthy_after_write_failure.frame_count > 0
    await _opens_as_a_clip(tmp_path / "after-write-failure.mp4", healthy_after_write_failure)

    started = Event()
    release_after_cancellation = Event()
    cancel_lifecycle: list[str] = []

    def observe_cancellation(state: str) -> None:
        """Hold the *copying* pass, which is the one with bytes in the staging file.

        Cancelling the first pass would prove less: it writes nothing, so no artifact could have
        survived it. The second `PLAYING` is the muxing pipeline.
        """

        cancel_lifecycle.append(state)
        if state == "PLAYING" and cancel_lifecycle.count("PLAYING") == 2:
            started.set()
            release_after_cancellation.wait()

    cancelled_root, cancelled_service, cancelled_request = _provision(
        tmp_path / "cancelled",
        GstVideoClipper(observe_cancellation),
        "clip-cancellation",
    )
    scope_ready = anyio.Event()
    finished = anyio.Event()
    cancel_scope: anyio.CancelScope | None = None

    async def run_clip() -> None:
        nonlocal cancel_scope
        with anyio.CancelScope() as scope:
            cancel_scope = scope
            scope_ready.set()
            await cancelled_service.clip(cancelled_request)
        finished.set()

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run_clip)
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

    replay = await cancelled_service.clip(cancelled_request)
    assert replay.status == "cancelled"
    assert replay.error is not None
    assert replay.error.code is None
    assert replay.data is None
    assert replay.artifacts == []
    assert replay.metrics.bus_outcome is None
    assert replay.metrics.pipeline_final_state == "NULL"
    assert replay.pipeline is not None
    assert cancel_lifecycle == ["PLAYING", "NULL", "PLAYING", "NULL"]
    _no_artifact_survives(cancelled_root)

    healthy_after_cancellation = await GstVideoClipper().clip(_plan(tmp_path, "after-cancellation.mp4"))
    assert healthy_after_cancellation.pipeline_final_state == "NULL"
    assert healthy_after_cancellation.bus_outcome == "eos"
    await _opens_as_a_clip(tmp_path / "after-cancellation.mp4", healthy_after_cancellation)

    # One observation the controller under test cannot author. Every failure above became a typed
    # result, and a typed result deliberately holds no pipeline reference, so the honest assertion
    # here is that **no** pipeline object survives these calls at all — not that the survivors report
    # `NULL`. The node below holds a raised failure and therefore has survivors to inspect.
    assert _live_pipeline_states() == []


@pytest.mark.security
@pytest.mark.integration
@pytest.mark.anyio
async def test_a_deadline_in_the_copying_pass_reports_null_and_leaves_nothing_behind(
    tmp_path,
) -> None:
    """The deadline is proved by injecting the clock, not by waiting one out.

    The clock is advanced from the *second* running state, so the budget expires inside the pipeline
    that is writing bytes rather than in the pass that only reads.
    """

    now_ns = 0
    lifecycle: list[str] = []

    def clock() -> int:
        return now_ns

    def observe_lifecycle(state: str) -> None:
        nonlocal now_ns
        lifecycle.append(state)
        if state == "PLAYING" and lifecycle.count("PLAYING") == 2:
            now_ns = 60_000_000_000

    workspace_root, service, request = _provision(
        tmp_path,
        GstVideoClipper(observe_lifecycle, clock=clock),
        "clip-deadline",
    )

    result = await service.clip(request)
    replay = await service.clip(request)

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "DEADLINE_EXCEEDED"
    assert result.error.retryable is True
    assert result.metrics.bus_outcome is None
    assert result.metrics.pipeline_final_state == "NULL"
    assert replay == result
    assert lifecycle == ["PLAYING", "NULL", "PLAYING", "NULL"]
    _no_artifact_survives(workspace_root)


@pytest.mark.security
@pytest.mark.integration
@pytest.mark.anyio
async def test_the_two_clip_passes_share_one_deadline(tmp_path) -> None:
    """The copying pass inherits what is left of the budget, never a fresh copy of it.

    The clock is advanced as the first pass reaches its terminal state, so the remainder is already
    negative when the second pass would start. It never starts, and the failure is still the
    registered retryable deadline with the first pipeline's terminal state reported.
    """

    now_ns = 0
    lifecycle: list[str] = []

    def clock() -> int:
        return now_ns

    def observe_lifecycle(state: str) -> None:
        nonlocal now_ns
        lifecycle.append(state)
        if state == "NULL":
            now_ns = 60_000_000_000

    workspace_root, service, request = _provision(
        tmp_path,
        GstVideoClipper(observe_lifecycle, clock=clock),
        "clip-shared-deadline",
    )

    result = await service.clip(request)

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "DEADLINE_EXCEEDED"
    assert lifecycle == ["PLAYING", "NULL"]
    # The assertion the docstring above always claimed and the node never made. A budget exhausted
    # *between* the two passes has a pipeline to report on — one that ran to end of stream and
    # reached `NULL` — and a null pair here would be indistinguishable from the deadline that
    # expires before any pipeline exists, which is what the node below asserts with exactly that
    # null pair.
    assert result.metrics.bus_outcome == "eos"
    assert result.metrics.pipeline_final_state == "NULL"
    _no_artifact_survives(workspace_root)


@pytest.mark.integration
@pytest.mark.anyio
async def test_a_deadline_in_the_surveying_pass_reports_null_and_leaves_nothing_behind(
    tmp_path,
) -> None:
    """The first pass's own abnormal path, which nothing else in this file reaches.

    The clock is advanced from the *first* running state, so the budget expires inside the seeked,
    muxer-free pass that only reads. Its probe and its handler are released by the same controller,
    and the terminal state is the only proof of that.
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
        GstVideoClipper(observe_lifecycle, clock=clock),
        "clip-survey-deadline",
    )

    result = await service.clip(request)

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "DEADLINE_EXCEEDED"
    assert result.error.retryable is True
    assert result.metrics.bus_outcome is None
    assert result.metrics.pipeline_final_state == "NULL"
    # One cycle only: the copying pass is never built, so no muxer ever opens the output file.
    assert lifecycle == ["PLAYING", "NULL"]
    _no_artifact_survives(workspace_root)


@pytest.mark.integration
@pytest.mark.anyio
async def test_a_range_the_source_cannot_fill_refuses_rather_than_writing_an_empty_clip(
    tmp_path,
) -> None:
    """The adapter's own completeness check, reached with a window no buffer satisfies.

    The service refuses a range past the source duration before any pipeline exists, so this drives
    the adapter directly to reach the check it owns: an end-of-stream that admitted no frame is a
    refusal, never a zero-length artifact or an invented range.
    """

    output_path = tmp_path / "empty.mp4"
    lifecycle: list[str] = []

    with pytest.raises(VideoClipError) as refusal:
        await GstVideoClipper(lifecycle.append).clip(
            ClipPlan(
                source_path=FIXTURE,
                output_path=output_path,
                # The fixture's last frame presents at 1.966 s, so a frame-exact window past it
                # observes every buffer and admits none. Keyframe alignment could not produce this
                # case: it would still open at the access point at 1 s.
                window=ClipWindow(
                    start_ns=2_010_000_000,
                    stop_ns=2_020_000_000,
                    align_start_to_access_point=False,
                ),
                encoder=None,
                timeout_seconds=30,
            )
        )

    assert refusal.value.code == "UNSUPPORTED_MEDIA"
    assert refusal.value.bus_outcome == "eos"
    assert refusal.value.pipeline_final_state == "NULL"
    assert lifecycle == ["PLAYING", "NULL"]

    # A failure clears its traceback frames on the worker thread (`gst_support.run_native`), so no
    # pipeline outlives its call: the native state machine shows none left alive at all.
    assert _live_pipeline_states() == []
