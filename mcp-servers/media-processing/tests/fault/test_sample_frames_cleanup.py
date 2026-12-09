# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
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

from media_mcp.artifacts.workspace import WorkspaceArtifactStore
from media_mcp.contracts.frames import SampleFramesRequest
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.frames import (
    FrameSamplingCancelled,
    FrameSamplingError,
    frame_selection,
)
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.pipelines.gst_frames import GstFrameSampler
from media_mcp.pipelines.sample_frames import SampleFramesService
from media_mcp.sources.workspace import WorkspaceSourceResolver

FIXTURE = Path(__file__).parents[1] / "media" / "h264-aac-2s.mp4"
TARGETS_NS = (0, 500_000_000, 1_000_000_000, 1_500_000_000)
SELECTION = frame_selection(
    mode="interval",
    start_ns=0,
    end_ns=2_000_000_000,
    interval_ns=500_000_000,
    max_frames=4,
)
# The same abnormal paths over the other selection rule, because the graph differs: this one pins a
# parser and a capsfilter ahead of the decoder and runs a pad probe over the encoded buffers, so
# every route out of a run is a route the probe was live on and the interval nodes prove none of it.
KEYFRAME_SELECTION = frame_selection(
    mode="keyframe",
    start_ns=0,
    end_ns=2_000_000_000,
    interval_ns=None,
    max_frames=4,
)


def _live_pipeline_states() -> list[str]:
    """Reads the actual state off every pipeline object still alive in this process.

    Everything else this file asserts about teardown comes from the lifecycle controller's
    own report: the terminal state on the failure and the observer sequence. A report
    announced without the transition behind it would leave all of those passing while the
    pipelines stayed alive, so release needs one observation the controller cannot produce.
    Each failure this test still holds keeps its pipeline reachable through its traceback,
    which is what makes this list non-empty and the assertion on it worth making.
    """
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    gc.collect()
    return [pipeline.current_state.value_nick for pipeline in gc.get_objects() if isinstance(pipeline, Gst.Pipeline)]


def _fail_the_running_pipeline_on_the_bus() -> None:
    """Posts the error message an element would have posted after the running state.

    The sampler's own loop is the only place a bus error observed *after* startup is
    classified, and no media input reaches it: measured in the pinned runtime, every
    truncation and payload mutation of the fixture either fails inside the bounded startup
    wait or ends in a clean end-of-stream. Injecting the message leaves the pipeline, its
    bus, the pop, the classification and the teardown real, and is the only way this node
    can exist at all.

    The lifecycle observer is handed a state name rather than the pipeline, so `gc` is the
    available handle — the same one `_live_pipeline_states` uses. Filtering on the running
    state picks out the pipeline this operation owns; the pipelines earlier nodes left
    behind all reported `NULL`.
    """
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import GLib, Gst

    gc.collect()
    running = [
        pipeline
        for pipeline in gc.get_objects()
        if isinstance(pipeline, Gst.Pipeline) and pipeline.current_state == Gst.State.PLAYING
    ]
    assert len(running) == 1
    assert (
        running[0]
        .get_bus()
        .post(Gst.Message.new_error(running[0], GLib.Error("injected element failure"), "fault injection"))
    )


def _output_paths(tmp_path, prefix: str) -> tuple[Path, ...]:
    return tuple(tmp_path / f"{prefix}-{index}.jpg" for index in range(4))


async def _sample(sampler: GstFrameSampler, tmp_path, prefix: str, selection=SELECTION):
    return await sampler.sample(
        FIXTURE,
        _output_paths(tmp_path, prefix),
        selection,
        0,
        320,
        240,
        10,
    )


async def _time_out_a_running_sample(tmp_path, prefix: str, selection):
    """Fail one real run on its own deadline, by advancing an injected clock from PLAYING.

    The clock is injected rather than waited out, so the deadline fires inside the operation's
    polling loop and nothing here times a machine.
    """
    now_ns = 0
    lifecycle: list[str] = []

    def clock() -> int:
        return now_ns

    def observe_lifecycle(state: str) -> None:
        nonlocal now_ns
        lifecycle.append(state)
        if state == "PLAYING":
            now_ns = 1_000_000_000

    with pytest.raises(FrameSamplingError) as timeout_error:
        await GstFrameSampler(observe_lifecycle, clock=clock).sample(
            FIXTURE,
            _output_paths(tmp_path, prefix),
            selection,
            0,
            320,
            240,
            1,
        )
    return timeout_error.value, lifecycle


async def _cancel_a_running_sample(tmp_path, prefix: str, selection):
    """Cancel one real run through a real cancel scope, held at the running state by an event.

    Held rather than delayed, so the cancellation arrives at a known point inside the native worker
    — which the worker is configured to wait for rather than abandon, and that wait is the thing
    every teardown assertion here depends on.
    """
    started = Event()
    release_after_cancellation = Event()
    lifecycle: list[str] = []

    def observe_lifecycle(state: str) -> None:
        lifecycle.append(state)
        if state == "PLAYING":
            started.set()
            release_after_cancellation.wait()

    sampler = GstFrameSampler(observe_lifecycle)
    scope_ready = anyio.Event()
    finished = anyio.Event()
    cancel_scope = anyio.CancelScope()
    cancellation_errors: list[FrameSamplingCancelled] = []

    async def run_sampling() -> None:
        with cancel_scope:
            scope_ready.set()
            try:
                await _sample(sampler, tmp_path, prefix, selection)
            except FrameSamplingCancelled as error:
                cancellation_errors.append(error)
        finished.set()

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run_sampling)
        try:
            await scope_ready.wait()
            # A generous deadline is a deadlock breaker, not a promptness bound. `started`
            # is set only from the PLAYING callback, so a pipeline that never starts — a
            # missing element, a caps failure, a bus error, a missing binding — would
            # otherwise block this thread forever, and because anyio runs the wait
            # non-cancellably the task group could never unwind.
            assert await to_thread.run_sync(started.wait, 30)
            assert cancel_scope is not None
            cancel_scope.cancel()
        finally:
            # The observer blocks inside the native worker thread, so the release has to
            # happen even when an assertion above fails; otherwise the worker never
            # returns and the failure becomes a hang.
            release_after_cancellation.set()
        await finished.wait()

    assert cancel_scope.cancel_called is True
    return cancellation_errors, lifecycle


async def _fail_a_running_sample_on_the_bus(tmp_path, prefix: str, selection):
    """Post an element failure once the run is playing, so the pumping loop classifies it."""
    lifecycle: list[str] = []

    def observe_lifecycle(state: str) -> None:
        lifecycle.append(state)
        if state == "PLAYING":
            _fail_the_running_pipeline_on_the_bus()

    with pytest.raises(FrameSamplingError) as bus_error:
        await _sample(GstFrameSampler(observe_lifecycle), tmp_path, prefix, selection)
    return bus_error.value, lifecycle


def _provision_service(tmp_path, sampler, idempotency_key: str):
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
    service = SampleFramesService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        discoverer=GstPbutilsMediaDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        frame_sampler=sampler,
        capacity=MediaOperationCapacity(1),
    )
    request = SampleFramesRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": idempotency_key,
            "source": {
                "uri": f"workspace://inputs/{FIXTURE.name}",
                "expected_sha256": digest,
            },
            "options": {
                "source_range": {"start_ns": 0, "end_ns": 2_000_000_000},
                "interval_ns": 500_000_000,
                "max_frames": 4,
            },
            "execution": {"timeout_seconds": 10},
        }
    )
    return workspace_root, service, request


@pytest.mark.integration
@pytest.mark.anyio
async def test_sample_frames_releases_pipeline_resources(tmp_path) -> None:
    success_lifecycle: list[str] = []
    success = await _sample(GstFrameSampler(success_lifecycle.append), tmp_path, "success")
    assert success.bus_outcome == "eos"
    assert success.pipeline_final_state == "NULL"
    assert success_lifecycle == ["PLAYING", "NULL"]

    timeout_error, timeout_lifecycle = await _time_out_a_running_sample(tmp_path, "timeout", SELECTION)
    assert timeout_error.code == "DEADLINE_EXCEEDED"
    assert timeout_error.bus_outcome is None
    assert timeout_error.pipeline_final_state == "NULL"
    assert timeout_lifecycle == ["PLAYING", "NULL"]

    after_timeout = await _sample(GstFrameSampler(), tmp_path, "after-timeout")
    assert after_timeout.pipeline_final_state == "NULL"

    cancellation_errors, cancellation_lifecycle = await _cancel_a_running_sample(tmp_path, "cancelled", SELECTION)
    assert len(cancellation_errors) == 1
    assert cancellation_errors[0].bus_outcome is None
    assert cancellation_errors[0].pipeline_final_state == "NULL"
    assert cancellation_lifecycle == ["PLAYING", "NULL"]

    after_cancellation = await _sample(GstFrameSampler(), tmp_path, "after-cancellation")
    assert after_cancellation.pipeline_final_state == "NULL"

    # A failure clears its traceback frames on the worker thread (`gst_support.run_native`), so no
    # pipeline outlives its call: the native state machine shows none left alive at all.
    assert _live_pipeline_states() == []


@pytest.mark.integration
@pytest.mark.anyio
async def test_keyframe_mode_survives_every_abnormal_path_its_probe_runs_on(tmp_path) -> None:
    """Keyframe mode's graph carries a pad probe, and every route out of a run has to release it.

    All four routes, because they leave the run at different points and the probe is registered
    before any of them: a deadline and a cancellation break out of the pumping loop, a bus error is
    classified inside it, and success passes through `finish`. What each abnormal run proves is that
    the healthy keyframe run *after* it still reports the right access points in the same process.

    This node cannot prove the registration itself, and must not be read as though it did: a pad
    probe references its callback and not the pipeline, so a probe the controller never received
    leaks on every path here while every state, sequence and outcome below stays correct. That claim
    is `test_keyframe_capture_hands_its_pad_probe_to_the_lifecycle`, in the unit layer, where the
    registry is observable.
    """
    success_lifecycle: list[str] = []
    success = await _sample(
        GstFrameSampler(success_lifecycle.append),
        tmp_path,
        "keyframe-success",
        KEYFRAME_SELECTION,
    )
    assert [frame.source_pts_ns for frame in success.frames] == [0, 1_000_000_000]
    assert [frame.is_access_point for frame in success.frames] == [True, True]
    assert [frame.target_pts_ns for frame in success.frames] == [None, None]
    assert success.truncated is False
    assert success.bus_outcome == "eos"
    assert success.pipeline_final_state == "NULL"
    assert success_lifecycle == ["PLAYING", "NULL"]

    timeout_error, timeout_lifecycle = await _time_out_a_running_sample(
        tmp_path, "keyframe-timeout", KEYFRAME_SELECTION
    )
    assert timeout_error.code == "DEADLINE_EXCEEDED"
    assert timeout_error.pipeline_final_state == "NULL"
    assert timeout_lifecycle == ["PLAYING", "NULL"]

    await _assert_healthy_keyframe_sample(tmp_path, "keyframe-after-timeout")

    cancellation_errors, cancellation_lifecycle = await _cancel_a_running_sample(
        tmp_path, "keyframe-cancelled", KEYFRAME_SELECTION
    )
    assert len(cancellation_errors) == 1
    assert cancellation_errors[0].bus_outcome is None
    assert cancellation_errors[0].pipeline_final_state == "NULL"
    assert cancellation_lifecycle == ["PLAYING", "NULL"]

    await _assert_healthy_keyframe_sample(tmp_path, "keyframe-after-cancellation")

    bus_error, bus_error_lifecycle = await _fail_a_running_sample_on_the_bus(
        tmp_path, "keyframe-bus-error", KEYFRAME_SELECTION
    )
    assert bus_error.code == "MEDIA_CORRUPT"
    assert bus_error.retryable is False
    assert bus_error.bus_outcome == "error"
    assert bus_error.pipeline_final_state == "NULL"
    assert bus_error_lifecycle == ["PLAYING", "NULL"]

    await _assert_healthy_keyframe_sample(tmp_path, "keyframe-after-bus-error")

    # A failure clears its traceback frames on the worker thread (`gst_support.run_native`), so no
    # pipeline outlives its call: the native state machine shows none left alive at all.
    assert _live_pipeline_states() == []


async def _assert_healthy_keyframe_sample(tmp_path, prefix: str) -> None:
    """One whole keyframe run, in the same process as the abnormal one it follows."""
    healthy = await _sample(GstFrameSampler(), tmp_path, prefix, KEYFRAME_SELECTION)
    assert [frame.source_pts_ns for frame in healthy.frames] == [0, 1_000_000_000]
    assert [frame.is_access_point for frame in healthy.frames] == [True, True]
    assert healthy.bus_outcome == "eos"
    assert healthy.pipeline_final_state == "NULL"


@pytest.mark.security
@pytest.mark.integration
@pytest.mark.anyio
async def test_sample_frames_reports_a_bus_error_after_the_running_state_as_corrupt_media(
    tmp_path,
) -> None:
    """An error the running loop pops is corrupt media, and the pipeline is still released.

    Reaching the running state is itself the evidence that the requested stream linked:
    this graph pre-rolls only through the pad the demux linker connected, so `NO_VIDEO_STREAM`
    here would mean the adapter took an unlinked stream for an absent one on a route where it
    cannot be one. The bus outcome pins that the failure came from the error branch rather
    than from a deadline or a startup wait, and the lifecycle pair pins that a failure this
    late still released the watchers and reached the terminal state.
    """

    bus_error, lifecycle = await _fail_a_running_sample_on_the_bus(tmp_path, "bus-error", SELECTION)

    assert bus_error.code == "MEDIA_CORRUPT"
    assert bus_error.retryable is False
    assert bus_error.bus_outcome == "error"
    assert bus_error.pipeline_final_state == "NULL"
    assert lifecycle == ["PLAYING", "NULL"]

    after_bus_error = await _sample(GstFrameSampler(), tmp_path, "after-bus-error")
    assert len(after_bus_error.frames) == len(TARGETS_NS)
    assert after_bus_error.bus_outcome == "eos"
    assert after_bus_error.pipeline_final_state == "NULL"


@pytest.mark.integration
@pytest.mark.anyio
async def test_sample_frames_service_replays_real_pipeline_timeout_diagnostics(
    tmp_path,
) -> None:
    now_ns = 0
    lifecycle: list[str] = []

    def clock() -> int:
        return now_ns

    def observe_lifecycle(state: str) -> None:
        nonlocal now_ns
        lifecycle.append(state)
        if state == "PLAYING":
            now_ns = 10_000_000_000

    workspace_root, service, request = _provision_service(
        tmp_path,
        GstFrameSampler(observe_lifecycle, clock=clock),
        "real-frame-timeout",
    )

    result = await service.sample(request)
    replay = await service.sample(request)

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "DEADLINE_EXCEEDED"
    assert result.metrics.bus_outcome is None
    assert result.metrics.pipeline_final_state == "NULL"
    assert result.pipeline is not None
    assert replay == result
    assert lifecycle == ["PLAYING", "NULL"]
    artifact_root = workspace_root / "artifacts"
    assert list(artifact_root.rglob("*.partial")) == []
    assert list(artifact_root.rglob("*.jpg")) == []


@pytest.mark.integration
@pytest.mark.anyio
async def test_sample_frames_service_replays_real_pipeline_cancellation_diagnostics(
    tmp_path,
) -> None:
    started = Event()
    release_after_cancellation = Event()
    lifecycle: list[str] = []

    def observe_lifecycle(state: str) -> None:
        lifecycle.append(state)
        if state == "PLAYING":
            started.set()
            release_after_cancellation.wait()

    workspace_root, service, request = _provision_service(
        tmp_path,
        GstFrameSampler(observe_lifecycle),
        "real-frame-cancellation",
    )
    scope_ready = anyio.Event()
    finished = anyio.Event()
    cancel_scope: anyio.CancelScope | None = None

    async def run_sampling() -> None:
        nonlocal cancel_scope
        with anyio.CancelScope() as scope:
            cancel_scope = scope
            scope_ready.set()
            await service.sample(request)
        finished.set()

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run_sampling)
        try:
            await scope_ready.wait()
            # A generous deadline is a deadlock breaker, not a promptness bound — see the
            # cancellation wait in `_cancel_a_running_sample`.
            assert await to_thread.run_sync(started.wait, 30)
            assert cancel_scope is not None
            cancel_scope.cancel()
        finally:
            release_after_cancellation.set()
        await finished.wait()

    replay = await service.sample(request)
    assert replay.status == "cancelled"
    assert replay.error is not None
    assert replay.error.code is None
    assert replay.metrics.bus_outcome is None
    assert replay.metrics.pipeline_final_state == "NULL"
    assert replay.pipeline is not None
    assert lifecycle == ["PLAYING", "NULL"]
    artifact_root = workspace_root / "artifacts"
    assert list(artifact_root.rglob("*.partial")) == []
    assert list(artifact_root.rglob("*.jpg")) == []
