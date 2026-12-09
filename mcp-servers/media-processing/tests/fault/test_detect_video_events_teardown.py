# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
"""Where a failed `detect_video_events` call's pipeline is finally released, and what that costs the loop.

**The hazard this file pins was measured here before it was fixed.** Releasing a request-owned inference
pipeline destroys its compiled model, which takes hundreds of milliseconds (measured: 0.27 s for the
ball/rim detector, about 1 s for pose plus re-identification at default threads). On success the last
reference died on the adapter's worker thread, through the GObject wrapper with the GIL released. On a
failure it did not: the domain exception leaving the graph runner carried a traceback whose frames held
the pipeline, and the runner's own `failure` local referenced that exception back, so the frames formed a
reference cycle. Nothing freed them when the service dropped the exception; the next cyclic collection
did, on whichever thread ran it. Measured in the pinned image with the committed COCO detector, that was
the event-loop thread, every time, and the loop stalled 0.39 to 0.41 s while the model was destroyed.

So the observation that discriminates is **where and when the pipeline object is finalized**, read off a
GObject weak reference the controller cannot author: before the service returns, and on a thread other
than the loop's. The loop-lag bound beside it is only a deadlock breaker, generous by design — the
tests never assert how fast anything is, and a GIL hand-off can delay a timer by seconds.

Each abnormal run is followed by a healthy one in the same process, because native state crosses
operation boundaries.
"""

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

import json
import struct
import threading
import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import anyio
import pytest
from anyio import to_thread

from media_mcp.artifacts.workspace import WorkspaceArtifactStore
from media_mcp.contracts.events import DetectVideoEventsRequest
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.pipelines import gst_graph
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.detect_video_events import DetectVideoEventsService
from media_mcp.pipelines.events import (
    DetectedEvent,
    ObservedFrame,
    VideoEventAnalysisCancelled,
)
from media_mcp.pipelines.gst_events import GstVideoEventAnalyzer
from media_mcp.pipelines.lifecycle import GstPipelineLifecycle
from media_mcp.pipelines.models import ModelProfileResolver, profiles_directory
from media_mcp.sources.workspace import WorkspaceSourceResolver

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

FIXTURE = Path(__file__).parents[1] / "media" / "h264-omz-crossroad-1f.mp4"
BFRAMES = Path(__file__).parents[1] / "media" / "h264-bframes-4s.mp4"
MODEL_CACHE = Path("/models")
DETECTOR_ID = "coco-detection-v1"
PROFILE_ID = "fault-teardown"
#: A deadlock breaker, not a speed claim: an order of magnitude above the stall it would otherwise
#: let through unnoticed, so only a loop blocked for good fails it.
LOOP_STALL_BREAKER_SECONDS = 5.0
LAG_PERIOD_SECONDS = 0.005


@dataclass(frozen=True)
class _DetectorProfile:
    """An analysis profile over the committed detector whose reducer reports nothing."""

    network_path: Path
    model_proc_path: Path | None
    threshold: float
    labels: tuple[str, ...]
    profile_id: str = PROFILE_ID
    profile_version: int = 1
    reducer_id: str = "fault-teardown-reducer-v1"
    event_taxonomy: str = "fault"
    event_taxonomy_version: int = 1
    analysis_fps: int = 5
    analysis_width: int = 1280
    analysis_height: int = 720
    thumbnails_required: bool = False

    def reduce(self, frames: tuple[ObservedFrame, ...]) -> tuple[DetectedEvent, ...]:
        return ()


async def _profile() -> _DetectorProfile:
    resolver = ModelProfileResolver(manifest_path=profiles_directory() / f"{DETECTOR_ID}.json", cache_root=MODEL_CACHE)
    resolved = await resolver.resolve(DETECTOR_ID, profile_version=1)
    threshold = resolved.manifest.inference.threshold
    assert threshold is not None
    return _DetectorProfile(
        network_path=resolved.network_path,
        model_proc_path=resolved.model_proc_path,
        threshold=threshold,
        labels=tuple(resolved.manifest.fingerprint.labels),
    )


class _Finalizations:
    """Records the thread and time each pipeline object is finalized at, off a GObject weak reference.

    Installed as the runner's lifecycle class so it sees each pipeline the moment it is built; it
    changes nothing the controller does.
    """

    def __init__(self) -> None:
        self.threads: list[str] = []

    def lifecycle_class(self):
        record = self.threads

        class Recording(GstPipelineLifecycle):
            def __init__(self, pipeline, gst, observer=None, **options) -> None:
                super().__init__(pipeline, gst, observer, **options)
                pipeline.weak_ref(lambda: record.append(threading.current_thread().name))

        return Recording


class _AfterStartClock:
    """Real time until the run announces `PLAYING`, then a spent budget: a deadline in the pump."""

    def __init__(self) -> None:
        self._started = False

    def observe(self, state: str) -> None:
        if state == "PLAYING":
            self._started = True

    def __call__(self) -> int:
        return time.monotonic_ns() + (10**15 if self._started else 0)


class _PumpGateClock:
    """Parks the worker on its first clock read after `PLAYING`, so a cancel lands mid-pump."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self._started = False

    def observe(self, state: str) -> None:
        if state == "PLAYING":
            self._started = True

    def __call__(self) -> int:
        if self._started and not self.entered.is_set():
            self.entered.set()
            self.release.wait(30)
        return time.monotonic_ns()


class _LoopLag:
    """The real event loop's own lag: how late a short sleep wakes, sampled while a call runs."""

    def __init__(self) -> None:
        self.worst_seconds = 0.0
        self._stop = anyio.Event()

    async def run(self) -> None:
        while not self._stop.is_set():
            asleep = time.monotonic()
            await anyio.sleep(LAG_PERIOD_SECONDS)
            late = time.monotonic() - asleep - LAG_PERIOD_SECONDS
            self.worst_seconds = max(self.worst_seconds, late)

    def stop(self) -> None:
        self._stop.set()


class _OutcomeRecordingAnalyzer:
    """Runs the real adapter, keeping how a cancelled run ended.

    The service re-raises the caller's own cancellation rather than the adapter's typed one, so the
    bus outcome and terminal state the pipeline reached are observable nowhere else.
    """

    def __init__(self, analyzer: GstVideoEventAnalyzer) -> None:
        self._analyzer = analyzer
        self.outcomes: list[tuple[str, str | None, str | None]] = []

    async def analyze(self, *args, **kwargs):
        try:
            return await self._analyzer.analyze(*args, **kwargs)
        except VideoEventAnalysisCancelled as error:
            self.outcomes.append(("cancelled", error.bus_outcome, error.pipeline_final_state))
            raise

    async def capture_frame(self, *args, **kwargs):
        return await self._analyzer.capture_frame(*args, **kwargs)


def _workspace(tmp_path: Path):
    workspace_root = tmp_path / "workspace"
    (workspace_root / "inputs").mkdir(parents=True)
    copyfile(FIXTURE, workspace_root / "inputs" / FIXTURE.name)
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"), workspace_root
    )
    return context, workspace_root


def _service(context, profile, analyzer) -> DetectVideoEventsService:
    return DetectVideoEventsService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(),
        analysis_profiles={(PROFILE_ID, 1): profile},
        analyzer=analyzer,
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        capacity=MediaOperationCapacity(1),
    )


def _request(context, key: str, name: str = FIXTURE.name, payload: bytes | None = None) -> DetectVideoEventsRequest:
    payload = FIXTURE.read_bytes() if payload is None else payload
    return DetectVideoEventsRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": key,
            "source": {
                "uri": f"workspace://inputs/{name}",
                "expected_sha256": sha256(payload).hexdigest(),
            },
            "options": {
                "analysis_profile_id": PROFILE_ID,
                "analysis_profile_version": 1,
                "source_range": {"start_ns": 0, "end_ns": 1_000_000_000},
            },
            "execution": {"timeout_seconds": 120},
        }
    )


def _repeated_pts() -> bytes:
    """The B-frame clip with its second sample in decode order presenting one frame early.

    Decodes as 0.067, 0.100, 0.133, 0.133, 0.200 s, the shape of recorder segments the frame
    tools were found refusing. Its one changed field is the second entry of the composition-offset table, found by
    walking the sample table's boxes by their sizes.
    """
    data = bytearray(BFRAMES.read_bytes())
    assert sha256(data).hexdigest() == json.loads(BFRAMES.with_suffix(".json").read_text())["sha256"]

    def body(kind: bytes) -> int:
        start, end = 0, len(data)
        for name in (b"moov", b"trak", b"mdia", b"minf", b"stbl", kind):
            position = start
            while struct.unpack_from(">4s", data, position + 4)[0] != name:
                position += struct.unpack_from(">I", data, position)[0]
                assert position < end, f"no {name!r} box"
            start, end = position + 8, position + struct.unpack_from(">I", data, position)[0]
        return start

    _, frame_delta = struct.unpack_from(">II", data, body(b"stts") + 8)
    samples, offset = struct.unpack_from(">II", data, body(b"ctts") + 16)
    assert samples == 1, "the second composition-offset entry must cover the second sample alone"
    struct.pack_into(">I", data, body(b"ctts") + 20, offset - frame_delta)
    return bytes(data)


async def _detect_watching_the_loop(service, request, finalizations):
    """Run one call with a loop-lag sampler beside it; the finalizations seen when it returned."""
    lag = _LoopLag()
    result = finalized_at_return = None
    async with anyio.create_task_group() as task_group:
        task_group.start_soon(lag.run)
        try:
            result = await service.detect(request)
        finally:
            finalized_at_return = list(finalizations.threads)
            lag.stop()
    assert result is not None
    assert finalized_at_return is not None
    return result, finalized_at_return, lag.worst_seconds


def _assert_released_off_the_loop(finalized_at_return: list[str], worst_lag: float) -> None:
    loop_thread = threading.current_thread().name
    assert finalized_at_return, (
        "the pipeline was still alive when the service returned, so its model is destroyed later, "
        "on whatever thread next runs a cyclic collection"
    )
    assert loop_thread not in finalized_at_return, finalized_at_return
    assert worst_lag < LOOP_STALL_BREAKER_SECONDS, worst_lag


def _assert_no_staged_artifacts(workspace_root: Path) -> None:
    staging_root = workspace_root / "artifacts" / ".staging"
    assert not staging_root.exists() or list(staging_root.iterdir()) == []


async def _healthy_call_in_the_same_process(context, profile, finalizations, workspace_root):
    lifecycle: list[str] = []
    finalizations.threads.clear()
    service = _service(context, profile, GstVideoEventAnalyzer(lifecycle.append))

    result, finalized, worst_lag = await _detect_watching_the_loop(service, _request(context, "healthy"), finalizations)

    assert result.status == "ok", result.error
    assert result.metrics.bus_outcome == "eos"
    assert result.metrics.pipeline_final_state == "NULL"
    assert lifecycle == ["PLAYING", "NULL"], lifecycle
    _assert_released_off_the_loop(finalized, worst_lag)
    _assert_no_staged_artifacts(workspace_root)


@pytest.mark.security
async def test_a_deadline_releases_the_analysis_pipeline_before_the_call_returns(tmp_path, monkeypatch) -> None:
    context, workspace_root = _workspace(tmp_path)
    profile = await _profile()
    finalizations = _Finalizations()
    monkeypatch.setattr(gst_graph, "GstPipelineLifecycle", finalizations.lifecycle_class())
    clock = _AfterStartClock()
    lifecycle: list[str] = []

    def observe(state: str) -> None:
        lifecycle.append(state)
        clock.observe(state)

    service = _service(context, profile, GstVideoEventAnalyzer(observe, clock=clock))

    result, finalized, worst_lag = await _detect_watching_the_loop(
        service, _request(context, "deadline"), finalizations
    )

    assert result.status == "error"
    assert result.error is not None
    assert (result.error.code, result.error.retryable) == ("DEADLINE_EXCEEDED", True)
    # The pump ran out of budget before any bus message ended it, so no outcome was recorded.
    assert result.metrics.bus_outcome is None
    assert result.metrics.pipeline_final_state == "NULL"
    assert lifecycle == ["PLAYING", "NULL"], lifecycle
    _assert_no_staged_artifacts(workspace_root)
    _assert_released_off_the_loop(finalized, worst_lag)

    await _healthy_call_in_the_same_process(context, profile, finalizations, workspace_root)


async def test_a_cancel_mid_analysis_releases_the_pipeline_before_the_cancel_unwinds(tmp_path, monkeypatch) -> None:
    context, workspace_root = _workspace(tmp_path)
    profile = await _profile()
    finalizations = _Finalizations()
    monkeypatch.setattr(gst_graph, "GstPipelineLifecycle", finalizations.lifecycle_class())
    clock = _PumpGateClock()
    lifecycle: list[str] = []

    def observe(state: str) -> None:
        lifecycle.append(state)
        clock.observe(state)

    analyzer = _OutcomeRecordingAnalyzer(GstVideoEventAnalyzer(observe, clock=clock))
    service = _service(context, profile, analyzer)
    lag = _LoopLag()
    cancelled: list[BaseException] = []
    finalized_at_unwind: list[str] = []

    async def cancelled_call(scope: anyio.CancelScope) -> None:
        with scope:
            try:
                await service.detect(_request(context, "cancelled"))
            except anyio.get_cancelled_exc_class() as error:
                cancelled.append(error)
                raise
            finally:
                finalized_at_unwind.extend(finalizations.threads)

    scope = anyio.CancelScope()
    async with anyio.create_task_group() as sampler:
        sampler.start_soon(lag.run)
        async with anyio.create_task_group() as task_group:
            task_group.start_soon(cancelled_call, scope)
            await to_thread.run_sync(clock.entered.wait, 30)
            assert clock.entered.is_set(), "the analysis never reached its pump"
            scope.cancel()
            clock.release.set()
        lag.stop()

    assert cancelled, "the caller's own cancellation must propagate"
    # The service re-raises the caller's cancellation, so how the pipeline ended is read off the
    # adapter's own typed exception: no bus message ended the run, and it reached `NULL`.
    assert analyzer.outcomes == [("cancelled", None, "NULL")], analyzer.outcomes
    assert lifecycle == ["PLAYING", "NULL"], lifecycle
    _assert_no_staged_artifacts(workspace_root)
    _assert_released_off_the_loop(finalized_at_unwind, lag.worst_seconds)

    await _healthy_call_in_the_same_process(context, profile, finalizations, workspace_root)


async def test_a_timestamp_discontinuity_is_refused_and_releases_the_pipeline_before_returning(
    tmp_path, monkeypatch
) -> None:
    """The refusal is raised on the worker from a break a streaming-thread probe recorded."""
    context, workspace_root = _workspace(tmp_path)
    payload = _repeated_pts()
    name = "repeated-pts.mp4"
    (workspace_root / "inputs" / name).write_bytes(payload)
    profile = await _profile()
    finalizations = _Finalizations()
    monkeypatch.setattr(gst_graph, "GstPipelineLifecycle", finalizations.lifecycle_class())
    lifecycle: list[str] = []
    service = _service(context, profile, GstVideoEventAnalyzer(lifecycle.append))

    result, finalized, worst_lag = await _detect_watching_the_loop(
        service, _request(context, "discontinuous", name, payload), finalizations
    )

    assert result.status == "error"
    assert result.error is not None
    assert (result.error.code, result.error.category, result.error.retryable) == (
        "UNSUPPORTED_MEDIA",
        "inference",
        False,
    )
    assert result.metrics.pipeline_final_state == "NULL"
    # The repeat is four frames in, so it can be consumed while the run still waits for PLAYING.
    assert lifecycle in (["NULL"], ["PLAYING", "NULL"]), lifecycle
    _assert_no_staged_artifacts(workspace_root)
    _assert_released_off_the_loop(finalized, worst_lag)

    await _healthy_call_in_the_same_process(context, profile, finalizations, workspace_root)
