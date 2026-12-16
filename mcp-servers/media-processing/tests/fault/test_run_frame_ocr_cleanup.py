# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Teardown claims about `run_frame_ocr`'s two graphs, against real media and the real recogniser.

The operation runs a decode graph and then a recognition graph, so a fault in either leaves the other's
teardown to prove as well. Every case pairs the abnormal run with a healthy one in the same process,
because native state crosses operation boundaries and only the next run shows what the last left
behind. Besides the controller's own reports — bus outcome, final state, lifecycle sequence — each case
reads the live state of every pipeline object still in the process, which the controller cannot author.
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

from media_mcp.contracts.ocr import RunFrameOcrRequest
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.pipelines.gst_ocr import GstFrameRecogniser
from media_mcp.pipelines.models import ModelProfileResolver, profiles_directory
from media_mcp.pipelines.ocr import FrameOcrCancelled, FrameOcrError
from media_mcp.pipelines.run_frame_ocr import (
    FrameOcrDependencies,
    RunFrameOcrService,
    SourceAccess,
)
from media_mcp.sources.workspace import WorkspaceSourceResolver

FIXTURE = Path(__file__).parents[1] / "media" / "h264-drawn-digits-2f.mp4"
PROFILE_ID = "text-recognition-v1"
PROFILE_VERSION = 1
MODEL_MANIFEST = profiles_directory() / f"{PROFILE_ID}.json"
MODEL_CACHE = Path("/models")
#: The digit 7's cell on the fixture's first frame, as fractions of its 640 x 360 pixels.
SEVEN = {"x_min": 448 / 640, "y_min": 40 / 360, "x_max": 512 / 640, "y_max": 120 / 360}
#: One complete healthy cycle: the decode graph, then the recognition graph.
FULL_CYCLE = ["PLAYING", "NULL", "PLAYING", "NULL"]


def _live_pipeline_states() -> list[str]:
    """The actual state of every pipeline still alive, read off the native objects."""
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    gc.collect()
    return [pipeline.current_state.value_nick for pipeline in gc.get_objects() if isinstance(pipeline, Gst.Pipeline)]


class RecognitionStartupGate:
    """The adapter's clock and lifecycle observer in one: parks the worker as the recogniser starts.

    Follows `StartupGateClock` in `test_detect_objects_cleanup.py`, one graph later. The decode graph
    runs on a clock standing at zero. Once its `NULL` is announced, the second clock read is the one the
    recognition graph computes its deadline from, after its pipeline object exists and before the state
    change that loads the model: that read blocks until the test has cancelled and reports zero, and
    every read after it reports ten minutes later, so the budget is already spent. A startup wait that
    tested the deadline before cancellation would therefore end as `DEADLINE_EXCEEDED`, and the
    recorded outcome is what discriminates, never a duration.
    """

    EXHAUSTED_NS = 10 * 60 * 1_000_000_000

    def __init__(self) -> None:
        self.lifecycle: list[str] = []
        self.entered = Event()
        self.release = Event()
        self._reads_after_decode = 0

    def observe(self, state: str) -> None:
        self.lifecycle.append(state)

    def clock(self) -> int:
        if self.lifecycle[:2] != ["PLAYING", "NULL"]:
            return 0
        self._reads_after_decode += 1
        if self._reads_after_decode < 2:
            return 0
        if self._reads_after_decode == 2:
            self.entered.set()
            self.release.wait()
            return 0
        return self.EXHAUSTED_NS


class OutcomeRecordingRecogniser:
    """Runs the real adapter and keeps how it ended, which the service's own re-raise would hide."""

    def __init__(self, recogniser) -> None:
        self._recogniser = recogniser
        self.outcomes: list[tuple[str, str | None, str | None, str | None]] = []

    async def recognise(self, *args, **kwargs):
        try:
            recognition = await self._recogniser.recognise(*args, **kwargs)
        except FrameOcrCancelled as error:
            self.outcomes.append(("cancelled", None, error.bus_outcome, error.pipeline_final_state))
            raise
        except FrameOcrError as error:
            self.outcomes.append(("error", error.code, error.bus_outcome, error.pipeline_final_state))
            raise
        self.outcomes.append(("ok", None, recognition.bus_outcome, recognition.pipeline_final_state))
        return recognition


def _provision(tmp_path: Path, payload: bytes | None = None):
    workspace_root = tmp_path / "workspace"
    (workspace_root / "inputs").mkdir(parents=True)
    copyfile(FIXTURE, workspace_root / "inputs" / FIXTURE.name)
    if payload is not None:
        (workspace_root / "inputs" / "degenerate.mp4").write_bytes(payload)
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"), workspace_root
    )
    return context, workspace_root


def _service(context, recogniser) -> RunFrameOcrService:
    return RunFrameOcrService(
        execution_context=context,
        source=SourceAccess(resolver=WorkspaceSourceResolver(), discoverer=GstPbutilsMediaDiscoverer()),
        frame_ocr=FrameOcrDependencies(
            profiles={
                (PROFILE_ID, PROFILE_VERSION): ModelProfileResolver(
                    manifest_path=MODEL_MANIFEST, cache_root=MODEL_CACHE
                )
            },
            recogniser=recogniser,
        ),
        idempotency_repository=InMemoryIdempotencyRepository(),
        capacity=MediaOperationCapacity(1),
    )


def _request(context, workspace_root: Path, key: str, *, at_ns: int = 0, name: str = FIXTURE.name):
    digest = sha256((workspace_root / "inputs" / name).read_bytes()).hexdigest()
    return RunFrameOcrRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": key,
            "source": {"uri": f"workspace://inputs/{name}", "expected_sha256": digest},
            "options": {
                "recognition_profile_id": PROFILE_ID,
                "recognition_profile_version": PROFILE_VERSION,
                "mode": "digits",
                "instants": [{"requested_pts_ns": at_ns, "regions": [{"region_id": "seven", "box": SEVEN}]}],
            },
            "execution": {"timeout_seconds": 60},
        }
    )


async def _healthy_run(context, workspace_root: Path, key: str) -> list[str]:
    """A healthy read in the same process, returning its lifecycle: the assertion on the run before."""
    lifecycle: list[str] = []
    result = await _service(context, GstFrameRecogniser(lifecycle.append)).read(_request(context, workspace_root, key))
    assert result.status == "ok", result.error
    assert result.data is not None
    (read,) = result.data.instants[0].regions
    assert (read.status, read.text) == ("read", "7")
    assert (result.metrics.bus_outcome, result.metrics.pipeline_final_state) == ("eos", "NULL")
    return lifecycle


def _assert_nothing_left(workspace_root: Path) -> None:
    """No pipeline alive past its terminal state, and nothing staged: this tool publishes no artifact."""
    assert set(_live_pipeline_states()) <= {"null"}
    staging = workspace_root / "artifacts" / ".staging"
    assert not staging.exists() or list(staging.iterdir()) == []


@pytest.mark.integration
@pytest.mark.anyio
async def test_cancelling_during_model_load_reaches_null_and_the_next_run_succeeds(tmp_path) -> None:
    context, workspace_root = _provision(tmp_path)
    gate = RecognitionStartupGate()
    recogniser = OutcomeRecordingRecogniser(GstFrameRecogniser(gate.observe, clock=gate.clock))
    service = _service(context, recogniser)
    cancelled_exc_class = anyio.get_cancelled_exc_class()
    cancellations: list[BaseException] = []
    scope_ready = anyio.Event()
    cancel_scope: anyio.CancelScope | None = None

    async def run() -> None:
        nonlocal cancel_scope
        with anyio.CancelScope() as scope:
            cancel_scope = scope
            scope_ready.set()
            try:
                await service.read(_request(context, workspace_root, "cancelled"))
            except cancelled_exc_class as error:
                cancellations.append(error)
                raise

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run)
        await scope_ready.wait()
        await to_thread.run_sync(gate.entered.wait, 60)
        assert gate.entered.is_set(), "the recogniser never reached its startup"
        assert cancel_scope is not None
        cancel_scope.cancel()
        gate.release.set()

    assert cancellations, "the caller's own cancellation must propagate"
    assert recogniser.outcomes == [("cancelled", None, None, "NULL")]
    # The decode graph's full cycle, then the recognition graph's terminal state with no running one.
    assert gate.lifecycle == ["PLAYING", "NULL", "NULL"]
    _assert_nothing_left(workspace_root)
    replay = await service.read(_request(context, workspace_root, "cancelled"))
    assert replay.status == "cancelled" and replay.error is not None and replay.error.code is None

    assert await _healthy_run(context, workspace_root, "after-cancel") == FULL_CYCLE
    _assert_nothing_left(workspace_root)


@pytest.mark.integration
@pytest.mark.anyio
async def test_an_instant_past_the_end_is_not_found_and_the_next_run_succeeds(tmp_path) -> None:
    context, workspace_root = _provision(tmp_path)
    lifecycle: list[str] = []
    recogniser = OutcomeRecordingRecogniser(GstFrameRecogniser(lifecycle.append))

    # Past the fixture's last frame and inside its one-second duration, so only the decode can tell.
    result = await _service(context, recogniser).read(
        _request(context, workspace_root, "past-the-end", at_ns=900_000_000)
    )

    assert result.status == "error" and result.error is not None
    assert (result.error.code, result.error.category) == ("FRAME_NOT_FOUND", "inference")
    assert recogniser.outcomes == [("error", "FRAME_NOT_FOUND", "eos", "NULL")]
    assert (result.metrics.bus_outcome, result.metrics.pipeline_final_state) == ("eos", "NULL")
    # The recognition graph is never built when the decode graph has nothing to hand it.
    assert lifecycle == ["PLAYING", "NULL"]
    _assert_nothing_left(workspace_root)

    assert await _healthy_run(context, workspace_root, "after-not-found") == FULL_CYCLE
    _assert_nothing_left(workspace_root)


@pytest.mark.integration
@pytest.mark.anyio
async def test_a_source_with_no_media_data_is_refused_before_any_pipeline_and_the_next_run_succeeds(
    tmp_path,
) -> None:
    # The fixture is written with its index first, so cutting just past the media box's own header
    # keeps the index and drops every frame. Discovery reads that as corrupt, so no graph is built.
    payload = FIXTURE.read_bytes()
    context, workspace_root = _provision(tmp_path, payload[: payload.index(b"mdat") + 4])
    lifecycle: list[str] = []
    recogniser = OutcomeRecordingRecogniser(GstFrameRecogniser(lifecycle.append))

    result = await _service(context, recogniser).read(
        _request(context, workspace_root, "truncated", name="degenerate.mp4")
    )

    assert result.status == "error" and result.error is not None
    assert (result.error.code, result.error.category) == ("MEDIA_CORRUPT", "media")
    assert (result.metrics.bus_outcome, result.metrics.pipeline_final_state) == (None, None)
    assert (recogniser.outcomes, lifecycle) == ([], [])
    _assert_nothing_left(workspace_root)

    assert await _healthy_run(context, workspace_root, "after-truncated") == FULL_CYCLE
    _assert_nothing_left(workspace_root)


@pytest.mark.integration
@pytest.mark.anyio
async def test_a_recogniser_failure_mid_run_is_the_profiles_reaches_null_and_the_next_run_succeeds(
    tmp_path, monkeypatch
) -> None:
    """A recogniser that fails on a canvas mid-run is torn down, reported as the model stage's failure.

    The canvas is cut to half the height its caps declare, which `gvainference` reports as a
    frame-processing failure on the bus, and a graph that read no media is not reported as corrupt
    media. Measured beside it: the same element left wedged in PAUSED by a pre-processing failure,
    which no teardown order releases, is why a profile naming any backend but `ie` is refused before
    a pipeline exists (`tests/protocol/test_run_frame_ocr.py`).
    """
    from media_mcp.pipelines import gst_ocr

    context, workspace_root = _provision(tmp_path)
    whole_mosaic = gst_ocr._mosaic
    monkeypatch.setattr(gst_ocr, "_mosaic", lambda *args: whole_mosaic(*args)[: whole_mosaic(*args).shape[0] // 2])
    lifecycle: list[str] = []
    recogniser = OutcomeRecordingRecogniser(GstFrameRecogniser(lifecycle.append))

    result = await _service(context, recogniser).read(_request(context, workspace_root, "short-canvas"))

    assert result.status == "error" and result.error is not None
    assert (result.error.code, result.error.category, result.error.retryable) == (
        "MODEL_PROFILE_UNAVAILABLE",
        "inference",
        False,
    )
    assert recogniser.outcomes == [("error", "MODEL_PROFILE_UNAVAILABLE", "error", "NULL")]
    assert (result.metrics.bus_outcome, result.metrics.pipeline_final_state) == ("error", "NULL")
    assert lifecycle == FULL_CYCLE
    _assert_nothing_left(workspace_root)
    monkeypatch.undo()

    assert await _healthy_run(context, workspace_root, "after-short-canvas") == FULL_CYCLE
    _assert_nothing_left(workspace_root)


@pytest.mark.integration
@pytest.mark.anyio
async def test_repeated_reads_do_not_grow_owned_pipelines(tmp_path) -> None:
    context, workspace_root = _provision(tmp_path)

    for attempt in range(3):
        assert await _healthy_run(context, workspace_root, f"run-{attempt}") == FULL_CYCLE

    _assert_nothing_left(workspace_root)
