# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
"""Teardown claims about `track_objects`' graph, against real media and both real models.

The graph is the first here with two inference elements and a buffer-dropping probe ahead of them, and
its consume step maps every frame's memory. Each of those is a way to leave a pipeline alive, so the
sibling graphs' teardown evidence says nothing about this one. Every case pairs an abnormal run with a
healthy one in the same process, and adds the one observation the lifecycle controller cannot author:
the native state of every pipeline still alive after a forced collection.
"""

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison
# `gi.require_version` has to run before each `gi.repository` import, so the imports sit in the
# helpers that need them.
# pylint: disable=import-outside-toplevel

import gc
import json
import struct
from hashlib import sha256
from pathlib import Path
from threading import Event

import anyio
import pytest
from anyio import to_thread

from media_mcp.contracts.tracks import TrackObjectsRequest
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.gst_tracks import GstTrackingAnalyzer
from media_mcp.pipelines.models import ModelProfileResolver, profiles_directory
from media_mcp.pipelines.track_objects import TrackingModels, TrackObjectsService
from media_mcp.pipelines.tracks import TrackingCancelled, TrackingError
from media_mcp.sources.workspace import WorkspaceSourceResolver

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

FIXTURE = Path(__file__).parents[1] / "media" / "h264-video-only-2s.mp4"
BFRAMES = Path(__file__).parents[1] / "media" / "h264-bframes-4s.mp4"
MODEL_CACHE = Path("/models")
POSE = ("person-pose-v1", 1)
REID = ("person-reid-v1", 1)


def _live_pipeline_states() -> list[str]:
    """The actual state of every pipeline object still alive, read off the native objects."""
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    gc.collect()
    return [pipeline.current_state.value_nick for pipeline in gc.get_objects() if isinstance(pipeline, Gst.Pipeline)]


class StartupGateClock:
    """Parks the worker on the adapter's clock after the graph is built and before it runs.

    That is where a cancel during model load lands: both inference elements compile their networks
    on the way to PAUSED. Every later read reports the budget spent, so a startup wait that did not
    test for cancellation first could only end as a deadline — the outcome, not a duration, is what
    discriminates.
    """

    EXHAUSTED_NS = 10 * 60 * 1_000_000_000

    def __init__(self, entered: Event, release: Event) -> None:
        self._entered = entered
        self._release = release
        self._calls = 0

    def __call__(self) -> int:
        self._calls += 1
        if self._calls == 1:
            self._entered.set()
            self._release.wait()
            return 0
        return self.EXHAUSTED_NS


class OutcomeRecordingAnalyzer:
    """Runs the real adapter and keeps how it ended, which the service does not re-raise."""

    def __init__(self, analyzer: GstTrackingAnalyzer) -> None:
        self._analyzer = analyzer
        self.outcomes: list[tuple[str, str | None, str | None, str | None]] = []

    async def analyze(self, request, timeout_seconds):
        try:
            analysis = await self._analyzer.analyze(request, timeout_seconds)
        except TrackingCancelled as error:
            self.outcomes.append(("cancelled", None, error.bus_outcome, error.pipeline_final_state))
            raise
        except TrackingError as error:
            self.outcomes.append(("error", error.code, error.bus_outcome, error.pipeline_final_state))
            raise
        self.outcomes.append(("ok", None, analysis.bus_outcome, analysis.pipeline_final_state))
        return analysis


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


def _resolver(profile_id: str) -> ModelProfileResolver:
    return ModelProfileResolver(manifest_path=profiles_directory() / f"{profile_id}.json", cache_root=MODEL_CACHE)


def _provision(tmp_path: Path, payload: bytes, name: str = FIXTURE.name):
    workspace_root = tmp_path / "workspace"
    (workspace_root / "inputs").mkdir(parents=True, exist_ok=True)
    (workspace_root / "inputs" / name).write_bytes(payload)
    return LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"), workspace_root
    )


def _service(context, analyzer) -> TrackObjectsService:
    return TrackObjectsService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        models=TrackingModels(
            detection_profiles={POSE: _resolver(POSE[0])},
            reid_profiles={REID: _resolver(REID[0])},
            analyzer=analyzer,
        ),
        capacity=MediaOperationCapacity(1),
    )


def _request(context, name: str, payload: bytes, key: str) -> TrackObjectsRequest:
    return TrackObjectsRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": key,
            "source": {
                "uri": f"workspace://inputs/{name}",
                "expected_sha256": sha256(payload).hexdigest(),
            },
            "options": {
                "detection_profile_id": POSE[0],
                "detection_profile_version": POSE[1],
                "reid_profile_id": REID[0],
                "reid_profile_version": REID[1],
                "source_range": {"start_ns": 0, "end_ns": 2_000_000_000},
            },
            "execution": {"timeout_seconds": 60},
        }
    )


def _no_artifacts(context) -> None:
    """This tool publishes nothing, so nothing may be staged or published by any run."""
    artifacts = context.workspace_root / "artifacts"
    assert not artifacts.exists() or not any(path.is_file() for path in artifacts.rglob("*"))


async def _healthy(tmp_path: Path) -> list[str]:
    lifecycle: list[str] = []
    payload = FIXTURE.read_bytes()
    context = _provision(tmp_path / "healthy", payload)
    analyzer = OutcomeRecordingAnalyzer(GstTrackingAnalyzer(lifecycle.append))

    result = await _service(context, analyzer).track(_request(context, FIXTURE.name, payload, "ok"))

    assert result.status == "ok", result.error
    assert analyzer.outcomes == [("ok", None, "eos", "NULL")]
    assert (result.metrics.bus_outcome, result.metrics.pipeline_final_state) == ("eos", "NULL")
    _no_artifacts(context)
    return lifecycle


async def test_cancelled_tracking_reaches_null_and_publishes_nothing(tmp_path: Path) -> None:
    """A cancel during model load ends the one pipeline at NULL, and the next run is clean.

    Nothing is recorded as complete: the idempotency record holds a cancelled result, and this tool
    has no artifact to leave half-written.
    """
    payload = FIXTURE.read_bytes()
    context = _provision(tmp_path / "cancelled", payload)
    entered_startup = Event()
    release_after_cancellation = Event()
    lifecycle: list[str] = []
    analyzer = OutcomeRecordingAnalyzer(
        GstTrackingAnalyzer(lifecycle.append, clock=StartupGateClock(entered_startup, release_after_cancellation))
    )
    service = _service(context, analyzer)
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
                await service.track(_request(context, FIXTURE.name, payload, "cancelled"))
            except cancelled_exc_class as error:
                cancellations.append(error)
                raise

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run)
        await scope_ready.wait()
        await to_thread.run_sync(entered_startup.wait, 60)
        assert entered_startup.is_set(), "the adapter never reached its startup wait"
        assert cancel_scope is not None
        cancel_scope.cancel()
        release_after_cancellation.set()

    assert cancellations, "the caller's own cancellation must propagate"
    assert [outcome[:2] for outcome in analyzer.outcomes] == [("cancelled", None)]
    assert analyzer.outcomes[0][3] == "NULL"
    # Built and never started: the controller announced only the terminal state it reached.
    assert lifecycle == ["NULL"]
    _no_artifacts(context)
    assert set(_live_pipeline_states()) <= {"null"}
    # The recorded outcome is what a retry under the key replays: cancelled, with no code, and with
    # the source and lineage verified before the cancel arrived.
    replay = await service.track(_request(context, FIXTURE.name, payload, "cancelled"))
    assert replay.status == "cancelled"
    assert replay.error is not None and replay.error.code is None
    assert replay.source is not None and replay.source.sha256 == sha256(payload).hexdigest()
    assert replay.lineage is not None and replay.lineage.reid.profile_version == REID[1]
    assert len(analyzer.outcomes) == 1, "a replay must not run the pipeline again"

    assert await _healthy(tmp_path) == ["PLAYING", "NULL"]
    assert set(_live_pipeline_states()) <= {"null"}


@pytest.mark.security
async def test_a_corrupt_source_fails_typed_and_a_healthy_run_follows_in_one_process(
    tmp_path: Path,
) -> None:
    whole = FIXTURE.read_bytes()
    # A header truncation: the demuxer errors before any stream appears (measured in the pinned
    # runtime, as `gst_support.DemuxStreamLinker` records). Cutting at a third instead still decodes
    # the frames that survive and ends cleanly, which is not an abnormal run at all.
    payload = whole[:512]
    name = "truncated.mp4"
    context = _provision(tmp_path / "corrupt", payload, name)
    lifecycle: list[str] = []
    analyzer = OutcomeRecordingAnalyzer(GstTrackingAnalyzer(lifecycle.append))

    result = await _service(context, analyzer).track(_request(context, name, payload, "bad"))

    assert result.status == "error"
    assert result.error is not None
    # The inference stage reports the media it could not start on as its own failure, as every
    # DL Streamer tool here does (`docs/using/error-codes.md`, the `inference` category row).
    assert (result.error.code, result.error.category) == ("MEDIA_CORRUPT", "inference")
    # A startup failure ends before the pumping loop, so it publishes no bus outcome of its own.
    assert analyzer.outcomes == [("error", "MEDIA_CORRUPT", None, "NULL")]
    assert (result.metrics.bus_outcome, result.metrics.pipeline_final_state) == (None, "NULL")
    assert lifecycle == ["NULL"]
    _no_artifacts(context)
    assert set(_live_pipeline_states()) <= {"null"}

    assert await _healthy(tmp_path) == ["PLAYING", "NULL"]
    assert set(_live_pipeline_states()) <= {"null"}


async def test_a_timestamp_discontinuity_is_refused_typed_and_a_healthy_run_follows(
    tmp_path: Path,
) -> None:
    """The refusal is raised on the worker from a break a streaming-thread probe recorded."""
    payload = _repeated_pts()
    name = "repeated-pts.mp4"
    context = _provision(tmp_path / "discontinuous", payload, name)
    lifecycle: list[str] = []
    analyzer = OutcomeRecordingAnalyzer(GstTrackingAnalyzer(lifecycle.append))

    result = await _service(context, analyzer).track(_request(context, name, payload, "broken"))

    assert result.status == "error"
    assert result.error is not None
    assert (result.error.code, result.error.category) == ("UNSUPPORTED_MEDIA", "inference")
    assert [(kind, code, state) for kind, code, _, state in analyzer.outcomes] == [
        ("error", "UNSUPPORTED_MEDIA", "NULL")
    ]
    assert result.metrics.pipeline_final_state == "NULL"
    # The repeat is four frames in, so it can be consumed while the run still waits for PLAYING.
    assert lifecycle in (["NULL"], ["PLAYING", "NULL"])
    _no_artifacts(context)
    assert set(_live_pipeline_states()) <= {"null"}

    assert await _healthy(tmp_path) == ["PLAYING", "NULL"]
    assert set(_live_pipeline_states()) <= {"null"}


async def test_repeated_runs_do_not_grow_owned_pipelines(tmp_path: Path) -> None:
    """Native state crosses operation boundaries, so the third run is the one that catches a leak."""
    for attempt in range(3):
        await _healthy(tmp_path / f"run-{attempt}")
    assert set(_live_pipeline_states()) <= {"null"}
