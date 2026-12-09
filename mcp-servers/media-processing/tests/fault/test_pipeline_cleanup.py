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
from media_mcp.contracts.audio import ExtractAudioRequest
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.pipelines.audio import (
    AudioExtractionCancelled,
    AudioExtractionError,
    AudioPiecePlan,
)
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.extract_audio import ExtractAudioService
from media_mcp.pipelines.gst_audio import GstAudioExtractor
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.sources.workspace import WorkspaceSourceResolver

FIXTURE = Path(__file__).parents[1] / "media" / "h264-aac-2s.mp4"
#: From the fixture's sibling manifest. Every node here calls the adapter or the service directly,
#: so where the adapter is called directly the duration the service would have discovered is
#: supplied by hand.
FIXTURE_DURATION_NS = 2_021_333_333


def _one_piece(source: Path, output: Path, *, timeout_seconds: float = 10) -> AudioPiecePlan:
    """The plan for a single piece covering the whole source, which seeks not at all.

    That is the default request shape and the one every node below uses except the
    mid-set failure, so the pipeline each of these nodes tears down is the same one the primary use
    case runs.
    """
    return AudioPiecePlan(
        source_path=source,
        output_paths=(output,),
        requested_range=None,
        source_duration_ns=FIXTURE_DURATION_NS,
        piece_duration_ns=None,
        overlap_ns=0,
        stream_index=0,
        timeout_seconds=timeout_seconds,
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

    The extractor's own loop is the only place a bus error observed *after* startup is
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


def _provision_service(tmp_path, extractor, idempotency_key: str):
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
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        discoverer=GstPbutilsMediaDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )
    request = ExtractAudioRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": idempotency_key,
            "source": {
                "uri": f"workspace://inputs/{FIXTURE.name}",
                "expected_sha256": digest,
            },
            "execution": {"timeout_seconds": 10},
        }
    )
    return workspace_root, service, request


@pytest.mark.integration
@pytest.mark.anyio
async def test_extract_audio_releases_pipeline_resources(tmp_path) -> None:  # pylint: disable=too-many-statements  # one node walks every abnormal exit in order, each followed by a healthy run
    success_lifecycle: list[str] = []
    success = await GstAudioExtractor(success_lifecycle.append).extract(_one_piece(FIXTURE, tmp_path / "success.wav"))
    assert success.bus_outcome == "eos"
    assert success.pipeline_final_state == "NULL"
    assert success_lifecycle == ["PLAYING", "NULL"]

    corrupt_path = tmp_path / "corrupt.mp4"
    corrupt_path.write_bytes(FIXTURE.read_bytes()[:256])
    corrupt_lifecycle: list[str] = []
    with pytest.raises(AudioExtractionError) as corrupt_error:
        await GstAudioExtractor(corrupt_lifecycle.append).extract(_one_piece(corrupt_path, tmp_path / "corrupt.wav"))
    assert corrupt_error.value.code == "MEDIA_CORRUPT"
    assert corrupt_error.value.pipeline_final_state == "NULL"
    assert corrupt_lifecycle[-1:] == ["NULL"]

    now_ns = 0
    timeout_lifecycle: list[str] = []

    def clock() -> int:
        return now_ns

    def observe_timeout_lifecycle(state: str) -> None:
        nonlocal now_ns
        timeout_lifecycle.append(state)
        if state == "PLAYING":
            now_ns = 1_000_000_000

    with pytest.raises(AudioExtractionError) as timeout_error:
        await GstAudioExtractor(
            observe_timeout_lifecycle,
            clock=clock,
        ).extract(_one_piece(FIXTURE, tmp_path / "timeout.wav", timeout_seconds=1))
    assert timeout_error.value.code == "DEADLINE_EXCEEDED"
    assert timeout_error.value.bus_outcome is None
    assert timeout_error.value.pipeline_final_state == "NULL"
    assert timeout_lifecycle == ["PLAYING", "NULL"]

    after_timeout = await GstAudioExtractor().extract(_one_piece(FIXTURE, tmp_path / "after-timeout.wav"))
    assert after_timeout.pipeline_final_state == "NULL"

    started = Event()
    release_after_cancellation = Event()
    cancellation_lifecycle: list[str] = []

    def observe_cancellation_lifecycle(state: str) -> None:
        cancellation_lifecycle.append(state)
        if state == "PLAYING":
            started.set()
            release_after_cancellation.wait()

    extractor = GstAudioExtractor(observe_cancellation_lifecycle)
    scope_ready = anyio.Event()
    finished = anyio.Event()
    cancel_scope = anyio.CancelScope()
    cancellation_errors: list[AudioExtractionCancelled] = []

    async def run_extraction() -> None:
        with cancel_scope:
            scope_ready.set()
            try:
                await extractor.extract(_one_piece(FIXTURE, tmp_path / "cancelled.wav"))
            except AudioExtractionCancelled as error:
                cancellation_errors.append(error)
        finished.set()

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run_extraction)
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
    assert len(cancellation_errors) == 1
    assert cancellation_errors[0].bus_outcome is None
    assert cancellation_errors[0].pipeline_final_state == "NULL"
    assert cancellation_lifecycle == ["PLAYING", "NULL"]

    after_cancellation = await GstAudioExtractor().extract(_one_piece(FIXTURE, tmp_path / "after-cancellation.wav"))
    assert after_cancellation.pipeline_final_state == "NULL"

    # A failure clears its traceback frames on the worker thread (`gst_support.run_native`), so no
    # pipeline outlives its call: the native state machine shows none left alive at all.
    assert _live_pipeline_states() == []


@pytest.mark.security
@pytest.mark.integration
@pytest.mark.anyio
async def test_extract_audio_reports_a_bus_error_after_the_running_state_as_corrupt_media(
    tmp_path,
) -> None:
    """An error the running loop pops is corrupt media, and the pipeline is still released.

    Reaching the running state is itself the evidence that the requested stream linked:
    this graph pre-rolls only through the pad the demux linker connected, so `NO_AUDIO_STREAM`
    here would mean the adapter took an unlinked stream for an absent one on a route where it
    cannot be one. The bus outcome pins that the failure came from the error branch rather
    than from a deadline or a startup wait, and the lifecycle pair pins that a failure this
    late still released the probe and reached the terminal state.
    """

    lifecycle: list[str] = []

    def observe_lifecycle(state: str) -> None:
        lifecycle.append(state)
        if state == "PLAYING":
            _fail_the_running_pipeline_on_the_bus()

    with pytest.raises(AudioExtractionError) as bus_error:
        await GstAudioExtractor(observe_lifecycle).extract(_one_piece(FIXTURE, tmp_path / "bus-error.wav"))

    assert bus_error.value.code == "MEDIA_CORRUPT"
    assert bus_error.value.retryable is False
    assert bus_error.value.bus_outcome == "error"
    assert bus_error.value.pipeline_final_state == "NULL"
    assert lifecycle == ["PLAYING", "NULL"]

    after_bus_error = await GstAudioExtractor().extract(_one_piece(FIXTURE, tmp_path / "after-bus-error.wav"))
    assert after_bus_error.pieces[0].sample_count > 0
    assert after_bus_error.bus_outcome == "eos"
    assert after_bus_error.pipeline_final_state == "NULL"


@pytest.mark.integration
@pytest.mark.anyio
async def test_extract_audio_releases_every_pipeline_when_a_piece_of_a_set_fails(
    tmp_path,
) -> None:
    """A set runs one pipeline per piece, and a failure in the second still releases both.

    This is the route a multi-piece extraction adds: the first piece completed and was torn down
    before the second was built, so the two lifecycle cycles are the evidence that no run outlived
    its own terminal transition — and the failing one reached `NULL` like any other. The error is
    injected on the *second* running state, because no truncation of this fixture reaches the pumping
    loop at all (see `_fail_the_running_pipeline_on_the_bus`).

    Reaching that injection requires the first piece to have tiled exactly: started at 0 and reached
    the 1.5 s stop it was seeked to, which this fixture's 2 s audio track is long enough to serve. If
    this node instead fails with `UNSUPPORTED_MEDIA` naming piece 0, that is the adapter reporting
    that a sample-accurate seek in the pinned runtime does not land on the sample it asked for — a
    real finding about whether the published geometry is servable, rather than a fault in this node.
    """

    lifecycle: list[str] = []

    def observe_lifecycle(state: str) -> None:
        lifecycle.append(state)
        if state == "PLAYING" and lifecycle.count("PLAYING") == 2:
            _fail_the_running_pipeline_on_the_bus()

    plan = AudioPiecePlan(
        source_path=FIXTURE,
        output_paths=(tmp_path / "piece-0.wav", tmp_path / "piece-1.wav"),
        requested_range=None,
        source_duration_ns=FIXTURE_DURATION_NS,
        piece_duration_ns=1_500_000_000,
        overlap_ns=500_000_000,
        stream_index=0,
        timeout_seconds=10,
    )

    with pytest.raises(AudioExtractionError) as mid_set_error:
        await GstAudioExtractor(observe_lifecycle).extract(plan)

    assert mid_set_error.value.code == "MEDIA_CORRUPT"
    assert mid_set_error.value.bus_outcome == "error"
    assert mid_set_error.value.pipeline_final_state == "NULL"
    assert lifecycle == ["PLAYING", "NULL", "PLAYING", "NULL"]

    after_mid_set_error = await GstAudioExtractor().extract(_one_piece(FIXTURE, tmp_path / "after-mid-set-error.wav"))
    assert after_mid_set_error.pieces[0].sample_count > 0
    assert after_mid_set_error.pipeline_final_state == "NULL"


@pytest.mark.integration
@pytest.mark.anyio
async def test_extract_audio_service_replays_real_pipeline_timeout_diagnostics(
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
        GstAudioExtractor(observe_lifecycle, clock=clock),
        "real-pipeline-timeout",
    )

    result = await service.extract(request)
    replay = await service.extract(request)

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
    assert list(artifact_root.rglob("*.wav")) == []


@pytest.mark.integration
@pytest.mark.anyio
async def test_extract_audio_service_replays_real_pipeline_cancellation_diagnostics(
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
        GstAudioExtractor(observe_lifecycle),
        "real-pipeline-cancellation",
    )
    scope_ready = anyio.Event()
    finished = anyio.Event()
    cancel_scope: anyio.CancelScope | None = None

    async def run_extraction() -> None:
        nonlocal cancel_scope
        with anyio.CancelScope() as scope:
            cancel_scope = scope
            scope_ready.set()
            await service.extract(request)
        finished.set()

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run_extraction)
        try:
            await scope_ready.wait()
            # A generous deadline is a deadlock breaker, not a promptness bound — see the
            # cancellation wait in `test_extract_audio_releases_pipeline_resources`.
            assert await to_thread.run_sync(started.wait, 30)
            assert cancel_scope is not None
            cancel_scope.cancel()
        finally:
            release_after_cancellation.set()
        await finished.wait()

    replay = await service.extract(request)
    assert replay.status == "cancelled"
    assert replay.error is not None
    assert replay.error.code is None
    assert replay.metrics.bus_outcome is None
    assert replay.metrics.pipeline_final_state == "NULL"
    assert replay.pipeline is not None
    assert lifecycle == ["PLAYING", "NULL"]
    artifact_root = workspace_root / "artifacts"
    assert list(artifact_root.rglob("*.partial")) == []
    assert list(artifact_root.rglob("*.wav")) == []
