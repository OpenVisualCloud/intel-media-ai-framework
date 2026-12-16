# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
"""Teardown claims about `detect_objects`' still-image graph, against real media.

The graph is new in one way that matters here: it opens **no container**, so it is the first in this
repository whose source links statically and whose startup therefore has no dynamic pad to wait for. A
teardown property proved for the demuxing graphs is not evidence about this one, which is why these
cases exist rather than being assumed from the siblings.

`detect_objects` also differs from `extract_visual_entities` in what a cancelled run leaves behind: it
publishes artifacts, so it owns an idempotency record and *records* a cancelled outcome instead of
having nowhere to put one. What is asserted below is the adapter's own release, plus one observation the
controller cannot author — the live state of every pipeline object still in the process.
"""

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison
# `gi.require_version` has to run before each `gi.repository` import, so the imports sit in the
# helpers that need them.
# pylint: disable=import-outside-toplevel

import gc
from pathlib import Path, PurePosixPath
from shutil import copyfile
from threading import Event

import anyio
import pytest
from anyio import to_thread

from media_mcp.artifacts.provenance import ArtifactOrigin
from media_mcp.artifacts.read import WorkspaceArtifactReader
from media_mcp.artifacts.workspace import ArtifactPublication, WorkspaceArtifactStore
from media_mcp.contracts.artifact import SourceTimeRange
from media_mcp.contracts.common import SourceIdentity
from media_mcp.contracts.detections import DetectObjectsRequest
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.detect_objects import DetectObjectsService
from media_mcp.pipelines.detections import ImageDetectionCancelled, ImageDetectionError
from media_mcp.pipelines.gst_detections import GstImageDetector
from media_mcp.pipelines.models import ModelProfileResolver, profiles_directory

FRAME_FIXTURE = Path(__file__).parents[1] / "media" / "h264-omz-crossroad-1f.mp4"
# Asked of the package rather than spelled as a container path: the document is package data, so it
# travels wherever the package is installed and no image layout is assumed here.
MODEL_CACHE = Path("/models")
PROFILE_ID = "coco-detection-v1"
MODEL_MANIFEST = profiles_directory() / f"{PROFILE_ID}.json"


def _live_pipeline_states() -> list[str]:
    """The actual state of every pipeline still alive, read off the native objects.

    Everything else here comes from the lifecycle controller's own report. A controller that announced
    a terminal state it never reached would leave those assertions passing while the pipelines stayed
    alive, so release needs one observation the subject cannot produce.
    """
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    gc.collect()
    return [pipeline.current_state.value_nick for pipeline in gc.get_objects() if isinstance(pipeline, Gst.Pipeline)]


class StartupGateClock:
    """Parks the worker on the adapter's own clock, just before startup begins.

    The adapter reads its clock once to compute the deadline and again on every pass of the startup
    wait. Blocking the first read leaves the worker after the graph is built and before it reaches the
    running state, which is where a cancel arriving during model load lands. Every later read reports
    the budget as already spent, so a startup wait that does not test for cancellation before spending
    it can only end as a deadline. That difference in *outcome*, never a measured duration, is what this
    gate discriminates.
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


class OutcomeRecordingDetector:
    """Runs the real adapter, keeping how it ended.

    The service re-raises the caller's own cancellation rather than the adapter's typed one, so the
    terminal state the pipeline reached is observable nowhere else.
    """

    def __init__(self, detector) -> None:
        self._detector = detector
        self.outcomes: list[tuple[str, str | None, str | None]] = []

    async def detect(self, *args, **kwargs):
        try:
            analysis = await self._detector.detect(*args, **kwargs)
        except ImageDetectionCancelled as error:
            self.outcomes.append(("cancelled", None, error.pipeline_final_state))
            raise
        except ImageDetectionError as error:
            self.outcomes.append(("error", error.code, error.pipeline_final_state))
            raise
        self.outcomes.append(("ok", None, analysis.pipeline_final_state))
        return analysis

    async def crop(self, *args, **kwargs):
        return await self._detector.crop(*args, **kwargs)


def _provision(tmp_path):
    workspace_root = tmp_path / "workspace"
    (workspace_root / "inputs").mkdir(parents=True)
    copyfile(FRAME_FIXTURE, workspace_root / "inputs" / FRAME_FIXTURE.name)
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    return context


async def _published_frame(context, payload: bytes):
    """Publish a real JPEG as an artifact, without needing the sampling pipeline for a teardown test."""
    store = WorkspaceArtifactStore()
    async with store.stage(context) as staged:
        staged.path.write_bytes(payload)
        (stored,) = await store.finalize_many(
            context,
            (
                ArtifactPublication(
                    staged=staged,
                    relative_path=PurePosixPath("frames", "fault-frame.jpg"),
                    origin=ArtifactOrigin(
                        artifact_id="fault-frame",
                        media_type="image/jpeg",
                        source_range=SourceTimeRange(start_ns=0, end_ns=33_333_333),
                        source=SourceIdentity(
                            uri=f"workspace://inputs/{FRAME_FIXTURE.name}",
                            source_id=f"sha256:{'c2' * 32}",
                            sha256="c2" * 32,
                            size_bytes=49_747,
                        ),
                        tool_contract="sample_frames@0.1.0",
                    ),
                ),
            ),
        )
    return stored


def _service(context, detector) -> DetectObjectsService:
    return DetectObjectsService(
        execution_context=context,
        artifact_reader=WorkspaceArtifactReader(),
        detection_profiles={
            (PROFILE_ID, 1): ModelProfileResolver(manifest_path=MODEL_MANIFEST, cache_root=MODEL_CACHE)
        },
        detector=detector,
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        capacity=MediaOperationCapacity(1),
    )


def _request(context, stored, key: str) -> DetectObjectsRequest:
    return DetectObjectsRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": key,
            "images": [
                {
                    "artifact_uri": stored.uri,
                    "expected_sha256": f"sha256:{stored.sha256}",
                }
            ],
            "options": {
                "detection_profile_id": PROFILE_ID,
                "detection_profile_version": 1,
            },
            "execution": {"timeout_seconds": 30},
        }
    )


@pytest.mark.integration
@pytest.mark.anyio
async def test_cancelling_during_startup_releases_the_still_image_pipeline(tmp_path) -> None:
    """A cancel arriving before the graph runs must still leave it torn down.

    The gated clock parks the worker after the pipeline is built and before it reaches the running
    state. If the startup wait spent its budget instead of testing for cancellation, the outcome would
    be a deadline rather than a cancellation, and the assertion on the recorded outcome catches that.
    """
    context = _provision(tmp_path)
    stored = await _published_frame(context, FRAME_FIXTURE.read_bytes())

    entered_startup = Event()
    release_after_cancellation = Event()
    lifecycle: list[str] = []
    detector = OutcomeRecordingDetector(
        GstImageDetector(
            lifecycle.append,
            clock=StartupGateClock(entered_startup, release_after_cancellation),
        )
    )
    service = _service(context, detector)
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
                await service.detect(_request(context, stored, "cancelled"))
            except cancelled_exc_class as error:
                cancellations.append(error)
                raise

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run)
        await scope_ready.wait()
        await to_thread.run_sync(entered_startup.wait, 30)
        assert entered_startup.is_set(), "the adapter never reached its startup wait"
        assert cancel_scope is not None
        cancel_scope.cancel()
        release_after_cancellation.set()

    assert cancellations, "the caller's own cancellation must propagate"
    assert detector.outcomes, "the adapter must report how it ended"
    outcome, code, final_state = detector.outcomes[-1]
    assert (outcome, code) == ("cancelled", None)
    assert final_state == "NULL"
    assert lifecycle[-1] == "NULL"
    assert set(_live_pipeline_states()) <= {"null"}


@pytest.mark.integration
@pytest.mark.anyio
async def test_repeated_detections_do_not_grow_owned_pipelines(tmp_path) -> None:
    """Native state crosses operation boundaries, so the third run is the one that catches a leak."""
    context = _provision(tmp_path)
    stored = await _published_frame(context, FRAME_FIXTURE.read_bytes())
    service = _service(context, GstImageDetector())

    for attempt in range(3):
        result = await service.detect(_request(context, stored, f"run-{attempt}"))
        # The fixture is an MP4, not a JPEG, so decoding it as a still fails — which is exactly the
        # repeated *failure* path a leak would hide in.
        assert result.status == "error"
        assert result.error is not None
        assert result.metrics.pipeline_final_state in {None, "NULL"}

    assert set(_live_pipeline_states()) <= {"null"}
    staging_root = context.workspace_root / "artifacts" / ".staging"
    assert not staging_root.exists() or list(staging_root.iterdir()) == []
