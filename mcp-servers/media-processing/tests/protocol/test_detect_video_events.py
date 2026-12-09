# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

import anyio
import pytest
from mcp import Client

from media_mcp.artifacts.workspace import WorkspaceArtifactStore
from media_mcp.contracts.events import MAX_EVENTS_PER_RESULT, DetectVideoEventsRequest, DetectVideoEventsResult
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.mcp.server import (
    PROTOCOL_VERSION,
    EventAnalysisDependencies,
    InferenceDependencies,
    create_server,
)
from media_mcp.pipelines import detect_video_events as detect_video_events_module
from media_mcp.pipelines.detect_video_events import DetectVideoEventsService
from media_mcp.pipelines.events import (
    DetectedEvent,
    EventAnalysis,
    Observation,
    ObservedFrame,
    VideoEventAnalysisCancelled,
    VideoEventAnalysisError,
)
from media_mcp.sources.workspace import WorkspaceSourceResolver

SOURCE_BYTES = b"a finite video"
PROFILE_ID = "basketball-shot-events"
PROFILE_VERSION = 1


@dataclass
class StubProfile:
    """An installed profile, reduced to what the tool needs from one."""

    profile_id: str = PROFILE_ID
    profile_version: int = PROFILE_VERSION
    reducer_id: str = "basketball-shot-reducer-v1"
    event_taxonomy: str = "basketball"
    event_taxonomy_version: int = 1
    analysis_fps: int = 15
    analysis_width: int = 1280
    analysis_height: int = 720
    threshold: float = 0.15
    labels: tuple[str, ...] = ("ball", "rim")
    network_path: Path = Path("/models/network.xml")
    model_proc_path: Path | None = Path("/models/model-proc.json")
    thumbnails_required: bool = True

    def reduce(self, frames: tuple[ObservedFrame, ...]) -> tuple[DetectedEvent, ...]:
        return tuple(
            DetectedEvent(
                event_type="basketball.shot_like",
                source_pts_ns=frame.source_pts_ns,
                confidence=0.5,
            )
            for frame in frames
            if frame.observations
        )


@dataclass
class StubAnalyzer:
    frames: tuple[ObservedFrame, ...]
    calls: list[str] = field(default_factory=list)

    async def analyze(self, source_path, profile, start_ns, end_ns, timeout_seconds) -> EventAnalysis:
        self.calls.append("analyze")
        return EventAnalysis(frames=self.frames, bus_outcome="range-complete", pipeline_final_state="NULL")

    async def capture_frame(self, source_path, profile, source_pts_ns, timeout_seconds) -> bytes:
        self.calls.append(f"capture:{source_pts_ns}")
        return b"\xff\xd8jpeg\xff\xd9"


def _observed(pts_ns: int, *, detected: bool) -> ObservedFrame:
    observations = (Observation(label="rim", confidence=0.9, x=1.0, y=1.0, w=1.0, h=1.0),) if detected else ()
    return ObservedFrame(source_pts_ns=pts_ns, observations=observations)


def _server(tmp_path: Path, analyzer: StubAnalyzer, profiles=None):
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    (input_root / "source.mp4").write_bytes(SOURCE_BYTES)
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"), workspace_root
    )
    installed = {(PROFILE_ID, PROFILE_VERSION): StubProfile()} if profiles is None else profiles
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        inference=InferenceDependencies(
            event_analysis=EventAnalysisDependencies(profiles=installed, analyzer=analyzer)
        ),
    )
    return server, context, workspace_root


def _payload(context, *, profile_id=PROFILE_ID, profile_version=PROFILE_VERSION, key="k1"):
    return {
        "workspace_id": context.workspace_handle.workspace_id,
        "idempotency_key": key,
        "source": {
            "uri": "workspace://inputs/source.mp4",
            "expected_sha256": sha256(SOURCE_BYTES).hexdigest(),
        },
        "options": {
            "analysis_profile_id": profile_id,
            "analysis_profile_version": profile_version,
            "source_range": {"start_ns": 0, "end_ns": 2_000_000_000},
        },
    }


async def _call(server, payload) -> DetectVideoEventsResult:
    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("detect_video_events", payload)
    assert response.structured_content is not None, response.content
    return DetectVideoEventsResult.model_validate(response.structured_content)


def test_detect_video_events_is_advertised_when_its_dependencies_are_supplied(
    tmp_path: Path,
) -> None:
    server, _, _ = _server(tmp_path, StubAnalyzer(frames=()))

    async def listing():
        async with Client(server, mode=PROTOCOL_VERSION) as client:
            return await client.list_tools()

    assert "detect_video_events" in [tool.name for tool in anyio.run(listing).tools]


def test_events_carry_profile_lineage_and_a_published_thumbnail(tmp_path: Path) -> None:
    analyzer = StubAnalyzer(frames=(_observed(0, detected=True), _observed(1_000_000_000, detected=False)))
    server, context, workspace_root = _server(tmp_path, analyzer)

    result = anyio.run(_call, server, _payload(context))

    assert result.status == "ok"
    assert result.data is not None and len(result.data.events) == 1
    event = result.data.events[0]
    assert event.event_type == "basketball.shot_like"
    assert event.source_pts_ns == 0
    assert event.confidence == 0.5
    # The thumbnail is a workspace artifact reference, never bytes in the result.
    assert event.thumbnail is not None
    assert event.thumbnail.media_type == "image/jpeg"
    assert event.evidence.thumbnail_artifact_id == event.thumbnail.artifact_id
    published = workspace_root / event.thumbnail.uri.removeprefix("workspace://")
    assert published.read_bytes() == b"\xff\xd8jpeg\xff\xd9"
    assert result.profile is not None
    assert (result.profile.profile_id, result.profile.reducer_id) == (
        PROFILE_ID,
        "basketball-shot-reducer-v1",
    )
    assert result.metrics.pipeline_final_state == "NULL"
    assert analyzer.calls == ["analyze", "capture:0"]


def test_execution_lineage_reports_a_model_answered_and_names_the_profile(
    tmp_path: Path,
) -> None:
    """The analysis runs a local model, so the result is `model_bound` and never `deterministic`.

    `reproducibility` is what a caller caches on: a `deterministic` answer is a fact about the source
    that holds forever, while a `model_bound` one is a model's opinion that has to be re-derived when
    the model changes. Reporting this event list as deterministic invites a consumer to store a
    model's reading of the media as ground truth. The profile identity comes from the request rather
    than from the installed profile, so the refusal of an uninstalled profile carries lineage too.
    """
    analyzer = StubAnalyzer(frames=(_observed(0, detected=True),))
    server, context, _ = _server(tmp_path, analyzer)

    result = anyio.run(_call, server, _payload(context))

    assert result.status == "ok"
    assert result.execution.reproducibility == "model_bound"
    assert result.execution.model_profile == PROFILE_ID
    assert result.execution.pipeline == "dlstreamer-profile-event-analysis"
    assert result.execution.configuration == f"{PROFILE_ID}@{PROFILE_VERSION}"

    refused = anyio.run(_call, server, _payload(context, profile_version=99, key="k2"))

    assert refused.status == "error"
    assert refused.execution.reproducibility == "model_bound"
    assert refused.execution.model_profile == PROFILE_ID


def test_event_identity_is_deterministic_under_the_same_source_and_profile(
    tmp_path: Path,
) -> None:
    frames = (_observed(0, detected=True),)
    server_one, context_one, _ = _server(tmp_path / "one", StubAnalyzer(frames=frames))
    first = anyio.run(_call, server_one, _payload(context_one))
    server_two, context_two, _ = _server(tmp_path / "two", StubAnalyzer(frames=frames))
    second = anyio.run(_call, server_two, _payload(context_two))

    assert first.data is not None and second.data is not None
    assert [event.event_id for event in first.data.events] == [event.event_id for event in second.data.events]


def test_an_uninstalled_profile_is_refused_before_any_media_work(tmp_path: Path) -> None:
    # The refusal must reach the caller as a typed result naming the registered code, and the
    # analyzer proves the ordering: a profile decided after opening media would have called it.
    analyzer = StubAnalyzer(frames=(_observed(0, detected=True),))
    server, context, _ = _server(tmp_path, analyzer)

    result = anyio.run(_call, server, _payload(context, profile_version=99))

    assert result.status == "error"
    assert result.data is None
    assert result.error is not None
    assert result.error.code == "ANALYSIS_PROFILE_UNSUPPORTED"
    assert result.error.category == "inference"
    assert result.error.retryable is False
    assert result.metrics.pipeline_final_state is None
    assert analyzer.calls == []


def test_evidence_cites_the_source_it_came_from(tmp_path: Path) -> None:
    """`EventEvidence.source_id` is the source's identity, never the event's own.

    Evidence answers "what supports this observation", and an event citing itself supports nothing. The
    field also has one meaning across the repository: every other tool's evidence carries the content
    digest, so a caller correlating events with the bytes they came from reads the same field here.
    """
    analyzer = StubAnalyzer(frames=(_observed(500_000_000, detected=True),))
    server, context, _ = _server(tmp_path, analyzer)

    result = anyio.run(_call, server, _payload(context))

    assert result.status == "ok"
    assert result.source is not None
    assert result.data is not None
    event = result.data.events[0]
    assert event.evidence.source_id == result.source.source_id
    assert event.evidence.source_id != event.event_id
    assert event.evidence.source_id.startswith("sha256:")


@pytest.mark.security
def test_more_events_than_one_result_can_carry_are_refused_before_any_thumbnail(
    tmp_path: Path,
) -> None:
    """The contract bounds the event list, so the service has to decide before it publishes.

    Unguarded, the bound surfaces as a bare pydantic `ValidationError` inside the service — after
    every thumbnail has already been finalized, which is the one thing publication being atomic is
    supposed to prevent. It reaches a caller as an exception rather than a typed result. This is the
    same refusal `extract_visual_entities` makes for an overfull frame, and it is a refusal rather
    than a truncation because a shortened event list reads exactly like a complete one.
    """

    @dataclass
    class FloodingProfile(StubProfile):
        """A profile whose reducer answers with one event past what the result can hold."""

        def reduce(self, frames: tuple[ObservedFrame, ...]) -> tuple[DetectedEvent, ...]:
            return tuple(
                DetectedEvent(
                    event_type="basketball.shot_like",
                    source_pts_ns=index * 1_000_000,
                    confidence=0.5,
                )
                for index in range(MAX_EVENTS_PER_RESULT + 1)
            )

    analyzer = StubAnalyzer(frames=(_observed(0, detected=True),))
    server, context, workspace_root = _server(
        tmp_path,
        analyzer,
        profiles={(PROFILE_ID, PROFILE_VERSION): FloodingProfile()},
    )

    result = anyio.run(_call, server, _payload(context))

    assert result.status == "error"
    assert result.data is None
    assert result.error is not None
    assert result.error.code == "UNSUPPORTED_MEDIA"
    assert result.error.category == "media"
    assert result.error.retryable is False
    assert str(MAX_EVENTS_PER_RESULT) in result.error.message
    # The analysis ran and answered, so its diagnostics belong on the failure like any other.
    assert result.metrics.bus_outcome == "range-complete"
    assert result.metrics.pipeline_final_state == "NULL"
    # Nothing published, and nothing captured: the refusal is decided before the frames are grabbed.
    assert result.artifacts == []
    assert analyzer.calls == ["analyze"], analyzer.calls
    assert not list((workspace_root / "artifacts").rglob("*.jpg"))


def test_a_failure_after_verification_still_names_the_verified_source(tmp_path: Path) -> None:
    """A failure raised past the resolver reports the source it was reading.

    `source` means "the verified source, or null when nothing was verified", so returning null after a
    successful lease tells a caller that verification never happened. Correlating a failure with the
    bytes behind it is the whole use of the field, and every sibling service threads the identity into
    its error result.
    """

    class FailingAnalyzer(StubAnalyzer):
        async def analyze(self, source_path, profile, start_ns, end_ns, timeout_seconds):
            self.calls.append("analyze")
            raise VideoEventAnalysisError("FRAME_NOT_FOUND", "The requested frame was not reached.")

    analyzer = FailingAnalyzer(frames=())
    server, context, _ = _server(tmp_path, analyzer)

    result = anyio.run(_call, server, _payload(context))

    assert result.status == "error"
    assert result.error is not None and result.error.code == "FRAME_NOT_FOUND"
    assert result.data is None
    assert analyzer.calls == ["analyze"], "the failure must come from past the resolver"
    assert result.source is not None, "verification happened, so the source must be reported"
    assert result.source.uri == "workspace://inputs/source.mp4"
    assert result.source.sha256 == sha256(SOURCE_BYTES).hexdigest()
    assert result.source.source_id == f"sha256:{sha256(SOURCE_BYTES).hexdigest()}"


@pytest.mark.anyio
async def test_a_deadline_is_reported_as_a_deadline_and_not_as_an_artifact_failure(
    tmp_path: Path,
) -> None:
    """`TimeoutError` is a subclass of `OSError`, which made this misreport for as long as it existed.

    The service caught `(ArtifactStoreError, OSError)` before `TimeoutError`, so a call that ran out of
    its own budget was told its bytes could not be persisted — non-retryable — when a retry is exactly
    the remedy. Found on 2026-08-26 by the equivalent test on `detect_objects`, which shares the shape.
    """

    @dataclass
    class BlockingAnalyzer(StubAnalyzer):
        entered: anyio.Event = field(default_factory=anyio.Event)

        async def analyze(self, source_path, profile, start_ns, end_ns, timeout_seconds) -> EventAnalysis:
            self.calls.append("analyze")
            self.entered.set()
            await anyio.sleep_forever()
            raise AssertionError("unreachable")

    analyzer = BlockingAnalyzer(frames=(_observed(0, detected=True),))
    server, context, _ = _server(tmp_path, analyzer)

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "detect_video_events",
            _payload(context, key="deadline") | {"execution": {"timeout_seconds": 1}},
        )

    result = DetectVideoEventsResult.model_validate(response.structured_content)
    assert analyzer.entered.is_set(), "the analyzer must be reached inside the deadline"
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "DEADLINE_EXCEEDED"
    assert result.error.retryable is True
    assert result.artifacts == []


class NativeWorkAnalyzer:
    """Stands in for the adapter during native work: a cancel arrives as its own cancelled type,
    carrying the pipeline's terminal state, as `run_native` translates it."""

    def __init__(self, on_entry: Callable[[], None] = lambda: None) -> None:
        self.entered = anyio.Event()
        self.on_entry = on_entry

    async def analyze(self, source_path, profile, start_ns, end_ns, timeout_seconds) -> EventAnalysis:
        self.on_entry()
        self.entered.set()
        try:
            await anyio.sleep_forever()
        except anyio.get_cancelled_exc_class() as cancelled:
            # No bus message ends a cancelled run, so the runner records no outcome for it.
            raise VideoEventAnalysisCancelled(cancelled, pipeline_final_state="NULL") from cancelled
        raise AssertionError("unreachable")

    async def capture_frame(self, source_path, profile, source_pts_ns, timeout_seconds) -> bytes:
        raise AssertionError("no event, so no capture")


def _direct_service(tmp_path: Path, analyzer) -> tuple[DetectVideoEventsService, object]:
    _, context, _ = _server(tmp_path, StubAnalyzer(frames=()))
    service = DetectVideoEventsService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        analysis_profiles={(PROFILE_ID, PROFILE_VERSION): StubProfile()},
        analyzer=analyzer,
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
    )
    return service, context


@pytest.mark.security
@pytest.mark.anyio
async def test_the_services_own_deadline_during_native_work_is_a_typed_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native_work_deadline
) -> None:
    """The budget runs out while the analysis is inside native work. The adapter's cancellation is not
    the scope's own exception, so without the service asking which scope fired it escapes as a bare
    cancellation. The deadline expires as native work starts rather than after a fixed time, so it holds
    on any host."""
    monkeypatch.setattr(detect_video_events_module, "fail_after", native_work_deadline.fail_after)
    analyzer = NativeWorkAnalyzer(on_entry=native_work_deadline.expire)
    service, context = _direct_service(tmp_path, analyzer)

    result = await service.detect(DetectVideoEventsRequest.model_validate(_payload(context)))

    assert analyzer.entered.is_set()
    assert result.status == "error"
    assert result.error is not None
    assert (result.error.code, result.error.retryable) == ("DEADLINE_EXCEEDED", True)
    assert (result.metrics.bus_outcome, result.metrics.pipeline_final_state) == (None, "NULL")


@pytest.mark.anyio
async def test_a_callers_own_cancel_during_native_work_stays_a_cancellation(
    tmp_path: Path,
) -> None:
    analyzer = NativeWorkAnalyzer()
    service, context = _direct_service(tmp_path, analyzer)
    request = DetectVideoEventsRequest.model_validate(_payload(context, key="cancelled"))
    cancelled: list[BaseException] = []

    async def call(scope: anyio.CancelScope) -> None:
        with scope:
            try:
                await service.detect(request)
            except anyio.get_cancelled_exc_class() as error:
                cancelled.append(error)
                raise

    scope = anyio.CancelScope()
    async with anyio.create_task_group() as group:
        group.start_soon(call, scope)
        await analyzer.entered.wait()
        scope.cancel()

    assert cancelled, "the caller's cancellation must propagate, not become a failure"
    replay = await service.detect(request)
    assert replay.status == "cancelled" and replay.error is not None and replay.error.code is None
