# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The shared key-unit seek's abnormal paths on a B-frame source, each followed by a healthy run.

`GraphRunner` aims a key-unit seek `KEY_UNIT_SEEK_LEAD_NS` before the instant an operation needs, gates
the lead with a pad probe, and refuses a seek whose segment still opens after the instant
(`gst_graph.SeekGate`). Two of its paths end a run abnormally, and both are driven here against every
adapter that seeks by key unit:

- **The refusal.** No committed source reorders by more than the lead, and media is never generated at
  test time, so each node takes the lead away instead: with a zero lead the seek to 3 s lands at the
  keyframe presenting at 3.067 s, exactly as it did before the lead existed, and the runner has to
  refuse it from the segment the native probe read. That is the one observation of the guard on real
  media; the unit layer proves its arithmetic.
- **A source that ends before the instant**, where the gate drops every frame the lead delivered after
  the first. The run must still end on the operation's own end-of-stream verdict. The first frame
  after the seek always passes so that the sink has a buffer to pre-roll on. Seeded on 2026-10-12, the
  run ended the same way with that frame dropped as well, so this node shows that path works and does
  not prove the rule is needed. The unit layer pins the decision.

Every abnormal run is followed in the same process by a healthy led seek that must answer from the frame
at 3 s, and no pipeline may be left alive in any state but `NULL`.
"""

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison
# `gi.require_version` has to run before each `gi.repository` import, so the imports sit in the
# helpers that need them.
# pylint: disable=import-outside-toplevel

import gc
import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import pytest

from media_mcp.contracts.ocr import RunFrameOcrRequest
from media_mcp.contracts.tracks import TrackObjectsRequest
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.pipelines import gst_graph
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.clip import ClipPlan, ClipWindow, VideoClipError
from media_mcp.pipelines.events import DetectedEvent, ObservedFrame, VideoEventAnalysisError
from media_mcp.pipelines.frames import FrameSamplingError, frame_selection
from media_mcp.pipelines.gst_clip import GstVideoClipper
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.pipelines.gst_events import GstVideoEventAnalyzer
from media_mcp.pipelines.gst_frames import GstFrameSampler
from media_mcp.pipelines.gst_ocr import GstFrameRecogniser
from media_mcp.pipelines.gst_tracks import GstTrackingAnalyzer
from media_mcp.pipelines.models import ModelProfileResolver, profiles_directory
from media_mcp.pipelines.run_frame_ocr import FrameOcrDependencies, RunFrameOcrService, SourceAccess
from media_mcp.pipelines.track_objects import TrackingModels, TrackObjectsService
from media_mcp.sources.workspace import WorkspaceSourceResolver

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

FIXTURE = Path(__file__).parents[1] / "media" / "h264-bframes-4s.mp4"
MANIFEST = json.loads(FIXTURE.with_suffix(".json").read_text(encoding="utf-8"))
MODEL_CACHE = Path("/models")
SECOND = 1_000_000_000
AT_3_S, AFTER_3_S = sorted(int(pts) for pts in MANIFEST["timing"]["frame_pts_ns"])
LATE_KEYFRAME_NS = MANIFEST["timing"]["key_unit_seek_to_3s_first_pts_ns"]
UNREACHABLE = "without losing frames"


def _live_pipeline_states() -> list[str]:
    """The native state of every pipeline still alive: an observation the controller cannot author."""
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    gc.collect()
    return [pipeline.current_state.value_nick for pipeline in gc.get_objects() if isinstance(pipeline, Gst.Pipeline)]


@pytest.fixture
def unled(monkeypatch):
    """Take the lead away, so a seek to 3 s lands where an unled one does: at the late keyframe."""
    assert sha256(FIXTURE.read_bytes()).hexdigest() == MANIFEST["sha256"]
    assert LATE_KEYFRAME_NS > AFTER_3_S, "the fixture no longer shows the hazard"
    monkeypatch.setattr(gst_graph, "KEY_UNIT_SEEK_LEAD_NS", 0)
    return monkeypatch


def _workspace(tmp_path: Path):
    workspace_root = tmp_path / "workspace"
    (workspace_root / "inputs").mkdir(parents=True)
    copyfile(FIXTURE, workspace_root / "inputs" / FIXTURE.name)
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"), workspace_root
    )
    return context, workspace_root


def _source() -> dict[str, str]:
    return {
        "uri": f"workspace://inputs/{FIXTURE.name}",
        "expected_sha256": sha256(FIXTURE.read_bytes()).hexdigest(),
    }


def _resolver(profile_id: str) -> ModelProfileResolver:
    return ModelProfileResolver(manifest_path=profiles_directory() / f"{profile_id}.json", cache_root=MODEL_CACHE)


async def _sample_at_3_s(tmp_path: Path, prefix: str, lifecycle: list[str]):
    selection = frame_selection(
        mode="interval", start_ns=AT_3_S, end_ns=AT_3_S + 40_000_000, interval_ns=20_000_000, max_frames=4
    )
    return await GstFrameSampler(lifecycle.append).sample(
        FIXTURE, tuple(tmp_path / f"{prefix}-{index}.jpg" for index in range(2)), selection, 0, 160, 120, 10
    )


async def _healthy_sample(tmp_path: Path) -> None:
    lifecycle: list[str] = []
    sampling = await _sample_at_3_s(tmp_path, "healthy", lifecycle)
    assert [frame.source_pts_ns for frame in sampling.frames] == [AT_3_S, AFTER_3_S]
    assert (sampling.bus_outcome, sampling.pipeline_final_state) == ("eos", "NULL")
    assert lifecycle == ["PLAYING", "NULL"]
    assert set(_live_pipeline_states()) <= {"null"}


async def test_sample_frames_refuses_a_late_landing_and_the_next_led_seek_answers(tmp_path, unled) -> None:
    lifecycle: list[str] = []

    with pytest.raises(FrameSamplingError, match=UNREACHABLE) as refused:
        await _sample_at_3_s(tmp_path, "unled", lifecycle)

    assert refused.value.code == "UNSUPPORTED_MEDIA"
    # Refused once the running state was confirmed and before anything was pulled from the bus.
    assert (refused.value.bus_outcome, refused.value.pipeline_final_state) == (None, "NULL")
    assert lifecycle == ["PLAYING", "NULL"]
    assert not any(tmp_path.glob("unled-*.jpg"))
    assert set(_live_pipeline_states()) <= {"null"}

    unled.undo()
    await _healthy_sample(tmp_path)


async def test_sample_frames_past_the_last_frame_is_not_found_and_the_next_led_seek_answers(tmp_path) -> None:
    """Every frame the led seek delivers is before the target, and the verdict is still the operation's.

    The last frame presents at 4.033 s, so nothing answers a target at 4.05 s, while the seek a lead
    before it delivers frames from 2.067 s, all of them before the target.
    """
    selection = frame_selection(
        mode="interval", start_ns=4_050_000_000, end_ns=4_150_000_000, interval_ns=50_000_000, max_frames=4
    )
    lifecycle: list[str] = []

    with pytest.raises(FrameSamplingError) as missing:
        await GstFrameSampler(lifecycle.append).sample(
            FIXTURE, tuple(tmp_path / f"past-{index}.jpg" for index in range(2)), selection, 0, 160, 120, 10
        )

    assert missing.value.code == "FRAME_NOT_FOUND"
    assert (missing.value.bus_outcome, missing.value.pipeline_final_state) == ("eos", "NULL")
    assert lifecycle == ["PLAYING", "NULL"]
    assert set(_live_pipeline_states()) <= {"null"}

    await _healthy_sample(tmp_path)


def _clip_plan(tmp_path: Path, name: str) -> ClipPlan:
    return ClipPlan(
        source_path=FIXTURE,
        output_path=tmp_path / name,
        window=ClipWindow(start_ns=AT_3_S, stop_ns=AT_3_S + SECOND // 2, align_start_to_access_point=True),
        encoder=None,
        timeout_seconds=30,
    )


async def test_clip_video_refuses_a_late_landing_survey_and_the_next_led_clip_opens(tmp_path, unled) -> None:
    lifecycle: list[str] = []

    with pytest.raises(VideoClipError, match=UNREACHABLE) as refused:
        await GstVideoClipper(lifecycle.append).clip(_clip_plan(tmp_path, "unled.mp4"))

    assert refused.value.code == "UNSUPPORTED_MEDIA"
    assert refused.value.pipeline_final_state == "NULL"
    # The survey refused, so the copying graph was never built and nothing was written.
    assert lifecycle == ["PLAYING", "NULL"]
    assert list(tmp_path.iterdir()) == []
    assert set(_live_pipeline_states()) <= {"null"}

    unled.undo()
    lifecycle.clear()
    clipped = await GstVideoClipper(lifecycle.append).clip(_clip_plan(tmp_path, "led.mp4"))
    # The access point presenting before 3 s, one group of pictures before the late keyframe.
    assert clipped.actual_start_ns == LATE_KEYFRAME_NS - SECOND
    assert lifecycle == ["PLAYING", "NULL", "PLAYING", "NULL"]
    opened = await GstPbutilsMediaDiscoverer().discover(tmp_path / "led.mp4", 20)
    assert len(opened.video_streams) == 1 and opened.duration_ns
    assert set(_live_pipeline_states()) <= {"null"}


# Not frozen: `AnalysisProfile` declares writable attributes, which a frozen dataclass cannot satisfy.
@dataclass
class _DetectorProfile:
    """An analysis profile over the committed detector whose reducer reports nothing.

    Built here rather than from `examples/`, which `make test-fault` does not mount. Only the capture
    graph runs below, and it reads nothing of a profile but its geometry.
    """

    network_path: Path
    model_proc_path: Path | None
    threshold: float
    labels: tuple[str, ...]
    profile_id: str = "fault-bframe-seek"
    profile_version: int = 1
    reducer_id: str = "fault-bframe-seek-reducer-v1"
    event_taxonomy: str = "fault"
    event_taxonomy_version: int = 1
    analysis_fps: int = 5
    analysis_width: int = 160
    analysis_height: int = 120
    thumbnails_required: bool = False

    def reduce(self, frames: tuple[ObservedFrame, ...]) -> tuple[DetectedEvent, ...]:
        return ()


async def _detector_profile() -> _DetectorProfile:
    resolved = await _resolver("coco-detection-v1").resolve("coco-detection-v1", profile_version=1)
    threshold = resolved.manifest.inference.threshold
    assert threshold is not None
    return _DetectorProfile(
        network_path=resolved.network_path,
        model_proc_path=resolved.model_proc_path,
        threshold=threshold,
        labels=tuple(resolved.manifest.fingerprint.labels),
    )


async def test_detect_video_events_refuses_a_late_capture_and_the_next_led_capture_answers(unled) -> None:
    profile = await _detector_profile()
    lifecycle: list[str] = []

    with pytest.raises(VideoEventAnalysisError, match=UNREACHABLE) as refused:
        await GstVideoEventAnalyzer(lifecycle.append).capture_frame(FIXTURE, profile, AT_3_S, 30)

    assert refused.value.code == "UNSUPPORTED_MEDIA"
    assert refused.value.pipeline_final_state == "NULL"
    assert lifecycle == ["PLAYING", "NULL"]
    assert set(_live_pipeline_states()) <= {"null"}

    unled.undo()
    analyzer = GstVideoEventAnalyzer()
    # The frame at 3 s is also the first at or after 2.99 s, which no seek reaches late.
    assert await analyzer.capture_frame(FIXTURE, profile, AT_3_S, 30) == await analyzer.capture_frame(
        FIXTURE, profile, AT_3_S - 10_000_000, 30
    )
    assert set(_live_pipeline_states()) <= {"null"}


def _ocr_request(context, key: str) -> RunFrameOcrRequest:
    whole = {"region_id": "whole", "box": {"x_min": 0.0, "y_min": 0.0, "x_max": 1.0, "y_max": 1.0}}
    return RunFrameOcrRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": key,
            "source": _source(),
            "options": {
                "recognition_profile_id": "text-recognition-v1",
                "recognition_profile_version": 1,
                "mode": "text",
                "instants": [{"requested_pts_ns": AT_3_S, "regions": [whole]}],
            },
            "execution": {"timeout_seconds": 60},
        }
    )


def _ocr_service(context, lifecycle: list[str]) -> RunFrameOcrService:
    return RunFrameOcrService(
        execution_context=context,
        source=SourceAccess(resolver=WorkspaceSourceResolver(), discoverer=GstPbutilsMediaDiscoverer()),
        frame_ocr=FrameOcrDependencies(
            profiles={("text-recognition-v1", 1): _resolver("text-recognition-v1")},
            recogniser=GstFrameRecogniser(lifecycle.append),
        ),
        idempotency_repository=InMemoryIdempotencyRepository(),
        capacity=MediaOperationCapacity(1),
    )


async def test_run_frame_ocr_refuses_a_late_landing_and_the_next_led_read_answers(tmp_path, unled) -> None:
    context, _ = _workspace(tmp_path)
    lifecycle: list[str] = []

    result = await _ocr_service(context, lifecycle).read(_ocr_request(context, "unled"))

    assert result.status == "error" and result.error is not None
    assert result.error.code == "UNSUPPORTED_MEDIA"
    assert result.metrics.pipeline_final_state == "NULL"
    # The decode graph refused, so the recognition graph was never built.
    assert lifecycle == ["PLAYING", "NULL"]
    assert set(_live_pipeline_states()) <= {"null"}

    unled.undo()
    lifecycle.clear()
    result = await _ocr_service(context, lifecycle).read(_ocr_request(context, "led"))
    assert result.status == "ok", result.error
    assert result.data is not None
    assert [instant.source_pts_ns for instant in result.data.instants] == [AT_3_S]
    assert lifecycle == ["PLAYING", "NULL", "PLAYING", "NULL"]
    assert set(_live_pipeline_states()) <= {"null"}


def _track_request(context, key: str) -> TrackObjectsRequest:
    return TrackObjectsRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": key,
            "source": _source(),
            "options": {
                "detection_profile_id": "person-pose-v1",
                "detection_profile_version": 1,
                "reid_profile_id": "person-reid-v1",
                "reid_profile_version": 1,
                "source_range": {"start_ns": AT_3_S, "end_ns": AT_3_S + SECOND // 2},
            },
            "execution": {"timeout_seconds": 120},
        }
    )


def _track_service(context, lifecycle: list[str]) -> TrackObjectsService:
    return TrackObjectsService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        models=TrackingModels(
            detection_profiles={("person-pose-v1", 1): _resolver("person-pose-v1")},
            reid_profiles={("person-reid-v1", 1): _resolver("person-reid-v1")},
            analyzer=GstTrackingAnalyzer(lifecycle.append),
        ),
        capacity=MediaOperationCapacity(1),
    )


async def test_track_objects_refuses_a_late_landing_and_the_next_led_range_answers(tmp_path, unled) -> None:
    context, _ = _workspace(tmp_path)
    lifecycle: list[str] = []

    result = await _track_service(context, lifecycle).track(_track_request(context, "unled"))

    assert result.status == "error" and result.error is not None
    assert result.error.code == "UNSUPPORTED_MEDIA"
    assert result.metrics.pipeline_final_state == "NULL"
    assert lifecycle == ["PLAYING", "NULL"]
    assert set(_live_pipeline_states()) <= {"null"}

    unled.undo()
    lifecycle.clear()
    result = await _track_service(context, lifecycle).track(_track_request(context, "led"))
    assert result.status == "ok", result.error
    assert result.data is not None
    assert result.data.actual_source_range.start_ns == AT_3_S
    assert result.data.analysed_frame_count == 15
    assert lifecycle == ["PLAYING", "NULL"]
    assert set(_live_pipeline_states()) <= {"null"}
