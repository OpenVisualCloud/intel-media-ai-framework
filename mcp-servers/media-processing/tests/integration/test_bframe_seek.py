# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Every seeking video tool on a B-frame source, at an instant a key-unit seek would land after.

`tests/media/h264-bframes-4s.mp4` presents each frame one composition offset (66.7 ms) after it decodes,
so its keyframes present at 0.067 s, 1.067 s, 2.067 s and 3.067 s while they decode on whole seconds. A
`FLUSH|KEY_UNIT` seek to 3 s therefore opens its segment at the keyframe presenting at 3.067 s and the
frames at 3.000 s and 3.033 s are never delivered; the manifest records both. Each node below asks one
tool for something at 3 s and asserts the tool answered from the frame that is really there, so a seek
that lands late fails here rather than as a timestamp no frame has.

`run_frame_ocr`'s node is
`tests/integration/test_run_frame_ocr.py::test_an_instant_in_a_b_frame_encode_is_answered_by_its_own_frame`,
next to that tool's other real-recogniser nodes.
"""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from typing import Any

import anyio
import anyio.to_thread
import pytest
from mcp import Client

from examples.cooccurrence.profile import CooccurrenceProfile
from examples.cooccurrence.reducer import CooccurrenceRule
from media_mcp.artifacts.workspace import WorkspaceArtifactStore
from media_mcp.contracts.clip import ClipVideoResult
from media_mcp.contracts.tracks import TrackObjectsRequest
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.mcp.server import PROTOCOL_VERSION, MediaAdapters, create_server
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.frames import frame_selection
from media_mcp.pipelines.gst_clip import GstVideoClipper
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.pipelines.gst_events import GstVideoEventAnalyzer
from media_mcp.pipelines.gst_frames import GstFrameSampler
from media_mcp.pipelines.gst_tracks import GstTrackingAnalyzer
from media_mcp.pipelines.models import ModelProfileResolver, profiles_directory
from media_mcp.pipelines.track_objects import TrackingModels, TrackObjectsService
from media_mcp.sources.workspace import WorkspaceSourceResolver

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

FIXTURE = Path(__file__).parents[1] / "media" / "h264-bframes-4s.mp4"
MODEL_CACHE = Path("/models")
SECOND = 1_000_000_000
#: The frames presenting at 3.000 s and 3.033 s, and the keyframe a key-unit seek to 3 s opens at.
TIMING = json.loads(FIXTURE.with_suffix(".json").read_text(encoding="utf-8"))["timing"]
AT_3_S, AFTER_3_S = sorted(int(pts) for pts in TIMING["frame_pts_ns"])
LATE_KEYFRAME_NS = TIMING["key_unit_seek_to_3s_first_pts_ns"]
#: The access point presenting before 3 s: one group of pictures (30 frames) earlier.
EARLIER_KEYFRAME_NS = LATE_KEYFRAME_NS - SECOND
#: Where the source's frames begin and end: its first presentation time, and that plus its duration.
_VIDEO = json.loads(FIXTURE.with_suffix(".json").read_text(encoding="utf-8"))
FIRST_PTS_NS = _VIDEO["video"]["first_source_pts_ns"]
SOURCE_END_NS = FIRST_PTS_NS + _VIDEO["duration_ns"]


def _fixture_holds_the_hazard() -> None:
    assert (
        sha256(FIXTURE.read_bytes()).hexdigest()
        == json.loads(FIXTURE.with_suffix(".json").read_text(encoding="utf-8"))["sha256"]
    )
    assert (AT_3_S, AFTER_3_S) == (3 * SECOND, 3_033_333_333)
    assert LATE_KEYFRAME_NS > AFTER_3_S, "the fixture no longer shows the hazard"


async def test_sample_frames_answers_a_target_at_3_s_with_the_frame_at_3_s(tmp_path) -> None:
    _fixture_holds_the_hazard()
    # Two targets, 20 ms apart, in a range that ends after the second frame begins: one answered by
    # the frame at 3.000 s, the other by the frame at 3.033 s, and neither by the keyframe at 3.067 s.
    selection = frame_selection(
        mode="interval", start_ns=AT_3_S, end_ns=AT_3_S + 40_000_000, interval_ns=20_000_000, max_frames=4
    )
    lifecycle: list[str] = []

    sampling = await GstFrameSampler(lifecycle.append).sample(
        FIXTURE, tuple(tmp_path / f"frame-{index}.jpg" for index in range(2)), selection, 0, 160, 120, 10
    )

    assert [(frame.target_pts_ns, frame.source_pts_ns) for frame in sampling.frames] == [
        (AT_3_S, AT_3_S),
        (AT_3_S + 20_000_000, AFTER_3_S),
    ]
    # Whole frames, not ones clipped to where a segment happened to open.
    assert {frame.source_duration_ns for frame in sampling.frames} <= {33_333_333, 33_333_334}
    assert (sampling.bus_outcome, sampling.pipeline_final_state) == ("eos", "NULL")
    assert lifecycle == ["PLAYING", "NULL"]


async def test_sample_frames_counts_every_frame_the_led_seek_decoded_including_the_gated_ones(tmp_path) -> None:
    """`decoded_frame_count` is what was decoded, so it includes the frames the seek's gate dropped.

    The seek is aimed at 1 s, two seconds before the range, and snaps to the keyframe presenting at
    1.067 s. From there to 3.100 s, 62 frames decode, measured with a bare graph in the pinned image:
    the keyframe passes the gate as the pre-roll frame, the 57 after it presenting before 3 s are
    dropped there and never reach the appsink, the frames at 3.000 s and 3.033 s are kept, and the two
    at 3.067 s and 3.100 s decode past the range end before the source stops. Without the gate's count
    the reply would say 5, and an unled seek decoded 2.
    """
    _fixture_holds_the_hazard()
    selection = frame_selection(
        mode="interval", start_ns=AT_3_S, end_ns=AT_3_S + 40_000_000, interval_ns=20_000_000, max_frames=4
    )

    sampling = await GstFrameSampler().sample(
        FIXTURE, tuple(tmp_path / f"frame-{index}.jpg" for index in range(2)), selection, 0, 160, 120, 10
    )

    assert len(sampling.frames) == 2
    assert sampling.decoded_frame_count == 62


async def test_sample_frames_keyframe_mode_reports_the_access_point_inside_a_range_at_3_s(tmp_path) -> None:
    _fixture_holds_the_hazard()
    selection = frame_selection(mode="keyframe", start_ns=AT_3_S, end_ns=4 * SECOND, interval_ns=None, max_frames=4)

    sampling = await GstFrameSampler().sample(
        FIXTURE, tuple(tmp_path / f"frame-{index}.jpg" for index in range(4)), selection, 0, 160, 120, 10
    )

    assert [frame.source_pts_ns for frame in sampling.frames] == [LATE_KEYFRAME_NS]
    assert [frame.is_access_point for frame in sampling.frames] == [True]
    assert (sampling.bus_outcome, sampling.pipeline_final_state) == ("eos", "NULL")


@pytest.mark.parametrize(
    ("requested", "copied"),
    [
        # Both starts fall between a keyframe's decode time and its presentation time (1.000 s and
        # 1.067 s; 3.000 s and 3.067 s), so an unled survey found no access point at or before either.
        # The end of a reordered source closes at the next access point at or after the requested end,
        # which is 2.067 s for the first range; the second has none, so it runs to the source's end.
        pytest.param((SECOND, SECOND + SECOND // 2), (FIRST_PTS_NS, EARLIER_KEYFRAME_NS), id="1s"),
        pytest.param((AT_3_S, AT_3_S + SECOND // 2), (EARLIER_KEYFRAME_NS, SOURCE_END_NS), id="3s"),
    ],
)
async def test_clip_video_copies_whole_groups_of_pictures_around_a_range_on_a_b_frame_source(
    tmp_path, requested, copied
) -> None:
    """Both ends of a keyframe clip of a reordered source, on real media.

    The start moves back to the access point presenting before the requested start, and the end moves
    out to the next access point, because a B-frame stream is copied in decode order and a frame that
    presents inside the range may reference one presenting after it.
    """
    _fixture_holds_the_hazard()
    workspace_root = tmp_path / "workspace"
    (workspace_root / "inputs").mkdir(parents=True)
    copyfile(FIXTURE, workspace_root / "inputs" / FIXTURE.name)
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"), workspace_root
    )
    lifecycle: list[str] = []
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        media_discoverer=GstPbutilsMediaDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(video_clipper=GstVideoClipper(lifecycle.append)),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "clip_video",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": f"bframe-clip-{requested[0]}",
                "source": {
                    "uri": f"workspace://inputs/{FIXTURE.name}",
                    "expected_sha256": sha256(FIXTURE.read_bytes()).hexdigest(),
                },
                "options": {"source_range": {"start_ns": requested[0], "end_ns": requested[1]}},
                "execution": {"timeout_seconds": 30},
            },
        )

    result = ClipVideoResult.model_validate(response.structured_content)
    assert result.status == "ok", result.error
    assert result.data is not None
    assert (result.data.requested_source_range.start_ns, result.data.requested_source_range.end_ns) == requested
    assert (result.data.actual_source_range.start_ns, result.data.actual_source_range.end_ns) == copied
    assert result.data.start_drift_ns == copied[0] - requested[0]
    clip = await GstPbutilsMediaDiscoverer().discover(
        workspace_root / "artifacts" / result.artifacts[0].uri.removeprefix("workspace://artifacts/"), 20
    )
    assert clip.duration_ns is not None and clip.duration_ns > 0
    assert lifecycle == ["PLAYING", "NULL", "PLAYING", "NULL"]


async def _cooccurrence_profile() -> Any:
    """The example analysis profile, verified off the event loop: its own check runs one of its own."""
    rule = CooccurrenceRule.over("car", "person", min_confidence=0.3)
    # Any: the profile is a frozen dataclass, which pyright reads as read-only against the `AnalysisProfile`
    # port's writable attributes, and the callers both pass it to the port and `replace` it as a dataclass.
    return await anyio.to_thread.run_sync(CooccurrenceProfile.from_cache, MODEL_CACHE, rule)


async def test_detect_video_events_captures_the_frame_at_3_s_rather_than_the_next_keyframe() -> None:
    """Captured bytes are the evidence, because the capture graph returns nothing else.

    The frame at 3.000 s is also the first frame at or after 2.99 s, which no seek reaches late, so the
    two captures must agree; and it is not the keyframe at 3.067 s, so that capture must differ.
    """
    _fixture_holds_the_hazard()
    profile = await _cooccurrence_profile()
    analyzer = GstVideoEventAnalyzer()

    before = await analyzer.capture_frame(FIXTURE, profile, AT_3_S - 10_000_000, 30)
    at = await analyzer.capture_frame(FIXTURE, profile, AT_3_S, 30)
    keyframe = await analyzer.capture_frame(FIXTURE, profile, LATE_KEYFRAME_NS, 30)

    assert at == before
    assert at != keyframe


async def test_detect_video_events_analyses_a_range_at_3_s_from_its_first_frame() -> None:
    """At the source's own rate, half a second of range is fifteen analysed frames, none lost.

    The profile's 5 frames a second would hide a late landing: the rate converter's grid starts at the
    segment, so a seek landing at 3.067 s and one landing earlier both put a slot there. At 30 frames a
    second the two frames before the late keyframe are slots of their own, and a late landing loses
    both.
    """
    _fixture_holds_the_hazard()
    profile = replace(await _cooccurrence_profile(), analysis_fps=30)
    lifecycle: list[str] = []

    analysis = await GstVideoEventAnalyzer(lifecycle.append).analyze(FIXTURE, profile, AT_3_S, AT_3_S + SECOND // 2, 60)

    times = [frame.source_pts_ns for frame in analysis.frames]
    assert len(times) == 15, times
    assert AT_3_S <= times[0] < AFTER_3_S
    assert times[-1] < AT_3_S + SECOND // 2
    assert (analysis.bus_outcome, analysis.pipeline_final_state) == ("range-complete", "NULL")
    assert lifecycle == ["PLAYING", "NULL"]


async def test_track_objects_analyses_a_range_at_3_s_from_the_frame_at_3_s(tmp_path) -> None:
    _fixture_holds_the_hazard()
    workspace_root = tmp_path / "workspace"
    (workspace_root / "inputs").mkdir(parents=True)
    copyfile(FIXTURE, workspace_root / "inputs" / FIXTURE.name)
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"), workspace_root
    )

    def resolver(profile_id: str) -> ModelProfileResolver:
        return ModelProfileResolver(manifest_path=profiles_directory() / f"{profile_id}.json", cache_root=MODEL_CACHE)

    lifecycle: list[str] = []
    service = TrackObjectsService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        models=TrackingModels(
            detection_profiles={("person-pose-v1", 1): resolver("person-pose-v1")},
            reid_profiles={("person-reid-v1", 1): resolver("person-reid-v1")},
            analyzer=GstTrackingAnalyzer(lifecycle.append),
        ),
        capacity=MediaOperationCapacity(1),
    )
    request = TrackObjectsRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": "bframe-track-at-3s",
            "source": {
                "uri": f"workspace://inputs/{FIXTURE.name}",
                "expected_sha256": sha256(FIXTURE.read_bytes()).hexdigest(),
            },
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

    result = await service.track(request)

    assert result.status == "ok", result.error
    assert result.data is not None
    assert result.data.actual_source_range.start_ns == AT_3_S
    assert result.data.camera_motion.source_pts_ns[0] == AFTER_3_S
    assert result.data.analysed_frame_count == 15
    assert (result.metrics.bus_outcome, result.metrics.pipeline_final_state) == ("range-complete", "NULL")
    assert lifecycle == ["PLAYING", "NULL"]
