# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`track_objects` against real CPU inference and real decoding, in the pinned container.

**No committed fixture shows a person**: this repository commits synthetic or consented media only,
and none of either kind has people the pose model finds. So these cases prove the media boundary —
the analysed timeline, the range, the seek and thinning probe, camera motion's shape, teardown, and
OpenCV and DL Streamer sharing one process — on synthetic test-pattern video with nobody in it. Who is
tracked, and how well, is measured on real footage outside this repository, not here.
"""

import json
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import pytest

from media_mcp.contracts.tracks import TrackObjectsRequest
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.gst_tracks import GstTrackingAnalyzer
from media_mcp.pipelines.models import (
    InstalledProfiles,
    ModelProfileResolver,
    operator_profile_id,
    profiles_directory,
)
from media_mcp.pipelines.track_objects import TrackingModels, TrackObjectsService
from media_mcp.sources.workspace import WorkspaceSourceResolver

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

MEDIA = Path(__file__).parents[1] / "media"
STEADY = MEDIA / "h264-video-only-2s.mp4"
VARIABLE = MEDIA / "h264-vfr-2s.mp4"
MODEL_CACHE = Path("/models")
POSE = ("person-pose-v1", 1)
REID = ("person-reid-v1", 1)


def _manifest(fixture: Path) -> dict:
    return json.loads(fixture.with_suffix(".json").read_text(encoding="utf-8"))


def _resolver(profile_id: str) -> ModelProfileResolver:
    return ModelProfileResolver(manifest_path=profiles_directory() / f"{profile_id}.json", cache_root=MODEL_CACHE)


def _service(tmp_path: Path, fixture: Path, lifecycle: list[str] | None = None):
    workspace_root = tmp_path / "workspace"
    (workspace_root / "inputs").mkdir(parents=True)
    copyfile(fixture, workspace_root / "inputs" / fixture.name)
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"), workspace_root
    )
    service = TrackObjectsService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        models=TrackingModels(
            detection_profiles={POSE: _resolver(POSE[0])},
            reid_profiles={REID: _resolver(REID[0])},
            analyzer=GstTrackingAnalyzer(lifecycle.append if lifecycle is not None else None),
        ),
        capacity=MediaOperationCapacity(1),
    )
    return service, context


def _request(context, fixture: Path, start_ns: int, end_ns: int, key: str = "k1"):
    return TrackObjectsRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": key,
            "source": {
                "uri": f"workspace://inputs/{fixture.name}",
                "expected_sha256": sha256(fixture.read_bytes()).hexdigest(),
            },
            "options": {
                "detection_profile_id": POSE[0],
                "detection_profile_version": POSE[1],
                "reid_profile_id": REID[0],
                "reid_profile_version": REID[1],
                "source_range": {"start_ns": start_ns, "end_ns": end_ns},
            },
            "execution": {"timeout_seconds": 120},
        }
    )


async def test_cv2_and_gvadetect_share_one_process(tmp_path: Path) -> None:
    """The coexistence condition: the wheel's OpenCV loaded, then DL Streamer's own beside it.

    The image's DL Streamer links its native OpenCV from `/opt/opencv`; the server imports the
    `opencv-python-headless` wheel. Both must work in one process, in either order of use.
    """
    # Imported here: the node proves the order of loading, wheel OpenCV first and DL Streamer's beside it.
    # pylint: disable=import-outside-toplevel
    import cv2
    import numpy as np

    assert cv2.__version__ == "4.13.0"
    assert "/opt/opencv" not in cv2.__file__
    service, context = _service(tmp_path, STEADY)

    result = await service.track(_request(context, STEADY, 0, 2_000_000_000))

    assert result.status == "ok", result.error
    assert result.data is not None and result.data.analysed_frame_count == 60
    grey = cv2.resize(np.full((64, 64), 7, np.uint8), None, fx=0.5, fy=0.5)
    assert grey.shape == (32, 32) and int(grey[0, 0]) == 7


async def test_every_frame_is_analysed_at_its_own_source_timestamp(tmp_path: Path) -> None:
    lifecycle: list[str] = []
    service, context = _service(tmp_path, STEADY, lifecycle)
    video = _manifest(STEADY)["video"]

    result = await service.track(_request(context, STEADY, 0, 2_000_000_000))

    assert result.status == "ok", result.error
    data = result.data
    assert data is not None
    assert (data.frame_width, data.frame_height) == (video["width"], video["height"])
    assert data.analysed_frame_count == video["frames"]
    instants = [data.actual_source_range.start_ns, *data.camera_motion.source_pts_ns]
    assert instants[0] == 0
    gaps = {later - earlier for earlier, later in zip(instants, instants[1:])}
    assert gaps <= {33_333_333, 33_333_334}
    assert data.actual_source_range.end_ns == 2_000_000_000
    assert len(data.camera_motion.affines) == video["frames"] - 1
    assert result.metrics.bus_outcome == "eos"
    assert result.metrics.pipeline_final_state == "NULL"
    assert lifecycle == ["PLAYING", "NULL"]
    assert result.lineage is not None and result.lineage.reid.demo_asset_id is None


async def test_a_range_inside_the_source_starts_at_its_first_frame_and_never_earlier(
    tmp_path: Path,
) -> None:
    """The seek snaps to the keyframe at 1 s; the probe keeps every frame before 1.1 s from the model."""
    service, context = _service(tmp_path, STEADY)

    result = await service.track(_request(context, STEADY, 1_100_000_000, 1_600_000_000))

    assert result.status == "ok", result.error
    data = result.data
    assert data is not None
    start = data.actual_source_range.start_ns
    assert 1_100_000_000 <= start < 1_100_000_000 + 33_333_334
    assert data.actual_source_range.end_ns <= 1_600_000_000
    assert data.analysed_frame_count == 15
    assert data.camera_motion.source_pts_ns[-1] < 1_600_000_000
    assert result.metrics.bus_outcome == "range-complete"


async def test_a_variable_rate_source_keeps_every_frame_at_its_own_time(tmp_path: Path) -> None:
    service, context = _service(tmp_path, VARIABLE)
    video = _manifest(VARIABLE)["video"]

    result = await service.track(_request(context, VARIABLE, 0, 2_000_000_000))

    assert result.status == "ok", result.error
    data = result.data
    assert data is not None
    assert data.analysed_frame_count == video["frames"]
    instants = [data.actual_source_range.start_ns, *data.camera_motion.source_pts_ns]
    gaps = {later - earlier for earlier, later in zip(instants, instants[1:])}
    assert gaps <= set(video["frame_duration_ns"])
    assert max(gaps) > 60_000_000, "the 15 frames/s half was not reported at its own spacing"


async def test_a_range_past_the_end_of_the_source_is_frame_not_found(tmp_path: Path) -> None:
    service, context = _service(tmp_path, STEADY)

    result = await service.track(_request(context, STEADY, 5_000_000_000, 6_000_000_000))

    assert result.status == "error"
    assert result.error is not None
    assert (result.error.code, result.error.category) == ("FRAME_NOT_FOUND", "inference")
    assert result.metrics.pipeline_final_state == "NULL"


def _operator_copy(operator_root: Path, committed_id: str, name: str) -> tuple[str, int]:
    """The committed document re-identified as an operator one, over the same cached bytes."""
    document = json.loads((profiles_directory() / f"{committed_id}.json").read_text(encoding="utf-8"))
    document["pin"] = "operator_supplied"
    document["profile_id"] = operator_profile_id(name, document)
    operator_root.mkdir(parents=True, exist_ok=True)
    (operator_root / f"{document['profile_id']}.json").write_text(json.dumps(document), encoding="utf-8")
    return document["profile_id"], document["profile_version"]


async def test_operator_pose_and_re_id_profiles_run_the_real_tracker(tmp_path: Path) -> None:
    """A deployment's own pose and re-ID models reach the real graph through the operator tier.

    Both operator documents are the committed ones re-identified, so the bytes are known to load; what
    this proves is the path, from an operator root through discovery to a real tracking run, with
    lineage naming the operator identifiers and the committed weights. No fixture shows a person, so
    it says nothing about tracks.
    """
    operator_root = tmp_path / "operator"
    pose = _operator_copy(operator_root, POSE[0], "pose-copy")
    reid = _operator_copy(operator_root, REID[0], "reid-copy")
    installed = InstalledProfiles.discover(MODEL_CACHE, operator_root=operator_root)
    pose_resolvers = installed.resolvers_for_role("pose_estimation")
    reid_resolvers = installed.resolvers_for_role("person_reidentification")
    assert pose in pose_resolvers and reid in reid_resolvers

    workspace_root = tmp_path / "workspace"
    (workspace_root / "inputs").mkdir(parents=True)
    copyfile(STEADY, workspace_root / "inputs" / STEADY.name)
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"), workspace_root
    )
    service = TrackObjectsService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        models=TrackingModels(
            detection_profiles={pose: pose_resolvers[pose]},
            reid_profiles={reid: reid_resolvers[reid]},
            analyzer=GstTrackingAnalyzer(),
        ),
        capacity=MediaOperationCapacity(1),
    )
    request = TrackObjectsRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": "operator",
            "source": {
                "uri": f"workspace://inputs/{STEADY.name}",
                "expected_sha256": sha256(STEADY.read_bytes()).hexdigest(),
            },
            "options": {
                "detection_profile_id": pose[0],
                "detection_profile_version": pose[1],
                "reid_profile_id": reid[0],
                "reid_profile_version": reid[1],
                "source_range": {"start_ns": 0, "end_ns": 2_000_000_000},
            },
            "execution": {"timeout_seconds": 120},
        }
    )

    result = await service.track(request)

    assert result.status == "ok", result.error
    assert result.data is not None and result.data.analysed_frame_count == 60
    assert result.lineage is not None
    committed = {
        profile_id: {
            spec["role"]: spec["sha256"]
            for spec in json.loads((profiles_directory() / f"{profile_id}.json").read_text())["files"]
        }
        for profile_id in (POSE[0], REID[0])
    }
    detector, re_id = result.lineage.detector, result.lineage.reid
    assert (detector.profile_id, detector.profile_version) == pose
    assert (re_id.profile_id, re_id.profile_version) == reid
    assert re_id.sha256 == committed[REID[0]]["weights"]
    assert re_id.demo_asset_id is None
