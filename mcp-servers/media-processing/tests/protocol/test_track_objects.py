# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
"""`track_objects` through its service, with a hand-written analyzer standing in for the pipeline.

What this layer proves: the order of side effects (workspace, profiles, source, profile bytes, the
deployment's re-ID override, then media), the typed result for every stable failure, idempotency, and
that the reply is assembled onto the contract's grid and inside its bounds. Real frames, timestamps
and teardown belong to the integration and fault layers.
"""

# One module for the tool's whole service layer; splitting it by concern is a separate change.
# pylint: disable=too-many-lines
# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import product
from pathlib import Path
from typing import Any, cast

import anyio
import numpy as np
import pytest
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError
from mcp.client import Client

from media_mcp.assets.admission import AssetAdmissionError
from media_mcp.contracts.tracks import (
    APPEARANCE_DIMENSIONS,
    COLOUR_HISTOGRAM_BINS,
    GRID_DECIMALS,
    MAX_KEYPOINT_SAMPLES,
    MAX_TORSO_SAMPLES,
    MAX_TRACK_SAMPLES,
    MAX_TRACKLETS,
    MIN_TORSO_EVERY_FRAMES,
    TrackObjectsRequest,
    TrackObjectsResult,
)
from media_mcp.execution import LocalExecutionContext, LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.mcp.server import PROTOCOL_VERSION, InferenceDependencies, create_server
from media_mcp.pipelines import track_objects as track_objects_module
from media_mcp.pipelines.appearance import TorsoColour
from media_mcp.pipelines.models import (
    ModelProfile,
    ModelProfileError,
    ModelProfileResolver,
    ResolvedModelProfile,
    profiles_directory,
)
from media_mcp.pipelines.track_objects import (
    RESPONSE_CEILING_BYTES,
    TrackingModels,
    TrackObjectsService,
)
from media_mcp.pipelines.tracker import TRACKER_ID
from media_mcp.pipelines.tracks import (
    AnalysedFrame,
    FrameDetection,
    TrackingAnalysis,
    TrackingAnalysisRequest,
    TrackingCancelled,
    TrackingError,
    VerifiedReidWeights,
)
from media_mcp.sources.workspace import WorkspaceSourceResolver

SOURCE_BYTES = b"a finite video"
POSE = ("person-pose-v1", 1)
REID = ("person-reid-v1", 1)
WIDTH, HEIGHT = 1920, 1080
PERIOD_NS = 33_333_333
OVERRIDE_SHA = "ab" * 32


def _resolved(name: str) -> ResolvedModelProfile:
    manifest = ModelProfile.model_validate_json((profiles_directory() / f"{name}.json").read_text())
    files = {item.role: item for item in manifest.files}
    return ResolvedModelProfile(
        manifest=manifest,
        network_path=Path(f"/models/{name}.xml"),
        model_proc_path=None,
        network_sha256=files["network"].sha256,
        weights_sha256=files["weights"].sha256,
        model_proc_sha256=None,
    )


@dataclass
class StubResolver:
    """A profile resolver that verifies nothing and records that it was asked."""

    name: str
    calls: list[str]
    fail: bool = False

    async def resolve(self, profile_id: str, *, profile_version: int | None = None):
        self.calls.append(f"resolve:{profile_id}")
        if self.fail:
            raise ModelProfileError("The model profile is unavailable.")
        return _resolved(self.name)


def _stub_resolver(name: str, calls: list[str], fail: bool = False) -> ModelProfileResolver:
    """A `StubResolver` where the service declares the concrete resolver: the stub matches it by
    behaviour, which is all the service relies on."""
    return cast(ModelProfileResolver, StubResolver(name, calls, fail))


@dataclass
class StubAnalyzer:
    frames: tuple[AnalysedFrame, ...]
    calls: list[str]
    requests: list[TrackingAnalysisRequest] = field(default_factory=list)
    error: TrackingError | None = None

    async def analyze(self, request, timeout_seconds) -> TrackingAnalysis:
        self.calls.append("analyze")
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return TrackingAnalysis(
            frames=self.frames,
            width=WIDTH,
            height=HEIGHT,
            bus_outcome="range-complete",
            pipeline_final_state="NULL",
        )


class AnalyzerThatMustNotRun:
    async def analyze(self, request, timeout_seconds) -> TrackingAnalysis:
        raise AssertionError("the analyzer ran before every refusal had been decided")


@dataclass
class StubOverride:
    calls: list[str]
    refuse: bool = False
    parent: tuple[str, int] = REID

    def verify(self) -> VerifiedReidWeights:
        self.calls.append("override")
        if self.refuse:
            raise AssetAdmissionError("digest mismatch")
        return VerifiedReidWeights(
            asset_id="reid-finetune-v1",
            network_path=Path("/demo/reid-finetune.xml"),
            weights_sha256=OVERRIDE_SHA,
            parent_profile_id=self.parent[0],
            parent_profile_version=self.parent[1],
        )


@dataclass
class Harness:
    service: TrackObjectsService
    context: LocalExecutionContext
    calls: list[str]


@dataclass(frozen=True)
class Options:
    override: StubOverride | None = None
    detection_fails: bool = False


def _harness(
    tmp_path: Path,
    analyzer=None,
    *,
    frames: tuple[AnalysedFrame, ...] = (),
    options: Options = Options(),
    calls: list[str] | None = None,
) -> Harness:
    calls = [] if calls is None else calls
    workspace_root = tmp_path / "workspace"
    (workspace_root / "inputs").mkdir(parents=True, exist_ok=True)
    (workspace_root / "inputs" / "source.mp4").write_bytes(SOURCE_BYTES)
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"), workspace_root
    )
    service = TrackObjectsService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        idempotency_repository=InMemoryIdempotencyRepository(),
        models=TrackingModels(
            detection_profiles={POSE: _stub_resolver("person-pose-v1", calls, fail=options.detection_fails)},
            reid_profiles={REID: _stub_resolver("person-reid-v1", calls)},
            analyzer=analyzer if analyzer is not None else StubAnalyzer(frames, calls),
            reid_override=options.override,
        ),
    )
    return Harness(service, context, calls)


def _request(harness: Harness, key: str = "k1", **options) -> TrackObjectsRequest:
    payload_options = {
        "detection_profile_id": POSE[0],
        "detection_profile_version": POSE[1],
        "reid_profile_id": REID[0],
        "reid_profile_version": REID[1],
        "source_range": {"start_ns": 0, "end_ns": 2_000_000_000},
    }
    payload_options.update(options)
    return TrackObjectsRequest.model_validate(
        {
            "workspace_id": harness.context.workspace_handle.workspace_id,
            "idempotency_key": key,
            "source": {
                "uri": "workspace://inputs/source.mp4",
                "expected_sha256": sha256(SOURCE_BYTES).hexdigest(),
            },
            "options": payload_options,
        }
    )


def _track(harness: Harness, request: TrackObjectsRequest) -> TrackObjectsResult:
    result = anyio.run(harness.service.track, request)
    # Every result, ok or not, must survive the public model's own validation.
    return TrackObjectsResult.model_validate(result.model_dump(mode="json"))


def _unit(seed: int) -> np.ndarray:
    vector = np.random.default_rng(seed).normal(size=APPEARANCE_DIMENSIONS)
    return vector / np.linalg.norm(vector)


def _person(
    x: float,
    y: float = 300.0,
    *,
    seed: int = 1,
    size: tuple[float, float] = (90.0, 240.0),
    colour: TorsoColour | None = None,
) -> FrameDetection:
    w, h = size
    keypoints = np.zeros((17, 3))
    keypoints[:, 0] = x + w * np.linspace(0.1, 0.9, 17)
    keypoints[:, 1] = y + h * np.linspace(0.05, 0.98, 17)
    keypoints[:, 2] = 0.9
    return FrameDetection(
        box=np.array([x, y, w, h]),
        confidence=0.9,
        keypoints=keypoints,
        embedding=_unit(seed),
        colour=colour,
    )


def _colour(value: float) -> TorsoColour:
    histogram = np.zeros(COLOUR_HISTOGRAM_BINS)
    histogram[3] = 1.0
    return TorsoColour(
        histogram=histogram,
        lab_mean=np.array([value, 0.5, 0.5]),
        lab_std=np.array([0.01, 0.02, 0.03]),
        stripe_energy=np.array([0.1, 0.2]),
    )


def _frames(count: int, people, *, affine: np.ndarray | None = None) -> tuple[AnalysedFrame, ...]:
    return tuple(
        AnalysedFrame(
            source_pts_ns=index * PERIOD_NS,
            duration_ns=PERIOD_NS,
            detections=tuple(people(index)),
            camera_affine=None if index == 0 else affine,
        )
        for index in range(count)
    )


def _on_grid(value: float) -> bool:
    return round(value, GRID_DECIMALS) == value


# ------------------------------------------------------------------------------------- the answer


def test_a_walking_person_is_one_tracklet_with_normalized_samples_on_the_grid(
    tmp_path: Path,
) -> None:
    # Pixel positions chosen so every fraction has more digits than the grid keeps.
    frames = _frames(5, lambda i: [_person(301.37 + 3.1 * i)])
    harness = _harness(tmp_path, frames=frames)

    result = _track(harness, _request(harness))

    assert result.status == "ok", result.error
    data = result.data
    assert data is not None
    assert (data.frame_width, data.frame_height) == (WIDTH, HEIGHT)
    assert data.analysed_frame_count == 5
    assert data.actual_source_range.start_ns == 0
    assert data.actual_source_range.end_ns == 5 * PERIOD_NS
    assert [track.track_id for track in data.tracks] == [1]
    samples = data.tracks[0].samples
    assert samples.source_pts_ns == [i * PERIOD_NS for i in range(5)]
    assert samples.x_min[0] == round(301.37 / WIDTH, GRID_DECIMALS)
    assert samples.x_max[0] == round((301.37 + 90) / WIDTH, GRID_DECIMALS)
    assert all(_on_grid(value) for value in samples.x_min + samples.y_max)
    assert data.camera_motion.source_pts_ns == [i * PERIOD_NS for i in range(1, 5)]
    assert data.camera_motion.affines == [None] * 4


def test_the_result_names_both_models_by_the_bytes_that_ran_and_the_tracker(
    tmp_path: Path,
) -> None:
    harness = _harness(tmp_path, frames=_frames(2, lambda i: [_person(300.0)]))

    result = _track(harness, _request(harness))

    assert result.execution.reproducibility == "model_bound"
    assert result.execution.model_profile == POSE[0]
    assert result.lineage is not None
    assert (result.lineage.detector.profile_id, result.lineage.detector.sha256) == (
        POSE[0],
        _resolved("person-pose-v1").weights_sha256,
    )
    assert (result.lineage.reid.profile_id, result.lineage.reid.sha256) == (
        REID[0],
        _resolved("person-reid-v1").weights_sha256,
    )
    assert result.lineage.reid.demo_asset_id is None
    assert result.lineage.tracker == TRACKER_ID
    assert result.metrics.bus_outcome == "range-complete"
    assert result.metrics.pipeline_final_state == "NULL"
    assert result.source is not None and result.source.sha256 == sha256(SOURCE_BYTES).hexdigest()


def test_turning_appearance_off_drops_the_vectors_and_changes_no_track(tmp_path: Path) -> None:
    def people(i: int) -> list[FrameDetection]:
        return [_person(200.0 + 2 * i, seed=1), _person(900.0 - 2 * i, seed=2)]

    frames = _frames(12, people)
    harness = _harness(tmp_path, frames=frames)

    with_vectors = _track(harness, _request(harness, key="a"))
    without = _track(harness, _request(harness, key="b", appearance=False))

    assert with_vectors.data is not None and without.data is not None
    assert without.data.appearance_included is False
    assert all(track.appearance is None for track in without.data.tracks)
    assert [t.samples for t in without.data.tracks] == [t.samples for t in with_vectors.data.tracks]
    first = with_vectors.data.tracks[0].appearance
    assert first is not None and len(first.mean.values) == APPEARANCE_DIMENSIONS
    restored = first.mean.scale * np.asarray(first.mean.values, float)
    assert float(restored @ _unit(1) / np.linalg.norm(restored)) > 0.999


def test_keypoints_arrive_only_for_samples_inside_the_keypoint_ranges(tmp_path: Path) -> None:
    harness = _harness(tmp_path, frames=_frames(6, lambda i: [_person(300.0 + i)]))
    ranges = [{"start_ns": 2 * PERIOD_NS, "end_ns": 4 * PERIOD_NS}]

    result = _track(harness, _request(harness, keypoint_ranges=ranges))

    assert result.data is not None
    keypoints = result.data.tracks[0].keypoints
    assert [sample.source_pts_ns for sample in keypoints] == [2 * PERIOD_NS, 3 * PERIOD_NS]
    assert all(0 <= value <= 1 and _on_grid(value) for value in keypoints[0].x + keypoints[0].y)
    assert keypoints[0].confidence == [0.9] * 17


def test_torso_points_arrive_for_every_strided_sample_and_nowhere_else(tmp_path: Path) -> None:
    """The stride counts analysed frames from the range's first, so a tracklet that appears late
    still gets its torso only on the shared every-third frames, and the four points are COCO 5, 6,
    11 and 12 in that order, exactly as the detection carried them."""

    def people(index: int) -> list[FrameDetection]:
        early = [_person(300.0 + index, seed=1)]
        return early + [_person(1200.0 - index, seed=2)] if index >= 2 else early

    frames = _frames(8, people)
    harness = _harness(tmp_path, frames=frames)

    result = _track(harness, _request(harness, torso_every_frames=3))

    assert result.status == "ok", result.error
    data = result.data
    assert data is not None
    assert data.torso_every_frames == 3
    assert data.keypoint_ranges == []
    first, late = data.tracks
    for track, frame_indices in ((first, [0, 3, 6]), (late, [3, 6])):
        assert track.keypoints == []
        torso = track.torso
        assert torso is not None
        assert torso.source_pts_ns == [i * PERIOD_NS for i in frame_indices]
        detections = [frames[i].detections[0 if track is first else 1] for i in frame_indices]
        expected = [d.keypoints[[5, 6, 11, 12]] for d in detections]
        # Python's rounding of a float, as the grid is defined, not numpy's of an np.float64.
        assert torso.x == [[round(float(v) / WIDTH, GRID_DECIMALS) for v in e[:, 0]] for e in expected]
        assert torso.y == [[round(float(v) / HEIGHT, GRID_DECIMALS) for v in e[:, 1]] for e in expected]
        assert torso.confidence == [[0.9] * 4 for _ in frame_indices]

    without = _track(harness, _request(harness, key="k2"))
    assert without.data is not None and without.data.torso_every_frames is None
    assert all(track.torso is None for track in without.data.tracks)


def test_a_torso_point_outside_the_frame_is_clamped_to_its_edge_with_its_confidence(
    tmp_path: Path,
) -> None:
    """The documented exception to raw output: off-frame coordinates land on the edge, 0 or 1."""
    person = _person(300.0)
    keypoints = person.keypoints.copy()
    keypoints[5] = (-40.0, 2000.0, 0.37)
    off_frame = FrameDetection(
        box=person.box,
        confidence=person.confidence,
        keypoints=keypoints,
        embedding=person.embedding,
        colour=None,
    )
    harness = _harness(tmp_path, frames=_frames(1, lambda i: [off_frame]))

    result = _track(harness, _request(harness, torso_every_frames=MIN_TORSO_EVERY_FRAMES))

    assert result.status == "ok", result.error
    assert result.data is not None
    torso = result.data.tracks[0].torso
    assert torso is not None
    assert (torso.x[0][0], torso.y[0][0], torso.confidence[0][0]) == (0.0, 1.0, 0.37)
    assert torso.x[0][1] == round(float(keypoints[6, 0]) / WIDTH, GRID_DECIMALS)


def test_a_tracklet_with_no_strided_sample_has_empty_torso_columns_not_null(
    tmp_path: Path,
) -> None:
    """Null means torso points were not asked for; asked for and absent is empty columns."""

    def people(index: int) -> list[FrameDetection]:
        always = [_person(300.0, seed=1)]
        return always + [_person(1200.0, seed=2)] if index in (1, 2) else always

    harness = _harness(tmp_path, frames=_frames(4, people))

    result = _track(harness, _request(harness, torso_every_frames=MIN_TORSO_EVERY_FRAMES))

    assert result.status == "ok", result.error
    assert result.data is not None
    always, brief = result.data.tracks
    assert brief.samples.source_pts_ns == [PERIOD_NS, 2 * PERIOD_NS]
    assert brief.torso is not None
    assert (brief.torso.source_pts_ns, brief.torso.x, brief.torso.y, brief.torso.confidence) == (
        [],
        [],
        [],
        [],
    )
    assert always.torso is not None and always.torso.source_pts_ns == [0, 3 * PERIOD_NS]


def test_the_colour_summary_averages_only_the_samples_that_measured_one(tmp_path: Path) -> None:
    def people(index: int) -> list[FrameDetection]:
        return [_person(300.0, colour=_colour(0.2 + 0.1 * index) if index % 3 == 0 else None)]

    harness = _harness(tmp_path, frames=_frames(7, people))

    result = _track(harness, _request(harness))

    assert result.data is not None
    colour = result.data.tracks[0].colour
    assert colour is not None
    assert colour.sample_count == 3
    assert colour.lab_mean[0] == pytest.approx(0.5)
    assert colour.hsv_histogram[3] == 1.0


def test_camera_motion_is_reported_in_frame_fractions(tmp_path: Path) -> None:
    pan = np.array([[1.0, 0.0, -19.2], [0.0, 1.0, 5.4]])
    harness = _harness(tmp_path, frames=_frames(3, lambda i: [], affine=pan))

    result = _track(harness, _request(harness))

    assert result.data is not None
    assert result.data.tracks == []
    assert result.data.camera_motion.affines == [[1.0, 0.0, -0.01, 0.0, 1.0, 0.005]] * 2


def test_an_implausible_camera_estimate_is_reported_as_unknown(tmp_path: Path) -> None:
    wild = np.array([[40.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    harness = _harness(tmp_path, frames=_frames(2, lambda i: [], affine=wild))

    result = _track(harness, _request(harness))

    assert result.data is not None
    assert result.data.camera_motion.affines == [None]


# ----------------------------------------------------------------------- ordering and refusals


@pytest.mark.parametrize("unknown", [{"detection_profile_version": 2}, {"reid_profile_id": "person-reid-v9"}])
def test_an_uninstalled_detector_or_reid_profile_is_refused_before_any_media_work(
    tmp_path: Path, unknown: dict[str, Any]
) -> None:
    """Refused before the source is opened, any profile byte is read, or any model loads."""
    harness = _harness(tmp_path, AnalyzerThatMustNotRun())

    result = _track(harness, _request(harness, **unknown))

    assert result.status == "error"
    assert result.error is not None
    assert (result.error.code, result.error.category) == (
        "ANALYSIS_PROFILE_UNSUPPORTED",
        "inference",
    )
    assert result.source is None and result.lineage is None
    assert result.metrics.pipeline_final_state is None
    assert harness.calls == []


@pytest.mark.security
def test_another_workspace_is_refused_as_an_unavailable_source(tmp_path: Path) -> None:
    harness = _harness(tmp_path, AnalyzerThatMustNotRun())
    request = _request(harness).model_copy(update={"workspace_id": "elsewhere"})

    result = _track(harness, request)

    assert result.error is not None and result.error.code == "SOURCE_UNAVAILABLE"
    assert harness.calls == []


@pytest.mark.security
def test_a_wrong_source_checksum_is_refused_before_any_profile_is_verified(
    tmp_path: Path,
) -> None:
    harness = _harness(tmp_path, AnalyzerThatMustNotRun())
    request = _request(harness)
    request = request.model_copy(update={"source": request.source.model_copy(update={"expected_sha256": "0" * 64})})

    result = _track(harness, request)

    assert result.error is not None and result.error.code == "SOURCE_CHECKSUM_MISMATCH"
    assert harness.calls == []


@pytest.mark.security
def test_profile_bytes_that_do_not_verify_stop_the_call_before_media(tmp_path: Path) -> None:
    harness = _harness(tmp_path, AnalyzerThatMustNotRun(), options=Options(detection_fails=True))

    result = _track(harness, _request(harness))

    assert result.error is not None
    assert (result.error.code, result.error.category) == ("MODEL_PROFILE_UNAVAILABLE", "inference")
    assert result.lineage is None
    assert result.source is not None
    assert harness.calls == [f"resolve:{POSE[0]}"]


@pytest.mark.security
def test_an_override_whose_bytes_changed_is_refused_before_any_pipeline(tmp_path: Path) -> None:
    calls: list[str] = []
    harness = _harness(
        tmp_path, AnalyzerThatMustNotRun(), options=Options(StubOverride(calls, refuse=True)), calls=calls
    )

    result = _track(harness, _request(harness))

    assert result.error is not None
    assert (result.error.code, result.error.category) == ("MODEL_PROFILE_UNAVAILABLE", "inference")
    assert result.error.retryable is False
    assert harness.calls == [f"resolve:{POSE[0]}", f"resolve:{REID[0]}", "override"]


def test_an_override_runs_its_own_network_and_names_its_digest_and_asset(tmp_path: Path) -> None:
    calls: list[str] = []
    analyzer = StubAnalyzer(_frames(2, lambda i: [_person(300.0)]), calls)
    harness = _harness(tmp_path, analyzer, options=Options(StubOverride(calls)), calls=calls)

    result = _track(harness, _request(harness))

    assert result.status == "ok"
    assert result.lineage is not None
    reid = result.lineage.reid
    assert (reid.profile_id, reid.profile_version, reid.sha256, reid.demo_asset_id) == (
        REID[0],
        REID[1],
        OVERRIDE_SHA,
        "reid-finetune-v1",
    )
    assert analyzer.requests[0].reid.network_path == Path("/demo/reid-finetune.xml")
    assert analyzer.requests[0].detector.network_path == Path("/models/person-pose-v1.xml")
    # Verified every call, after the profiles and before media.
    assert calls == [f"resolve:{POSE[0]}", f"resolve:{REID[0]}", "override", "analyze"]


def test_an_override_for_another_profile_leaves_the_stock_weights(tmp_path: Path) -> None:
    calls: list[str] = []
    analyzer = StubAnalyzer(_frames(2, lambda i: [_person(300.0)]), calls)
    override = StubOverride(calls, parent=("person-reid-v9", 1))
    harness = _harness(tmp_path, analyzer, options=Options(override), calls=calls)

    result = _track(harness, _request(harness))

    assert result.lineage is not None and result.lineage.reid.demo_asset_id is None
    assert analyzer.requests[0].reid.network_path == Path("/models/person-reid-v1.xml")


def test_the_analyzer_is_asked_for_the_range_the_exclusions_and_the_rates(tmp_path: Path) -> None:
    calls: list[str] = []
    analyzer = StubAnalyzer(_frames(1, lambda i: []), calls)
    harness = _harness(tmp_path, analyzer, calls=calls)
    overlay = {"x_min": 0.0, "y_min": 0.82, "x_max": 0.17, "y_max": 1.0}

    _track(
        harness,
        _request(
            harness,
            source_range={"start_ns": 500, "end_ns": 6_000_000_500},
            camera_motion_exclusions=[overlay],
        ),
    )

    asked = analyzer.requests[0]
    assert (asked.start_ns, asked.end_ns) == (500, 6_000_000_500)
    assert asked.camera_motion_exclusions == ((0.0, 0.82, 0.17, 1.0),)
    assert (asked.colour_every, asked.corners_every, asked.min_box_height_px) == (3, 3, 40.0)
    assert asked.detector.threshold == 0.25 and asked.reid.threshold is None


def test_the_deployment_feature_interval_sets_both_colour_and_corner_cadence(
    tmp_path: Path,
) -> None:
    calls: list[str] = []
    analyzer = StubAnalyzer(_frames(1, lambda i: []), calls)
    harness = _harness(tmp_path, analyzer, calls=calls)
    service = TrackObjectsService(
        execution_context=harness.context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        idempotency_repository=InMemoryIdempotencyRepository(),
        models=TrackingModels(
            detection_profiles={POSE: _stub_resolver("person-pose-v1", calls)},
            reid_profiles={REID: _stub_resolver("person-reid-v1", calls)},
            analyzer=analyzer,
            feature_interval=1,
        ),
    )

    anyio.run(service.track, _request(harness))

    assert (analyzer.requests[0].colour_every, analyzer.requests[0].corners_every) == (1, 1)
    with pytest.raises(ValueError, match="feature_interval"):
        TrackingModels(detection_profiles={}, reid_profiles={}, analyzer=analyzer, feature_interval=4)


def test_the_feature_interval_is_named_in_every_results_execution_configuration(
    tmp_path: Path,
) -> None:
    """It changes camera motion and so, occasionally, tracks: two deployments differing only in it
    must not produce results that claim the same configuration."""
    configurations = []
    for interval in (1, 3):
        calls: list[str] = []
        analyzer = StubAnalyzer(_frames(2, lambda i: [_person(300.0)]), calls)
        harness = _harness(tmp_path / str(interval), analyzer, calls=calls)
        service = TrackObjectsService(
            execution_context=harness.context,
            source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
            idempotency_repository=InMemoryIdempotencyRepository(),
            models=TrackingModels(
                detection_profiles={POSE: _stub_resolver("person-pose-v1", calls)},
                reid_profiles={REID: _stub_resolver("person-reid-v1", calls)},
                analyzer=analyzer,
                feature_interval=interval,
            ),
        )
        ok = anyio.run(service.track, _request(harness))
        elsewhere = _request(harness, key="k2").model_copy(update={"workspace_id": "elsewhere"})
        refused = anyio.run(service.track, elsewhere)
        assert ok.status == "ok" and refused.status == "error"
        # Even a refusal before any profile resolved names it: the reference is built first.
        assert ok.execution == refused.execution
        configurations.append(ok.execution.configuration)

    assert configurations[0] != configurations[1]
    assert configurations[0].endswith("features-every-1")
    assert configurations[1].endswith("features-every-3")


# --------------------------------------------------------------------------- media-shaped failures


def test_a_range_with_no_analysed_frame_is_frame_not_found_with_its_pipeline_state(
    tmp_path: Path,
) -> None:
    harness = _harness(tmp_path, frames=())

    result = _track(harness, _request(harness))

    assert result.status == "error"
    assert result.error is not None
    assert (result.error.code, result.error.category) == ("FRAME_NOT_FOUND", "inference")
    assert result.metrics.pipeline_final_state == "NULL"
    assert result.lineage is not None


@pytest.mark.security
def test_more_tracklets_than_one_reply_carries_is_refused_not_shortened(tmp_path: Path) -> None:
    # A new, unrelated person appears in each frame and stays, until the tracklet bound is passed.
    def people(index: int) -> list[FrameDetection]:
        return [_person(10.0 + 12 * k, 40.0 + 6 * (k % 7), seed=k, size=(8, 60)) for k in range(index + 1)]

    frames = _frames(MAX_TRACKLETS + 1, people)
    harness = _harness(tmp_path, frames=frames)

    result = _track(harness, _request(harness, source_range={"start_ns": 0, "end_ns": 8_000_000_000}))

    assert result.status == "error"
    assert result.error is not None
    assert (result.error.code, result.error.category) == ("UNSUPPORTED_MEDIA", "inference")
    assert "shorter" in result.error.message


def test_more_torso_samples_than_one_reply_carries_is_refused_not_thinned(tmp_path: Path) -> None:
    """People seen only on strided frames put every sample on one: 17 for 80 frames and an 18th
    once is one torso sample past the cap, with every other count well inside its own."""
    stride = MIN_TORSO_EVERY_FRAMES

    def people(index: int) -> list[FrameDetection]:
        if index % stride:
            return []
        extra = 1 if index == 0 else 0
        return [_person(10.0 + 110 * k, seed=k) for k in range(17 + extra)]

    frames = _frames(240, people)
    harness = _harness(tmp_path, frames=frames)
    request = _request(harness, source_range={"start_ns": 0, "end_ns": 8_000_000_000}, torso_every_frames=stride)

    result = _track(harness, request)

    assert result.status == "error"
    assert result.error is not None
    assert (result.error.code, result.error.category) == ("UNSUPPORTED_MEDIA", "inference")
    assert result.error.message.startswith("The range holds more torso samples than")
    assert sum(len(frame.detections) for frame in frames) == MAX_TORSO_SAMPLES + 1


def _crowd(index: int) -> list[FrameDetection]:
    """A new, unrelated person in every frame, who stays: one more tracklet per frame."""
    return [_person(10.0 + 12 * k, 40.0 + 6 * (k % 7), seed=k, size=(8, 60)) for k in range(index + 1)]


@pytest.mark.parametrize(
    ("case", "code"),
    [
        ("frame width the detector cannot read", "UNSUPPORTED_MEDIA"),
        ("more than one reply carries", "UNSUPPORTED_MEDIA"),
        ("no frame in the range", "FRAME_NOT_FOUND"),
    ],
)
def test_every_media_shaped_refusal_is_reported_by_the_inference_stage(tmp_path: Path, case: str, code: str) -> None:
    """One category for one tool's model stage, as the registry's rule for `detect_objects` says.

    The adapter's width refusal, the assembly's bound refusals and an empty range are all decided by
    the stage that ran the models, so all three are `inference`, whatever the code says about media.
    """
    calls: list[str] = []
    if case.startswith("frame width"):
        analyzer = StubAnalyzer(
            (), calls, error=TrackingError("UNSUPPORTED_MEDIA", "width", pipeline_final_state="NULL")
        )
    elif case.startswith("more than"):
        analyzer = StubAnalyzer(_frames(MAX_TRACKLETS + 1, _crowd), calls)
    else:
        analyzer = StubAnalyzer((), calls)
    harness = _harness(tmp_path, analyzer, calls=calls)

    result = _track(harness, _request(harness, source_range={"start_ns": 0, "end_ns": 8_000_000_000}))

    assert result.status == "error"
    assert result.error is not None
    assert (result.error.code, result.error.category, result.error.retryable) == (
        code,
        "inference",
        False,
    )
    assert result.metrics.pipeline_final_state == "NULL"


def test_a_reply_past_the_response_ceiling_is_refused_typed_rather_than_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last guard behind the count bounds: a reply that serializes past the ceiling."""
    monkeypatch.setattr(track_objects_module, "RESPONSE_CEILING_BYTES", 2_000)
    harness = _harness(tmp_path, frames=_frames(4, lambda i: [_person(300.0 + i)]))

    result = _track(harness, _request(harness))

    assert result.status == "error"
    assert result.error is not None
    assert (result.error.code, result.error.category) == ("UNSUPPORTED_MEDIA", "inference")
    assert "larger than one response" in result.error.message
    assert result.lineage is not None


def test_a_reply_the_contract_refuses_becomes_a_typed_failure(tmp_path: Path) -> None:
    """A defect in assembly — here a zero re-ID vector, which has no direction to quantise — must
    reach the caller as a typed result, never as an exception through the transport."""
    broken = _person(300.0)
    broken = FrameDetection(
        box=broken.box,
        confidence=broken.confidence,
        keypoints=broken.keypoints,
        embedding=np.zeros(APPEARANCE_DIMENSIONS),
        colour=None,
    )
    harness = _harness(tmp_path, frames=_frames(2, lambda i: [broken]))

    result = _track(harness, _request(harness))

    assert result.status == "error"
    assert result.error is not None and result.error.code == "UNSUPPORTED_MEDIA"


@pytest.mark.parametrize(("code", "retryable"), [("MODEL_PROFILE_UNAVAILABLE", False), ("DEADLINE_EXCEEDED", True)])
def test_an_analysis_failure_keeps_its_code_and_pipeline_diagnostics(
    tmp_path: Path, code: str, retryable: bool
) -> None:
    calls: list[str] = []
    error = TrackingError(code, "failed", retryable=retryable, bus_outcome="error", pipeline_final_state="NULL")
    harness = _harness(tmp_path, StubAnalyzer((), calls, error=error), calls=calls)

    result = _track(harness, _request(harness))

    assert result.error is not None
    assert (result.error.code, result.error.category, result.error.retryable) == (
        code,
        "inference",
        retryable,
    )
    assert (result.metrics.bus_outcome, result.metrics.pipeline_final_state) == ("error", "NULL")
    assert result.lineage is not None


class CancellingAnalyzer:
    """Cancels its caller's scope while the analysis runs, as a client disconnect would."""

    def __init__(self) -> None:
        self.scope: anyio.CancelScope | None = None

    async def analyze(self, request, timeout_seconds) -> TrackingAnalysis:
        assert self.scope is not None
        self.scope.cancel()
        await anyio.sleep_forever()
        raise AssertionError("unreachable")


def test_a_cancelled_call_records_the_source_and_lineage_it_had_established(
    tmp_path: Path,
) -> None:
    """Cancelled after both profiles verified: the recorded result still names what was verified.

    The contract allows a null lineage only when a call failed before the profiles resolved, and the
    replay a retry with the same key receives is that recorded result.
    """
    analyzer = CancellingAnalyzer()
    harness = _harness(tmp_path, analyzer)
    request = _request(harness)

    async def cancelled() -> None:
        with anyio.CancelScope() as scope:
            analyzer.scope = scope
            await harness.service.track(request)
        assert scope.cancelled_caught

    anyio.run(cancelled)
    replay = _track(harness, request)

    assert replay.status == "cancelled"
    assert replay.error is not None and replay.error.code is None
    assert replay.source is not None and replay.source.sha256 == sha256(SOURCE_BYTES).hexdigest()
    assert replay.lineage is not None
    assert (replay.lineage.reid.profile_id, replay.lineage.reid.profile_version) == REID


# ------------------------------------------------------------------------------------- idempotency


def test_a_repeated_key_replays_and_a_changed_request_under_it_conflicts(tmp_path: Path) -> None:
    calls: list[str] = []
    analyzer = StubAnalyzer(_frames(2, lambda i: [_person(300.0)]), calls)
    harness = _harness(tmp_path, analyzer, calls=calls)

    first = _track(harness, _request(harness))
    replay = _track(harness, _request(harness))
    conflict = _track(harness, _request(harness, appearance=False))

    assert replay == first
    assert calls.count("analyze") == 1
    assert conflict.error is not None and conflict.error.code == "IDEMPOTENCY_CONFLICT"


# ------------------------------------------------------------------------------- the response size


KEYPOINT_CAP_RANGES = [
    {"start_ns": start * PERIOD_NS, "end_ns": start * PERIOD_NS + 100_000_001} for start in (10, 50, 90)
] + [{"start_ns": 130 * PERIOD_NS, "end_ns": 130 * PERIOD_NS + 199_999_997}]


@pytest.mark.parametrize(
    ("pose", "pose_samples"),
    [
        ({"keypoint_ranges": KEYPOINT_CAP_RANGES}, MAX_KEYPOINT_SAMPLES),
        ({"torso_every_frames": MIN_TORSO_EVERY_FRAMES}, MAX_TORSO_SAMPLES),
    ],
    ids=["keypoints", "torso"],
)
def test_a_near_maximal_service_built_reply_stays_inside_the_response_ceiling(
    tmp_path: Path, pose: dict, pose_samples: int
) -> None:
    """The contract test bounds hand-built worst-case bytes; this bounds what the service writes.

    Seventeen people a frame for 240 frames, each replaced every 35 frames by a stranger who looks
    nothing like them, so the tracker births 119 tracklets over 4,080 samples; either four keypoint
    ranges reach the keypoint cap of 306, or the smallest torso stride reaches the torso cap of 1,360;
    every vector is a full-range int8 one and every coordinate has six decimals.
    """
    lifetime = 35

    def people(index: int) -> list[FrameDetection]:
        generation = index // lifetime
        return [
            _person(
                3.3 + 112.7 * lane + 7.1 * (generation % 2),
                101.7 + 37.3 * (generation % 3) + 0.37 * index,
                seed=1000 * generation + lane,
                size=(60.3, 200.7),
                colour=_colour(0.123457),
            )
            for lane in range(17)
        ]

    frames = _frames(240, people)
    harness = _harness(tmp_path, frames=frames)

    result = anyio.run(
        harness.service.track,
        _request(harness, source_range={"start_ns": 0, "end_ns": 8_000_000_000}, **pose),
    )

    assert result.status == "ok", result.error
    assert result.data is not None
    tracks = result.data.tracks
    assert len(tracks) == 7 * 17
    assert sum(len(t.samples.source_pts_ns) for t in tracks) == MAX_TRACK_SAMPLES
    keypoints = sum(len(t.keypoints) for t in tracks)
    torso = sum(len(t.torso.source_pts_ns) for t in tracks if t.torso is not None)
    assert keypoints + torso == pose_samples
    # Measured at 703,940 bytes with keypoints and 719,500 with torso points at `track_objects@0.1.0`;
    # the contract test bounds the worst case.
    assert len(result.model_dump_json().encode("utf-8")) <= RESPONSE_CEILING_BYTES


# ------------------------------------------------------------------------------ through a client


def _server(harness: Harness, analyzer, calls: list[str]):
    return create_server(
        execution_context=harness.context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        idempotency_repository=InMemoryIdempotencyRepository(),
        inference=InferenceDependencies(
            tracking=TrackingModels(
                detection_profiles={POSE: _stub_resolver("person-pose-v1", calls)},
                reid_profiles={REID: _stub_resolver("person-reid-v1", calls)},
                analyzer=analyzer,
            )
        ),
    )


def _arguments(request: TrackObjectsRequest) -> dict:
    """A request as a client sends it: the workspace is the server's, so it is left out."""
    return request.model_dump(mode="json", exclude={"workspace_id"})


async def _listed(server) -> dict:
    async with Client(server, mode=PROTOCOL_VERSION) as client:
        return {tool.name: tool for tool in (await client.list_tools()).tools}


def test_track_objects_is_advertised_only_with_its_models_and_annotated_read_only(
    tmp_path: Path,
) -> None:
    """It publishes nothing and changes nothing, so an interactive client need not prompt for it."""
    calls: list[str] = []
    harness = _harness(tmp_path, calls=calls)
    without = create_server(
        execution_context=harness.context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        idempotency_repository=InMemoryIdempotencyRepository(),
    )

    assert "track_objects" not in anyio.run(_listed, without)
    advertised = anyio.run(_listed, _server(harness, AnalyzerThatMustNotRun(), calls))["track_objects"]

    assert advertised.annotations is not None
    assert advertised.annotations.read_only_hint is True
    assert advertised.annotations.destructive_hint is False
    assert advertised.annotations.idempotent_hint is True
    assert advertised.annotations.open_world_hint is False
    schema = advertised.input_schema
    assert set(schema["required"]) == {"idempotency_key", "source", "options"}
    assert "workspace_id" not in schema["required"]
    assert calls == []


def test_an_uninstalled_profile_is_refused_through_a_client_too(tmp_path: Path) -> None:
    calls: list[str] = []
    harness = _harness(tmp_path, calls=calls)
    server = _server(harness, AnalyzerThatMustNotRun(), calls)

    async def call():
        async with Client(server, mode=PROTOCOL_VERSION) as client:
            return await client.call_tool("track_objects", _arguments(_request(harness, reid_profile_version=2)))

    response = anyio.run(call)

    result = TrackObjectsResult.model_validate(response.structured_content)
    assert response.is_error is True
    assert result.error is not None and result.error.code == "ANALYSIS_PROFILE_UNSUPPORTED"
    assert result.lineage is None and result.metrics.pipeline_final_state is None
    assert calls == []


@pytest.mark.parametrize(
    "pose",
    [
        {"keypoint_ranges": [{"start_ns": 0, "end_ns": 2 * PERIOD_NS}]},
        {"torso_every_frames": MIN_TORSO_EVERY_FRAMES},
    ],
    ids=["keypoints", "torso"],
)
def test_direct_service_and_mcp_results_have_equivalent_typed_semantics(tmp_path: Path, pose: dict) -> None:
    """The translation drops nothing: status, tracks, pose, lineage, metrics, final state."""
    calls: list[str] = []
    frames = _frames(6, lambda i: [_person(300.0 + 2 * i, colour=_colour(0.4))])
    analyzer = StubAnalyzer(frames, calls)
    harness = _harness(tmp_path, analyzer, calls=calls)

    direct = anyio.run(harness.service.track, _request(harness, key="direct", **pose))

    async def call():
        async with Client(_server(harness, analyzer, calls), mode=PROTOCOL_VERSION) as client:
            return await client.call_tool("track_objects", _arguments(_request(harness, key="through-mcp", **pose)))

    response = anyio.run(call)

    through_mcp = TrackObjectsResult.model_validate(response.structured_content)
    assert response.is_error is False
    assert direct.status == "ok" and direct.data is not None and direct.data.tracks
    assert direct.data.tracks[0].keypoints or direct.data.tracks[0].torso
    assert through_mcp.model_dump(exclude={"operation_id", "metrics"}) == direct.model_dump(
        exclude={"operation_id", "metrics"}
    )
    assert through_mcp.metrics.model_dump(exclude={"elapsed_ns"}) == direct.metrics.model_dump(exclude={"elapsed_ns"})


def test_advertised_schema_enforces_the_result_truth_table(tmp_path: Path) -> None:
    """Read from a live server: the envelope admits exactly the four legal status-and-payload states.

    Hand-written rather than generated, because the schema export builds a server with no model cache,
    which does not advertise this tool at all.
    """
    calls: list[str] = []
    harness = _harness(tmp_path, calls=calls)
    schema = anyio.run(_listed, _server(harness, AnalyzerThatMustNotRun(), calls))["track_objects"].output_schema
    assert schema is not None
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    answering = _harness(tmp_path / "ok", frames=_frames(2, lambda i: [_person(300.0)]))
    model = _track(answering, _request(answering))
    assert model.status == "ok"
    payload = model.model_dump(mode="json")
    data, lineage = payload["data"], payload["lineage"]
    error = {
        "code": "ANALYSIS_PROFILE_UNSUPPORTED",
        "category": "inference",
        "message": "A tracking profile is not installed.",
        "retryable": False,
    }
    valid_states = {
        ("ok", True, False),
        ("partial", True, True),
        ("cancelled", False, True),
        ("error", False, True),
    }
    for status, has_data, has_error in product(("ok", "partial", "cancelled", "error"), (False, True), (False, True)):
        example = payload | {
            "status": status,
            "data": data if has_data else None,
            "lineage": lineage,
            "error": error if has_error else None,
        }
        if (status, has_data, has_error) in valid_states:
            validator.validate(example)
        else:
            with pytest.raises(JsonSchemaValidationError):
                validator.validate(example)


def _described(root: dict, field: dict) -> bool:
    """A description beside the field, or on the one shape it refers to: the generated page's rule."""
    if field.get("description"):
        return True
    branches = [branch for branch in field.get("anyOf", ()) if branch.get("type") != "null"]
    reference = branches[0].get("$ref") if len(branches) == 1 else field.get("$ref")
    if not isinstance(reference, str):
        return False
    return bool(root.get("$defs", {}).get(reference.rsplit("/", 1)[-1], {}).get("description"))


def test_every_advertised_track_objects_field_carries_a_description(tmp_path: Path) -> None:
    """The contract suite's description ratchet reads a server with no model cache, which does not
    advertise this tool, so the same rule is applied here to the live schema."""
    calls: list[str] = []
    harness = _harness(tmp_path, calls=calls)
    tool = anyio.run(_listed, _server(harness, AnalyzerThatMustNotRun(), calls))["track_objects"]

    assert tool.description and tool.description.strip()
    gaps = [
        f"{side}: {owner}.{name}"
        for side, schema in (("request", tool.input_schema), ("result", tool.output_schema))
        for owner, definition in [("<root>", schema), *schema.get("$defs", {}).items()]
        for name, field in definition.get("properties", {}).items()
        if not _described(schema, field)
    ]
    assert not gaps, gaps


class NativeWorkAnalyzer:
    """Stands in for the adapter during native work: a cancel arrives as `TrackingCancelled`."""

    def __init__(self, on_entry: Callable[[], None] = lambda: None) -> None:
        self.entered = anyio.Event()
        self.on_entry = on_entry

    async def analyze(self, request, timeout_seconds) -> TrackingAnalysis:
        self.on_entry()
        self.entered.set()
        try:
            await anyio.sleep_forever()
        except anyio.get_cancelled_exc_class() as cancelled:
            raise TrackingCancelled(cancelled, pipeline_final_state="NULL") from cancelled
        raise AssertionError("unreachable")


@pytest.mark.security
def test_the_services_own_deadline_during_native_work_is_a_typed_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native_work_deadline
) -> None:
    """The budget runs out while the analyzer is inside native work; the caller sees a typed,
    retryable deadline with the pipeline's state, never a bare cancellation. The deadline expires as
    the analyzer starts rather than after a fixed time, which a loaded host could spend leasing the
    source."""
    monkeypatch.setattr(track_objects_module, "fail_after", native_work_deadline.fail_after)
    analyzer = NativeWorkAnalyzer(on_entry=native_work_deadline.expire)
    harness = _harness(tmp_path, analyzer)

    result = _track(harness, _request(harness))

    assert analyzer.entered.is_set()
    assert result.error is not None
    assert (result.status, result.error.code, result.error.retryable) == (
        "error",
        "DEADLINE_EXCEEDED",
        True,
    )
    assert result.metrics.pipeline_final_state == "NULL"
    assert result.lineage is not None
