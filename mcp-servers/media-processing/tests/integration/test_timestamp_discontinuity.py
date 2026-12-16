# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A decoded timestamp that does not advance, refused alike by every tool that decodes video frames.

The input is `tests/media/h264-bframes-4s.mp4` with one 4-byte field changed in the test: the P-frame
decoded second presents one frame early, onto the B-frame presenting before it. Measured in the pinned
image, both graph front ends (`qtdemux ! decodebin3`, and with `h264parse` between them) decode it as
0.067, 0.100, 0.133, **0.133**, 0.200 s: one repeated timestamp and the slot after it empty.

That is the decoded shape of the recorder segments the frame tools were found refusing. A Bristol camera
writes an SEI after a keyframe's slice data, the recorder's ffmpeg starts a new frame there, and each
segment's second packet carries the keyframe's PTS. That packet shape is in every such segment, and
alone it decides nothing: measured on five recorded segments and the segment first found refused, the decoder
smoothed it away in three, and in the others decoded 0.100, 0.133, **0.133**, 0.200 s. All four tools
refused exactly those, and before this guard `track_objects` and `detect_video_events` answered them.

Each refusal is paired with an acceptance: the same call over the committed clip, and the same source
asked only for a range or an instant after the repeat, so a guard that refuses too much fails here too.
"""

import json
import struct
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import pytest

from media_mcp.contracts.ocr import RunFrameOcrRequest
from media_mcp.contracts.tracks import TrackObjectsRequest
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.events import DetectedEvent, ObservedFrame, VideoEventAnalysisError
from media_mcp.pipelines.frames import FrameSamplingError, frame_selection
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.pipelines.gst_events import GstVideoEventAnalyzer
from media_mcp.pipelines.gst_frames import GstFrameSampler
from media_mcp.pipelines.gst_ocr import GstFrameRecogniser
from media_mcp.pipelines.gst_tracks import GstTrackingAnalyzer
from media_mcp.pipelines.models import ModelProfileResolver, profiles_directory
from media_mcp.pipelines.run_frame_ocr import (
    FrameOcrDependencies,
    RunFrameOcrService,
    SourceAccess,
)
from media_mcp.pipelines.track_objects import TrackingModels, TrackObjectsService
from media_mcp.sources.workspace import WorkspaceSourceResolver

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

FIXTURE = Path(__file__).parents[1] / "media" / "h264-bframes-4s.mp4"
MANIFEST = json.loads(FIXTURE.with_suffix(".json").read_text(encoding="utf-8"))
MODEL_CACHE = Path("/models")
SECOND = 1_000_000_000
FIRST_PTS_NS = MANIFEST["video"]["first_source_pts_ns"]
FRAME_NS = SECOND / 30
DISCONTINUITY = "The video stream contains a timestamp discontinuity."
POSE = ("person-pose-v1", 1)
REID = ("person-reid-v1", 1)
DETECTOR_ID = "coco-detection-v1"
RECOGNISER = ("text-recognition-v1", 1)
#: A refused run's two honest lifecycles. The repeat is four frames in, so it can be consumed while
#: the run still waits for PLAYING (`gst_graph._SinkDrain`) and fail before announcing it, or after.
_REFUSED_LIFECYCLES = (["NULL"], ["PLAYING", "NULL"])
#: A range that holds the repeat at 0.133 s and starts after zero, so it is reached through a seek.
#: The guard must start judging when the seek's flush arrives, which only its reset makes it do.
ACROSS_THE_REPEAT_AFTER_A_SEEK = (SECOND // 10, 6 * SECOND // 10)
#: Half a second at 1 s. Its key-unit seek is led two seconds back to zero, so the lead decodes the
#: repeat, and the range itself is clean.
AFTER_THE_REPEAT = (SECOND, SECOND + SECOND // 2)
#: Ranges of the committed clip whose seek's pre-roll opens the guard's window before the flush, so
#: a guard that survived the seek would read the seek's first frame as a step back. 15 frames each.
CLEAN_AFTER_A_SEEK = ((SECOND // 5, 7 * SECOND // 10), (SECOND // 2, SECOND))


def _box_body(data: bytes | bytearray, path: tuple[bytes, ...]) -> int:
    """The offset of the body of the box at `path`, walking each level's boxes by their sizes."""
    start, end = 0, len(data)
    for kind in path:
        position = start
        while position < end:
            size, name = struct.unpack_from(">I4s", data, position)
            if name == kind:
                break
            position += size
        else:
            raise AssertionError(f"{FIXTURE.name} has no {kind!r} box where expected")
        start, end = position + 8, position + size
    return start


def _repeated_pts(directory: Path) -> Path:
    """The committed clip with its second sample in decode order presenting one frame early."""
    data = bytearray(FIXTURE.read_bytes())
    assert sha256(data).hexdigest() == MANIFEST["sha256"]
    table = (b"moov", b"trak", b"mdia", b"minf", b"stbl")
    # Each table body is version and flags, an entry count, then (sample count, value) pairs.
    _, frame_delta = struct.unpack_from(">II", data, _box_body(data, (*table, b"stts")) + 8)
    second_entry = _box_body(data, (*table, b"ctts")) + 8 + 8
    samples, offset = struct.unpack_from(">II", data, second_entry)
    assert samples == 1, "the second composition-offset entry must cover the second sample alone"
    struct.pack_into(">I", data, second_entry + 4, offset - frame_delta)
    changed = directory / "h264-bframes-4s-repeated-pts.mp4"
    changed.write_bytes(bytes(data))
    return changed


def _resolver(profile_id: str) -> ModelProfileResolver:
    return ModelProfileResolver(manifest_path=profiles_directory() / f"{profile_id}.json", cache_root=MODEL_CACHE)


def _provision(tmp_path: Path, source: Path):
    workspace_root = tmp_path / "workspace"
    (workspace_root / "inputs").mkdir(parents=True)
    copyfile(source, workspace_root / "inputs" / source.name)
    return LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"), workspace_root
    )


def _source(source: Path) -> dict:
    return {
        "uri": f"workspace://inputs/{source.name}",
        "expected_sha256": sha256(source.read_bytes()).hexdigest(),
    }


async def _track(tmp_path: Path, source: Path, source_range: tuple[int, int]):
    context = _provision(tmp_path, source)
    lifecycle: list[str] = []
    service = TrackObjectsService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        models=TrackingModels(
            detection_profiles={POSE: _resolver(POSE[0])},
            reid_profiles={REID: _resolver(REID[0])},
            analyzer=GstTrackingAnalyzer(lifecycle.append),
        ),
        capacity=MediaOperationCapacity(1),
    )
    request = TrackObjectsRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": "discontinuity",
            "source": _source(source),
            "options": {
                "detection_profile_id": POSE[0],
                "detection_profile_version": POSE[1],
                "reid_profile_id": REID[0],
                "reid_profile_version": REID[1],
                "source_range": {"start_ns": source_range[0], "end_ns": source_range[1]},
            },
            "execution": {"timeout_seconds": 120},
        }
    )
    return await service.track(request), lifecycle


async def _read(tmp_path: Path, source: Path, instants_ns: list[int]):
    context = _provision(tmp_path, source)
    lifecycle: list[str] = []
    service = RunFrameOcrService(
        execution_context=context,
        source=SourceAccess(resolver=WorkspaceSourceResolver(), discoverer=GstPbutilsMediaDiscoverer()),
        frame_ocr=FrameOcrDependencies(
            profiles={RECOGNISER: _resolver(RECOGNISER[0])},
            recogniser=GstFrameRecogniser(lifecycle.append),
        ),
        idempotency_repository=InMemoryIdempotencyRepository(),
        capacity=MediaOperationCapacity(1),
    )
    region = {"region_id": "corner", "box": {"x_min": 0.1, "y_min": 0.1, "x_max": 0.5, "y_max": 0.3}}
    request = RunFrameOcrRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": "discontinuity",
            "source": _source(source),
            "options": {
                "recognition_profile_id": RECOGNISER[0],
                "recognition_profile_version": RECOGNISER[1],
                "mode": "text",
                "instants": [{"requested_pts_ns": pts, "regions": [region]} for pts in instants_ns],
            },
            "execution": {"timeout_seconds": 120},
        }
    )
    return await service.read(request), lifecycle


# Not frozen: the `AnalysisProfile` port declares plain, writable attributes, which a frozen dataclass cannot satisfy.
@dataclass
class _DetectorProfile:
    """An analysis profile over the committed COCO detector at the source's own rate and size."""

    network_path: Path
    model_proc_path: Path | None
    threshold: float
    labels: tuple[str, ...]
    profile_id: str = "discontinuity"
    profile_version: int = 1
    reducer_id: str = "discontinuity-reducer-v1"
    event_taxonomy: str = "discontinuity"
    event_taxonomy_version: int = 1
    analysis_fps: int = 30
    analysis_width: int = 160
    analysis_height: int = 120
    thumbnails_required: bool = False

    def reduce(self, frames: tuple[ObservedFrame, ...]) -> tuple[DetectedEvent, ...]:
        return ()


async def _detector_profile() -> _DetectorProfile:
    resolved = await _resolver(DETECTOR_ID).resolve(DETECTOR_ID, profile_version=1)
    threshold = resolved.manifest.inference.threshold
    assert threshold is not None
    return _DetectorProfile(
        network_path=resolved.network_path,
        model_proc_path=resolved.model_proc_path,
        threshold=threshold,
        labels=tuple(resolved.manifest.fingerprint.labels),
    )


def _assert_refused(error, lifecycle: list[str]) -> None:
    assert error is not None
    assert (error.code, error.message) == ("UNSUPPORTED_MEDIA", DISCONTINUITY)
    assert (error.category, error.retryable) == ("inference", False)
    assert lifecycle in _REFUSED_LIFECYCLES, lifecycle


async def test_sample_frames_refuses_the_repeated_timestamp(tmp_path: Path) -> None:
    """The reference refusal: the code and message the other three tools must match."""
    source = _repeated_pts(tmp_path)
    selection = frame_selection(mode="interval", start_ns=0, end_ns=SECOND, interval_ns=SECOND // 4, max_frames=4)
    lifecycle: list[str] = []

    with pytest.raises(FrameSamplingError) as refused:
        await GstFrameSampler(lifecycle.append).sample(
            source, tuple(tmp_path / f"frame-{index}.jpg" for index in range(4)), selection, 0, 160, 120, 30
        )

    assert (refused.value.code, str(refused.value)) == ("UNSUPPORTED_MEDIA", DISCONTINUITY)
    assert refused.value.pipeline_final_state == "NULL"
    assert lifecycle in _REFUSED_LIFECYCLES


async def test_run_frame_ocr_refuses_the_repeated_timestamp(tmp_path: Path) -> None:
    result, lifecycle = await _read(tmp_path, _repeated_pts(tmp_path), [0, SECOND // 2])

    assert result.status == "error"
    # Only the decode graph ran: the refusal comes before any recognition graph is built.
    _assert_refused(result.error, lifecycle)
    assert result.metrics.pipeline_final_state == "NULL"


async def test_track_objects_refuses_the_repeated_timestamp(tmp_path: Path) -> None:
    result, lifecycle = await _track(tmp_path, _repeated_pts(tmp_path), (0, SECOND))

    assert result.status == "error"
    _assert_refused(result.error, lifecycle)
    assert result.metrics.pipeline_final_state == "NULL"


async def test_track_objects_refuses_the_repeated_timestamp_reached_through_a_seek(tmp_path: Path) -> None:
    result, lifecycle = await _track(tmp_path, _repeated_pts(tmp_path), ACROSS_THE_REPEAT_AFTER_A_SEEK)

    assert result.status == "error"
    _assert_refused(result.error, lifecycle)


async def test_track_objects_analyses_every_frame_of_the_committed_clip(tmp_path: Path) -> None:
    result, lifecycle = await _track(tmp_path, FIXTURE, (0, SECOND))

    assert result.status == "ok", result.error
    assert result.data is not None
    times = result.data.camera_motion.source_pts_ns
    assert times == sorted(set(times))
    # Every frame from the first, at 0.067 s, up to the range end: 28 at 30 frames a second.
    assert result.data.analysed_frame_count == round((SECOND - FIRST_PTS_NS) / FRAME_NS)
    assert (result.metrics.bus_outcome, result.metrics.pipeline_final_state) == ("range-complete", "NULL")
    assert lifecycle == ["PLAYING", "NULL"]


@pytest.mark.parametrize("source_range", CLEAN_AFTER_A_SEEK)
async def test_track_objects_accepts_the_committed_clip_after_a_seek(tmp_path: Path, source_range) -> None:
    result, lifecycle = await _track(tmp_path, FIXTURE, source_range)

    assert result.status == "ok", result.error
    assert result.data is not None and result.data.analysed_frame_count == 15
    assert lifecycle == ["PLAYING", "NULL"]


async def test_run_frame_ocr_and_track_objects_both_judge_from_their_start_and_not_the_lead(
    tmp_path: Path,
) -> None:
    """Both seek to 1 s with the lead back to zero, so both decode the repeat before their start.

    `run_frame_ocr`'s probe sits ahead of the seek's gate and so sees the whole lead, and it refused
    here until it judged from its first instant, as `track_objects` judges from its range start.
    """
    source = _repeated_pts(tmp_path)

    read, read_lifecycle = await _read(tmp_path / "read", source, [AFTER_THE_REPEAT[0]])
    tracked, track_lifecycle = await _track(tmp_path / "track", source, AFTER_THE_REPEAT)

    assert read.status == "ok", read.error
    assert read.data is not None and read.data.instants[0].source_pts_ns == AFTER_THE_REPEAT[0]
    assert read_lifecycle == ["PLAYING", "NULL", "PLAYING", "NULL"]
    assert tracked.status == "ok", tracked.error
    assert tracked.data is not None and tracked.data.analysed_frame_count == 15
    assert track_lifecycle == ["PLAYING", "NULL"]


async def test_detect_video_events_refuses_the_repeated_timestamp(tmp_path: Path) -> None:
    profile = await _detector_profile()
    lifecycle: list[str] = []

    with pytest.raises(VideoEventAnalysisError) as refused:
        await GstVideoEventAnalyzer(lifecycle.append).analyze(_repeated_pts(tmp_path), profile, 0, SECOND, 60)

    assert (refused.value.code, str(refused.value)) == ("UNSUPPORTED_MEDIA", DISCONTINUITY)
    assert refused.value.pipeline_final_state == "NULL"
    assert lifecycle in _REFUSED_LIFECYCLES


async def test_detect_video_events_refuses_the_repeated_timestamp_reached_through_a_seek(
    tmp_path: Path,
) -> None:
    lifecycle: list[str] = []

    with pytest.raises(VideoEventAnalysisError) as refused:
        await GstVideoEventAnalyzer(lifecycle.append).analyze(
            _repeated_pts(tmp_path), await _detector_profile(), *ACROSS_THE_REPEAT_AFTER_A_SEEK, 60
        )

    assert (refused.value.code, str(refused.value)) == ("UNSUPPORTED_MEDIA", DISCONTINUITY)
    assert lifecycle in _REFUSED_LIFECYCLES


async def test_detect_video_events_analyses_every_frame_of_the_committed_clip() -> None:
    lifecycle: list[str] = []

    analysis = await GstVideoEventAnalyzer(lifecycle.append).analyze(FIXTURE, await _detector_profile(), 0, SECOND, 60)

    times = [frame.source_pts_ns for frame in analysis.frames]
    assert times == sorted(set(times))
    assert times[0] == FIRST_PTS_NS
    # The rate converter's own grid, whose step is truncated to 33333333 ns, so its 29th slot lands
    # at 0.99999999 s rather than on the source frame at 1 s: no slot lost, and one more than the 28
    # source frames `track_objects` reads over the same range.
    assert len(times) == round((SECOND - FIRST_PTS_NS) / FRAME_NS) + 1
    assert (analysis.bus_outcome, analysis.pipeline_final_state) == ("range-complete", "NULL")
    assert lifecycle == ["PLAYING", "NULL"]


@pytest.mark.parametrize("source_range", CLEAN_AFTER_A_SEEK)
async def test_detect_video_events_accepts_the_committed_clip_after_a_seek(source_range: tuple[int, int]) -> None:
    """Without the guard's reset at the seek's flush, measured: both ranges refused, the clip clean."""
    lifecycle: list[str] = []

    analysis = await GstVideoEventAnalyzer(lifecycle.append).analyze(
        FIXTURE, await _detector_profile(), *source_range, 60
    )

    assert len(analysis.frames) == 15
    assert (analysis.bus_outcome, analysis.pipeline_final_state) == ("range-complete", "NULL")
    assert lifecycle == ["PLAYING", "NULL"]


async def test_detect_video_events_judges_the_range_and_not_the_lead_before_its_seek(
    tmp_path: Path,
) -> None:
    lifecycle: list[str] = []

    analysis = await GstVideoEventAnalyzer(lifecycle.append).analyze(
        _repeated_pts(tmp_path), await _detector_profile(), *AFTER_THE_REPEAT, 60
    )

    assert len(analysis.frames) == 15
    assert (analysis.bus_outcome, analysis.pipeline_final_state) == ("range-complete", "NULL")
    assert lifecycle == ["PLAYING", "NULL"]
