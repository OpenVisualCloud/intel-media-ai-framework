# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest

from curation import config, limits
from curation import plan as plans
from curation.pipeline import (
    CurationPipeline,
    FatalJobError,
    JobCancelled,
    SourceRequest,
    UnitReport,
    caption_batches,
    frame_windows,
)
from curation.upstream import REFUSED, error_envelope
from search.contracts import IndexChunkResult
from tests.fakes import (
    MEDIA_TOOLS,
    SECOND,
    SOURCE_ID,
    SOURCE_SHA256,
    SOURCE_URI,
    FakeMedia,
    FakeSearch,
    MemoryJob,
    media_error,
)

MINUTE = 60 * SECOND


def _pipeline(media, search, job, plan: str | plans.Plan = "full"):
    return CurationPipeline(media, search, job, SourceRequest(SOURCE_URI, SOURCE_SHA256), plans.resolve(plan), 60)


async def _run(plan: str | plans.Plan = "full", media=None, search=None, job=None):
    media = media or FakeMedia()
    search = search or FakeSearch()
    job = job or MemoryJob()
    await _pipeline(media, search, job, plan).run()
    return media, search, job


async def test_full_plan_indexes_every_frame_and_segment():
    _, search, job = await _run("full")
    assert job.content == (SOURCE_ID, 60 * SECOND)
    assert job.totals == {"frames": 1, "speech": 2}
    assert job.total("indexed") == 60 + 2 * 2
    assert job.total("failed") == 0
    assert job.errors() == []
    kinds = sorted({chunk_id.split(":")[0] for chunk_id in search.moments})
    assert kinds == ["frame", "segment"]
    frame_moment = next(m for k, m in search.moments.items() if k.startswith("frame:"))
    assert "person" in frame_moment["fused_caption"]


NO_DETECTOR = MEDIA_TOOLS - {"detect_objects"}


@pytest.mark.parametrize(("plan", "indexed"), [("full", 60 + 2 * 2), ("frames-full", 60)])
async def test_without_detect_objects_the_frames_are_captioned_whole_and_the_job_says_so(plan, indexed):
    media, search, job = await _run(plan, media=FakeMedia(offered=NO_DETECTOR))
    assert media.calls_to("detect_objects") == []
    assert job.total("indexed") == indexed and job.total("failed") == 0
    assert job.errors() == []
    assert len(job.warnings()) == 1 and "object detection is unavailable" in job.warnings()[0]
    captioned = [image for call in media.calls_to("caption_image") for image in call["images"]]
    assert len(captioned) == 60, "one image per frame: no region crops"
    assert sum(chunk_id.startswith("frame:") for chunk_id in search.moments) == 60


async def test_when_the_tools_cannot_be_listed_the_plan_runs_as_given_and_search_refuses_every_frame():
    # Why the plan is fitted first: a failed detect_objects call makes search refuse each frame bundle.
    media, search, job = await _run("full", media=FakeMedia(offered=NO_DETECTOR, listing_fails=True))
    assert media.calls_to("detect_objects")
    assert job.warnings() == []
    assert job.total("indexed") == 2 * 2 and job.total("failed") == 60
    assert not any(chunk_id.startswith("frame:") for chunk_id in search.moments)


async def test_without_detect_objects_a_plan_with_nothing_else_to_run_fails_before_any_work():
    media = FakeMedia(offered=NO_DETECTOR)
    plan = plans.Plan(frames=plans.FramesPlan(), detect=plans.DetectPlan())
    with pytest.raises(FatalJobError) as raised:
        await _pipeline(media, FakeSearch(), MemoryJob(), plan).run()
    assert raised.value.code == "DETECTION_UNAVAILABLE"
    assert not media.calls


@pytest.mark.security
async def test_every_media_call_is_bounded_by_its_deadline_plus_the_configured_margin(monkeypatch):
    monkeypatch.setattr(config, "UPSTREAM_CALL_MARGIN_S", 7)
    deadlines = {
        "probe_video": limits.PROBE_TIMEOUT_S,
        "sample_frames": limits.SAMPLE_FRAMES_TIMEOUT_S,
        "detect_objects": limits.DETECT_OBJECTS_TIMEOUT_S,
        "caption_image": limits.CAPTION_IMAGE_MAX_DEADLINE_S,
        "extract_audio": limits.EXTRACT_AUDIO_TIMEOUT_S,
        "transcribe_audio": limits.TRANSCRIBE_AUDIO_MAX_DEADLINE_S,
    }
    media, _, _ = await _run("full")
    assert {tool for tool, _ in media.timeouts} == set(deadlines)
    for tool, timeout_s in media.timeouts:
        assert timeout_s == deadlines[tool] + 7, tool


async def test_the_hosted_model_calls_leave_the_deadline_to_media_processing():
    """A fixed deadline too short for the chosen model is refused before any work, so caption_image and
    transcribe_audio are sent none and media-processing sizes it from the model's measured speed."""
    media, _, _ = await _run("full")
    for tool in ("caption_image", "transcribe_audio"):
        calls = media.calls_to(tool)
        assert calls, tool
        assert all("execution" not in call for call in calls), tool


def _with_models(preset: str, **models) -> plans.Plan:
    return plans.with_models(plans.resolve(preset), **models)


async def test_the_chosen_captioning_and_speech_models_reach_every_call():
    plan = _with_models("full", vision_model="qwen3-vl-30b-a3b-instruct", speech_model="whisper-large-v3")
    media, search, job = await _run(plan)

    captions = media.calls_to("caption_image")
    transcriptions = media.calls_to("transcribe_audio")
    assert captions and transcriptions
    assert {call["options"]["model_profile"] for call in captions} == {"qwen3-vl-30b-a3b-instruct"}
    assert {call["options"]["model_profile"] for call in transcriptions} == {"whisper-large-v3"}
    assert job.total("failed") == 0
    assert job.total("indexed") == len(search.moments)


async def test_a_plan_naming_no_model_lets_media_processing_choose():
    media, _, _ = await _run("full")
    for tool in ("caption_image", "transcribe_audio"):
        assert all("model_profile" not in call["options"] for call in media.calls_to(tool)), tool


async def test_the_expected_embedding_model_is_sent_on_every_index_call():
    _, search, _ = await _run(_with_models("full", embedding_model="BAAI/bge-m3"))
    assert search.calls
    assert {call["model_id"] for call in search.calls} == {"BAAI/bge-m3"}


async def test_without_an_expected_embedding_model_the_tenant_s_is_used():
    _, search, _ = await _run("full")
    assert search.calls
    assert all("model_id" not in call for call in search.calls)


def _refusal(message: str) -> dict:
    return error_envelope(REFUSED, message, retryable=False)


async def test_an_embedding_model_mismatch_stops_the_job_at_the_first_refusal():
    mismatch = (
        f"{limits.EMBEDDING_MODEL_MISMATCH}: model_id 'BAAI/bge-m3' is not tenant 'local''s embedding model "
        "('BAAI/bge-large-en-v1.5'); nothing was indexed"
    )
    media = FakeMedia(duration_ns=15 * MINUTE, has_audio=False)
    search = FakeSearch(scripted=[_refusal(mismatch)])
    job = MemoryJob()

    with pytest.raises(FatalJobError) as raised:
        await _pipeline(media, search, job, _with_models("frames-captioned", embedding_model="BAAI/bge-m3")).run()

    assert raised.value.code == "EMBEDDING_MODEL_MISMATCH"
    assert raised.value.message == mismatch
    assert len(search.calls) == 1
    assert len(media.calls_to("sample_frames")) == 1
    assert not search.moments


async def test_any_other_refused_index_call_fails_only_its_own_moments():
    media = FakeMedia(duration_ns=15 * MINUTE, has_audio=False)
    search = FakeSearch(scripted=[_refusal("index_chunk refused the call")])
    _, _, job = await _run(_with_models("frames-captioned", embedding_model="BAAI/bge-m3"), media=media, search=search)

    assert job.total("failed") == 30
    assert job.total("indexed") == 900 - 30
    assert any(error["code"] == REFUSED for error in job.errors())


@pytest.mark.security
async def test_every_index_call_carries_the_job_tenant_and_classification():
    _, search, _ = await _run("full", job=MemoryJob(tenant="acme", classification="confidential"))
    assert search.calls
    for call in search.calls:
        assert call["tenant"] == "acme"
        assert call["classification"] == "confidential"
        assert call["job_id"] == "cur_test"
        assert len(call["bundles"]) <= limits.MAX_BUNDLES_PER_CALL


async def test_a_fifteen_minute_video_is_sampled_in_windows_without_repeating_a_frame():
    media, search, job = await _run("frames-captioned", media=FakeMedia(duration_ns=15 * MINUTE, has_audio=False))
    samples = media.calls_to("sample_frames")
    assert len(samples) == 8
    assert all(s["options"]["max_frames"] == limits.MAX_SAMPLED_FRAMES for s in samples)
    assert len(search.moments) == 900
    assert job.total("indexed") == 900
    for call in media.calls_to("caption_image"):
        assert len(call["images"]) <= plans.DEFAULT_CAPTION_IMAGES_PER_CALL


@pytest.mark.security
async def test_detect_calls_respect_the_upstream_batch_limit():
    media, _, _ = await _run("frames-full", media=FakeMedia(duration_ns=100 * SECOND))
    sizes = [len(call["images"]) for call in media.calls_to("detect_objects")]
    assert sizes == [32, 32, 32, 4]


async def test_a_frame_and_its_regions_always_share_one_caption_call():
    media = FakeMedia(duration_ns=20 * SECOND, detections_per_frame=lambda pts: 40)
    await _run("frames-full", media=media)
    calls = media.calls_to("caption_image")
    seen: set[str] = set()
    for call in calls:
        assert len(call["images"]) <= plans.DEFAULT_CAPTION_IMAGES_PER_CALL
        uris = {image["artifact_uri"] for image in call["images"]}
        assert not uris & seen
        seen |= uris
        for uri in uris:
            regions = [i for i in call["images"] if i["artifact_uri"] == uri and "region" in i]
            assert len(regions) == plans.DEFAULT_MAX_REGIONS_PER_FRAME
    assert len(seen) == 20


async def test_regions_are_the_most_confident_detections():
    media = FakeMedia(duration_ns=1 * SECOND, detections_per_frame=lambda pts: 12)
    plan = plans.Plan.model_validate(
        {
            "frames": {},
            "detect": {},
            "caption": {"regions": True, "max_regions_per_frame": 3},
        }
    )
    await _run(plan, media=media)
    (call,) = media.calls_to("caption_image")
    assert len(call["images"]) == 4


async def test_a_failed_caption_batch_reaches_search_as_upstream_failed():
    media = FakeMedia(
        duration_ns=20 * SECOND,
        scripted={"caption_image": [media_error("caption_image", "VLM_UNAVAILABLE", False)]},
    )
    _, _, job = await _run("frames-captioned", media=media)
    reasons = {e["code"] for e in job.errors()}
    assert {"VLM_UNAVAILABLE", "upstream_failed"} <= reasons
    first_call = min(20, plans.DEFAULT_CAPTION_IMAGES_PER_CALL)
    assert job.total("failed") == first_call
    assert job.total("indexed") == 20 - first_call


async def test_a_partly_failed_caption_fails_only_that_frame():
    media = FakeMedia(
        duration_ns=5 * SECOND,
        caption_text=lambda artifact_id: None if artifact_id.endswith("2000000000") else "A scene.",
    )
    _, _, job = await _run("frames-captioned", media=media)
    assert job.total("indexed") == 4
    assert job.total("failed") == 1
    assert [e["code"] for e in job.errors()] == ["upstream_failed"]
    assert any("partial" in w for w in job.warnings())


class _ModelChangedSearch(FakeSearch):
    """index_chunk as search reports it when the tenant's embedding model changed while the call ran:
    every bundle fused and embedded, and the first one failed with that reason by search's own result
    model."""

    async def call(self, tool: str, arguments: dict, timeout_s: float) -> dict:
        report = await super().call(tool, arguments, timeout_s)
        first = report["results"][0]
        report["results"][0] = {
            "status": "failed",
            "chunk_id": first["chunk_id"],
            "reason_code": "embedding_model_changed",
            "reason": "the tenant's embedding model changed during the call; send it again",
        }
        report["indexed"] -= 1
        report["failed"] += 1
        return IndexChunkResult.model_validate(report).model_dump()


async def test_a_moment_the_embedding_model_changed_under_is_reported_with_searchs_code():
    _, _, job = await _run("frames-captioned", media=FakeMedia(duration_ns=5 * SECOND), search=_ModelChangedSearch())
    assert job.total("failed") == 1
    assert job.total("indexed") == 4
    assert [(e["code"], e["stage"]) for e in job.errors()] == [("embedding_model_changed", "index_chunk")]


async def test_a_retryable_failure_is_retried_under_a_new_key():
    media = FakeMedia(
        duration_ns=5 * SECOND,
        scripted={"detect_objects": [media_error("detect_objects", "CAPACITY_EXCEEDED", True)]},
    )
    _, _, job = await _run("frames-full", media=media)
    keys = [call["idempotency_key"] for call in media.calls_to("detect_objects")]
    assert len(keys) == 2 and keys[0] != keys[1]
    assert keys[0].endswith(":a0") and keys[1].endswith(":a1")
    assert job.errors() == []


async def test_a_permanent_failure_is_not_retried():
    media = FakeMedia(
        duration_ns=5 * SECOND,
        scripted={"detect_objects": [media_error("detect_objects", "ANALYSIS_PROFILE_UNSUPPORTED", False)]},
    )
    _, _, job = await _run("frames-full", media=media)
    assert len(media.calls_to("detect_objects")) == 1
    assert "ANALYSIS_PROFILE_UNSUPPORTED" in {e["code"] for e in job.errors()}
    assert job.total("failed") == 5


async def test_a_failed_window_is_recorded_and_the_next_one_still_runs():
    media = FakeMedia(
        duration_ns=200 * SECOND,
        has_audio=False,
        scripted={"sample_frames": [media_error("sample_frames", "UNSUPPORTED_MEDIA", False)]},
    )
    _, _, job = await _run("frames-captioned", media=media)
    assert job.done == {"frames:0000", "frames:0001"}
    assert [e["unit"] for e in job.errors()] == ["frames:0000"]
    assert job.total("indexed") == 200 - 128


def _sample_ranges(media):
    return [
        (c["options"]["source_range"]["start_ns"], c["options"]["source_range"]["end_ns"])
        for c in media.calls_to("sample_frames")
    ]


async def test_a_container_a_little_longer_than_its_video_loses_only_the_missing_frame():
    media = FakeMedia(duration_ns=2_021_333_333, last_frame_pts_ns=1_966_000_000, has_audio=False)
    _, search, job = await _run("frames-captioned", media=media)
    assert _sample_ranges(media) == [(0, 2_021_333_333), (0, 2 * SECOND)]
    keys = [c["idempotency_key"] for c in media.calls_to("sample_frames")]
    assert len(set(keys)) == 2
    assert job.total("indexed") == 2
    assert len(search.moments) == 2
    assert job.errors() == []
    assert any("2 of 3 frames were sampled" in w for w in job.warnings())


async def test_a_container_much_longer_than_its_video_finds_the_frames_that_exist():
    media = FakeMedia(duration_ns=10_500_000_000, last_frame_pts_ns=6_900_000_000, has_audio=False)
    _, search, job = await _run("frames-captioned", media=media)
    assert job.total("indexed") == 7
    assert len(search.moments) == 7
    assert job.errors() == []
    assert len(media.calls_to("sample_frames")) <= 1 + 4
    assert any("7 of 11 frames were sampled" in w for w in job.warnings())


async def test_a_last_window_with_no_frame_at_all_is_empty_not_failed():
    media = FakeMedia(duration_ns=128 * SECOND + SECOND // 2, last_frame_pts_ns=127_900_000_000, has_audio=False)
    _, _, job = await _run("frames-captioned", media=media)
    assert job.done == {"frames:0000", "frames:0001"}
    assert job.total("indexed") == 128
    assert job.errors() == []
    assert any("no frame at or after 128000000000 ns" in w for w in job.warnings())
    assert len(media.calls_to("sample_frames")) == 2


async def test_windows_past_the_end_of_the_video_are_skipped_without_calls():
    media = FakeMedia(duration_ns=400 * SECOND, last_frame_pts_ns=130_500_000_000, has_audio=False)
    _, _, job = await _run("frames-captioned", media=media)
    assert job.done == {"frames:0000", "frames:0001", "frames:0002", "frames:0003"}
    assert job.total("indexed") == 131
    assert job.errors() == []
    assert all(start < 256 * SECOND for start, _ in _sample_ranges(media))
    assert sum("skipped" in w for w in job.warnings()) == 2


async def test_a_source_whose_video_has_no_reachable_frame_indexes_nothing_and_reports_no_error():
    media = FakeMedia(duration_ns=2_021_333_333, last_frame_pts_ns=-1, has_audio=False)
    _, _, job = await _run("frames-captioned", media=media)
    assert job.total("indexed") == 0
    assert job.errors() == []
    assert any("no frame at or after 0 ns" in w for w in job.warnings())


async def test_a_failure_other_than_a_missing_frame_while_searching_the_end_is_recorded():
    media = FakeMedia(
        duration_ns=10_500_000_000,
        last_frame_pts_ns=6_900_000_000,
        has_audio=False,
        scripted={"sample_frames": [None, media_error("sample_frames", "UNSUPPORTED_MEDIA", False)]},
    )
    _, _, job = await _run("frames-captioned", media=media)
    assert [(e["stage"], e["code"]) for e in job.errors()] == [("sample_frames", "UNSUPPORTED_MEDIA")]
    assert job.total("indexed") == 0


async def test_a_keyframe_window_with_no_access_point_is_empty_and_the_next_window_still_runs():
    plan = plans.Plan.model_validate({"frames": {"mode": "keyframe", "keyframe_window_ns": 50 * SECOND}, "caption": {}})
    media = FakeMedia(
        duration_ns=100 * SECOND,
        has_audio=False,
        scripted={"sample_frames": [media_error("sample_frames", "FRAME_NOT_FOUND", False)]},
    )
    _, _, job = await _run(plan, media=media)
    assert job.done == {"frames:0000", "frames:0001"}
    assert len(media.calls_to("sample_frames")) == 2
    assert job.errors() == []
    assert any("no codec access point" in w for w in job.warnings())


async def test_a_resumed_job_does_not_repeat_a_search_for_the_end_it_already_finished():
    media = FakeMedia(duration_ns=2_021_333_333, last_frame_pts_ns=1_966_000_000, has_audio=False)
    job = MemoryJob()
    await _run("frames-captioned", media=media, job=job)
    first = [c["idempotency_key"] for c in media.calls_to("sample_frames")]
    media.calls.clear()
    await _run("frames-captioned", media=media, job=job)
    assert media.calls_to("sample_frames") == []
    assert len(first) == len(set(first))


async def test_frames_with_no_text_are_skipped_not_failed():
    media = FakeMedia(duration_ns=3 * SECOND, detections_per_frame=lambda pts: 0)
    plan = plans.Plan.model_validate({"frames": {}, "detect": {}})
    _, _, job = await _run(plan, media=media)
    assert job.total("skipped") == 3
    assert job.total("failed") == 0


async def test_a_resumed_job_skips_completed_units_and_reuses_its_keys():
    first, _, _ = await _run("frames-captioned", media=FakeMedia(duration_ns=200 * SECOND))
    resumed_job = MemoryJob(done={"frames:0000"})
    second, _, _ = await _run("frames-captioned", media=FakeMedia(duration_ns=200 * SECOND), job=resumed_job)
    first_keys = {c["idempotency_key"] for c in first.calls_to("sample_frames")}
    second_keys = {c["idempotency_key"] for c in second.calls_to("sample_frames")}
    assert len(second_keys) == 1 and second_keys < first_keys


async def test_cancellation_stops_before_the_next_unit():
    job = MemoryJob(cancel_after_units=1)
    with pytest.raises(JobCancelled):
        await _run("frames-captioned", media=FakeMedia(duration_ns=300 * SECOND), job=job)
    assert job.done == {"frames:0000"}


async def test_speech_is_extracted_once_and_each_piece_transcribed():
    media = FakeMedia(duration_ns=95 * SECOND)
    _, search, job = await _run("transcript", media=media)
    (extract,) = media.calls_to("extract_audio")
    assert extract["options"]["piece_duration_ns"] == plans.DEFAULT_PIECE_DURATION_NS
    assert extract["options"]["overlap_ns"] == 0
    assert len(media.calls_to("transcribe_audio")) == 4
    assert job.totals == {"speech": 4}
    assert job.total("indexed") == 8
    assert all(k.startswith("segment:") for k in search.moments)


async def test_a_language_hint_reaches_transcription():
    plan = plans.Plan.model_validate({"transcript": {"language": "en"}})
    media, _, _ = await _run(plan)
    assert all(c["options"]["language"] == "en" for c in media.calls_to("transcribe_audio"))


async def test_a_source_without_audio_records_a_warning_instead_of_speech():
    _, _, job = await _run("full", media=FakeMedia(duration_ns=10 * SECOND, has_audio=False))
    assert job.totals["speech"] == 0
    assert any("no audio" in w for w in job.warnings())
    assert job.total("indexed") == 10


async def test_a_failed_extraction_records_an_error_and_ends_the_speech_stage():
    media = FakeMedia(scripted={"extract_audio": [media_error("extract_audio", "UNSUPPORTED_MEDIA", False)]})
    _, _, job = await _run("transcript", media=media)
    assert job.totals == {"speech": 0}
    assert [(e["unit"], e["code"]) for e in job.errors()] == [("speech", "UNSUPPORTED_MEDIA")]
    assert media.calls_to("transcribe_audio") == []


@pytest.mark.parametrize(
    ("audio_reaches_ns", "warned"),
    [
        pytest.param(95 * SECOND, False, id="whole-range"),
        # An AAC track ordinarily ends a frame or so before the container's declared duration.
        pytest.param(95 * SECOND - 21_333_333, False, id="ordinary-short-audio-tail"),
        pytest.param(60 * SECOND, True, id="two-of-four-pieces"),
        pytest.param(30 * SECOND, True, id="first-piece-only"),
    ],
)
async def test_speech_extracted_well_short_of_the_range_is_reported_not_silently_indexed(audio_reaches_ns, warned):
    """media-processing can answer `ok` with less audio than was asked for, and say so only in its ranges.

    That is how most of a benchmark's speech went missing behind a job that `succeeded` with empty
    errors and warnings: `extract_audio` stopped after the first 30 s piece of each clip, and this
    pipeline transcribed what came back without comparing `actual_source_range` with
    `requested_source_range`. Whatever made the pieces stop, the job has to say that the speech index
    covers less than the source. It still indexes the pieces it did get. A tail a few milliseconds
    short is ordinary media and must not warn on every job.
    """
    media = FakeMedia(duration_ns=95 * SECOND, audio_reaches_ns=audio_reaches_ns)
    _, _, job = await _run("transcript", media=media)

    assert job.totals["speech"] == len(media.calls_to("transcribe_audio")) > 0
    assert job.errors() == []
    assert bool(job.warnings()) is warned, job.warnings()


async def test_a_failed_transcription_fails_only_its_piece():
    media = FakeMedia(
        duration_ns=60 * SECOND,
        scripted={"transcribe_audio": [media_error("transcribe_audio", "ASR_FAILED", False)]},
    )
    _, _, job = await _run("transcript", media=media)
    assert job.done == {"speech:0000", "speech:0001"}
    assert [e["unit"] for e in job.errors()] == ["speech:0000"]
    assert job.total("indexed") == 2


@pytest.mark.security
@pytest.mark.parametrize(
    ("media", "plan", "code"),
    [
        (FakeMedia(duration_ns=None), "transcript", "DURATION_UNKNOWN"),
        (FakeMedia(duration_ns=16 * MINUTE), "transcript", "SOURCE_LIMIT_EXCEEDED"),
        (FakeMedia(seekable=False), "transcript", "SOURCE_NOT_SEEKABLE"),
        (FakeMedia(has_video=False), "frames-captioned", "NO_VIDEO_STREAM"),
        (
            FakeMedia(duration_ns=5 * SECOND),
            plans.Plan.model_validate({"range": {"end_ns": 6 * SECOND}, "transcript": {}}),
            "RANGE_PAST_DURATION",
        ),
        (
            FakeMedia(duration_ns=5 * SECOND),
            plans.Plan.model_validate({"range": {"start_ns": 5 * SECOND}, "transcript": {}}),
            "EMPTY_RANGE",
        ),
        (
            FakeMedia(scripted={"probe_video": [media_error("probe_video", "SOURCE_UNAVAILABLE", False)]}),
            "transcript",
            "SOURCE_UNAVAILABLE",
        ),
    ],
)
async def test_a_source_that_cannot_be_curated_fails_the_job(media, plan, code):
    with pytest.raises(FatalJobError) as raised:
        await _run(plan, media=media)
    assert raised.value.code == code
    assert media.calls_to("sample_frames") == []


async def test_an_unknown_duration_is_accepted_with_an_explicit_range():
    plan = plans.Plan.model_validate({"range": {"end_ns": 30 * SECOND}, "transcript": {}})
    _, _, job = await _run(plan, media=FakeMedia(duration_ns=None))
    assert job.content == (SOURCE_ID, None)
    assert job.total("indexed") == 2


async def test_an_index_call_that_fails_counts_its_bundles_failed():
    search = FakeSearch(
        scripted=[
            {"status": "error", "data": None, "error": {"code": "CALL_REFUSED", "message": "no", "retryable": False}}
        ]
    )
    _, _, job = await _run("frames-captioned", media=FakeMedia(duration_ns=40 * SECOND), search=search)
    assert job.total("failed") == 30
    assert job.total("indexed") == 10
    assert "CALL_REFUSED" in {e["code"] for e in job.errors()}


async def test_an_unreachable_search_is_retried():
    unreachable = {
        "status": "error",
        "data": None,
        "error": {"code": "UPSTREAM_UNREACHABLE", "message": "down", "retryable": True},
    }
    search = FakeSearch(scripted=[unreachable])
    _, search, job = await _run("frames-captioned", media=FakeMedia(duration_ns=3 * SECOND), search=search)
    assert len(search.calls) == 2
    assert job.total("indexed") == 3


@pytest.mark.security
async def test_an_oversized_bundle_fails_locally_and_is_not_sent():
    search = FakeSearch()
    pipeline = _pipeline(FakeMedia(), search, MemoryJob())
    report = UnitReport()
    await pipeline._index("frames:0000", [{"frame": "x" * (limits.MAX_BUNDLE_BYTES + 1)}], report)
    assert report.failed == 1
    assert report.errors[0]["code"] == "bundle_too_large"
    assert not search.calls


@pytest.mark.security
async def test_idempotency_keys_are_unique_per_call_and_within_the_upstream_limit():
    media, _, _ = await _run("full")
    keys = [args["idempotency_key"] for tool, args in media.calls if "idempotency_key" in args]
    assert len(keys) == len(set(keys))
    assert max(len(k) for k in keys) <= limits.MAX_IDEMPOTENCY_KEY_LENGTH


def test_interval_windows_hold_one_calls_frames_and_tile_the_range():
    plan = plans.resolve("frames-captioned")
    windows = frame_windows(0, 300 * SECOND, plan)
    assert windows == [(0, 128 * SECOND), (128 * SECOND, 256 * SECOND), (256 * SECOND, 300 * SECOND)]


def test_keyframe_windows_use_the_plan_window():
    plan = plans.Plan.model_validate({"frames": {"mode": "keyframe", "keyframe_window_ns": 50 * SECOND}, "caption": {}})
    assert frame_windows(10 * SECOND, 120 * SECOND, plan) == [
        (10 * SECOND, 60 * SECOND),
        (60 * SECOND, 110 * SECOND),
        (110 * SECOND, 120 * SECOND),
    ]


async def test_keyframe_truncation_is_reported_as_a_warning():
    plan = plans.Plan.model_validate(
        {"frames": {"mode": "keyframe", "keyframe_window_ns": 300 * SECOND}, "caption": {}}
    )
    _, _, job = await _run(plan, media=FakeMedia(duration_ns=300 * SECOND, has_audio=False))
    assert any("only the first 128 frames" in w for w in job.warnings())


def test_caption_batches_never_split_a_frame():
    entries = [({"id": f"f{n}"}, [{}] * size) for n, size in enumerate([5, 5, 5, 9, 1])]
    batches = caption_batches(entries, 10)
    assert [[frame["id"] for frame, _ in batch] for batch in batches] == [["f0", "f1"], ["f2"], ["f3", "f4"]]


def test_a_report_tallies_its_errors_by_stage_and_code():
    report = UnitReport()
    report.error("frames:0000", "index_chunk", "upstream_failed", "a")
    report.error("frames:0000", "index_chunk", "upstream_failed", "b")
    report.error("frames:0000", "caption_image", "EXTERNAL_UNAVAILABLE", "c")
    assert report.kinds() == {"index_chunk:upstream_failed": 2, "caption_image:EXTERNAL_UNAVAILABLE": 1}
    assert not UnitReport().kinds()
