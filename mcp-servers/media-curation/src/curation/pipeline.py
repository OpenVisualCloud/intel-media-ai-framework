# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""One curation job: derive a video's frames and speech through media-processing and index them
through search, without any result passing through the calling model.

The work is split into units, one per frame window and one per audio piece. A unit derives, builds
its bundles and indexes them, then is recorded complete with its counts in one write, so a job
resumed after a restart skips finished units and counts nothing twice. Idempotency keys derive from
the job and the unit, so a resumed unit replays what upstream still remembers instead of redoing it.
The audio pieces are worked beside the frame windows, so the speech is searchable long before the
captioning ends.
"""

import asyncio
import logging
from collections.abc import Coroutine
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, Protocol

from . import bundles, calllog, config, limits
from .plan import Plan, without_unavailable_steps
from .upstream import REFUSED, MediaCaller, ToolCaller, call_media, call_once, describe, failed, media_timeout

logger = logging.getLogger(__name__)


class FatalJobError(Exception):
    """The job cannot proceed at all, for example because the source cannot be probed."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class JobCancelled(Exception):
    pass


@dataclass
class UnitReport:
    indexed: int = 0
    skipped: int = 0
    failed: int = 0
    errors: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def error(self, unit: str, stage: str, code: str, message: str, chunk_id: str | None = None):
        entry = {"unit": unit, "stage": stage, "code": code, "message": message[:500]}
        if chunk_id:
            entry["chunk_id"] = chunk_id
        self.errors.append(entry)

    def kinds(self) -> dict[str, int]:
        tally: dict[str, int] = {}
        for entry in self.errors:
            kind = f"{entry['stage']}:{entry['code']}"
            tally[kind] = tally.get(kind, 0) + 1
        return tally

    def upstream_error(self, unit: str, stage: str, payload: dict) -> None:
        code, message = describe(payload)
        self.error(unit, stage, code, message)


async def run_together(*work: Coroutine[Any, Any, None]) -> None:
    """Run the coroutines side by side until every one has returned.

    A cancel request is not a failure: each side sees it before its own next unit, so a unit in
    flight on another side still finishes and is recorded, as when units run one at a time, and
    JobCancelled is raised once every side has stopped. Any other exception stops the other sides
    at once, and is raised as itself once they are cancelled and awaited, so nothing calls upstream
    after a job has failed or lost its lease. When sides fail together, the first side passed wins
    and every other failure is logged. A cancel of the caller is passed on to every side.
    """
    tasks = [asyncio.ensure_future(item) for item in work]
    raised: BaseException | None = None
    try:
        pending = set(tasks)
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_EXCEPTION)
            for task in tasks:
                if task in done and not task.cancelled():
                    error = task.exception()
                    if error is not None and not isinstance(error, JobCancelled):
                        raised = error
                        raise error
    finally:
        for task in tasks:
            task.cancel()
        for outcome in await asyncio.gather(*tasks, return_exceptions=True):
            if isinstance(outcome, Exception) and outcome is not raised and not isinstance(outcome, JobCancelled):
                logger.warning("a side running beside another also failed: %r", outcome)
    if any(isinstance(task.exception(), JobCancelled) for task in tasks):
        raise JobCancelled()


class JobContext(Protocol):
    job_id: str
    tenant: str
    classification: str

    def is_done(self, unit: str) -> bool: ...
    async def cancelled(self) -> bool: ...
    async def describe_source(self, content_id: str, duration_ns: int | None) -> None: ...
    async def set_total(self, stage: str, total: int) -> None: ...
    async def finish_unit(self, unit: str, report: UnitReport) -> None: ...
    async def note(self, report: UnitReport) -> None: ...


@dataclass(frozen=True)
class SourceRequest:
    uri: str
    sha256: str

    def ref(self) -> dict:
        return {"uri": self.uri, "expected_sha256": self.sha256}


def _required[T](value: T | None, name: str) -> T:
    """A plan field the validated plan guarantees for the step in hand."""
    if value is None:
        raise FatalJobError("INTERNAL", f"{name} is not set on a plan that needs it")
    return value


def frame_windows(start_ns: int, end_ns: int, plan: Plan) -> list[tuple[int, int]]:
    """Consecutive windows tiling [start_ns, end_ns). In interval mode a window is a whole number of
    intervals holding at most one call's frames, so the windows' targets fall on one grid and no
    frame is sampled twice."""
    frames = _required(plan.frames, "frames")
    if frames.mode == "interval":
        width = _required(frames.interval_ns, "frames.interval_ns") * limits.MAX_SAMPLED_FRAMES
    else:
        width = _required(frames.keyframe_window_ns, "frames.keyframe_window_ns")
    windows = []
    cursor = start_ns
    while cursor < end_ns:
        windows.append((cursor, min(cursor + width, end_ns)))
        cursor += width
    return windows


def image_ref(frame: dict) -> dict:
    return {"artifact_uri": frame["artifact"]["uri"], "expected_sha256": frame["artifact"]["sha256"]}


def top_regions(detections: dict | None, frame: dict, limit: int) -> list[dict]:
    if detections is None or detections.get("data") is None:
        return []
    own = bundles.cut_detections(detections, frame["artifact"]["uri"])["data"]["images"]
    boxes = [d for image in own for d in image["detections"]]
    boxes.sort(key=lambda d: d["confidence"], reverse=True)
    return boxes[:limit]


CaptionEntry = tuple[dict, list[dict]]


def caption_batches(entries: list[CaptionEntry], capacity: int) -> list[list[CaptionEntry]]:
    """Pack frames into caption calls without splitting one frame's entries across two calls,
    because a frame bundle carries exactly one caption result."""
    batches: list[list[CaptionEntry]] = []
    current: list[CaptionEntry] = []
    used = 0
    for frame, images in entries:
        if current and used + len(images) > capacity:
            batches.append(current)
            current, used = [], 0
        current.append((frame, images))
        used += len(images)
    if current:
        batches.append(current)
    return batches


class CurationPipeline:
    # One job's collaborators.
    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        media: MediaCaller,
        search: ToolCaller,
        job: JobContext,
        source: SourceRequest,
        plan: Plan,
        index_timeout_s: float,
    ):
        self._media = media
        self._search = search
        self._job = job
        self._source = source
        self._plan = plan
        self._index_timeout_s = index_timeout_s
        self._bundle_source: dict = {}
        self._frames_end_ns: int | None = None

    def _key(self, unit: str, stage: str) -> str:
        return f"cur:{self._job.job_id}:{unit}:{stage}"

    def _scope(self, unit: str | None = None, stage: str | None = None) -> AbstractContextManager[None]:
        return calllog.scope(self._job.job_id, unit, stage)

    async def run(self) -> None:
        with self._scope():
            await self._run()

    async def _run(self) -> None:
        """Probe, extract the audio, then work the speech pieces beside the frame windows, each
        side one unit at a time.

        media-processing refuses a call that finds its gate full. extract_audio, sample_frames and
        detect_objects share one gate, while caption_image and transcribe_audio each have their
        own. So the audio is extracted first, and then no two calls of the job meet at a gate."""
        await self._fit_plan_to_media()
        probe = await self._probe()
        start_ns, end_ns = self._resolve_range(probe)
        pieces = await self._extract(probe, start_ns, end_ns) if self._plan.transcript is not None else []
        await run_together(self._frames(start_ns, end_ns), self._speech(pieces))

    async def _fit_plan_to_media(self) -> None:
        """Drop the steps media-processing cannot run, with a warning, before any work.

        Without an object detection model media-processing offers no detect_objects, and every detect
        call would fail, and search would then refuse every frame bundle carrying the failure: the
        frames are captioned whole instead. A job resumed after a restart asks again."""
        if self._plan.detect is None:
            return
        offered = await self._media.tool_names(config.TOOL_LIST_TIMEOUT_S)
        try:
            plan, warnings = without_unavailable_steps(self._plan, offered)
        except ValueError as exc:
            raise FatalJobError("DETECTION_UNAVAILABLE", str(exc)) from exc
        if warnings:
            logger.warning("job %s: %s", self._job.job_id, "; ".join(warnings))
            self._plan = plan
            await self._job.note(UnitReport(warnings=warnings))

    async def _frames(self, start_ns: int, end_ns: int) -> None:
        if self._plan.frames is None:
            return
        windows = frame_windows(start_ns, end_ns, self._plan)
        await self._job.set_total("frames", len(windows))
        for index, (window_start, window_end) in enumerate(windows):
            unit = f"frames:{index:04d}"
            if self._job.is_done(unit):
                continue
            await self._check_cancel()
            with self._scope(unit):
                report = await self._frames_window(unit, window_start, window_end)
            await self._job.finish_unit(unit, report)

    async def _check_cancel(self) -> None:
        if await self._job.cancelled():
            raise JobCancelled()

    async def _probe(self) -> dict:
        with self._scope(stage="probe"):
            payload = await call_once(
                self._media,
                "probe_video",
                {"source": self._source.ref(), "execution": {"timeout_seconds": limits.PROBE_TIMEOUT_S}},
                media_timeout(limits.PROBE_TIMEOUT_S),
            )
        if failed(payload):
            code, message = describe(payload)
            raise FatalJobError(code, f"probe_video failed: {message}")
        data = payload["data"]
        if not data["seekable"]:
            raise FatalJobError("SOURCE_NOT_SEEKABLE", "the source does not support seeking")
        if self._plan.frames is not None and not data["video_streams"]:
            raise FatalJobError("NO_VIDEO_STREAM", "the plan samples frames but the source has no video")
        duration = data["duration_ns"]
        if duration is not None and duration > limits.MAX_SOURCE_DURATION_NS:
            raise FatalJobError(
                "SOURCE_LIMIT_EXCEEDED",
                f"the source runs {duration} ns, over media-processing's {limits.MAX_SOURCE_DURATION_NS} ns limit",
            )
        self._bundle_source = bundles.bundle_source(payload["source"], duration)
        await self._job.describe_source(payload["source"]["source_id"], duration)
        return payload

    def _resolve_range(self, probe: dict) -> tuple[int, int]:
        duration = probe["data"]["duration_ns"]
        start_ns = self._plan.range.start_ns
        end_ns = self._plan.range.end_ns
        if end_ns is None:
            if duration is None:
                raise FatalJobError(
                    "DURATION_UNKNOWN",
                    "the container declares no duration; give the plan a range.end_ns",
                )
            end_ns = duration
        if duration is not None and end_ns > duration:
            raise FatalJobError("RANGE_PAST_DURATION", f"range.end_ns {end_ns} is past the source's {duration} ns")
        if start_ns >= end_ns:
            raise FatalJobError("EMPTY_RANGE", f"range.start_ns {start_ns} is not before {end_ns}")
        return start_ns, end_ns

    async def _sample(self, unit: str, stage: str, start_ns: int, end_ns: int) -> dict:
        frames_plan = _required(self._plan.frames, "frames")
        options: dict[str, Any] = {
            "source_range": {"time_domain": "source", "start_ns": start_ns, "end_ns": end_ns},
            "mode": frames_plan.mode,
            "max_frames": limits.MAX_SAMPLED_FRAMES,
            "stream_index": 0,
        }
        if frames_plan.interval_ns is not None:
            options["interval_ns"] = frames_plan.interval_ns
        return await call_media(
            self._media,
            "sample_frames",
            self._key(unit, stage),
            {
                "source": self._source.ref(),
                "options": options,
                "execution": {
                    "quality_profile": "balanced",
                    "timeout_seconds": limits.SAMPLE_FRAMES_TIMEOUT_S,
                },
            },
            limits.SAMPLE_FRAMES_TIMEOUT_S,
        )

    async def _sample_window(
        self, unit: str, start_ns: int, end_ns: int, report: UnitReport
    ) -> tuple[dict, int] | None:
        """The window's sample and the end it covers, or None when it holds no frames, with the
        reason already on the report. Upstream fails a whole call for a frame it cannot supply, and
        the two modes mean different things by it: a keyframe window with no access point is simply
        empty, while an interval target with no frame means the video ended before it."""
        with self._scope(stage="sample"):
            sample = await self._sample(unit, "sample", start_ns, end_ns)
        if not failed(sample):
            return sample, end_ns
        if describe(sample)[0] != "FRAME_NOT_FOUND":
            report.upstream_error(unit, "sample_frames", sample)
            return None
        if _required(self._plan.frames, "frames").mode == "keyframe":
            report.warnings.append(f"{unit}: no codec access point in [{start_ns}, {end_ns}) ns, so it holds no frames")
            return None
        with self._scope(stage="sample"):
            return await self._sample_reachable(unit, start_ns, end_ns, report)

    async def _sample_reachable(
        self, unit: str, start_ns: int, end_ns: int, report: UnitReport
    ) -> tuple[dict, int] | None:
        """Sample an interval window whose last targets lie past the video's last frame, which
        happens when the container declares more time than its video track holds, for example
        because the audio runs longer. If the first k targets can be sampled, any fewer can, so the
        largest such k is found by bisection, starting with the common case of one missing target."""
        interval_ns = _required(_required(self._plan.frames, "frames").interval_ns, "frames.interval_ns")
        targets = -(-(end_ns - start_ns) // interval_ns)
        reachable, unreachable, best = 0, targets, None
        probe = targets - 1
        while unreachable - reachable > 1:
            sample = await self._sample(unit, f"sample-{probe}", start_ns, start_ns + probe * interval_ns)
            if not failed(sample):
                reachable, best = probe, sample
            elif describe(sample)[0] == "FRAME_NOT_FOUND":
                unreachable = probe
            else:
                report.upstream_error(unit, "sample_frames", sample)
                return None
            probe = (reachable + unreachable) // 2
        video_ends_ns = start_ns + reachable * interval_ns
        self._frames_end_ns = video_ends_ns
        if best is None:
            report.warnings.append(
                f"{unit}: the video has no frame at or after {video_ends_ns} ns, "
                f"before the {end_ns} ns the container declares"
            )
            return None
        report.warnings.append(
            f"{unit}: the video has no frame at {video_ends_ns} ns, before the {end_ns} ns the "
            f"container declares, so {reachable} of {targets} frames were sampled"
        )
        return best, video_ends_ns

    async def _frames_window(self, unit: str, start_ns: int, end_ns: int) -> UnitReport:
        report = UnitReport()
        if self._frames_end_ns is not None and start_ns >= self._frames_end_ns:
            report.warnings.append(
                f"{unit}: skipped, because the video has no frame at or after {self._frames_end_ns} ns"
            )
            return report
        outcome = await self._sample_window(unit, start_ns, end_ns, report)
        if outcome is None:
            return report
        sample, end_ns = outcome
        frames = sample["data"]["frames"]
        if sample["data"]["truncated"]:
            report.warnings.append(
                f"{unit}: sample_frames returned only the first {len(frames)} frames of "
                f"[{start_ns}, {end_ns}); shorten frames.keyframe_window_ns to cover the rest"
            )

        with self._scope(stage="detect"):
            detections = await self._detect(unit, frames, report)
        with self._scope(stage="caption"):
            captions = await self._caption(unit, frames, detections, report)
        frame_bundles = [
            bundles.frame_bundle(
                self._bundle_source,
                frame,
                sample["execution"],
                captions.get(frame["artifact"]["artifact_id"]),
                detections.get(frame["artifact"]["uri"]),
            )
            for frame in frames
        ]
        with self._scope(stage="index"):
            await self._index(unit, frame_bundles, report)
        return report

    async def _detect(self, unit: str, frames: list[dict], report: UnitReport) -> dict[str, dict]:
        detect_plan = self._plan.detect
        by_uri: dict[str, dict] = {}
        if detect_plan is None:
            return by_uri
        options: dict[str, Any] = {
            "detection_profile_id": detect_plan.detection_profile_id,
            "detection_profile_version": detect_plan.detection_profile_version,
        }
        if detect_plan.min_confidence is not None:
            options["min_confidence"] = detect_plan.min_confidence
        for number, batch in enumerate(bundles.chunked(frames, detect_plan.images_per_call)):
            result = await call_media(
                self._media,
                "detect_objects",
                self._key(unit, f"detect:{number:02d}"),
                {
                    "images": [image_ref(frame) for frame in batch],
                    "options": options,
                    "execution": {"timeout_seconds": limits.DETECT_OBJECTS_TIMEOUT_S},
                },
                limits.DETECT_OBJECTS_TIMEOUT_S,
            )
            if failed(result):
                report.upstream_error(unit, "detect_objects", result)
            for frame in batch:
                by_uri[frame["artifact"]["uri"]] = result
        return by_uri

    async def _caption(
        self, unit: str, frames: list[dict], detections: dict[str, dict], report: UnitReport
    ) -> dict[str, dict]:
        caption_plan = self._plan.caption
        by_artifact: dict[str, dict] = {}
        if caption_plan is None:
            return by_artifact
        entries = []
        for frame in frames:
            images = [image_ref(frame)]
            if caption_plan.regions:
                regions = top_regions(
                    detections.get(frame["artifact"]["uri"]),
                    frame,
                    caption_plan.max_regions_per_frame,
                )
                images.extend({**image_ref(frame), "region": d["box"]} for d in regions)
            entries.append((frame, images))
        options: dict[str, Any] = {"prompt_profile": caption_plan.prompt_profile}
        if caption_plan.model_profile is not None:
            options["model_profile"] = caption_plan.model_profile
        batches = caption_batches(entries, caption_plan.images_per_call)
        for number, batch in enumerate(batches):
            result = await call_media(
                self._media,
                "caption_image",
                self._key(unit, f"caption:{number:02d}"),
                {"images": [image for _, images in batch for image in images], "options": options},
                limits.CAPTION_IMAGE_MAX_DEADLINE_S,
            )
            if failed(result):
                report.upstream_error(unit, "caption_image", result)
            elif result.get("status") == "partial":
                code, message = describe(result)
                report.warnings.append(f"{unit}: caption_image was partial ({code}: {message})")
            for frame, _ in batch:
                by_artifact[frame["artifact"]["artifact_id"]] = result
        return by_artifact

    async def _extract(self, probe: dict, start_ns: int, end_ns: int) -> list[dict]:
        """The audio pieces to transcribe, or none, with the reason noted on the job."""
        transcript_plan = _required(self._plan.transcript, "transcript")
        if not probe["data"]["has_audio"]:
            report = UnitReport(warnings=["the source has no audio track, so no speech was indexed"])
            await self._job.set_total("speech", 0)
            await self._job.note(report)
            return []
        await self._check_cancel()
        with self._scope("speech", "extract"):
            extract = await call_media(
                self._media,
                "extract_audio",
                self._key("speech", "extract"),
                {
                    "source": self._source.ref(),
                    "options": {
                        "source_range": {"time_domain": "source", "start_ns": start_ns, "end_ns": end_ns},
                        "stream_index": 0,
                        "piece_duration_ns": transcript_plan.piece_duration_ns,
                        "overlap_ns": transcript_plan.overlap_ns,
                    },
                    "execution": {
                        "quality_profile": "balanced",
                        "timeout_seconds": limits.EXTRACT_AUDIO_TIMEOUT_S,
                    },
                },
                limits.EXTRACT_AUDIO_TIMEOUT_S,
            )
        if failed(extract):
            report = UnitReport()
            report.upstream_error("speech", "extract_audio", extract)
            await self._job.set_total("speech", 0)
            await self._job.note(report)
            return []
        pieces = [
            artifact for artifact in extract.get("artifacts") or [] if artifact["media_type"].startswith("audio/")
        ]
        await self._job.set_total("speech", len(pieces))
        # media-processing answers `ok` for audio that ends before the range does, and says so only in
        # its ranges: a short audio track, or an extraction that stopped early. Either way the speech
        # index covers less than the source, so the job says how much.
        reached_ns = extract["data"]["actual_source_range"]["end_ns"]
        if end_ns - reached_ns > limits.SPEECH_SHORTFALL_WARNING_NS:
            await self._job.note(
                UnitReport(
                    warnings=[
                        f"the audio extracted for speech ends at {reached_ns / 1e9:.1f} s of the "
                        f"{end_ns / 1e9:.1f} s requested, so nothing said after that is indexed"
                    ]
                )
            )
        return pieces

    async def _speech(self, pieces: list[dict]) -> None:
        if not pieces:
            return
        transcript_plan = _required(self._plan.transcript, "transcript")
        options: dict[str, Any] = {"publish_subtitles": False}
        if transcript_plan.language is not None:
            options["language"] = transcript_plan.language
        if transcript_plan.model_profile is not None:
            options["model_profile"] = transcript_plan.model_profile
        for index, piece in enumerate(pieces):
            unit = f"speech:{index:04d}"
            if self._job.is_done(unit):
                continue
            await self._check_cancel()
            report = UnitReport()
            with self._scope(unit, "transcribe"):
                transcription = await call_media(
                    self._media,
                    "transcribe_audio",
                    self._key(unit, "transcribe"),
                    {
                        "audio": {"artifact_uri": piece["uri"], "expected_sha256": piece["sha256"]},
                        "options": options,
                    },
                    limits.TRANSCRIBE_AUDIO_MAX_DEADLINE_S,
                )
            if failed(transcription):
                report.upstream_error(unit, "transcribe_audio", transcription)
            else:
                with self._scope(unit, "index"):
                    await self._index(unit, bundles.segment_bundles(self._bundle_source, transcription), report)
            await self._job.finish_unit(unit, report)

    async def _index(self, unit: str, unit_bundles: list[dict], report: UnitReport) -> None:
        sendable = []
        for bundle in unit_bundles:
            if bundles.fits(bundle):
                sendable.append(bundle)
            else:
                report.failed += 1
                report.error(
                    unit,
                    "index_chunk",
                    "bundle_too_large",
                    f"a bundle is {bundles.encoded_size(bundle)} bytes, over search's "
                    f"{limits.MAX_BUNDLE_BYTES}-byte limit",
                )
        arguments: dict[str, Any] = {
            "classification": self._job.classification,
            "tenant": self._job.tenant,
            "job_id": self._job.job_id,
        }
        if self._plan.embedding_model is not None:
            arguments["model_id"] = self._plan.embedding_model
        for batch in bundles.chunked(sendable, limits.MAX_BUNDLES_PER_CALL):
            payload = await call_once(
                self._search, "index_chunk", {"bundles": batch, **arguments}, self._index_timeout_s
            )
            if failed(payload):
                code, message = describe(payload)
                # Every later call would be refused the same way, so the job stops rather than
                # deriving the rest of the video for nothing.
                if code == REFUSED and message.startswith(limits.EMBEDDING_MODEL_MISMATCH):
                    raise FatalJobError("EMBEDDING_MODEL_MISMATCH", message)
                report.failed += len(batch)
                report.upstream_error(unit, "index_chunk", payload)
                continue
            report.indexed += payload["indexed"]
            report.skipped += payload["skipped"]
            report.failed += payload["failed"]
            for entry in payload["results"]:
                if entry["status"] == "failed":
                    report.error(
                        unit,
                        "index_chunk",
                        entry.get("reason_code") or "failed",
                        entry.get("reason") or "",
                        entry.get("chunk_id"),
                    )
