# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stand-ins for the two MCP servers, built on their own code.

FakeMedia validates every request with media-processing's own request model, as its handler would
after filling in the workspace, and answers with results built and validated by its own result
models. FakeSearch runs each bundle through search's own prepare_bundle and fuse_prepared, the
validation and fusion index_chunk performs before it embeds and writes. Neither server's runtime is
imported by the curation package itself.
"""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

from curation.pipeline import UnitReport
from curation.upstream import REFUSED, error_envelope
from media_mcp.contracts.artifact import ArtifactRef
from media_mcp.contracts.audio import ExtractAudioRequest, ExtractAudioResult
from media_mcp.contracts.caption import CaptionImageRequest, CaptionImageResult
from media_mcp.contracts.detections import DetectObjectsRequest, DetectObjectsResult
from media_mcp.contracts.frames import SampleFramesRequest, SampleFramesResult
from media_mcp.contracts.probe import ProbeVideoRequest, ProbeVideoResult
from media_mcp.contracts.transcript import TranscribeAudioRequest, TranscriptResult
from search.fuse import BundleRejected, FusionSkipped, fuse_prepared, prepare_bundle

WORKSPACE_ID = "ws_test"
SOURCE_SHA256 = "a" * 64
SOURCE_URI = "workspace://inputs/clip.mp4"
SOURCE_ID = f"sha256:{SOURCE_SHA256}"
SECOND = 1_000_000_000

CAPTION_EXECUTION = {
    "contract_version": "chat-completions@1",
    "tool_contract": "caption_image@0.1.0",
    "model": "vlm-model",
    "model_revision": "vlm-model-2026-08",
    "model_profile": "image-captioning",
    "prompt_profile": "frame-caption-v1",
    "prompt_profile_version": "1",
    "prompt_profile_sha256": "sha256:" + "c" * 64,
}
TRANSCRIPTION_EXECUTION = {
    "contract_version": "audio-transcriptions@1",
    "tool_contract": "transcribe_audio@0.1.0",
    "model": "openai/whisper-small",
    "model_revision": "whisper-small-2026-08",
    "model_profile": "speech-to-text",
    "configuration": "test-configuration",
    "reproducibility": "model_bound",
}
_LINEAGE = {"image": "media-processing:test", "gstreamer": "1.24", "elements": ["filesrc"]}
# The gate each tool a job calls takes: media-processing's shared media gate
# (MEDIA_MCP_MEDIA_CAPACITY), a bound of the tool's own, or search. Every media-processing gate
# refuses a call that finds it full rather than queueing it. media-processing's
# tests/unit/test_operation_gates.py holds its server's wiring to this map (tests/contract checks the two agree).
GATES = {
    "probe_video": "media",
    "extract_audio": "media",
    "sample_frames": "media",
    "detect_objects": "media",
    "caption_image": "caption",
    "transcribe_audio": "transcribe",
    "index_chunk": "search",
}


def _dump(model) -> dict:
    return model.model_dump(mode="json", by_alias=True)


def execution(tool: str, model_profile: str | None = None) -> dict:
    return {
        "tool_contract": f"{tool}@0.1.0",
        "pipeline": tool,
        "configuration": "test-configuration",
        "reproducibility": "model_bound" if model_profile else "deterministic",
        "model_profile": model_profile,
    }


def source_identity() -> dict:
    return {"uri": SOURCE_URI, "source_id": SOURCE_ID, "sha256": SOURCE_SHA256, "size_bytes": 4096}


def error(code: str, retryable: bool, message: str = "failed", category: str = "external") -> dict:
    return {"code": code, "category": category, "message": message, "retryable": retryable}


def _digest(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


MEDIA_TOOLS = frozenset(
    {"probe_video", "sample_frames", "detect_objects", "caption_image", "extract_audio", "transcribe_audio"}
)


@dataclass
class FakeMedia:
    # The tools media-processing registers: detect_objects only when a detection model is installed.
    # A call to another tool is refused, as an MCP server refuses an unknown tool.
    offered: frozenset[str] = MEDIA_TOOLS
    # tool_names cannot reach the server, so whether a tool is offered is unknown.
    listing_fails: bool = False
    duration_ns: int | None = 60 * SECOND
    has_audio: bool = True
    has_video: bool = True
    seekable: bool = True
    detections_per_frame: Callable[[int], int] = lambda pts_ns: 2
    segments_per_piece: int = 2
    # Where extract_audio's pieces stop, if before the requested end: a short audio track, or an
    # extraction that stopped early. media-processing reports it as actual_source_range, still `ok`.
    audio_reaches_ns: int | None = None
    # Start of the source's last video frame; an interval target after it has no frame to land on.
    last_frame_pts_ns: int | None = None
    caption_text: Callable[[str], str | None] = lambda artifact_id: f"A scene at {artifact_id}."
    # Per tool, envelopes or callables answered before the normal behaviour, one per call.
    scripted: dict[str, list[Any]] = field(default_factory=dict)
    calls: list[tuple[str, dict]] = field(default_factory=list)
    timeouts: list[tuple[str, float]] = field(default_factory=list)
    _artifacts: dict[str, dict] = field(default_factory=dict)

    async def tool_names(self, timeout_s: float) -> frozenset[str] | None:
        return None if self.listing_fails else self.offered

    async def call(self, tool: str, arguments: dict, timeout_s: float) -> dict:
        self.calls.append((tool, arguments))
        self.timeouts.append((tool, timeout_s))
        if tool not in self.offered:
            return error_envelope(REFUSED, f"Unknown tool: '{tool}'", retryable=False)
        queue = self.scripted.get(tool)
        if queue:
            entry = queue.pop(0)
            scripted = cast(dict | None, entry(arguments) if callable(entry) else entry)
            if scripted is not None:
                return scripted
        handler: Callable[[dict], dict] = getattr(self, f"_{tool}")
        return handler(arguments)

    def calls_to(self, tool: str) -> list[dict]:
        return [arguments for name, arguments in self.calls if name == tool]

    def _envelope(self, model, **fields) -> dict:
        body = {"operation_id": "op_test", "warnings": [], "metrics": {"elapsed_ns": 1}, **fields}
        return _dump(model.model_validate(body))

    def _artifact(self, artifact_id: str, start_ns: int, end_ns: int, media_type: str) -> dict:
        extension = "jpg" if media_type == "image/jpeg" else "wav"
        artifact = _dump(
            ArtifactRef.model_validate(
                {
                    "artifact_id": artifact_id,
                    "uri": f"workspace://artifacts/{artifact_id}.{extension}",
                    "media_type": media_type,
                    "size_bytes": 2048,
                    "sha256": _digest(artifact_id),
                    "source_range": {"start_ns": start_ns, "end_ns": end_ns},
                }
            )
        )
        self._artifacts[artifact["uri"]] = artifact
        return artifact

    def _resolve(self, uri: str, expected_sha256: str) -> dict:
        artifact = self._artifacts[uri]
        assert artifact["sha256"] == expected_sha256, "a reference carried the wrong checksum"
        return artifact

    def _probe_video(self, arguments: dict) -> dict:
        ProbeVideoRequest.model_validate({**arguments, "workspace_id": WORKSPACE_ID})
        streams = (
            [
                {
                    "index": 0,
                    "codec": "h264",
                    "width": 1280,
                    "height": 720,
                    "frame_rate_numerator": 25,
                    "frame_rate_denominator": 1,
                    "pixel_aspect_ratio_numerator": 1,
                    "pixel_aspect_ratio_denominator": 1,
                    "variable_frame_rate": False,
                }
            ]
            if self.has_video
            else []
        )
        return self._envelope(
            ProbeVideoResult,
            status="ok",
            source=source_identity(),
            data={
                "container": "video/mp4",
                "duration_ns": self.duration_ns,
                "seekable": self.seekable,
                "has_audio": self.has_audio,
                "video_streams": streams,
                "audio_streams": [{"index": 1, "codec": "aac", "channels": 2, "sample_rate_hz": 48000}]
                if self.has_audio
                else [],
            },
            execution=execution("probe_video"),
            error=None,
        )

    def _sample_frames(self, arguments: dict) -> dict:
        request = SampleFramesRequest.model_validate({**arguments, "workspace_id": WORKSPACE_ID})
        options = request.options
        start, end = options.source_range.start_ns, options.source_range.end_ns
        step = options.interval_ns or 2 * SECOND
        targets = list(range(start, end, step))
        if (
            options.mode == "interval"
            and self.last_frame_pts_ns is not None
            and any(pts > self.last_frame_pts_ns for pts in targets[: options.max_frames])
        ):
            return media_error("sample_frames", "FRAME_NOT_FOUND", False)
        truncated = len(targets) > options.max_frames
        frames = []
        for pts in targets[: options.max_frames]:
            frame_id = f"frm_{pts:015d}"
            artifact = self._artifact(frame_id, pts, pts + 40_000_000, "image/jpeg")
            frames.append(
                {
                    "frame_id": frame_id,
                    "target_pts_ns": pts if options.mode == "interval" else None,
                    "source_pts_ns": pts,
                    "source_duration_ns": 40_000_000,
                    "width": 1280,
                    "height": 720,
                    "is_access_point": options.mode == "keyframe",
                    "artifact": artifact,
                    "evidence": {"source_id": SOURCE_ID, "artifact_id": frame_id, "source_pts_ns": pts},
                }
            )
        return self._envelope(
            SampleFramesResult,
            status="ok",
            source=source_identity(),
            data={
                "requested_source_range": options.source_range.model_dump(mode="json"),
                "actual_source_range": options.source_range.model_dump(mode="json"),
                "mode": options.mode,
                "interval_ns": options.interval_ns,
                "max_frames": options.max_frames,
                "stream_index": 0,
                "truncated": truncated,
                "frames": frames,
            },
            artifacts=[frame["artifact"] for frame in frames],
            execution=execution("sample_frames"),
            pipeline=_LINEAGE,
            error=None,
        )

    def _detect_objects(self, arguments: dict) -> dict:
        request = DetectObjectsRequest.model_validate({**arguments, "workspace_id": WORKSPACE_ID})
        images = []
        for ref in request.images:
            artifact = self._resolve(ref.artifact_uri, ref.expected_sha256)
            pts = artifact["source_range"]["start_ns"]
            count = self.detections_per_frame(pts)
            images.append(
                {
                    "artifact_uri": ref.artifact_uri,
                    "source_pts_ns": pts,
                    "width": 1280,
                    "height": 720,
                    "detections": [
                        {
                            "detection_id": f"det_{pts}_{n}",
                            "label": "person" if n % 2 == 0 else "car",
                            "label_id": n % 2,
                            "confidence": round(0.99 - n * 0.001, 3),
                            "box": {"x_min": 0.1, "y_min": 0.1, "x_max": 0.5, "y_max": 0.5},
                        }
                        for n in range(count)
                    ],
                }
            )
        options = request.options
        return self._envelope(
            DetectObjectsResult,
            status="ok",
            source=None,
            data={
                "detection_profile_id": options.detection_profile_id,
                "detection_profile_version": options.detection_profile_version,
                "min_confidence": options.min_confidence,
                "image_count": len(images),
                "images": images,
            },
            artifacts=[],
            execution=execution("detect_objects", "visual-entities-poc-v1"),
            error=None,
        )

    def _caption_image(self, arguments: dict) -> dict:
        request = CaptionImageRequest.model_validate({**arguments, "workspace_id": WORKSPACE_ID})
        observations = []
        for number, ref in enumerate(request.images):
            artifact = self._resolve(ref.artifact_uri, ref.expected_sha256)
            text = self.caption_text(artifact["artifact_id"])
            if text is None:
                observations.append(
                    {
                        "status": "error",
                        "error": error("VLM_TIMEOUT", True),
                        "frame_artifact": artifact,
                    }
                )
                continue
            observations.append(
                {
                    "status": "ok",
                    "observation_id": f"obs_{number + 1:04d}",
                    "description": text if ref.region is None else f"An object in {artifact['artifact_id']}.",
                    "region": ref.region.model_dump(mode="json") if ref.region else None,
                    "frame_artifact": artifact,
                    "evidence": {
                        "source_id": SOURCE_ID,
                        "artifact_id": artifact["artifact_id"],
                        "source_pts_ns": artifact["source_range"]["start_ns"],
                    },
                }
            )
        failed = sum(o["status"] == "error" for o in observations)
        status = "partial" if failed else "ok"
        return self._envelope(
            CaptionImageResult,
            status=status,
            source=None,
            data={
                "image_count": len(observations),
                "succeeded_count": len(observations) - failed,
                "failed_count": failed,
                "observations": observations,
            },
            execution={**CAPTION_EXECUTION, "model_profile": request.options.model_profile or "image-captioning"},
            error=error("VLM_TIMEOUT", True, "some images failed") if failed else None,
        )

    def _extract_audio(self, arguments: dict) -> dict:
        request = ExtractAudioRequest.model_validate({**arguments, "workspace_id": WORKSPACE_ID})
        options = request.options
        source_range, piece = options.source_range, options.piece_duration_ns
        assert source_range is not None and piece is not None
        start, end = source_range.start_ns, source_range.end_ns
        if self.audio_reaches_ns is not None:
            end = min(end, self.audio_reaches_ns)
        overlap = options.overlap_ns
        assert overlap is not None
        pieces = []
        cursor = start
        while True:
            piece_end = min(cursor + piece, end)
            pieces.append(self._artifact(f"aud_{cursor:015d}", cursor, piece_end, "audio/wav"))
            if piece_end == end:
                break
            cursor = piece_end - overlap
        return self._envelope(
            ExtractAudioResult,
            status="ok",
            source=source_identity(),
            data={
                "piece_count": len(pieces),
                "requested_piece_duration_ns": piece,
                "piece_duration_ns": piece,
                "overlap_ns": overlap,
                "requested_source_range": source_range.model_dump(mode="json"),
                "actual_source_range": {"start_ns": start, "end_ns": end},
            },
            artifacts=pieces,
            execution=execution("extract_audio"),
            pipeline=_LINEAGE,
            error=None,
        )

    def _transcribe_audio(self, arguments: dict) -> dict:
        request = TranscribeAudioRequest.model_validate({**arguments, "workspace_id": WORKSPACE_ID})
        audio = self._resolve(request.audio.artifact_uri, request.audio.expected_sha256)
        start, end = audio["source_range"]["start_ns"], audio["source_range"]["end_ns"]
        width = (end - start) // self.segments_per_piece
        segments = [
            {
                "segment_id": f"seg_{n:04d}",
                "text": f"Words spoken at {start + n * width}.",
                "language": "en",
                "evidence": {
                    "artifact_id": audio["artifact_id"],
                    "source_range": {"start_ns": start + n * width, "end_ns": start + (n + 1) * width},
                },
            }
            for n in range(self.segments_per_piece)
        ]
        return self._envelope(
            TranscriptResult,
            status="ok",
            source=source_identity(),
            audio_artifact=audio,
            data={"language": "en", "segment_count": len(segments), "segments": segments},
            artifacts=[],
            execution={
                **TRANSCRIPTION_EXECUTION,
                "model_profile": request.options.model_profile or "speech-to-text",
            },
            error=None,
        )


def media_error(tool: str, code: str, retryable: bool) -> dict:
    """A media-processing failure envelope of the given tool, as its result model shapes it."""
    models = {
        "sample_frames": (SampleFramesResult, {"pipeline": None, "artifacts": []}),
        "detect_objects": (DetectObjectsResult, {"artifacts": []}),
        "caption_image": (CaptionImageResult, {}),
        "extract_audio": (ExtractAudioResult, {"pipeline": None, "artifacts": []}),
        "transcribe_audio": (TranscriptResult, {"audio_artifact": None, "artifacts": []}),
        "probe_video": (ProbeVideoResult, {}),
    }
    model, extra = models[tool]
    execution_block = (
        CAPTION_EXECUTION
        if tool == "caption_image"
        else TRANSCRIPTION_EXECUTION
        if tool == "transcribe_audio"
        else execution(tool)
    )
    return _dump(
        model.model_validate(
            {
                "status": "error",
                "operation_id": "op_failed",
                "source": None,
                "data": None,
                "warnings": [],
                "execution": execution_block,
                "metrics": {"elapsed_ns": 1},
                "error": error(code, retryable),
                **extra,
            }
        )
    )


@dataclass
class FakeSearch:
    """index_chunk as far as its validation and fusion: every bundle is prepared and fused by
    search's own code, and reported the way the tool reports it."""

    calls: list[dict] = field(default_factory=list)
    moments: dict[str, dict] = field(default_factory=dict)
    scripted: list[dict] = field(default_factory=list)

    async def call(self, tool: str, arguments: dict, timeout_s: float) -> dict:
        assert tool == "index_chunk"
        self.calls.append(arguments)
        if self.scripted:
            return self.scripted.pop(0)
        assert 1 <= len(arguments["bundles"]) <= 30
        results = []
        for bundle in arguments["bundles"]:
            chunk_id = None
            try:
                prepared = prepare_bundle(bundle)
                chunk_id = prepared.chunk_id
                descriptor = fuse_prepared(prepared)
            except FusionSkipped as exc:
                results.append(
                    {"status": "skipped", "chunk_id": chunk_id, "reason_code": exc.reason_code, "reason": str(exc)}
                )
                continue
            except BundleRejected as exc:
                results.append(
                    {"status": "failed", "chunk_id": chunk_id, "reason_code": exc.reason_code, "reason": str(exc)}
                )
                continue
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                results.append(
                    {"status": "failed", "chunk_id": chunk_id, "reason_code": "malformed_bundle", "reason": str(exc)}
                )
                continue
            self.moments[descriptor["chunk_id"]] = descriptor
            results.append({"status": "indexed", "chunk_id": descriptor["chunk_id"]})
        counts = {s: sum(r["status"] == s for r in results) for s in ("indexed", "skipped", "failed")}
        return {**counts, "content_ids": [SOURCE_ID], "results": results}


@dataclass
class MemoryJob:
    """The pipeline's view of a job, held in memory."""

    job_id: str = "cur_test"
    tenant: str = "local"
    classification: str = "internal"
    done: set[str] = field(default_factory=set)
    totals: dict[str, int] = field(default_factory=dict)
    reports: list[tuple[str | None, UnitReport]] = field(default_factory=list)
    content: tuple[str, int | None] | None = None
    cancel_after_units: int | None = None

    def is_done(self, unit: str) -> bool:
        return unit in self.done

    async def cancelled(self) -> bool:
        return self.cancel_after_units is not None and len(self.done) >= self.cancel_after_units

    async def describe_source(self, content_id: str, duration_ns: int | None) -> None:
        self.content = (content_id, duration_ns)

    async def set_total(self, stage: str, total: int) -> None:
        self.totals[stage] = total

    async def finish_unit(self, unit: str, report: UnitReport) -> None:
        self.done.add(unit)
        self.reports.append((unit, report))

    async def note(self, report: UnitReport) -> None:
        self.reports.append((None, report))

    def total(self, name: str) -> int:
        return sum(getattr(report, name) for _, report in self.reports)

    def errors(self) -> list[dict]:
        return [e for _, report in self.reports for e in report.errors]

    def warnings(self) -> list[str]:
        return [w for _, report in self.reports for w in report.warnings]
