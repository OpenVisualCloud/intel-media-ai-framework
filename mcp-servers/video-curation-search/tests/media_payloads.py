# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Media-processing tool outputs built from that server's own contract models, and index_chunk
bundles assembled from them.

Every payload here is validated by the upstream pydantic model before it is dumped to the JSON a
caller would forward, so a fixture that drifts from what media-processing actually returns fails at
construction instead of passing against a shape upstream no longer produces. Test-only: the search
server never imports media-processing.
"""

import hashlib
import json

from media_mcp.contracts.artifact import ArtifactRef
from media_mcp.contracts.caption import (
    MAX_DESCRIPTION_CHARACTERS,
    CaptionImageResult,
    FrameObservation,
)
from media_mcp.contracts.common import ExecutionRef, SourceIdentity
from media_mcp.contracts.detections import (
    MAX_CROPS_PER_REQUEST,
    MAX_DETECTIONS_PER_FRAME,
    DetectObjectsResult,
)
from media_mcp.contracts.events import AnalysisProfileLineage, VideoEvent
from media_mcp.contracts.frames import SampledFrame
from media_mcp.contracts.probe import ProbeVideoResult
from media_mcp.contracts.transcript import ExternalExecutionLineage, TranscriptSegment

SOURCE_SHA256 = "a" * 64
SOURCE_ID = f"sha256:{SOURCE_SHA256}"

SAMPLE_FRAMES_CONTRACT = "sample_frames@0.1.0"
CAPTION_IMAGE_CONTRACT = "caption_image@0.1.0"
DETECT_OBJECTS_CONTRACT = "detect_objects@0.1.0"
DETECT_VIDEO_EVENTS_CONTRACT = "detect_video_events@0.1.0"
TRANSCRIBE_AUDIO_CONTRACT = "transcribe_audio@0.1.0"
PROBE_VIDEO_CONTRACT = "probe_video@0.1.0"

CAPTION_EXECUTION = {
    "contract_version": "chat-completions@1",
    "tool_contract": CAPTION_IMAGE_CONTRACT,
    "model": "vlm-model",
    "model_revision": "vlm-model-2026-08",
    "model_profile": "image-captioning",
    "prompt_profile": "frame-caption-v1",
    "prompt_profile_version": "1",
    "prompt_profile_sha256": "sha256:" + "c" * 64,
}


def _dump(model) -> dict:
    return model.model_dump(mode="json")


def source(
    source_id: str = SOURCE_ID, duration_ns: int | None = None, uri: str = "workspace://inputs/clip.mp4"
) -> dict:
    """A result's source block, with probe_video's duration when one is given."""
    sha256 = source_id.removeprefix("sha256:") if source_id.startswith("sha256:") else SOURCE_SHA256
    block = _dump(
        SourceIdentity.model_validate(
            {
                "uri": uri,
                "source_id": source_id,
                "sha256": sha256,
                "size_bytes": 4096,
            }
        )
    )
    if duration_ns is not None:
        block["duration_ns"] = duration_ns
    return block


def probe_video_result(source_block: dict, duration_ns: int | None = 5_000_000_000) -> dict:
    """A probe_video result for the given verified source block."""
    return _dump(
        ProbeVideoResult.model_validate(
            {
                "status": "ok",
                "operation_id": "op_probe",
                "source": source_block,
                "data": {
                    "container": "video/mp4",
                    "duration_ns": duration_ns,
                    "seekable": True,
                    "has_audio": True,
                    "video_streams": [],
                    "audio_streams": [],
                },
                "warnings": [],
                "execution": execution(PROBE_VIDEO_CONTRACT),
                "metrics": {"elapsed_ns": 1},
                "error": None,
            }
        )
    )


def execution(tool_contract: str, reproducibility: str = "deterministic", model_profile: str | None = None) -> dict:
    """A media-processing tool's own execution block."""
    return _dump(
        ExecutionRef.model_validate(
            {
                "tool_contract": tool_contract,
                "pipeline": tool_contract.split("@", 1)[0],
                "configuration": "test-configuration",
                "reproducibility": reproducibility,
                "model_profile": model_profile,
            }
        )
    )


def transcription_execution(
    model: str = "openai/whisper-small",
    model_revision: str | None = "whisper-small-2026-08",
    tool_contract: str = TRANSCRIBE_AUDIO_CONTRACT,
) -> dict:
    return _dump(
        ExternalExecutionLineage.model_validate(
            {
                "contract_version": "audio-transcriptions@1",
                "tool_contract": tool_contract,
                "model": model,
                "model_revision": model_revision,
                "model_profile": "speech-to-text",
                "configuration": "test-configuration",
                "reproducibility": "model_bound",
            }
        )
    )


def artifact(
    artifact_id: str,
    start_ns: int,
    end_ns: int | None = None,
    media_type: str = "image/jpeg",
    discontinuity: bool = False,
) -> dict:
    extension = {"image/jpeg": "jpg", "audio/wav": "wav"}.get(media_type, "bin")
    return _dump(
        ArtifactRef.model_validate(
            {
                "artifact_id": artifact_id,
                "uri": f"workspace://artifacts/{artifact_id}.{extension}",
                "media_type": media_type,
                "size_bytes": 1024,
                "sha256": "sha256:" + "b" * 64,
                "source_range": {
                    "start_ns": start_ns,
                    "end_ns": end_ns or start_ns + 1,
                    "discontinuity": discontinuity,
                },
            }
        )
    )


def frame(frame_id: str, pts_ns: int, duration_ns: int = 1_000_000_000, discontinuity: bool = False) -> dict:
    """A sampled frame. Upstream documents frame_id as identical to the frame's artifact id."""
    return _dump(
        SampledFrame.model_validate(
            {
                "frame_id": frame_id,
                "target_pts_ns": pts_ns,
                "source_pts_ns": pts_ns,
                "source_duration_ns": duration_ns,
                "width": 1280,
                "height": 720,
                "is_access_point": True,
                "artifact": artifact(frame_id, pts_ns, pts_ns + duration_ns, discontinuity=discontinuity),
                "evidence": {"source_id": SOURCE_ID, "artifact_id": frame_id, "source_pts_ns": pts_ns},
            }
        )
    )


def observation(image: dict, description: str, index: int = 0, region: dict | None = None) -> dict:
    """One described image of a caption_image result. `image` is the submitted artifact."""
    return _dump(
        FrameObservation.model_validate(
            {
                "status": "ok",
                "observation_id": f"obs_{index + 1:04d}",
                "description": description,
                "region": region,
                "frame_artifact": image,
                "evidence": {
                    "source_id": SOURCE_ID,
                    "artifact_id": image["artifact_id"],
                    "source_pts_ns": image["source_range"]["start_ns"],
                },
            }
        )
    )


def failed_observation(image: dict, code: str = "VLM_TIMEOUT", retryable: bool = True) -> dict:
    return _dump(
        FrameObservation.model_validate(
            {
                "status": "error",
                "error": {"code": code, "category": "external", "message": "failed", "retryable": retryable},
                "frame_artifact": image,
            }
        )
    )


def caption_result(*observations: dict, execution: dict | None = None) -> dict:
    """A caption_image result over the given observations, reported as ok or partial exactly as
    upstream would report that mix."""
    failed = sum(entry["status"] == "error" for entry in observations)
    return _dump(
        CaptionImageResult.model_validate(
            {
                "status": "partial" if failed else "ok",
                "operation_id": "op_caption",
                "source": None,
                "data": {
                    "image_count": len(observations),
                    "succeeded_count": len(observations) - failed,
                    "failed_count": failed,
                    "observations": list(observations),
                },
                "warnings": [],
                "execution": execution or CAPTION_EXECUTION,
                "metrics": {"elapsed_ns": 1},
                "error": (
                    {"code": "VLM_TIMEOUT", "category": "external", "message": "some images failed", "retryable": True}
                    if failed
                    else None
                ),
            }
        )
    )


def failed_own_caption(image: dict, *entries: dict) -> dict:
    """A partial caption_image result cut to one image whose own entry failed upstream, beside any
    other `entries` of the same image. Another image's success makes the batch partial rather than
    an error envelope, as upstream reports it, and is then cut away."""
    batch = caption_result(
        failed_observation(image),
        *entries,
        observation(artifact("frm_other_image", 99_000_000_000), "Another image.", len(entries) + 1),
    )
    own = batch["data"]["observations"][:-1]
    return {**batch, "data": {**batch["data"], "observations": own}}


def caption_error_result(code: str = "VLM_UNAVAILABLE", status: str = "error") -> dict:
    """A caption_image call that described nothing: data null, the reason in error. A cancelled
    call carries no code."""
    return _dump(
        CaptionImageResult.model_validate(
            {
                "status": status,
                "operation_id": "op_caption",
                "source": None,
                "data": None,
                "warnings": [],
                "execution": None,
                "metrics": {"elapsed_ns": 1},
                "error": {
                    "code": code if status == "error" else None,
                    "category": "external",
                    "message": "unavailable",
                    "retryable": True,
                },
            }
        )
    )


def caption_of(image: dict, *descriptions: str) -> dict:
    """A caption_image result describing one image, one whole-image observation per description."""
    return caption_result(*(observation(image, text, index) for index, text in enumerate(descriptions)))


def detection(label: str, index: int = 0, confidence: float = 0.9) -> dict:
    return {
        "detection_id": f"det_{index + 1:04d}",
        "label": label,
        "label_id": index,
        "confidence": confidence,
        "box": {"x_min": 0.1, "y_min": 0.1, "x_max": 0.5, "y_max": 0.5},
    }


def detected_image(image: dict, *detections: dict) -> dict:
    return {
        "artifact_uri": image["uri"],
        "source_pts_ns": image["source_range"]["start_ns"],
        "width": 1280,
        "height": 720,
        "detections": list(detections),
    }


def detect_objects_result(
    *images: dict, tool_contract: str = DETECT_OBJECTS_CONTRACT, crops: tuple[dict, ...] = ()
) -> dict:
    """A whole detect_objects result over the given detected images, with the crops it published."""
    return _dump(
        DetectObjectsResult.model_validate(
            {
                "status": "ok",
                "operation_id": "op_detect",
                "source": None,
                "data": {
                    "detection_profile_id": "coco-detection-v1",
                    "detection_profile_version": 1,
                    "min_confidence": None,
                    "image_count": len(images),
                    "images": list(images),
                },
                "artifacts": list(crops),
                "warnings": [],
                "execution": execution(tool_contract, "model_bound", "visual-entities-poc-v1"),
                "metrics": {"elapsed_ns": 1},
                "error": None,
            }
        )
    )


def detect_objects_error_result(status: str = "error") -> dict:
    """A detect_objects call that did not complete: data null, the reason in error."""
    return _dump(
        DetectObjectsResult.model_validate(
            {
                "status": status,
                "operation_id": "op_detect",
                "source": None,
                "data": None,
                "artifacts": [],
                "warnings": [],
                "execution": execution(DETECT_OBJECTS_CONTRACT, "model_bound", "visual-entities-poc-v1"),
                "metrics": {"elapsed_ns": 1},
                "error": {
                    "code": "ANALYSIS_PROFILE_UNSUPPORTED" if status == "error" else None,
                    "category": "inference",
                    "message": "The detection profile is not installed.",
                    "retryable": False,
                },
            }
        )
    )


def detect_objects_of(image: dict, *labels: str) -> dict:
    """A detect_objects result over one image, one box per label."""
    return detect_objects_result(
        detected_image(
            image,
            *(detection(label, index) for index, label in enumerate(labels)),
        )
    )


def video_event(
    event_id: str,
    start_ns: int,
    end_ns: int,
    event_type: str = "scene.transition",
    confidence: float = 0.9,
    with_thumbnail: bool = True,
    discontinuity: bool = False,
) -> dict:
    """A detect_video_events event. Upstream publishes its thumbnail under the event's own id."""
    return _dump(
        VideoEvent.model_validate(
            {
                "event_id": event_id,
                "event_taxonomy": "example",
                "event_taxonomy_version": 1,
                "event_type": event_type,
                "source_pts_ns": start_ns,
                "source_range": {"start_ns": start_ns, "end_ns": end_ns, "discontinuity": discontinuity},
                "confidence": confidence,
                "evidence": {
                    "source_id": SOURCE_ID,
                    "source_pts_ns": start_ns,
                    "thumbnail_artifact_id": event_id if with_thumbnail else None,
                },
                "thumbnail": artifact(event_id, start_ns) if with_thumbnail else None,
            }
        )
    )


def event_profile() -> dict:
    return _dump(
        AnalysisProfileLineage.model_validate(
            {
                "profile_id": "scene-transitions",
                "profile_version": 1,
                "reducer_id": "transition-v1",
                "analysis_fps": 2,
                "analysis_width": 320,
                "analysis_height": 180,
                "threshold": 0.5,
            }
        )
    )


def transcript_segment(
    segment_id: str,
    text: str,
    audio_artifact_id: str,
    start_ns: int,
    end_ns: int,
    language: str | None = "en",
    discontinuity: bool = False,
) -> dict:
    return _dump(
        TranscriptSegment.model_validate(
            {
                "segment_id": segment_id,
                "text": text,
                "language": language,
                "evidence": {
                    "artifact_id": audio_artifact_id,
                    "source_range": {"start_ns": start_ns, "end_ns": end_ns, "discontinuity": discontinuity},
                },
            }
        )
    )


def audio_artifact(artifact_id: str, start_ns: int = 0, end_ns: int = 600_000_000_000) -> dict:
    return artifact(artifact_id, start_ns, end_ns, media_type="audio/wav")


def frame_bundle(
    sampled: dict,
    caption: dict | None = None,
    detect_objects: dict | None = None,
    source_block: dict | None = None,
    tool_contract: str = SAMPLE_FRAMES_CONTRACT,
) -> dict:
    """A frame moment, with its caption and detections when given."""
    bundle = {
        "source": source_block or source(),
        "frame": sampled,
        "execution": execution(tool_contract),
    }
    if caption is not None:
        bundle["frame_caption"] = caption
    if detect_objects is not None:
        bundle["detect_objects"] = detect_objects
    return bundle


def captioned_frame_bundle(
    frame_id: str, pts_ns: int, description: str | None = None, source_block: dict | None = None
) -> dict:
    sampled = frame(frame_id, pts_ns)
    return frame_bundle(
        sampled,
        caption_of(sampled["artifact"], description or f"Frame {frame_id}."),
        source_block=source_block,
    )


def event_bundle(
    event: dict,
    caption: dict | None = None,
    detect_objects: dict | None = None,
    source_block: dict | None = None,
    tool_contract: str = DETECT_VIDEO_EVENTS_CONTRACT,
) -> dict:
    """An event moment, with its thumbnail's caption and detections when given."""
    bundle = {
        "source": source_block or source(),
        "event": event,
        "execution": execution(tool_contract),
        "profile": event_profile(),
    }
    if caption is not None:
        bundle["event_caption"] = caption
    if detect_objects is not None:
        bundle["detect_objects"] = detect_objects
    return bundle


def segment_bundle(
    segment: dict, audio: dict | None = None, transcription: dict | None = None, source_block: dict | None = None
) -> dict:
    """A transcript-segment moment, with the audio artifact its evidence cites."""
    return {
        "source": source_block or source(),
        "transcript_segment": segment,
        "audio_artifact": audio or audio_artifact(segment["evidence"]["artifact_id"]),
        "execution": transcription or transcription_execution(),
    }


def encoded_size(value) -> int:
    """Bytes of `value` as compact UTF-8 JSON, the encoding an MCP client sends."""
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def sized_bundle(bundle: dict, size_bytes: int) -> dict:
    """The bundle with its source uri lengthened so it encodes to exactly size_bytes."""
    padded = {**bundle, "source": {**bundle["source"]}}
    padded["source"]["uri"] += "x" * (size_bytes - encoded_size(bundle))
    assert encoded_size(padded) == size_bytes
    return padded


def worst_case_frame_bundle(frame_id: str = "frm_worst", pts_ns: int = 1_000_000_000) -> dict:
    """A frame bundle at upstream's own bounds: the longest caption, in three-byte characters, every
    detection a frame may hold, each with a long label and full-precision box, and every crop one
    detect_objects call may publish. Identifiers are 64-character digests, as upstream mints them."""

    def digest(value) -> str:
        return hashlib.sha256(f"{frame_id}:{value}".encode()).hexdigest()

    sampled = frame(digest("frame"), pts_ns)
    image = sampled["artifact"]
    crops = [artifact(digest(f"crop-{i}"), pts_ns) for i in range(MAX_CROPS_PER_REQUEST)]
    detections = []
    for i in range(MAX_DETECTIONS_PER_FRAME):
        entry = detection("traffic light", i, 0.123456789012345)
        entry["box"] = dict.fromkeys(("x_min", "y_min", "x_max", "y_max"), 0.12345678901234567)
        entry["crop_artifact_id"] = crops[i]["artifact_id"] if i < len(crops) else None
        detections.append(entry)
    return frame_bundle(
        sampled,
        caption_of(image, "\u4e2d" * MAX_DESCRIPTION_CHARACTERS),
        detect_objects_result(detected_image(image, *detections), crops=tuple(crops)),
    )
