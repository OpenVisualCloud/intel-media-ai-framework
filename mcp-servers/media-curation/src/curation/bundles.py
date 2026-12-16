# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Build index_chunk bundles from media-processing results.

search validates each bundle on its own and requires every result in it cut to the moment's own
image: a caption result holding only that image's observations, a detection result holding only
that image's entry and the crops its detections name, and every other field as returned. A result
that failed upstream is passed through whole, so search records the moment as upstream_failed rather
than indexing it without the text it should carry.
"""

import json
from collections.abc import Iterable, Iterator
from typing import Any

from . import limits


def bundle_source(probe_source: dict, duration_ns: int | None) -> dict:
    block = {
        "uri": probe_source["uri"],
        "source_id": probe_source["source_id"],
        "sha256": probe_source["sha256"],
        "size_bytes": probe_source["size_bytes"],
    }
    if duration_ns is not None:
        block["duration_ns"] = duration_ns
    return block


def cut_caption(result: dict, artifact_id: str) -> dict:
    data = result.get("data")
    if data is None:
        return result
    own = [o for o in data["observations"] if o["frame_artifact"]["artifact_id"] == artifact_id]
    return {**result, "data": {**data, "observations": own}}


def cut_detections(result: dict, artifact_uri: str) -> dict:
    data = result.get("data")
    if data is None:
        return result
    own = [image for image in data["images"] if image["artifact_uri"] == artifact_uri]
    named = {
        detection["crop_artifact_id"]
        for image in own
        for detection in image["detections"]
        if detection.get("crop_artifact_id")
    }
    crops = [a for a in result.get("artifacts") or [] if a["artifact_id"] in named]
    return {**result, "data": {**data, "images": own}, "artifacts": crops}


def frame_bundle(
    source: dict,
    frame: dict,
    sample_execution: dict,
    caption: dict | None,
    detections: dict | None,
) -> dict:
    bundle: dict[str, Any] = {"source": source, "frame": frame, "execution": sample_execution}
    if caption is not None:
        bundle["frame_caption"] = cut_caption(caption, frame["artifact"]["artifact_id"])
    if detections is not None:
        bundle["detect_objects"] = cut_detections(detections, frame["artifact"]["uri"])
    return bundle


def segment_bundles(source: dict, transcription: dict) -> list[dict]:
    """One bundle per segment of a successful transcription; none for a failed one, which has no
    segments to index."""
    data = transcription.get("data")
    audio = transcription.get("audio_artifact")
    if data is None or audio is None:
        return []
    return [
        {
            "source": source,
            "transcript_segment": segment,
            "audio_artifact": audio,
            "execution": transcription["execution"],
        }
        for segment in data["segments"]
    ]


def encoded_size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def fits(bundle: dict) -> bool:
    return encoded_size(bundle) <= limits.MAX_BUNDLE_BYTES


def chunked(items: Iterable, size: int) -> Iterator[list]:
    batch: list = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch
