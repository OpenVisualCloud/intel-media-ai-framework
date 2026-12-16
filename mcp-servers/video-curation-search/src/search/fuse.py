# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Fuse one index_chunk bundle into one moment descriptor.

A bundle is validated against its variant in contracts.py first (a frame, an event or a transcript
segment, each with the media-processing results it was derived from), so everything below reads
fields that are present and within upstream's bounds.

A moment is keyed by the upstream identity of the thing it indexes, never by its timestamp: a frame
and an event can start on the same instant, and two event profiles can report events at the same
instant, so a time-derived key would make unrelated moments overwrite each other. sample_frames'
frame_id and detect_video_events' event_id are documented upstream as safe to key on across calls.
A transcript segment_id is unique only within one transcription, so a segment is keyed by the audio
artifact it was transcribed from, a fingerprint of the transcription that produced it, and that id:
a different transcription of the same audio adds its own set of moments instead of overwriting
another's segments by position.

Only text reaches the embedding index, so anything that should be findable by search has to end up
in `fused_caption`. Detections are kept relationally too (in `descriptor`, for retrieve_evidence and
the detection table), but their labels are also folded into the fused text: a caption profile writes
one or two factual sentences about what is salient, so an object that is present but not salient
would otherwise be recorded in the database and still be unsearchable. Speech is never fused into a
visual moment; it is indexed only as standalone transcript segments.
"""

import hashlib
import json
from typing import NamedTuple

from pydantic import ValidationError

from . import config
from .contracts import BUNDLE_VARIANTS, INT64_MAX, MAX_BUNDLE_BYTES
from .lineage import caption_model_lineage, normalize_sha256

_MAX_REPORTED_ERRORS = 3


class FusionSkipped(Exception):
    """A bundle with nothing to index: not a pipeline failure, and nothing to retry."""

    def __init__(self, message: str, reason_code: str = "no_text"):
        super().__init__(message)
        self.reason_code = reason_code


class BundleRejected(ValueError):
    """A well-formed bundle this server refuses to index, with the reason code reported for it."""

    def __init__(self, message: str, reason_code: str):
        super().__init__(message)
        self.reason_code = reason_code


class UpstreamFailed(BundleRejected):
    """A caption or detection this moment needs failed upstream, so its text is unknown rather than
    empty. Nothing is indexed from the rest of the bundle; repeating the upstream call may succeed
    when upstream reports the error as retryable."""

    def __init__(self, message: str):
        super().__init__(message, "upstream_failed")


def _upstream_error(status: str, error: dict | None) -> str:
    code = error["code"] if error else None
    retryable = error["retryable"] if error else None
    return f"status {status!r}, error {code!r}, retryable {retryable}"


def _validation_message(exc: ValidationError) -> str:
    errors = exc.errors()
    parts = [
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in errors[:_MAX_REPORTED_ERRORS]
    ]
    more = len(errors) - _MAX_REPORTED_ERRORS
    return "; ".join(parts) + (f" (and {more} more)" if more > 0 else "")


def validate_bundle(bundle) -> tuple[str, dict]:
    """The bundle's kind and its validated content. Raises ValueError naming what is wrong."""
    if not isinstance(bundle, dict):
        raise ValueError("bundle is not an object")
    if "classification" in bundle:
        raise ValueError("classification is set once per call for the whole asset, not per bundle")
    kinds = [kind for kind in BUNDLE_VARIANTS if kind in bundle]
    if len(kinds) != 1:
        raise ValueError("bundle must contain exactly one of 'frame', 'event', or 'transcript_segment'")
    kind = kinds[0]
    try:
        validated = BUNDLE_VARIANTS[kind].model_validate(bundle)
    except ValidationError as exc:
        raise ValueError(_validation_message(exc)) from None
    return kind, validated.model_dump(mode="json")


def transcription_fingerprint(execution: dict) -> str:
    """Identifies the transcription a segment came from: its tool contract, model and revision."""
    identity = {key: execution.get(key) for key in ("tool_contract", "model", "model_revision")}
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def language_accepted(language: str) -> bool:
    return language.split("-", 1)[0].lower() in config.ACCEPTED_LANGUAGES


def _tool_contracts(*entries: tuple[str, str | None]) -> dict[str, str]:
    """The upstream contract behind each part of a moment, keyed by tool, each one allow-listed."""
    contracts: dict[str, str] = {}
    for tool, contract in entries:
        if contract is None:
            continue
        if contract.split("@", 1)[0] != tool or contract not in config.ACCEPTED_TOOL_CONTRACTS:
            raise BundleRejected(
                f"the {tool} result reports tool contract {contract!r}, which this server does not "
                f"accept (accepted: {', '.join(sorted(config.ACCEPTED_TOOL_CONTRACTS))})",
                "unsupported_tool_contract",
            )
        contracts[tool] = contract
    return contracts


def _execution_contract(result: dict | None) -> str | None:
    execution = (result or {}).get("execution")
    return execution["tool_contract"] if execution else None


def _required_identity(value: str, field: str) -> str:
    if not value:
        raise ValueError(f"{field} is required: it is the upstream identity this moment is keyed on")
    return value


def _detection_labels(detections: list[dict]) -> list[str]:
    """The detected labels, counted in first-seen order: eight boxes labelled "person" are one fact
    about the frame with a count of eight, not the word "person" repeated eight times (which would
    skew both the embedding and the full-text rank the same way duplication always does) and not a
    bare "person" with the count silently dropped. Detections below
    config.DETECTION_CONFIDENCE_FLOOR never reach this text at all - only descriptor["detections"]
    (and the detection table) keeps every box regardless of confidence.
    """
    counts: dict[str, int] = {}
    for detection in detections:
        if detection["confidence"] < config.DETECTION_CONFIDENCE_FLOOR:
            continue
        counts[detection["label"]] = counts.get(detection["label"], 0) + 1
    return [f"{count} {label}" for label, count in counts.items()]


def _labelled_sections(*sections: tuple[str, str | None]) -> str:
    """Join present (label, text) sections into one fused string, one per line, so a caption and a
    detection list stay distinguishable rather than concatenated into one undifferentiated blob with
    no signal for which clause is which."""
    return "\n".join(f"{label}: {text}" for label, text in sections if text)


def encoded_size(bundle) -> int:
    """Bytes of the bundle as compact UTF-8 JSON, the encoding an MCP client sends."""
    try:
        return len(json.dumps(bundle, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    except UnicodeEncodeError:
        # A lone surrogate has no UTF-8 encoding, and the codec's own message quotes where it is.
        raise ValueError("bundle contains a lone UTF-16 surrogate, which is not valid text") from None
    except RecursionError:
        raise ValueError("bundle is nested too deeply to encode") from None


def _contains_nul(value) -> bool:
    """Whether any string in the bundle, a key included, holds U+0000, which a Postgres text column
    cannot store. Iterative so deeply nested inputs cannot raise RecursionError."""
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            if "\x00" in current:
                return True
        elif isinstance(current, dict):
            for key, item in current.items():
                stack.append(key)
                stack.append(item)
        elif isinstance(current, (list, tuple)):
            stack.extend(current)
    return False


def require_within_size(bundle) -> None:
    size = encoded_size(bundle)
    if size > MAX_BUNDLE_BYTES:
        raise BundleRejected(
            f"bundle is {size} bytes as compact UTF-8 JSON, over the {MAX_BUNDLE_BYTES}-byte limit per bundle",
            "bundle_too_large",
        )


def _foreign(field: str, kind: str, names: list[str], own: str) -> ValueError:
    shown = ", ".join(repr(name) for name in names[:_MAX_REPORTED_ERRORS])
    more = len(names) - _MAX_REPORTED_ERRORS
    return ValueError(
        f"{field} carries {kind} ({shown}{f' and {more} more' if more > 0 else ''}): attach only "
        f"the entries of this moment's own image {own!r}"
    )


class PreparedBundle(NamedTuple):
    """A bundle that passed its size limit and its variant's schema, with the key of its moment."""

    kind: str
    bundle: dict
    content_id: str
    chunk_id: str


def prepare_bundle(bundle) -> PreparedBundle:
    """Validate a bundle and derive its moment's key. Every outcome decided after this names the
    moment; one raised here cannot."""
    require_within_size(bundle)
    if _contains_nul(bundle):
        raise ValueError("bundle must not contain a NUL (U+0000) character")
    kind, validated = validate_bundle(bundle)
    content_id = validated["source"]["source_id"]
    return PreparedBundle(kind, validated, content_id, _chunk_id(kind, validated))


def fuse_prepared(prepared: PreparedBundle) -> dict:
    fuse = {
        "frame": _fuse_frame_chunk,
        "event": _fuse_event_chunk,
        "transcript_segment": _fuse_transcript_segment_chunk,
    }[prepared.kind]
    return fuse(prepared.bundle, prepared.chunk_id)


def fuse_chunk(bundle) -> dict:
    return fuse_prepared(prepare_bundle(bundle))


_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1


def _require_valid_span(start_ns: int, end_ns: int, source: dict) -> None:
    """Checked before any caption or detection is read, so a moment refused for its range is never
    reported as an upstream failure the caller would pay to retry."""
    if start_ns < 0 or end_ns <= start_ns:
        raise ValueError(f"empty or negative time span: start_ns={start_ns} >= end_ns={end_ns}")
    if end_ns > INT64_MAX:
        raise ValueError(f"end_ns={end_ns} is beyond the largest time this index stores ({INT64_MAX})")
    require_within_duration(end_ns, source["duration_ns"])


def _require_artifact_ranges_fit(artifacts: list[dict]) -> None:
    """Every persisted artifact's source_range must fit Postgres int8range/bigint before embedding."""
    for artifact in artifacts:
        ref_range = artifact.get("source_range")
        if not isinstance(ref_range, dict):
            continue
        start_ns = ref_range.get("start_ns")
        end_ns = ref_range.get("end_ns")
        if start_ns is None or end_ns is None:
            continue
        if start_ns < 0 or start_ns > INT64_MAX or end_ns < 0 or end_ns > INT64_MAX or start_ns > end_ns:
            raise ValueError(f"artifact source_range [{start_ns}, {end_ns}) does not fit the index's 64-bit range")


def _require_detect_meta_fits(detect_objects: dict | None) -> None:
    """detection.detection_profile_version is a 32-bit Postgres INT."""
    if not detect_objects:
        return
    version = detect_objects["data"]["detection_profile_version"]
    if not _INT32_MIN <= version <= _INT32_MAX:
        raise ValueError(f"detection_profile_version={version} does not fit a 32-bit integer")


def _chunk_id(kind: str, bundle: dict) -> str:
    """The moment's key within its asset, from upstream identity alone."""
    if kind == "frame":
        return f"frame:{_required_identity(bundle['frame']['frame_id'], 'frame.frame_id')}"
    if kind == "event":
        return f"event:{_required_identity(bundle['event']['event_id'], 'event.event_id')}"
    segment = bundle["transcript_segment"]
    return (
        f"segment:{segment['evidence']['artifact_id']}:"
        f"{transcription_fingerprint(bundle['execution'])}:{segment['segment_id']}"
    )


def require_within_duration(end_ns: int, duration_ns: int | None) -> None:
    """Refuse a moment ending past the asset's duration by more than config.DURATION_TOLERANCE_NS."""
    if duration_ns is not None and end_ns > duration_ns + config.DURATION_TOLERANCE_NS:
        raise BundleRejected(
            f"the moment ends at {end_ns} ns, past the asset's duration of {duration_ns} ns by more "
            f"than the {config.DURATION_TOLERANCE_NS} ns tolerance",
            "range_past_duration",
        )


def _moment(source: dict, **fields) -> dict:
    return {
        "content_id": source["source_id"],
        "source_uri": source["uri"],
        "source_sha256": normalize_sha256(source["sha256"]),
        "source_size_bytes": source["size_bytes"],
        "source_duration_ns": source["duration_ns"],
        "language": None,
        **fields,
    }


def _fuse_frame_chunk(bundle: dict, chunk_id: str) -> dict:
    source = bundle["source"]
    frame = bundle["frame"]
    frame_caption = bundle["frame_caption"]
    detect_objects = bundle["detect_objects"]

    tool_contracts = _tool_contracts(
        ("sample_frames", bundle["execution"]["tool_contract"]),
        ("caption_image", _execution_contract(frame_caption)),
        ("detect_objects", _execution_contract(detect_objects)),
    )

    start_ns = frame["source_pts_ns"]
    end_ns = start_ns + frame["source_duration_ns"]
    _require_valid_span(start_ns, end_ns, source)
    frame_id = frame["frame_id"]
    frame_artifact = frame["artifact"]
    captions, caption_failure = _caption_records(
        frame_caption,
        "frame_caption",
        frame_artifact["artifact_id"],
        whole_kind="frame",
    )

    # Detections are collected before the emptiness check below, because their labels are part of the
    # searchable text: a frame that was detected on but not captioned still has something to embed.
    # A caption that failed upstream is raised only after them, so a malformed detection result is
    # reported first rather than after the caller has paid for a recaption; the span was checked
    # before either for the same reason.
    detections, crop_artifacts = _collect_detections(detect_objects, frame_artifact["uri"])
    if caption_failure is not None:
        raise caption_failure

    # A model that cannot caption a region differently (it answers the whole image) would otherwise
    # put the same sentences into the index, the reranker and every result up to nine times.
    visible_parts = list(dict.fromkeys(record["description"] for record in captions))
    object_labels = _detection_labels(detections)
    fused_caption = _labelled_sections(
        ("Visible", " ".join(visible_parts) if visible_parts else None),
        ("Objects", f"{', '.join(object_labels)}." if object_labels else None),
    )
    if not fused_caption:
        raise FusionSkipped(f"no caption/detection text for chunk {chunk_id} of {source['source_id']}")

    artifact_refs = [{**frame_artifact, "kind": "frame"}]
    artifact_refs.extend(_resolve_crop_refs(detections, crop_artifacts))
    _require_artifact_ranges_fit(artifact_refs)
    _require_detect_meta_fits(detect_objects)

    descriptor = {
        "frame_id": frame_id,
        "source_pts_ns": start_ns,
        "is_access_point": frame["is_access_point"],
        "detections": detections,
        "detect_objects_meta": _detect_objects_meta(detect_objects),
        "captions": captions,
        "frame_execution": bundle["execution"],
    }

    reproducibility = "model_bound" if captions or detections else bundle["execution"]["reproducibility"]
    return _moment(
        source,
        chunk_id=chunk_id,
        start_ns=start_ns,
        end_ns=end_ns,
        fused_caption=fused_caption,
        descriptor=descriptor,
        artifact_refs=artifact_refs,
        tool_contracts=tool_contracts,
        reproducibility=reproducibility,
        discontinuity=frame_artifact["source_range"]["discontinuity"],
    )


def _fuse_event_chunk(bundle: dict, chunk_id: str) -> dict:
    source = bundle["source"]
    event = bundle["event"]
    event_caption = bundle["event_caption"]
    detect_objects = bundle["detect_objects"]

    tool_contracts = _tool_contracts(
        ("detect_video_events", bundle["execution"]["tool_contract"]),
        ("caption_image", _execution_contract(event_caption)),
        ("detect_objects", _execution_contract(detect_objects)),
    )

    source_range = event["source_range"]
    start_ns, end_ns = source_range["start_ns"], source_range["end_ns"]
    _require_valid_span(start_ns, end_ns, source)
    if not 0 <= event["source_pts_ns"] <= INT64_MAX:
        raise ValueError(f"event source_pts_ns={event['source_pts_ns']} does not fit a 64-bit integer")
    event_id = event["event_id"]
    # The event's thumbnail is the one image of it upstream publishes, so it is what a caption of the
    # event describes and what a detection on the event was run against. Upstream detection images
    # carry no artifact id, so the thumbnail is matched by its URI.
    thumbnail = event["thumbnail"]
    captions, caption_failure = _caption_records(
        event_caption,
        "event_caption",
        thumbnail["artifact_id"] if thumbnail else None,
        whole_kind="event",
    )
    if detect_objects is not None and thumbnail is None:
        raise ValueError("detect_objects given, but this event has no thumbnail for it to describe")
    detections, crop_artifacts = _collect_detections(detect_objects, thumbnail["uri"]) if thumbnail else ([], {})
    if caption_failure is not None:
        raise caption_failure

    event_type = event["event_type"]
    label = event_type.replace(".", " ").replace("_", " ")
    visible_parts = [f"Detected event: {label} (confidence {event['confidence']:.2f})."]
    visible_parts.extend(dict.fromkeys(record["description"] for record in captions))
    object_labels = _detection_labels(detections)
    fused_caption = _labelled_sections(
        ("Visible", " ".join(visible_parts)),
        ("Objects", f"{', '.join(object_labels)}." if object_labels else None),
    )

    artifact_refs = [{**thumbnail, "kind": "thumbnail"}] if thumbnail else []
    artifact_refs.extend(_resolve_crop_refs(detections, crop_artifacts))
    _require_artifact_ranges_fit(artifact_refs)
    _require_detect_meta_fits(detect_objects)

    descriptor = {
        "event_id": event_id,
        "event_taxonomy": event["event_taxonomy"],
        "event_taxonomy_version": event["event_taxonomy_version"],
        "event_type": event_type,
        "confidence": event["confidence"],
        "source_pts_ns": event["source_pts_ns"],
        "detections": detections,
        "detect_objects_meta": _detect_objects_meta(detect_objects),
        "captions": captions,
        "profile": bundle["profile"],
        "event_execution": bundle["execution"],
    }

    return _moment(
        source,
        chunk_id=chunk_id,
        start_ns=start_ns,
        end_ns=end_ns,
        fused_caption=fused_caption,
        descriptor=descriptor,
        artifact_refs=artifact_refs,
        tool_contracts=tool_contracts,
        reproducibility="model_bound",
        discontinuity=source_range["discontinuity"],
    )


def _fuse_transcript_segment_chunk(bundle: dict, chunk_id: str) -> dict:
    """One ASR segment as its own moment, time-ranged by its own source_range - independent of frame
    sampling cadence, so an utterance is embedded exactly once regardless of how many frames it
    overlaps.
    """
    source = bundle["source"]
    segment = bundle["transcript_segment"]
    audio_artifact = bundle["audio_artifact"]
    execution = bundle["execution"]

    tool_contracts = _tool_contracts(("transcribe_audio", execution["tool_contract"]))

    evidence = segment["evidence"]
    source_range = evidence["source_range"]
    _require_valid_span(source_range["start_ns"], source_range["end_ns"], source)
    audio_artifact_id = evidence["artifact_id"]
    if audio_artifact["artifact_id"] != audio_artifact_id:
        raise ValueError(
            f"transcript_segment.evidence cites audio artifact {audio_artifact_id!r}, but the "
            f"bundle's audio_artifact is {audio_artifact['artifact_id']!r}"
        )
    segment_id = segment["segment_id"]

    language = segment["language"]
    if language is not None and not language_accepted(language):
        raise FusionSkipped(
            f"segment {segment_id!r} is in language {language!r}, which this deployment does not "
            f"index (accepted: {', '.join(sorted(config.ACCEPTED_LANGUAGES))})",
            "language_not_accepted",
        )
    text = segment["text"]
    if not text.strip():
        raise FusionSkipped(f"no transcript text for chunk {chunk_id} of {source['source_id']}")

    descriptor = {
        "segment_id": segment_id,
        "language": language,
        "confidence": segment["confidence"],
        "audio_artifact_id": audio_artifact_id,
        "transcription": {key: execution[key] for key in ("tool_contract", "model", "model_revision")},
    }

    artifact_refs = [{**audio_artifact, "kind": "audio"}]
    _require_artifact_ranges_fit(artifact_refs)

    return _moment(
        source,
        chunk_id=chunk_id,
        start_ns=source_range["start_ns"],
        end_ns=source_range["end_ns"],
        fused_caption=text,
        descriptor=descriptor,
        artifact_refs=artifact_refs,
        tool_contracts=tool_contracts,
        reproducibility=execution["reproducibility"],
        discontinuity=source_range["discontinuity"],
        language=language,
    )


def _detect_objects_meta(detect_objects: dict | None) -> dict | None:
    if not detect_objects:
        return None
    data = detect_objects["data"]
    return {
        "detection_profile_id": data["detection_profile_id"],
        "detection_profile_version": data["detection_profile_version"],
        "execution": detect_objects["execution"],
    }


def _caption_records(
    caption: dict | None,
    field: str,
    image_artifact_id: str | None,
    whole_kind: str,
) -> tuple[list[dict], UpstreamFailed | None]:
    """The observations of one caption_image result that describe this moment's own image.

    A caller attaches to each moment a copy of the batch result holding only the observations whose
    frame_artifact is its own image, so a bundle's size does not grow with the batch; one carrying
    another image's observations fails. An entry with no region describes the whole image; one with
    a region describes that part of it. A result with no data at all, or a failed entry for this
    image, is an upstream failure: the caption is unknown, not empty, so the moment is neither
    skipped nor indexed without it. It is returned rather than raised, so the caller can first
    report anything malformed elsewhere in the bundle. A result that never mentions this moment's
    image is a caller error that fails this bundle alone.

    Lineage is per call upstream (VisualExecutionLineage: "one model and one prompt describe every
    image in a batch"), so every record carries the result's own execution.
    """
    if caption is None:
        return [], None
    if image_artifact_id is None:
        raise ValueError(f"{field} given, but this moment has no image artifact for it to describe")
    data = caption["data"]
    if data is None:
        return [], UpstreamFailed(f"{field} carries no data ({_upstream_error(caption['status'], caption['error'])})")

    execution = caption["execution"] or {}
    lineage = caption_model_lineage(execution)
    whole: list[dict] = []
    regions: list[dict] = []
    matched_any = False
    foreign: list[str] = []
    failed: dict | None = None
    failed_retryable = False
    for observation in data["observations"]:
        if observation["frame_artifact"]["artifact_id"] != image_artifact_id:
            foreign.append(observation["frame_artifact"]["artifact_id"])
            continue
        matched_any = True
        if observation["status"] == "error":
            # A permanent failure is the one reported, so retryable is claimed only when every
            # failure of this image may pass on a repeat.
            permanent = not observation["error"]["retryable"]
            if failed is None or (permanent and failed_retryable):
                failed, failed_retryable = observation, not permanent
            continue
        description = observation["description"]
        if not description:
            raise ValueError(
                f"{field} observation {observation['observation_id']!r} succeeded but carries no description"
            )
        region = observation["region"]
        record = {
            "kind": "region" if region is not None else whole_kind,
            "observation_id": observation["observation_id"],
            "description": description,
            "confidence": observation["confidence"],
            "region": region,
            "evidence": observation["evidence"],
            "lineage": lineage,
            "tool_contract": execution.get("tool_contract"),
        }
        (regions if region is not None else whole).append(record)

    if not matched_any:
        raise ValueError(f"{field} has no observation of this moment's image {image_artifact_id!r}")
    if foreign:
        raise _foreign(field, "observations of other images", foreign, image_artifact_id)
    if failed is not None:
        return [], UpstreamFailed(
            f"{field} failed upstream for image {image_artifact_id!r} "
            f"({_upstream_error(failed['status'], failed['error'])})"
        )
    return whole + regions, None


def _collect_detections(
    detect_objects: dict | None,
    image_uri: str,
) -> tuple[list[dict], dict[str, dict]]:
    """The detections of this moment's own image, matched by its artifact URI, and their crops. The
    result must hold only that image's entry and the crops its detections name."""
    if detect_objects is None:
        return [], {}
    # Upstream sends data as null, beside an error, when the detection call itself failed or was
    # cancelled. The detector's output for this moment is then unknown rather than empty, so the
    # bundle is failed on its own instead of being indexed as if nothing had been detected.
    data = detect_objects["data"]
    if data is None:
        raise UpstreamFailed(
            f"detect_objects carries no data ({_upstream_error(detect_objects['status'], detect_objects['error'])})"
        )
    images = [image for image in data["images"] if image["artifact_uri"] == image_uri]
    if not images:
        raise ValueError("no detection images match this chunk")
    foreign = [image["artifact_uri"] for image in data["images"] if image["artifact_uri"] != image_uri]
    if foreign:
        raise _foreign("detect_objects", "detections of other images", foreign, image_uri)
    detections = [detection for image in images for detection in image["detections"]]
    named = {detection["crop_artifact_id"] for detection in detections}
    unnamed = [crop["artifact_id"] for crop in detect_objects["artifacts"] if crop["artifact_id"] not in named]
    if unnamed:
        raise _foreign(
            "detect_objects",
            "crop artifacts no detection of this image references",
            unnamed,
            image_uri,
        )
    crop_artifacts = {artifact["artifact_id"]: artifact for artifact in detect_objects["artifacts"]}
    return detections, crop_artifacts


def _resolve_crop_refs(detections: list[dict], crop_artifacts: dict[str, dict]) -> list[dict]:
    refs = []
    for detection in detections:
        crop_id = detection["crop_artifact_id"]
        if crop_id and crop_id in crop_artifacts:
            refs.append({**crop_artifacts[crop_id], "kind": "crop"})
    return refs
