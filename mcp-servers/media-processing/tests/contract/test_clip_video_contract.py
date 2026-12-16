# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
import pytest
from pydantic import ValidationError

from media_mcp.contracts.clip import ClipVideoRequest, ClipVideoResult

RUNTIME_IMAGE = "intel/dlstreamer@sha256:2380ef0ae8564e63e07bb8764d198bddee0f872ac675f52f158989a1087b34cb"


def _clip_result_payload(*, status: str, has_data: bool, has_error: bool) -> dict[str, object]:
    return {
        "status": status,
        "operation_id": "operation-1",
        "source": {
            "uri": "workspace://inputs/clip.mp4",
            "source_id": "source-1",
            "sha256": "b" * 64,
            "size_bytes": 161_517,
        },
        "data": (
            {
                "start_alignment": "keyframe",
                "re_encoded": False,
                "frame_count": 45,
                "requested_source_range": {
                    "start_ns": 500_000_000,
                    "end_ns": 1_500_000_000,
                },
                "actual_source_range": {"start_ns": 0, "end_ns": 1_500_000_000},
                "start_drift_ns": -500_000_000,
            }
            if has_data
            else None
        ),
        "artifacts": (
            [
                {
                    "artifact_id": "a" * 64,
                    "uri": "workspace://artifacts/clips/" + "a" * 64 + ".mp4",
                    "media_type": "video/mp4",
                    "size_bytes": 94_382,
                    "sha256": "sha256:" + "c" * 64,
                    "source_range": {"start_ns": 0, "end_ns": 1_500_000_000},
                }
            ]
            if has_data
            else []
        ),
        "warnings": [],
        "execution": {
            "tool_contract": "clip_video@0.1.0",
            "pipeline": "gstreamer-video-clip",
            "configuration": "h264-remux-video-only-mp4-keyframe-start-finite-video-poc-v1",
            "reproducibility": "deterministic",
        },
        "pipeline": {
            "image": RUNTIME_IMAGE,
            "gstreamer": "1.28.2",
            "elements": [
                "filesrc",
                "qtdemux",
                "h264parse",
                "fakesink",
                "mp4mux",
                "filesink",
            ],
            "encoder": None,
        },
        "metrics": {
            "elapsed_ns": 123_456,
            "bus_outcome": "eos",
            "pipeline_final_state": "NULL",
        },
        "error": (
            {
                "code": "MEDIA_CORRUPT",
                "category": "media",
                "message": "The media pipeline failed.",
                "retryable": False,
            }
            if has_error
            else None
        ),
    }


def test_clip_result_preserves_requested_actual_ranges_and_lineage() -> None:
    """The half-open ranges, the measured drift, the artifact checksum, and the lineage.

    This is the contract's whole claim: a caller receives the range it asked for and the range it
    got as separate facts in source time, with an immutable checksummed artifact whose applicable
    range is the *actual* one, and with the pipeline that produced it named.
    """

    result = ClipVideoResult.model_validate(_clip_result_payload(status="ok", has_data=True, has_error=False))

    assert result.data is not None
    assert result.data.requested_source_range.time_domain == "source"
    assert result.data.requested_source_range.start_ns == 500_000_000
    assert result.data.requested_source_range.end_ns == 1_500_000_000
    # The start snapped back to the access point at zero, and the drift says so rather than the
    # actual range quietly agreeing with the request.
    assert result.data.actual_source_range.start_ns == 0
    assert result.data.start_drift_ns == -500_000_000
    assert result.data.container == "video/mp4"
    assert result.data.video_codec == "video/x-h264"
    assert result.data.audio_included is False
    assert result.data.re_encoded is False

    artifact = result.artifacts[0]
    assert artifact.media_type == "video/mp4"
    assert artifact.immutable is True
    assert artifact.access_class == "workspace"
    assert artifact.sha256.startswith("sha256:")
    assert artifact.source_range == result.data.actual_source_range

    assert result.pipeline is not None
    assert result.pipeline.image == RUNTIME_IMAGE
    assert result.pipeline.elements[0] == "filesrc"
    assert "mp4mux" in result.pipeline.elements
    assert result.pipeline.encoder is None
    assert result.execution.tool_contract == "clip_video@0.1.0"
    assert result.execution.reproducibility == "deterministic"


def test_a_re_encoded_clip_carries_its_encoder_and_bitrate_in_lineage() -> None:
    """Re-encoded bytes must be distinguishable from copied ones by reading the result."""

    payload = _clip_result_payload(status="ok", has_data=True, has_error=False)
    payload["data"] = {
        "start_alignment": "exact",
        "re_encoded": True,
        "frame_count": 18,
        "requested_source_range": {"start_ns": 1_200_000_000, "end_ns": 1_800_000_000},
        "actual_source_range": {"start_ns": 1_200_000_000, "end_ns": 1_800_000_000},
        "start_drift_ns": 0,
    }
    payload["pipeline"] = {
        "image": RUNTIME_IMAGE,
        "gstreamer": "1.28.2",
        "elements": ["filesrc", "qtdemux", "decodebin3", "openh264enc", "mp4mux"],
        "encoder": {"element": "openh264enc", "bitrate_bps": 500_432},
    }

    result = ClipVideoResult.model_validate(payload)

    assert result.data is not None
    assert result.data.re_encoded is True
    assert result.data.start_alignment == "exact"
    assert result.pipeline is not None
    assert result.pipeline.encoder is not None
    assert result.pipeline.encoder.element == "openh264enc"
    assert result.pipeline.encoder.bitrate_bps == 500_432


@pytest.mark.parametrize(
    ("start_alignment", "actual_start_ns", "start_drift_ns", "reason"),
    [
        pytest.param("keyframe", 0, 0, "drift-contradicts-the-ranges", id="echoed-drift"),
        pytest.param(
            "keyframe",
            700_000_000,
            200_000_000,
            "a-remux-cannot-start-late",
            id="keyframe-starting-after-the-request",
        ),
        pytest.param(
            "exact",
            300_000_000,
            -200_000_000,
            "an-exact-clip-cannot-start-early",
            id="exact-starting-before-the-request",
        ),
    ],
)
def test_clip_data_rejects_a_drift_that_contradicts_its_ranges(
    start_alignment: str, actual_start_ns: int, start_drift_ns: int, reason: str
) -> None:
    """A drift is a derived fact, so a service cannot report one the ranges disagree with."""

    payload = _clip_result_payload(status="ok", has_data=True, has_error=False)
    data = payload["data"]
    assert isinstance(data, dict)
    data["start_alignment"] = start_alignment
    data["actual_source_range"] = {
        "start_ns": actual_start_ns,
        "end_ns": 1_500_000_000,
    }
    data["start_drift_ns"] = start_drift_ns

    with pytest.raises(ValidationError):
        ClipVideoResult.model_validate(payload)


@pytest.mark.parametrize(
    ("status", "has_data", "has_error"),
    [
        pytest.param("ok", True, False, id="ok"),
        pytest.param("partial", True, True, id="partial"),
        pytest.param("cancelled", False, True, id="cancelled"),
        pytest.param("error", False, True, id="error"),
    ],
)
def test_clip_result_accepts_consistent_status_states(status: str, has_data: bool, has_error: bool) -> None:
    result = ClipVideoResult.model_validate(_clip_result_payload(status=status, has_data=has_data, has_error=has_error))

    assert result.status == status


@pytest.mark.parametrize(
    ("status", "has_data", "has_error"),
    [
        pytest.param("ok", False, False, id="ok-without-data"),
        pytest.param("ok", True, True, id="ok-with-data-and-error"),
        pytest.param("partial", True, False, id="partial-without-error"),
        pytest.param("cancelled", True, True, id="cancelled-with-data-and-error"),
        pytest.param("error", True, False, id="error-with-only-data"),
    ],
)
def test_clip_result_rejects_contradictory_status_states(status: str, has_data: bool, has_error: bool) -> None:
    with pytest.raises(ValidationError):
        ClipVideoResult.model_validate(_clip_result_payload(status=status, has_data=has_data, has_error=has_error))


def test_clip_result_json_schema_preserves_strict_public_fields() -> None:
    schema = ClipVideoResult.model_json_schema()
    data_schema = schema["$defs"]["ClipVideoData"]

    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {
        "status",
        "operation_id",
        "source",
        "data",
        "artifacts",
        "warnings",
        "execution",
        "pipeline",
        "metrics",
        "error",
    }
    assert data_schema["additionalProperties"] is False
    assert set(data_schema["properties"]) == {
        "container",
        "video_codec",
        "audio_included",
        "start_alignment",
        "re_encoded",
        "frame_count",
        "requested_source_range",
        "actual_source_range",
        "start_drift_ns",
    }
    assert data_schema["properties"]["start_alignment"]["enum"] == ["keyframe", "exact"]


def test_a_clip_request_defaults_to_keyframe_alignment() -> None:
    """The cheap, lossless mode is the default; exactness is asked for explicitly."""

    request = ClipVideoRequest.model_validate(
        {
            "workspace_id": "workspace-1",
            "idempotency_key": "clip-1",
            "source": {
                "uri": "workspace://inputs/clip.mp4",
                "expected_sha256": "b" * 64,
            },
            "options": {"source_range": {"start_ns": 500_000_000, "end_ns": 1_500_000_000}},
        }
    )

    assert request.options.start_alignment == "keyframe"
    assert request.execution.timeout_seconds == 300

    with pytest.raises(ValidationError):
        ClipVideoRequest.model_validate(
            {
                "workspace_id": "workspace-1",
                "idempotency_key": "clip-1",
                "source": {
                    "uri": "workspace://inputs/clip.mp4",
                    "expected_sha256": "b" * 64,
                },
                "options": {
                    "source_range": {"start_ns": 0, "end_ns": 1_000_000_000},
                    "start_alignment": "smart",
                },
            }
        )
