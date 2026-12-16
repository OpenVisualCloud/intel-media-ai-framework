# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
import pytest
from pydantic import ValidationError

from media_mcp.contracts.probe import ProbeVideoResult


def _probe_result_payload(*, status: str, has_data: bool, has_error: bool) -> dict[str, object]:
    return {
        "status": status,
        "operation_id": "operation-1",
        "source": None,
        "data": (
            {
                "container": "video/quicktime",
                "duration_ns": 2_000_000_000,
                "seekable": True,
                "has_audio": False,
                "video_streams": [],
                "audio_streams": [],
            }
            if has_data
            else None
        ),
        "warnings": [],
        "execution": {
            "tool_contract": "probe_video@0.1.0",
            "pipeline": "media-discoverer",
            "configuration": "finite-video-poc-v1",
            "reproducibility": "deterministic",
        },
        "metrics": {"elapsed_ns": 123_456},
        "error": (
            {
                "code": "MEDIA_CORRUPT",
                "category": "media",
                "message": "The media source is corrupt.",
                "retryable": False,
            }
            if has_error
            else None
        ),
    }


def test_probe_video_result_contains_source_and_execution_lineage() -> None:
    digest = "a" * 64

    result = ProbeVideoResult.model_validate(
        {
            "status": "ok",
            "operation_id": "operation-1",
            "source": {
                "uri": "workspace://inputs/clip.mp4",
                "source_id": f"sha256:{digest}",
                "sha256": digest,
                "size_bytes": 1024,
            },
            "data": {
                "container": "video/quicktime",
                "duration_ns": 2_000_000_000,
                "seekable": True,
                "has_audio": False,
                "video_streams": [
                    {
                        "index": 0,
                        "codec": "video/x-h264",
                        "width": 320,
                        "height": 240,
                        "frame_rate_numerator": 30,
                        "frame_rate_denominator": 1,
                        "pixel_aspect_ratio_numerator": 1,
                        "pixel_aspect_ratio_denominator": 1,
                        "variable_frame_rate": False,
                    }
                ],
                "audio_streams": [],
            },
            "warnings": [],
            "execution": {
                "tool_contract": "probe_video@0.1.0",
                "pipeline": "media-discoverer",
                "configuration": "finite-video-poc-v1",
                "reproducibility": "deterministic",
            },
            "metrics": {"elapsed_ns": 123_456},
            "error": None,
        }
    )

    assert result.status == "ok"
    assert result.source is not None
    assert result.source.source_id == f"sha256:{digest}"
    assert result.source.sha256 == digest
    assert result.data is not None
    assert result.data.video_streams[0].pixel_aspect_ratio_numerator == 1
    assert result.data.video_streams[0].pixel_aspect_ratio_denominator == 1
    assert result.execution.tool_contract == "probe_video@0.1.0"
    assert result.execution.pipeline == "media-discoverer"
    assert result.execution.configuration == "finite-video-poc-v1"
    assert result.metrics.elapsed_ns == 123_456


@pytest.mark.parametrize(
    ("status", "has_data", "has_error"),
    [
        pytest.param("ok", True, False, id="ok"),
        pytest.param("partial", True, True, id="partial"),
        pytest.param("cancelled", False, True, id="cancelled"),
        pytest.param("error", False, True, id="error"),
    ],
)
def test_probe_video_result_accepts_consistent_status_states(status: str, has_data: bool, has_error: bool) -> None:
    result = ProbeVideoResult.model_validate(
        _probe_result_payload(
            status=status,
            has_data=has_data,
            has_error=has_error,
        )
    )

    assert result.status == status


@pytest.mark.parametrize(
    ("status", "has_data", "has_error"),
    [
        pytest.param("ok", False, False, id="ok-without-data"),
        pytest.param("ok", False, True, id="ok-with-only-error"),
        pytest.param("ok", True, True, id="ok-with-data-and-error"),
        pytest.param("partial", False, False, id="partial-with-neither"),
        pytest.param("partial", True, False, id="partial-without-error"),
        pytest.param("partial", False, True, id="partial-without-data"),
        pytest.param("cancelled", False, False, id="cancelled-without-error"),
        pytest.param("cancelled", True, False, id="cancelled-with-only-data"),
        pytest.param("cancelled", True, True, id="cancelled-with-data-and-error"),
        pytest.param("error", False, False, id="error-without-error"),
        pytest.param("error", True, False, id="error-with-only-data"),
        pytest.param("error", True, True, id="error-with-data-and-error"),
    ],
)
def test_probe_video_result_rejects_contradictory_status_states(status: str, has_data: bool, has_error: bool) -> None:
    with pytest.raises(ValidationError):
        ProbeVideoResult.model_validate(
            _probe_result_payload(
                status=status,
                has_data=has_data,
                has_error=has_error,
            )
        )


def test_probe_video_result_json_schema_preserves_strict_public_fields() -> None:
    schema = ProbeVideoResult.model_json_schema()

    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {
        "status",
        "operation_id",
        "source",
        "data",
        "warnings",
        "execution",
        "metrics",
        "error",
    }
    assert schema["properties"]["status"]["enum"] == [
        "ok",
        "partial",
        "cancelled",
        "error",
    ]
