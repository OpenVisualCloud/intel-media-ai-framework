# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
import pytest
from pydantic import ValidationError

from media_mcp.contracts.frames import SampleFramesRequest, SampleFramesResult


def _request_payload() -> dict[str, object]:
    return {
        "workspace_id": "ws_example",
        "idempotency_key": "sample-operation",
        "source": {
            "uri": "workspace://inputs/clip.mp4",
            "expected_sha256": "0" * 64,
        },
        "options": {
            "source_range": {"start_ns": 0, "end_ns": 2_000_000_000},
            "interval_ns": 500_000_000,
            "max_frames": 4,
        },
    }


def _result_payload(*, status: str, has_data: bool, has_error: bool) -> dict[str, object]:
    return {
        "status": status,
        "operation_id": "operation-1",
        "source": None,
        "data": (
            {
                "requested_source_range": {"start_ns": 0, "end_ns": 2_000_000_000},
                "actual_source_range": {"start_ns": 0, "end_ns": 2_000_000_000},
                "mode": "interval",
                "interval_ns": 500_000_000,
                "max_frames": 4,
                "stream_index": 0,
                "truncated": False,
                "frames": [
                    {
                        "frame_id": "frame-1",
                        "target_pts_ns": 0,
                        "is_access_point": None,
                        "source_pts_ns": 0,
                        "source_duration_ns": 33_333_333,
                        "width": 320,
                        "height": 240,
                        "artifact": {
                            "artifact_id": "artifact-1",
                            "uri": "workspace://artifacts/frames/artifact-1.jpg",
                            "media_type": "image/jpeg",
                            "size_bytes": 4_096,
                            "sha256": "sha256:" + "b" * 64,
                            "source_range": {
                                "start_ns": 0,
                                "end_ns": 33_333_333,
                            },
                        },
                        "evidence": {
                            "source_id": "sha256:" + "a" * 64,
                            "artifact_id": "artifact-1",
                            "source_pts_ns": 0,
                        },
                    }
                ],
            }
            if has_data
            else None
        ),
        "warnings": [],
        "execution": {
            "tool_contract": "sample_frames@0.1.0",
            "pipeline": "gstreamer-frame-sampling",
            "configuration": "jpeg-frames-finite-video-poc-v1",
            "reproducibility": "deterministic",
        },
        "pipeline": None,
        "metrics": {"elapsed_ns": 123_456},
        "error": (
            {
                "code": "FRAME_NOT_FOUND",
                "category": "media",
                "message": "No frame was found at the requested time.",
                "retryable": False,
            }
            if has_error
            else None
        ),
    }


@pytest.mark.parametrize(
    ("missing_field", "invalid_value"),
    [
        ("source_range", None),
        ("interval_ns", None),
        ("max_frames", None),
        ("max_frames", 0),
        ("max_frames", 129),
    ],
)
def test_sample_frames_requires_finite_bounds(missing_field, invalid_value) -> None:
    payload = _request_payload()
    options = payload["options"]
    assert isinstance(options, dict)
    if invalid_value is None:
        options.pop(missing_field)
    else:
        options[missing_field] = invalid_value

    with pytest.raises(ValidationError):
        SampleFramesRequest.model_validate(payload)


def test_each_mode_requires_only_its_own_parameter() -> None:
    """`interval_ns` belongs to one mode, and the other refuses it rather than ignoring it.

    A silently ignored request field is the failure this guards: a caller who passes an interval in
    `keyframe` mode has asked for something the mode cannot honour, and accepting the request would
    return frames chosen by a rule they did not ask for.
    """
    missing_interval = _request_payload()
    interval_options = missing_interval["options"]
    assert isinstance(interval_options, dict)
    interval_options.pop("interval_ns")
    with pytest.raises(ValidationError):
        SampleFramesRequest.model_validate(missing_interval)

    refused_interval = _request_payload()
    keyframe_options = refused_interval["options"]
    assert isinstance(keyframe_options, dict)
    keyframe_options["mode"] = "keyframe"
    with pytest.raises(ValidationError):
        SampleFramesRequest.model_validate(refused_interval)

    keyframe_options.pop("interval_ns")
    accepted = SampleFramesRequest.model_validate(refused_interval)
    assert accepted.options.mode == "keyframe"
    assert accepted.options.interval_ns is None

    explicit_interval = _request_payload()
    explicit_options = explicit_interval["options"]
    assert isinstance(explicit_options, dict)
    explicit_options["mode"] = "interval"
    assert SampleFramesRequest.model_validate(explicit_interval).options.mode == "interval"


def test_sample_frames_refuses_the_unadmitted_stride_mode() -> None:
    """`frame_stride` was proposed and declined, so both spellings of it stay refused."""
    unadmitted_mode = _request_payload()
    mode_options = unadmitted_mode["options"]
    assert isinstance(mode_options, dict)
    mode_options["mode"] = "frame_stride"
    with pytest.raises(ValidationError):
        SampleFramesRequest.model_validate(unadmitted_mode)

    unadmitted_field = _request_payload()
    field_options = unadmitted_field["options"]
    assert isinstance(field_options, dict)
    field_options["frame_stride"] = 5
    with pytest.raises(ValidationError):
        SampleFramesRequest.model_validate(unadmitted_field)


def test_sample_frames_rejects_discontinuous_or_extra_options() -> None:
    discontinuous = _request_payload()
    options = discontinuous["options"]
    assert isinstance(options, dict)
    source_range = options["source_range"]
    assert isinstance(source_range, dict)
    source_range["discontinuity"] = True
    with pytest.raises(ValidationError):
        SampleFramesRequest.model_validate(discontinuous)

    extra = _request_payload()
    extra_options = extra["options"]
    assert isinstance(extra_options, dict)
    extra_options["representative"] = True
    with pytest.raises(ValidationError):
        SampleFramesRequest.model_validate(extra)


@pytest.mark.parametrize(
    ("status", "has_data", "has_error"),
    [
        pytest.param("ok", True, False, id="ok"),
        pytest.param("partial", True, True, id="partial"),
        pytest.param("cancelled", False, True, id="cancelled"),
        pytest.param("error", False, True, id="error"),
    ],
)
def test_sample_frames_result_accepts_consistent_status_states(status: str, has_data: bool, has_error: bool) -> None:
    result = SampleFramesResult.model_validate(_result_payload(status=status, has_data=has_data, has_error=has_error))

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
def test_sample_frames_result_rejects_contradictory_status_states(status: str, has_data: bool, has_error: bool) -> None:
    with pytest.raises(ValidationError):
        SampleFramesResult.model_validate(_result_payload(status=status, has_data=has_data, has_error=has_error))


def test_keyframe_mode_results_carry_nulls_where_no_instant_was_requested() -> None:
    """The whole keyframe-mode result shape, including every field that became nullable.

    `target_pts_ns` and `interval_ns` are null because this mode names no instants, and
    `is_access_point` is true because it selects on exactly that. A `truncated` prefix is the
    normal shape here rather than an exception, so it is pinned as accepted.
    """
    payload = _result_payload(status="ok", has_data=True, has_error=False)
    data = payload["data"]
    assert isinstance(data, dict)
    data["mode"] = "keyframe"
    data["interval_ns"] = None
    data["truncated"] = True
    frames = data["frames"]
    assert isinstance(frames, list)
    frame = frames[0]
    assert isinstance(frame, dict)
    frame["target_pts_ns"] = None
    frame["is_access_point"] = True

    result = SampleFramesResult.model_validate(payload)

    assert result.data is not None
    assert result.data.mode == "keyframe"
    assert result.data.interval_ns is None
    assert result.data.truncated is True
    assert result.data.frames[0].target_pts_ns is None
    assert result.data.frames[0].is_access_point is True


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("mode", "frame_stride", id="unadmitted-mode"),
        pytest.param("interval_ns", 0, id="non-positive-interval"),
        pytest.param("max_frames", 129, id="over-the-ceiling"),
        pytest.param("truncated", None, id="unknown-truncation"),
        pytest.param("frame_stride", 5, id="unadmitted-field"),
    ],
)
def test_sample_frames_result_refuses_unsupported_selection_reports(field, value) -> None:
    payload = _result_payload(status="ok", has_data=True, has_error=False)
    data = payload["data"]
    assert isinstance(data, dict)
    data[field] = value

    with pytest.raises(ValidationError):
        SampleFramesResult.model_validate(payload)


def test_sample_frames_result_json_schema_preserves_strict_public_fields() -> None:
    schema = SampleFramesResult.model_json_schema()
    sampled_frame_schema = schema["$defs"]["SampledFrame"]
    data_schema = schema["$defs"]["SampleFramesData"]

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
    assert schema["properties"]["status"]["enum"] == [
        "ok",
        "partial",
        "cancelled",
        "error",
    ]
    assert sampled_frame_schema["additionalProperties"] is False
    assert set(sampled_frame_schema["properties"]) == {
        "frame_id",
        "target_pts_ns",
        "is_access_point",
        "source_pts_ns",
        "source_duration_ns",
        "width",
        "height",
        "artifact",
        "evidence",
    }
    # `frame_stride` is absent from both halves of the contract because the mode was declined, and
    # this is the assertion that keeps it absent.
    assert data_schema["additionalProperties"] is False
    assert set(data_schema["properties"]) == {
        "requested_source_range",
        "actual_source_range",
        "mode",
        "interval_ns",
        "max_frames",
        "stream_index",
        "truncated",
        "frames",
    }
    assert data_schema["properties"]["mode"]["enum"] == ["interval", "keyframe"]
    assert data_schema["properties"]["frames"]["maxItems"] == 128
    assert schema["properties"]["artifacts"]["maxItems"] == 128
