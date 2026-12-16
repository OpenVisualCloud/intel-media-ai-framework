# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
import pytest
from pydantic import ValidationError

from media_mcp.contracts.probe import ProbeAudioData, ProbeAudioResult, ProbeAudioStream


def _audio_data() -> dict[str, object]:
    return {
        "container": "video/quicktime, variant=(string)iso",
        "duration_ns": 2_021_111_111,
        "seekable": True,
        "has_video": False,
        "audio_streams": [
            {
                "index": 0,
                "codec": "audio/mpeg, mpegversion=(int)4",
                "channels": 2,
                "sample_rate_hz": 48_000,
                "bitrate_bps": 127_872,
            }
        ],
    }


def _probe_result_payload(*, status: str, has_data: bool, has_error: bool) -> dict[str, object]:
    return {
        "status": status,
        "operation_id": "operation-1",
        "source": None,
        "data": _audio_data() if has_data else None,
        "warnings": [],
        "execution": {
            "tool_contract": "probe_audio@0.1.0",
            "pipeline": "media-discoverer",
            "configuration": "finite-video-poc-v1",
            "reproducibility": "deterministic",
        },
        "metrics": {"elapsed_ns": 123_456},
        "error": (
            {
                "code": "NO_AUDIO_STREAM",
                "category": "media",
                "message": "The media source does not contain an audio stream.",
                "retryable": False,
            }
            if has_error
            else None
        ),
    }


def test_probe_audio_result_contains_source_and_execution_lineage() -> None:
    digest = "b" * 64

    result = ProbeAudioResult.model_validate(
        _probe_result_payload(status="ok", has_data=True, has_error=False)
        | {
            "source": {
                "uri": "workspace://inputs/track.m4a",
                "source_id": f"sha256:{digest}",
                "sha256": digest,
                "size_bytes": 33_488,
            }
        }
    )

    assert result.status == "ok"
    assert result.source is not None
    assert result.source.source_id == f"sha256:{digest}"
    assert result.data is not None
    assert result.data.duration_ns == 2_021_111_111
    assert result.data.has_video is False
    assert result.data.audio_streams[0].sample_rate_hz == 48_000
    assert result.data.audio_streams[0].bitrate_bps == 127_872
    assert result.execution.tool_contract == "probe_audio@0.1.0"
    assert result.execution.pipeline == "media-discoverer"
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
def test_probe_audio_result_accepts_consistent_status_states(status: str, has_data: bool, has_error: bool) -> None:
    result = ProbeAudioResult.model_validate(
        _probe_result_payload(status=status, has_data=has_data, has_error=has_error)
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
def test_probe_audio_result_rejects_contradictory_status_states(status: str, has_data: bool, has_error: bool) -> None:
    with pytest.raises(ValidationError):
        ProbeAudioResult.model_validate(_probe_result_payload(status=status, has_data=has_data, has_error=has_error))


def test_probe_audio_stream_reports_an_unknown_rate_as_null() -> None:
    """An absent channel count, sample rate, or bitrate is null, never a usable zero.

    The adapter is what converts the container's unreported `0`; this pins that the contract
    accepts the null it produces, so nothing downstream needs a sentinel.
    """

    stream = ProbeAudioStream.model_validate(
        {
            "index": 1,
            "codec": "audio/mpeg, mpegversion=(int)4",
            "channels": None,
            "sample_rate_hz": None,
            "bitrate_bps": None,
        }
    )

    assert (stream.channels, stream.sample_rate_hz, stream.bitrate_bps) == (
        None,
        None,
        None,
    )


def test_probe_audio_data_rejects_the_video_probe_shape() -> None:
    """`probe_audio` and `probe_video` return different data shapes, and neither accepts the other.

    `has_audio` is meaningless here — a source with no audio stream is refused with
    `NO_AUDIO_STREAM` rather than reported — so a payload carrying it is a copied video result,
    which strict contract models reject rather than silently ignore.
    """

    with pytest.raises(ValidationError):
        ProbeAudioData.model_validate(_audio_data() | {"has_audio": True})


def test_probe_audio_result_json_schema_preserves_strict_public_fields() -> None:
    schema = ProbeAudioResult.model_json_schema()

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
    definitions = schema["$defs"]
    assert set(definitions["ProbeAudioData"]["properties"]) == {
        "container",
        "duration_ns",
        "seekable",
        "has_video",
        "audio_streams",
    }
    assert set(definitions["ProbeAudioStream"]["properties"]) == {
        "index",
        "codec",
        "channels",
        "sample_rate_hz",
        "bitrate_bps",
    }
    assert definitions["ProbeAudioStream"]["additionalProperties"] is False
