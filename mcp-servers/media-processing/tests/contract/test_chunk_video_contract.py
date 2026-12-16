# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
from typing import cast

import pytest
from pydantic import ValidationError

from media_mcp.contracts.chunk import ChunkVideoRequest, ChunkVideoResult

RUNTIME_IMAGE = "intel/dlstreamer@sha256:2380ef0ae8564e63e07bb8764d198bddee0f872ac675f52f158989a1087b34cb"
SECOND = 1_000_000_000


def _chunk(index: int, start_ns: int, end_ns: int) -> dict[str, object]:
    identity = f"{index:064x}"
    return {
        "chunk_id": identity,
        "index": index,
        "source_range": {"start_ns": start_ns, "end_ns": end_ns},
        "frame_count": 30,
        "artifact": {
            "artifact_id": identity,
            "uri": f"workspace://artifacts/chunks/{identity}.mp4",
            "media_type": "video/mp4",
            "size_bytes": 62_991,
            "sha256": f"sha256:{identity}",
            "source_range": {"start_ns": start_ns, "end_ns": end_ns},
        },
    }


def _chunks() -> list[dict[str, object]]:
    return [_chunk(0, 0, SECOND), _chunk(1, SECOND, 2 * SECOND)]


def _chunk_result_payload(
    *,
    status: str,
    has_data: bool,
    has_error: bool,
    chunks: list[dict[str, object]] | None = None,
    **data_overrides: object,
) -> dict[str, object]:
    published = _chunks() if chunks is None else chunks
    first_range = cast(dict[str, int], published[0]["source_range"])
    last_range = cast(dict[str, int], published[-1]["source_range"])
    data = {
        "requested_chunk_duration_ns": SECOND,
        "requested_source_range": {"start_ns": 0, "end_ns": 2_021_333_333},
        "actual_source_range": {
            "start_ns": first_range["start_ns"],
            "end_ns": last_range["end_ns"],
        },
        "chunk_count": len(published),
        "final_chunk_is_short": False,
        "chunks": published,
    } | data_overrides
    return {
        "status": status,
        "operation_id": "operation-1",
        "source": {
            "uri": "workspace://inputs/chunk.mp4",
            "source_id": "source-1",
            "sha256": "b" * 64,
            "size_bytes": 161_517,
        },
        "data": data if has_data else None,
        "artifacts": ([chunk["artifact"] for chunk in published] if has_data else []),
        "warnings": [],
        "execution": {
            "tool_contract": "chunk_video@0.1.0",
            "pipeline": "gstreamer-video-chunk",
            "configuration": ("h264-remux-video-only-mp4-access-point-chunks-finite-video-poc-v1"),
            "reproducibility": "deterministic",
        },
        "pipeline": {
            "image": RUNTIME_IMAGE,
            "gstreamer": "1.28.2",
            "elements": [
                "filesrc",
                "qtdemux",
                "h264parse",
                "splitmuxsink",
                "mp4mux",
                "filesink",
            ],
        },
        "metrics": {
            "elapsed_ns": 123_456,
            "bus_outcome": "eos",
            "pipeline_final_state": "NULL",
            "chunk_count": len(published),
        },
        "error": (
            {
                "code": "UNSUPPORTED_MEDIA",
                "category": "media",
                "message": "The media source is not supported for chunking.",
                "retryable": False,
            }
            if has_error
            else None
        ),
    }


def test_chunk_manifest_maps_actual_to_source_time() -> None:
    """Every chunk records its measured range, its checksum, its identity, and how it was produced.

    This is the contract's whole claim: a caller can take any one chunk, know exactly which source
    interval it covers, verify its bytes, and reproduce it from the configuration identity — and the
    requested chunk duration stays beside the measured boundaries rather than replacing them.
    """

    result = ChunkVideoResult.model_validate(_chunk_result_payload(status="ok", has_data=True, has_error=False))

    assert result.data is not None
    assert result.data.container == "video/mp4"
    assert result.data.video_codec == "video/x-h264"
    assert result.data.audio_included is False
    assert result.data.re_encoded is False
    assert result.data.requested_chunk_duration_ns == SECOND
    # The request covers the whole source; the chunks cover what the video track holds, and the two
    # are separate fields rather than one rounded away.
    assert result.data.requested_source_range.end_ns == 2_021_333_333
    assert result.data.actual_source_range.start_ns == 0
    assert result.data.actual_source_range.end_ns == 2 * SECOND

    first, second = result.data.chunks
    assert first.source_range.time_domain == "source"
    assert first.source_range.end_ns == second.source_range.start_ns
    assert first.artifact.source_range == first.source_range
    assert first.artifact.immutable is True
    assert first.artifact.access_class == "workspace"
    assert first.artifact.sha256.startswith("sha256:")
    assert first.chunk_id == first.artifact.artifact_id
    assert second.chunk_id != first.chunk_id
    assert [chunk.artifact for chunk in result.data.chunks] == result.artifacts

    assert result.pipeline is not None
    assert result.pipeline.image == RUNTIME_IMAGE
    assert "splitmuxsink" in result.pipeline.elements
    assert result.execution.tool_contract == "chunk_video@0.1.0"
    assert result.execution.reproducibility == "deterministic"
    assert result.metrics.chunk_count == 2


def test_a_chunk_set_with_a_gap_or_an_overlap_is_rejected() -> None:
    """The coverage promise is enforced, so a service cannot publish a hole in it."""

    with pytest.raises(ValidationError):
        ChunkVideoResult.model_validate(
            _chunk_result_payload(
                status="ok",
                has_data=True,
                has_error=False,
                chunks=[_chunk(0, 0, SECOND), _chunk(1, 2 * SECOND, 3 * SECOND)],
            )
        )

    with pytest.raises(ValidationError):
        ChunkVideoResult.model_validate(
            _chunk_result_payload(
                status="ok",
                has_data=True,
                has_error=False,
                chunks=[
                    _chunk(0, 0, 2 * SECOND),
                    _chunk(1, SECOND, 3 * SECOND),
                ],
            )
        )


def test_the_reported_span_must_be_the_span_of_the_chunks() -> None:
    """A span nobody measured is the one number a caller cannot check for itself."""

    with pytest.raises(ValidationError):
        ChunkVideoResult.model_validate(
            _chunk_result_payload(
                status="ok",
                has_data=True,
                has_error=False,
                actual_source_range={"start_ns": 0, "end_ns": 2_021_333_333},
            )
        )


def test_a_short_final_chunk_must_be_declared_from_its_measured_length() -> None:
    """`final_chunk_is_short` is derived, so a wrong flag cannot travel beside right boundaries."""

    short = ChunkVideoResult.model_validate(
        _chunk_result_payload(
            status="ok",
            has_data=True,
            has_error=False,
            chunks=[_chunk(0, 0, SECOND), _chunk(1, SECOND, SECOND + 300_000_000)],
            final_chunk_is_short=True,
        )
    )
    assert short.data is not None
    assert short.data.final_chunk_is_short is True

    with pytest.raises(ValidationError):
        ChunkVideoResult.model_validate(
            _chunk_result_payload(
                status="ok",
                has_data=True,
                has_error=False,
                chunks=[
                    _chunk(0, 0, SECOND),
                    _chunk(1, SECOND, SECOND + 300_000_000),
                ],
                final_chunk_is_short=False,
            )
        )


def test_chunk_indexes_and_count_must_agree_with_the_published_set() -> None:
    with pytest.raises(ValidationError):
        ChunkVideoResult.model_validate(
            _chunk_result_payload(status="ok", has_data=True, has_error=False, chunk_count=3)
        )

    with pytest.raises(ValidationError):
        ChunkVideoResult.model_validate(
            _chunk_result_payload(
                status="ok",
                has_data=True,
                has_error=False,
                chunks=[_chunk(1, 0, SECOND), _chunk(0, SECOND, 2 * SECOND)],
            )
        )


@pytest.mark.parametrize(
    ("status", "has_data", "has_error"),
    [
        pytest.param("ok", True, False, id="ok"),
        pytest.param("partial", True, True, id="partial"),
        pytest.param("cancelled", False, True, id="cancelled"),
        pytest.param("error", False, True, id="error"),
    ],
)
def test_chunk_result_accepts_consistent_status_states(status: str, has_data: bool, has_error: bool) -> None:
    result = ChunkVideoResult.model_validate(
        _chunk_result_payload(status=status, has_data=has_data, has_error=has_error)
    )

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
def test_chunk_result_rejects_contradictory_status_states(status: str, has_data: bool, has_error: bool) -> None:
    with pytest.raises(ValidationError):
        ChunkVideoResult.model_validate(_chunk_result_payload(status=status, has_data=has_data, has_error=has_error))


def test_chunk_result_json_schema_preserves_strict_public_fields() -> None:
    schema = ChunkVideoResult.model_json_schema()
    data_schema = schema["$defs"]["ChunkVideoData"]
    chunk_schema = schema["$defs"]["VideoChunkRecord"]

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
        "re_encoded",
        "requested_chunk_duration_ns",
        "requested_source_range",
        "actual_source_range",
        "chunk_count",
        "final_chunk_is_short",
        "chunks",
    }
    assert chunk_schema["additionalProperties"] is False
    assert set(chunk_schema["properties"]) == {
        "chunk_id",
        "index",
        "source_range",
        "frame_count",
        "artifact",
    }


def test_a_chunk_request_defaults_to_the_frozen_five_minute_duration() -> None:
    """The envelope's own value is the default, and a caller may narrow it within bounds."""

    request = ChunkVideoRequest.model_validate(
        {
            "workspace_id": "workspace-1",
            "idempotency_key": "chunk-1",
            "source": {
                "uri": "workspace://inputs/chunk.mp4",
                "expected_sha256": "b" * 64,
            },
        }
    )

    assert request.options.target_chunk_duration_ns == 300_000_000_000
    assert request.execution.timeout_seconds == 300

    for rejected in (999_999_999, 900_000_000_001):
        with pytest.raises(ValidationError):
            ChunkVideoRequest.model_validate(
                {
                    "workspace_id": "workspace-1",
                    "idempotency_key": "chunk-1",
                    "source": {
                        "uri": "workspace://inputs/chunk.mp4",
                        "expected_sha256": "b" * 64,
                    },
                    "options": {"target_chunk_duration_ns": rejected},
                }
            )
