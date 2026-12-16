# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
from pydantic import ValidationError

from media_mcp.contracts.audio import ExtractAudioResult


def test_audio_artifact_has_checksum_time_range_and_lineage() -> None:
    digest = "a" * 64
    artifact_digest = "b" * 64
    payload = {
        "status": "ok",
        "operation_id": "operation-1",
        "source": {
            "uri": "workspace://inputs/clip.mp4",
            "source_id": f"sha256:{digest}",
            "sha256": digest,
            "size_bytes": 1024,
        },
        "data": {
            "sample_rate_hz": 16_000,
            "channels": 1,
            "sample_format": "S16LE",
            "piece_count": 1,
            "requested_piece_duration_ns": 120_000_000_000,
            "piece_duration_ns": 120_000_000_000,
            "overlap_ns": 60_000_000_000,
            "requested_source_range": {
                "start_ns": 500_000_000,
                "end_ns": 1_500_000_000,
            },
            "actual_source_range": {
                "start_ns": 500_000_000,
                "end_ns": 1_500_000_000,
            },
        },
        "artifacts": [
            {
                "artifact_id": "artifact-1",
                "uri": "workspace://artifacts/audio/artifact-1.wav",
                "media_type": "audio/wav",
                "size_bytes": 32_044,
                "sha256": f"sha256:{artifact_digest}",
                "source_range": {
                    "start_ns": 500_000_000,
                    "end_ns": 1_500_000_000,
                },
                "access_class": "workspace",
                "immutable": True,
            }
        ],
        "warnings": [],
        "execution": {
            "tool_contract": "extract_audio@0.1.0",
            "pipeline": "gstreamer-audio-extraction",
            "configuration": "pcm-s16le-mono-16000-finite-video-poc-v1",
            "reproducibility": "deterministic",
        },
        "pipeline": {
            "image": "intel/dlstreamer@sha256:" + "c" * 64,
            "gstreamer": "1.28.2",
            "elements": ["filesrc", "qtdemux", "wavenc"],
        },
        "metrics": {
            "elapsed_ns": 123_456,
            "bus_outcome": "eos",
            "pipeline_final_state": "NULL",
        },
        "error": None,
    }

    result = ExtractAudioResult.model_validate(payload)

    assert result.data is not None
    assert result.artifacts[0].sha256 == f"sha256:{artifact_digest}"
    assert result.artifacts[0].source_range == result.data.actual_source_range
    assert result.artifacts[0].access_class == "workspace"
    assert result.execution.configuration == ("pcm-s16le-mono-16000-finite-video-poc-v1")
    assert result.pipeline is not None
    assert result.pipeline.gstreamer == "1.28.2"

    payload["artifacts"][0]["uri"] = "/tmp/private/audio.wav"
    with pytest.raises(ValidationError):
        ExtractAudioResult.model_validate(payload)
