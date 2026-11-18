"""Every bound restated in curation/limits.py, held to the constant it mirrors on either server."""

import pytest

import media_mcp.pipelines.caption_image as caption_pipeline
import media_mcp.pipelines.detect_objects as detect_pipeline
import media_mcp.pipelines.sample_frames as sample_pipeline
import media_mcp.pipelines.transcribe_audio as transcribe_pipeline
from curation import limits
from media_mcp.contracts import audio, caption, detections, frames, probe, transcript
from media_mcp.contracts.frames import SampleFramesRequest
from media_mcp.pipelines.envelope import MAX_SOURCE_DURATION_NS
from search import config as search_config
from search import contracts as search_contracts


def _bound(model, field: str, kind: str):
    for item in model.model_fields[field].metadata:
        value = getattr(item, kind, None)
        if value is not None:
            return value
    raise AssertionError(f"{model.__name__}.{field} has no {kind} bound")


@pytest.mark.parametrize(
    ("mirrored", "upstream"),
    [
        (limits.MAX_SAMPLED_FRAMES, frames.MAX_SAMPLED_FRAMES),
        (limits.MAX_DETECT_IMAGES_PER_REQUEST, detections.MAX_IMAGES_PER_REQUEST),
        (limits.MAX_CAPTION_IMAGES_PER_REQUEST, caption.MAX_CAPTION_IMAGES_PER_REQUEST),
        (limits.MAX_AUDIO_PIECES_PER_RESULT, audio.MAX_AUDIO_PIECES_PER_RESULT),
        (limits.MIN_PIECE_DURATION_NS, audio.MIN_PIECE_DURATION_NS),
        (limits.MAX_PIECE_DURATION_NS, audio.MAX_PIECE_DURATION_NS),
        (limits.MAX_SOURCE_DURATION_NS, MAX_SOURCE_DURATION_NS),
        (limits.CAPTION_IMAGE_TIMEOUT_S, caption.MAX_CAPTION_TIMEOUT_SECONDS),
        (limits.TRANSCRIBE_AUDIO_TIMEOUT_S, transcript.MAX_TRANSCRIPTION_TIMEOUT_SECONDS),
        (limits.MAX_BUNDLES_PER_CALL, search_contracts.MAX_BUNDLES_PER_CALL),
        (limits.MAX_BUNDLE_BYTES, search_contracts.MAX_BUNDLE_BYTES),
        (limits.MAX_JOB_ID_LENGTH, search_contracts.MAX_JOB_ID_LENGTH),
        (limits.CLASSIFICATIONS, search_contracts.CLASSIFICATIONS),
    ],
)
def test_mirrored_constant_matches(mirrored, upstream):
    assert mirrored == upstream


@pytest.mark.parametrize(
    ("mirrored", "model", "field"),
    [
        (limits.PROBE_TIMEOUT_S, probe.ProbeExecution, "timeout_seconds"),
        (limits.SAMPLE_FRAMES_TIMEOUT_S, frames.SampleFramesExecution, "timeout_seconds"),
        (limits.DETECT_OBJECTS_TIMEOUT_S, detections.DetectObjectsExecution, "timeout_seconds"),
        (limits.EXTRACT_AUDIO_TIMEOUT_S, audio.ExtractAudioExecution, "timeout_seconds"),
    ],
)
def test_mirrored_deadline_is_the_upstream_cap(mirrored, model, field):
    assert mirrored == _bound(model, field, "le")


def test_idempotency_key_limit_matches():
    assert limits.MAX_IDEMPOTENCY_KEY_LENGTH == _bound(SampleFramesRequest, "idempotency_key", "max_length")


def test_search_accepts_every_tool_contract_the_job_indexes():
    produced = {
        sample_pipeline.TOOL_CONTRACT,
        caption_pipeline.TOOL_CONTRACT,
        detect_pipeline.TOOL_CONTRACT,
        transcribe_pipeline.TOOL_CONTRACT,
    }
    assert produced <= search_config.ACCEPTED_TOOL_CONTRACTS
