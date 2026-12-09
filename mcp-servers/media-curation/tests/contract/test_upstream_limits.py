# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Every bound restated in curation/limits.py, held to the constant it mirrors on either server."""

import ast
from pathlib import Path

import pytest

import media_mcp
import media_mcp.pipelines.caption_image as caption_pipeline
import media_mcp.pipelines.detect_objects as detect_pipeline
import media_mcp.pipelines.sample_frames as sample_pipeline
import media_mcp.pipelines.transcribe_audio as transcribe_pipeline
from curation import limits
from curation.plan import CaptionPlan, Plan, TranscriptPlan
from media_mcp.contracts import audio, caption, detections, frames, model_profile, probe, transcript
from media_mcp.contracts.frames import SampleFramesRequest
from media_mcp.pipelines.envelope import MAX_SOURCE_DURATION_NS
from search import config as search_config
from search import contracts as search_contracts
from tests.fakes import GATES


def _bound(model, field: str, kind: str):
    for item in model.model_fields[field].metadata:
        value = getattr(item, kind, None)
        if value is not None:
            return value
    raise AssertionError(f"{model.__name__}.{field} has no {kind} bound")


@pytest.mark.security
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
        (limits.MAX_BUNDLES_PER_CALL, search_contracts.MAX_BUNDLES_PER_CALL),
        (limits.MAX_BUNDLE_BYTES, search_contracts.MAX_BUNDLE_BYTES),
        (limits.MAX_JOB_ID_LENGTH, search_contracts.MAX_JOB_ID_LENGTH),
        (limits.MAX_MODEL_ID_LENGTH, search_contracts.MAX_MODEL_ID_LENGTH),
        (limits.CLASSIFICATIONS, search_contracts.CLASSIFICATIONS),
        (limits.EMBEDDING_MODEL_MISMATCH, search_contracts.EMBEDDING_MODEL_MISMATCH),
        (limits.MODEL_PROFILE_NAME_PATTERN, model_profile.MODEL_PROFILE_NAME_PATTERN),
        (limits.CAPTION_IMAGE_MAX_DEADLINE_S, caption.MAX_CAPTION_TIMEOUT_SECONDS),
        (limits.TRANSCRIBE_AUDIO_MAX_DEADLINE_S, transcript.MAX_TRANSCRIPTION_TIMEOUT_SECONDS),
    ],
)
def test_mirrored_constant_matches(mirrored, upstream):
    assert mirrored == upstream


@pytest.mark.security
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


@pytest.mark.security
@pytest.mark.parametrize(
    ("waited", "model"),
    [
        (limits.CAPTION_IMAGE_MAX_DEADLINE_S, caption.CaptionImageExecution),
        (limits.TRANSCRIBE_AUDIO_MAX_DEADLINE_S, transcript.TranscribeAudioExecution),
    ],
)
def test_curation_waits_as_long_as_the_longest_deadline_media_processing_computes(waited, model):
    """caption_image and transcribe_audio are sent no deadline and compute their own, which
    media-processing's configuration refuses to let exceed the most a caller may ask for. So that
    cap is the longest a job can be kept waiting, and the one curation waits for."""
    assert waited == _bound(model, "timeout_seconds", "le")
    assert model.model_fields["timeout_seconds"].default is None


@pytest.mark.security
@pytest.mark.parametrize(
    ("plan_step", "options"),
    [(CaptionPlan, caption.CaptionImageOptions), (TranscriptPlan, transcript.TranscribeAudioOptions)],
)
def test_a_plan_s_model_name_is_one_media_processing_accepts(plan_step, options):
    assert _bound(options, "model_profile", "pattern") == limits.MODEL_PROFILE_NAME_PATTERN
    assert _bound(plan_step, "model_profile", "pattern") == limits.MODEL_PROFILE_NAME_PATTERN


@pytest.mark.security
def test_a_plan_s_embedding_model_is_one_index_chunk_accepts():
    assert _bound(Plan, "embedding_model", "max_length") == search_contracts.MAX_MODEL_ID_LENGTH


@pytest.mark.security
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


def test_media_processing_holds_its_wiring_to_the_gates_a_job_assumes():
    """A job transcribes beside its frame windows because transcription and captioning hold bounds
    of their own, so they never meet sampling or detection at the shared gate.

    That is the server's wiring, so it is asserted where the server can be built:
    media-processing's `tests/unit/test_operation_gates.py` builds it with `create_server` and checks
    which tools' services hold one gate instance. This environment cannot import the server (it
    needs numpy), so this holds that test's expectation to the one this job is written against."""
    path = Path(media_mcp.__file__).resolve().parents[2] / "tests" / "unit" / "test_operation_gates.py"
    upstream = next(
        ast.literal_eval(node.value)
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.Assign) and any(getattr(target, "id", None) == "GATES" for target in node.targets)
    )
    assert upstream == {tool: gate for tool, gate in GATES.items() if gate != "search"}
