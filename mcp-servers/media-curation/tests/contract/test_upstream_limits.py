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
from media_mcp.contracts import audio, caption, detections, frames, probe, transcript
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


@pytest.mark.parametrize(
    ("budget", "model", "field"),
    [
        (limits.CAPTION_IMAGE_TIMEOUT_S, caption.CaptionImageExecution, "timeout_seconds"),
        (limits.TRANSCRIBE_AUDIO_TIMEOUT_S, transcript.TranscribeAudioExecution, "timeout_seconds"),
    ],
)
def test_the_hosted_model_budgets_are_ones_media_processing_accepts(budget, model, field):
    """caption_image and transcribe_audio compute their own deadline from the model's measured speed, and
    their cap is only the most a caller may ask for. A budget curation sends is kept to (the deadline is the
    shorter of the two), so it has to fall within the bounds rather than equal the cap."""
    assert _bound(model, field, "ge") <= budget <= _bound(model, field, "le")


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
