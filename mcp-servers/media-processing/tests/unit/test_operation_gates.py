# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Which tools the server puts behind one admission gate, read off the services `create_server` builds.

media-curation works a video's speech beside its frame windows because, in this server's wiring, the
media tools a job calls share one gate while captioning and transcription each hold a bound of their
own: no two calls of one job ever meet at a gate, so none is refused CAPACITY_EXCEEDED by its own job.
That is a property of the wiring, not of any one service's signature, so it is asserted on the gate
**instances** the built server's services hold. `GATES` is the expectation, the same map media-curation
keeps beside its fakes (`mcp-servers/media-curation/tests/fakes.py`).
"""

from typing import Any, cast

import pytest

from media_mcp.artifacts.workspace import WorkspaceArtifactStore
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.inference.endpoint import InferenceEndpoint
from media_mcp.mcp.server import (
    DetectionDependencies,
    InferenceDependencies,
    MediaAdapters,
    create_server,
)
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.caption_image import CaptionDependencies, CaptionImageService
from media_mcp.pipelines.detect_objects import DetectObjectsService
from media_mcp.pipelines.extract_audio import ExtractAudioService
from media_mcp.pipelines.probe import ProbeVideoService
from media_mcp.pipelines.sample_frames import SampleFramesService
from media_mcp.pipelines.transcribe_audio import TranscribeAudioService, TranscriptionDependencies
from media_mcp.sources.workspace import WorkspaceSourceResolver

pytestmark = pytest.mark.security

#: The gate each tool a curation job calls is admitted through.
GATES = {
    "probe_video": "media",
    "extract_audio": "media",
    "sample_frames": "media",
    "detect_objects": "media",
    "caption_image": "caption",
    "transcribe_audio": "transcribe",
}
_SERVICES: dict[str, type] = {
    "probe_video": ProbeVideoService,
    "extract_audio": ExtractAudioService,
    "sample_frames": SampleFramesService,
    "detect_objects": DetectObjectsService,
    "caption_image": CaptionImageService,
    "transcribe_audio": TranscribeAudioService,
}
#: Stands in for every adapter and model: building the server never calls one.
_UNUSED: Any = object()


def _built_gates(monkeypatch: pytest.MonkeyPatch, tmp_path, media_capacity: MediaOperationCapacity) -> dict:
    """Build the server with every tool a job calls, and return the gate each tool's service holds."""
    built: dict[str, Any] = {}
    for tool, service in _SERVICES.items():
        original = service.__init__

        def recording(self, *args, _tool=tool, _original=original, **kwargs) -> None:
            _original(self, *args, **kwargs)
            built[_tool] = self

        monkeypatch.setattr(service, "__init__", recording)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    endpoint = InferenceEndpoint(
        base_url="https://gateway.invalid/v1",
        api_key=None,
        vision_model="a-vision-model",
        transcribe_model="a-speech-model",
    )
    create_server(
        execution_context=LocalExecutionContextProvider().provision(
            VerifiedIdentity(principal_id="developer", tenant_id="local"), workspace
        ),
        source_resolver=WorkspaceSourceResolver(),
        media_discoverer=_UNUSED,
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(audio_extractor=_UNUSED, frame_sampler=_UNUSED),
        media_capacity=media_capacity,
        inference=InferenceDependencies(
            detection=DetectionDependencies(profiles={}, detector=_UNUSED),
            transcription=TranscriptionDependencies(endpoint=endpoint),
            caption=CaptionDependencies(endpoint=endpoint),
        ),
    )
    assert set(built) == set(GATES), "every tool a job calls was built"
    return {tool: cast(Any, service)._capacity for tool, service in built.items()}


def test_tools_share_a_gate_instance_exactly_when_a_curation_job_assumes_they_do(monkeypatch, tmp_path) -> None:
    media_capacity = MediaOperationCapacity(1)

    gates = _built_gates(monkeypatch, tmp_path, media_capacity)

    for tool, gate in gates.items():
        assert isinstance(gate, MediaOperationCapacity), tool
        assert (gate is media_capacity) == (GATES[tool] == "media"), tool
        for other, other_gate in gates.items():
            assert (gate is other_gate) == (GATES[tool] == GATES[other]), (tool, other)
