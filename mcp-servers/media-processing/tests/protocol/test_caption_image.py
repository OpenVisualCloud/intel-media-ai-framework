# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`caption_image` end to end, over a faked HTTP transport and real published frames.

**The transport is what is faked, never the client.** What this file establishes is that the tool is
advertised honestly, that a batch's outcome survives translation through MCP unchanged, and that the one
`partial` envelope in this server reaches a client as a handled call carrying both halves — and **not**
that the real endpoint accepts any of it. Faked-transport and real-endpoint evidence never merge.

The frames are published through the real artifact store, the way `sample_frames` publishes one, because
the instant each description cites comes from that recorded provenance rather than from the request.
"""
# pylint: disable=too-many-lines,duplicate-code  # one tool's cases; the truth-table check mirrors transcribe_audio's

import base64
import json
from dataclasses import replace
from hashlib import sha256
from itertools import product
from pathlib import PurePosixPath

import anyio
import cv2
import httpx2
import numpy as np
import pytest
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError
from mcp.client import Client
from mcp.types import TextResourceContents

from media_mcp.artifacts.provenance import ArtifactOrigin
from media_mcp.artifacts.workspace import ArtifactPublication, WorkspaceArtifactStore
from media_mcp.composition import build_server
from media_mcp.configuration import ServerConfiguration
from media_mcp.contracts.artifact import SourceTimeRange
from media_mcp.contracts.caption import (
    DEFAULT_CAPTION_PROMPT_PROFILE,
    FIRST_CAPTION_PROMPT_PROFILE,
    MAX_CAPTION_IMAGES_PER_REQUEST,
    MAX_CAPTION_TIMEOUT_SECONDS,
    CaptionImageRef,
    CaptionImageRequest,
    CaptionImageResult,
)
from media_mcp.contracts.common import SourceIdentity
from media_mcp.contracts.detections import NormalizedBox
from media_mcp.contracts.model_profile import MODEL_PROFILE_NAME_PATTERN
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.inference.client import VISION_CONTRACT_VERSION, HttpInferenceClient
from media_mcp.inference.endpoint import HostedModel, InferenceEndpoint
from media_mcp.inference.prompts import (
    DENSE_CAPTION_TEXT,
    FLORENCE_DENSE_CAPTION_TASK,
    caption_prompt_profile,
    vision_family,
)
from media_mcp.inference.speed import Observation, SpeedBook, speed_key
from media_mcp.mcp.server import MODEL_PROFILES_URI, InferenceDependencies, create_server
from media_mcp.pipelines.caption_image import (
    MODEL_PROFILE,
    TOOL_CONTRACT,
    CaptionDependencies,
    CaptionImageService,
)
from media_mcp.sources.workspace import WorkspaceSourceResolver

PROTOCOL_VERSION = "2026-07-28"

FIRST_FRAME_NS = 42_033_333_333
SECOND_FRAME_NS = 42_533_333_333
FRAME_DURATION_NS = 33_333_333
VISION_MODEL = "a-vision-model"
#: A real, tiny JPEG, so a region can be cut out of it; a frame's name is appended after its end marker,
#: which a decoder ignores and a fake gateway reads back.
JPEG_BYTES = cv2.imencode(".jpg", np.full((36, 64, 3), 128, dtype=np.uint8))[1].tobytes()


def _context(tmp_path):
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir(parents=True, exist_ok=True)
    return LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )


def _source(source_id: str = "c2" * 32) -> SourceIdentity:
    return SourceIdentity(
        uri="workspace://inputs/basketball.mp4",
        source_id=f"sha256:{source_id}",
        sha256=source_id,
        size_bytes=48_221_904,
    )


async def _publish_frame(
    store,
    context,
    *,
    name: str = "af_frame_0001",
    start_ns: int = FIRST_FRAME_NS,
    media_type: str = "image/jpeg",
    source: SourceIdentity | None = None,
    region: dict[str, float] | None = None,
) -> CaptionImageRef:
    async with store.stage(context) as staged:
        staged.path.write_bytes(JPEG_BYTES + name.encode())
        (stored,) = await store.finalize_many(
            context,
            (
                ArtifactPublication(
                    staged=staged,
                    relative_path=PurePosixPath("frames", f"{name}.jpg"),
                    origin=ArtifactOrigin(
                        artifact_id=name,
                        media_type=media_type,
                        source_range=SourceTimeRange(start_ns=start_ns, end_ns=start_ns + FRAME_DURATION_NS),
                        source=source or _source(),
                        tool_contract="sample_frames@0.1.0",
                    ),
                ),
            ),
        )
    return CaptionImageRef.model_validate(
        {
            "artifact_uri": stored.uri,
            "expected_sha256": f"sha256:{stored.sha256}",
            "region": region,
        }
    )


def _reply(text: str, *, model: str = VISION_MODEL) -> dict:
    return {
        "model": model,
        "choices": [{"message": {"role": "assistant", "content": text}}],
    }


def _endpoint(**overrides: object) -> InferenceEndpoint:
    values: dict[str, object] = {
        "base_url": "https://gateway.invalid/v1",
        "api_key": "secret-key",
        "vision_model": VISION_MODEL,
        "transcribe_model": None,
        "timeout_seconds": 60.0,
    }
    values.update(overrides)
    return InferenceEndpoint(**values)  # type: ignore[arg-type]


class _Gateway:
    """A faked HTTP transport plus the factory that puts a real client in front of it."""

    def __init__(self, *responses: httpx2.Response, endpoint: InferenceEndpoint | None = None) -> None:
        self._responses = list(responses) or [httpx2.Response(200, json=_reply("A rim and a ball."))]
        self.endpoint = endpoint or _endpoint()
        self.requests: list[httpx2.Request] = []
        self.clients_opened = 0

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self._responses[min(len(self.requests) - 1, len(self._responses) - 1)]

    def open_client(self, endpoint: InferenceEndpoint) -> HttpInferenceClient:
        self.clients_opened += 1
        return HttpInferenceClient(endpoint, transport=httpx2.MockTransport(self._handle))

    @property
    def only_request(self) -> httpx2.Request:
        assert len(self.requests) == 1, f"expected one request, got {len(self.requests)}"
        return self.requests[0]

    def dependencies(self) -> CaptionDependencies:
        return CaptionDependencies(endpoint=self.endpoint, open_client=self.open_client)


def _service(context, gateway: _Gateway) -> CaptionImageService:
    return CaptionImageService(
        execution_context=context,
        caption=gateway.dependencies(),
        idempotency_repository=InMemoryIdempotencyRepository(),
    )


def _server(context, gateway: _Gateway):
    return create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        inference=InferenceDependencies(caption=gateway.dependencies()),
    )


def _payload(*images: CaptionImageRef, key: str = "call-1", **options) -> dict[str, object]:
    payload: dict[str, object] = {
        "idempotency_key": key,
        "images": [image.model_dump() for image in images],
    }
    if options:
        payload["options"] = options
    return payload


def _request(context, *images: CaptionImageRef, key: str = "call-1", **options):
    return CaptionImageRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            **_payload(*images, key=key, **options),
        }
    )


@pytest.mark.anyio
async def test_caption_image_is_discoverable_and_its_schema_is_honest(tmp_path) -> None:
    """Read from a live server, because the SDK derives the schema and a copy could disagree."""
    context = _context(tmp_path)

    async with Client(_server(context, _Gateway()), mode=PROTOCOL_VERSION) as client:
        listing = await client.list_tools()

    tools = {tool.name: tool for tool in listing.tools}
    assert "caption_image" in tools
    advertised = tools["caption_image"]
    assert advertised.annotations is not None
    # It publishes nothing, so read-only is the honest annotation and a client need not prompt.
    assert advertised.annotations.read_only_hint is True
    assert advertised.annotations.idempotent_hint is True
    assert advertised.annotations.open_world_hint is True
    schema = advertised.input_schema
    assert set(schema["required"]) == {"idempotency_key", "images"}
    assert "workspace_id" not in schema.get("required", [])
    # The batch bound has to be advertised, not only enforced: a refusal a caller cannot see coming is
    # a refusal it will keep hitting.
    assert schema["properties"]["images"]["maxItems"] == MAX_CAPTION_IMAGES_PER_REQUEST
    assert schema["properties"]["images"]["minItems"] == 1
    definitions = schema["$defs"]
    # Optional: omitted, the deadline is computed from the model's measured speed on this machine.
    timeout = definitions["CaptionImageExecution"]["properties"]["timeout_seconds"]
    assert timeout["default"] is None
    assert timeout["anyOf"][0]["maximum"] == MAX_CAPTION_TIMEOUT_SECONDS == 3600
    assert (
        definitions["CaptionImageRef"]["properties"]["artifact_uri"]["pattern"]
        == r"^workspace://artifacts(/[A-Za-z0-9][A-Za-z0-9._-]*)+$"
    )
    # There is no prompt argument, only an alias: raw text must not be reachable through the schema. The
    # model is chosen the same way, by a name the operator configured, never a raw identifier or a URL.
    options = definitions["CaptionImageOptions"]["properties"]
    assert set(options) == {"prompt_profile", "model_profile"}
    assert options["model_profile"]["anyOf"][0]["pattern"] == MODEL_PROFILE_NAME_PATTERN
    assert "model_profile" not in definitions["CaptionImageOptions"].get("required", [])
    assert "Models offered as options.model_profile: image-captioning (default)." in (advertised.description or "")


@pytest.mark.anyio
async def test_a_partial_batch_reaches_a_client_as_a_handled_call_carrying_both_halves(
    tmp_path,
) -> None:
    """The one `partial` a client of this server can receive, and it is **not** an MCP error.

    Application status and the MCP result type are kept apart, and a partial result is
    deliberately handled: the call worked, and what failed is inside the payload. A client that only
    reads `is_error` would otherwise discard two paid-for descriptions.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    first = await _publish_frame(store, context)
    second = await _publish_frame(store, context, name="af_frame_0002", start_ns=SECOND_FRAME_NS)
    gateway = _Gateway(
        httpx2.Response(200, json=_reply("A jump shot from the right side of the key.")),
        httpx2.Response(429, json={"error": "provider text nobody may read"}),
    )

    async with Client(_server(context, gateway), mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("caption_image", _payload(first, second))

    assert response.is_error is False, "a partial result is a handled call, not an MCP error"
    result = CaptionImageResult.model_validate(response.structured_content)
    assert result.status == "partial"
    assert result.data is not None and result.error is not None
    assert (result.data.succeeded_count, result.data.failed_count) == (1, 1)
    described, failed = result.data.observations
    assert described.evidence is not None
    assert described.evidence.source_pts_ns == FIRST_FRAME_NS
    assert failed.frame_artifact.artifact_id == "af_frame_0002"
    assert failed.observation_id is None
    assert result.error.code == "EXTERNAL_RATE_LIMITED"
    assert not result.artifacts


@pytest.mark.anyio
async def test_direct_service_and_mcp_results_have_equivalent_typed_semantics(
    tmp_path,
) -> None:
    """The handler translates and nothing else: status, entries, evidence, lineage, error."""
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    first = await _publish_frame(store, context)
    second = await _publish_frame(
        store,
        context,
        name="af_frame_0002",
        start_ns=SECOND_FRAME_NS,
        region={"x_min": 0.58, "y_min": 0.31, "x_max": 0.62, "y_max": 0.36},
    )
    replies = (
        httpx2.Response(200, json=_reply("A jump shot from the right side of the key.")),
        httpx2.Response(429, json={"error": "down"}),
    )

    direct = await _service(context, _Gateway(*replies)).caption(_request(context, first, second, key="direct"))

    async with Client(_server(context, _Gateway(*replies)), mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("caption_image", _payload(first, second, key="through-mcp"))

    through_mcp = CaptionImageResult.model_validate(response.structured_content)
    assert direct.status == "partial"
    assert through_mcp.model_dump(exclude={"operation_id", "metrics"}) == direct.model_dump(
        exclude={"operation_id", "metrics"}
    )


@pytest.mark.anyio
async def test_a_failed_batch_reaches_a_client_as_a_typed_error_result(tmp_path) -> None:
    """A stable failure is a result, not an exception escaping to the transport."""
    context = _context(tmp_path)
    frame = await _publish_frame(WorkspaceArtifactStore(), context)
    gateway = _Gateway(httpx2.Response(503, json={"error": "down"}))

    async with Client(_server(context, gateway), mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("caption_image", _payload(frame))

    assert response.is_error is True
    result = CaptionImageResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "EXTERNAL_UNAVAILABLE"
    assert result.data is None


@pytest.mark.anyio
async def test_the_advertised_schema_enforces_the_result_truth_table(tmp_path) -> None:
    """Every combination of status, data, and error, checked against the schema a caller receives.

    **`partial` is reachable here, and the schema is where a consumer reads that**: this is the first
    tool in the server whose data and error can both be present, so the branch that was previously only
    validated is now the one a caller has to handle.
    """
    context = _context(tmp_path)

    async with Client(_server(context, _Gateway()), mode=PROTOCOL_VERSION) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    schema = tools["caption_image"].output_schema
    assert schema is not None
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    frame_artifact = {
        "artifact_id": "af_frame_0001",
        "uri": "workspace://artifacts/frames/af_frame_0001.jpg",
        "media_type": "image/jpeg",
        "size_bytes": 148_221,
        "sha256": f"sha256:{'1a' * 32}",
        "source_range": {
            "time_domain": "source",
            "start_ns": FIRST_FRAME_NS,
            "end_ns": FIRST_FRAME_NS + FRAME_DURATION_NS,
            "discontinuity": False,
        },
    }
    data = {
        "image_count": 1,
        "succeeded_count": 1,
        "failed_count": 0,
        "observations": [
            {
                "status": "ok",
                "error": None,
                "observation_id": "obs_0001",
                "description": "A player releases a jump shot while two defenders contest.",
                "confidence": None,
                "region": None,
                "frame_artifact": frame_artifact,
                "evidence": {
                    "source_id": _source().source_id,
                    "artifact_id": "af_frame_0001",
                    "time_domain": "source",
                    "source_pts_ns": FIRST_FRAME_NS,
                },
            }
        ],
    }
    error = {
        "code": "EXTERNAL_RATE_LIMITED",
        "category": "external",
        "message": "1 of 2 images could not be described.",
        "retryable": True,
    }
    payload = {
        "status": "ok",
        "operation_id": "operation-1",
        "source": None,
        "data": data,
        "artifacts": [],
        "warnings": [],
        "execution": {
            "contract_version": VISION_CONTRACT_VERSION,
            "tool_contract": TOOL_CONTRACT,
            "model": VISION_MODEL,
            "model_revision": VISION_MODEL,
            "model_profile": MODEL_PROFILE,
            "prompt_profile": "frame-caption-v1",
            "prompt_profile_version": "1",
            "prompt_profile_sha256": f"sha256:{'c3' * 32}",
            "reproducibility": "model_bound",
        },
        "metrics": {"elapsed_ns": 7_402_118_554},
        "error": None,
    }
    valid_states = {
        ("ok", True, False),
        ("partial", True, True),
        ("cancelled", False, True),
        ("error", False, True),
    }
    for status, has_data, has_error in product(("ok", "partial", "cancelled", "error"), (False, True), (False, True)):
        example = payload | {
            "status": status,
            "data": data if has_data else None,
            "error": error if has_error else None,
        }
        if (status, has_data, has_error) in valid_states:
            validator.validate(example)
        else:
            with pytest.raises(JsonSchemaValidationError):
                validator.validate(example)

    # A description may not claim determinism, and the schema is where a consumer reads that.
    with pytest.raises(JsonSchemaValidationError):
        execution = dict(payload["execution"])  # type: ignore[arg-type]
        validator.validate(payload | {"execution": execution | {"reproducibility": "deterministic"}})

    # This tool publishes nothing, and the published document says so rather than leaving a caller to
    # discover it.
    with pytest.raises(JsonSchemaValidationError):
        validator.validate(payload | {"artifacts": [frame_artifact]})


@pytest.mark.security
@pytest.mark.anyio
async def test_an_unapproved_prompt_profile_is_refused_before_a_client_exists(
    tmp_path,
) -> None:
    """No raw prompt text is accepted, so an alias outside the approved set is where that is enforced.

    The assertion that matters is the second one: no client was opened, so nothing was sent anywhere
    under an instruction nobody approved.
    """
    context = _context(tmp_path)
    frame = await _publish_frame(WorkspaceArtifactStore(), context)
    gateway = _Gateway()

    result = await _service(context, gateway).caption(
        _request(context, frame, prompt_profile="describe-this-however-you-like")
    )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "ANALYSIS_PROFILE_UNSUPPORTED"
    assert result.error.category == "inference"
    assert result.error.retryable is False
    assert gateway.clients_opened == 0
    assert not gateway.requests
    # Lineage cannot name a prompt it could not resolve, so this is the one result that carries none.
    assert result.execution is None
    assert result.data is None


@pytest.mark.anyio
async def test_images_from_two_videos_are_refused_before_any_model_call(tmp_path) -> None:
    """One call, one source, read from recorded provenance rather than from the request.

    The consuming team's specification omits this rule; it is applied anyway, because the envelope
    carries exactly one verified source and a description that cannot be joined to one asset is not
    worth returning.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    first = await _publish_frame(store, context)
    other_video = await _publish_frame(
        store,
        context,
        name="af_frame_0002",
        start_ns=SECOND_FRAME_NS,
        source=_source("d4" * 32),
    )
    gateway = _Gateway()

    result = await _service(context, gateway).caption(_request(context, first, other_video))

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "SOURCE_SET_INCONSISTENT"
    assert result.error.category == "source"
    assert result.error.retryable is False
    assert gateway.clients_opened == 0


@pytest.mark.anyio
async def test_an_artifact_that_is_not_an_image_never_reaches_the_endpoint(tmp_path) -> None:
    """Refused on the recorded media type, so a relabelled artifact cannot buy a model call."""
    context = _context(tmp_path)
    frame = await _publish_frame(WorkspaceArtifactStore(), context, name="audio-1", media_type="audio/wav")
    gateway = _Gateway()

    result = await _service(context, gateway).caption(_request(context, frame))

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "UNSUPPORTED_MEDIA"
    assert result.error.category == "media"
    assert gateway.clients_opened == 0
    # The artifacts were verified before being refused, so the caller can see which video they were of.
    assert result.source is not None


@pytest.mark.security
@pytest.mark.anyio
async def test_an_artifact_this_workspace_never_published_is_unavailable(tmp_path) -> None:
    """An unknown artifact and another workspace's are the same answer, so neither can be probed."""
    context = _context(tmp_path)
    gateway = _Gateway()

    result = await _service(context, gateway).caption(
        _request(
            context,
            CaptionImageRef(
                artifact_uri="workspace://artifacts/frames/never-published.jpg",
                expected_sha256=f"sha256:{'a' * 64}",
            ),
        )
    )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "SOURCE_UNAVAILABLE"
    assert result.error.category == "source"
    assert gateway.clients_opened == 0
    # Lineage is built before the artifacts are opened, so even this result carries it.
    assert result.execution is not None


@pytest.mark.security
@pytest.mark.anyio
async def test_a_tampered_artifact_is_refused_before_the_endpoint(tmp_path) -> None:
    """The bytes described are the ones the store measured, or the call fails."""
    context = _context(tmp_path)
    frame = await _publish_frame(WorkspaceArtifactStore(), context)
    published = context.workspace_root / "artifacts" / "frames" / "af_frame_0001.jpg"
    published.chmod(0o600)
    published.write_bytes(JPEG_BYTES + b"-tampered")
    gateway = _Gateway()

    result = await _service(context, gateway).caption(_request(context, frame))

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "SOURCE_CHECKSUM_MISMATCH"
    assert result.source is None
    assert gateway.clients_opened == 0


@pytest.mark.security
@pytest.mark.anyio
async def test_a_workspace_that_does_not_match_is_refused_before_anything_is_read(
    tmp_path,
) -> None:
    context = _context(tmp_path)
    frame = await _publish_frame(WorkspaceArtifactStore(), context)
    gateway = _Gateway()

    result = await _service(context, gateway).caption(
        CaptionImageRequest.model_validate({"workspace_id": "another-workspace", **_payload(frame)})
    )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "SOURCE_UNAVAILABLE"
    assert gateway.clients_opened == 0


@pytest.mark.anyio
async def test_a_replayed_partial_batch_replays_as_the_same_partial(tmp_path) -> None:
    """One key, one batch of model calls — including when the recorded outcome was `partial`.

    Retrying only the failed images is a *different* request under the same key, which is why that is
    refused rather than served: a caller wanting a second attempt at those images needs a new key.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    first = await _publish_frame(store, context)
    second = await _publish_frame(store, context, name="af_frame_0002", start_ns=SECOND_FRAME_NS)
    gateway = _Gateway(
        httpx2.Response(200, json=_reply("A jump shot from the right side of the key.")),
        httpx2.Response(429, json={"error": "slow down"}),
    )
    service = _service(context, gateway)

    original = await service.caption(_request(context, first, second, key="same"))
    replayed = await service.caption(_request(context, first, second, key="same"))

    assert original.status == replayed.status == "partial"
    assert original.operation_id == replayed.operation_id
    assert original.model_dump() == replayed.model_dump()
    assert len(gateway.requests) == 2, "a replay pays for no further model calls"

    conflicting = await service.caption(_request(context, second, key="same"))
    assert conflicting.status == "error"
    assert conflicting.error is not None
    assert conflicting.error.code == "IDEMPOTENCY_CONFLICT"
    assert conflicting.error.category == "execution"


@pytest.mark.security
@pytest.mark.anyio
async def test_each_model_call_is_bounded_by_what_is_left_of_the_batchs_budget(
    tmp_path,
) -> None:
    """One slow image must not silently consume the whole batch's deadline.

    Read off the requests the transport actually received: a service that passed the batch's full
    budget to every call would let sixty-four calls each wait as long as the whole operation may.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    first = await _publish_frame(store, context)
    second = await _publish_frame(store, context, name="af_frame_0002", start_ns=SECOND_FRAME_NS)
    gateway = _Gateway(httpx2.Response(200, json=_reply("A rim and a ball.")))

    result = await _service(context, gateway).caption(
        CaptionImageRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                **_payload(first, second),
                "execution": {"timeout_seconds": 30},
            }
        )
    )

    assert result.status == "ok", result.error
    bounds = [request.extensions["timeout"]["read"] for request in gateway.requests]
    assert len(bounds) == 2
    assert all(0 < bound <= 30 for bound in bounds)
    # Strictly decreasing, because each call is bounded by what the batch has left rather than by the
    # budget it started with.
    assert bounds[1] < bounds[0]


@pytest.mark.security
@pytest.mark.anyio
async def test_two_concurrent_batches_do_not_run_at_once(tmp_path) -> None:
    """One batch at a time, and a refusal that leaves the slot free for the next caller.

    This bound is the tool's own rather than the shared media gate: no GStreamer pipeline is built here,
    so holding that gate would block real media work behind a network call.
    """
    context = _context(tmp_path)
    frame = await _publish_frame(WorkspaceArtifactStore(), context)
    started = anyio.Event()
    release = anyio.Event()

    async def hold(request: httpx2.Request) -> httpx2.Response:
        started.set()
        await release.wait()
        return httpx2.Response(200, json=_reply("A rim and a ball."))

    class HoldingGateway(_Gateway):
        def open_client(self, endpoint: InferenceEndpoint) -> HttpInferenceClient:
            self.clients_opened += 1
            return HttpInferenceClient(endpoint, transport=httpx2.MockTransport(hold))

    gateway = HoldingGateway()
    service = _service(context, gateway)

    refused = None
    async with anyio.create_task_group() as task_group:
        task_group.start_soon(lambda: service.caption(_request(context, frame, key="active")))
        # A deadlock breaker, not a timing assertion: the first call reaching the transport is what
        # holds the slot.
        with anyio.fail_after(30):
            await started.wait()
        refused = await service.caption(_request(context, frame, key="excess"))
        release.set()

    assert refused is not None
    assert refused.status == "error"
    assert refused.error is not None
    assert refused.error.code == "CAPACITY_EXCEEDED"
    assert refused.error.retryable is True

    accepted = await service.caption(_request(context, frame, key="accepted"))
    assert accepted.status == "ok", accepted.error


@pytest.mark.anyio
async def test_no_caption_tool_is_advertised_without_a_configured_endpoint(
    tmp_path,
) -> None:
    """A deployment with no hosted model is a valid server with fewer tools.

    One gate is the whole gate: a configured endpoint always names a vision model, because the
    configuration boundary refuses a base URL without one — which the assembled server below is what
    actually proves, since every in-process test here supplies its dependencies directly.
    """
    context = _context(tmp_path)

    async with Client(
        create_server(execution_context=context, source_resolver=WorkspaceSourceResolver()),
        mode=PROTOCOL_VERSION,
    ) as client:
        unconfigured = {tool.name for tool in (await client.list_tools()).tools}
    assert "caption_image" not in unconfigured

    workspace_root = tmp_path / "served"
    (workspace_root / "inputs").mkdir(parents=True)
    environment = {"MEDIA_MCP_WORKSPACE_ROOT": str(workspace_root)}

    async with Client(
        build_server(ServerConfiguration.from_environment(environment)),
        mode=PROTOCOL_VERSION,
    ) as client:
        without_endpoint = {tool.name for tool in (await client.list_tools()).tools}
    assert "caption_image" not in without_endpoint

    async with Client(
        build_server(
            ServerConfiguration.from_environment(
                environment
                | {
                    "MEDIA_MCP_INFERENCE_BASE_URL": "https://gateway.invalid/v1",
                    "MEDIA_MCP_INFERENCE_VISION_MODEL": VISION_MODEL,
                }
            )
        ),
        mode=PROTOCOL_VERSION,
    ) as client:
        with_endpoint = {tool.name for tool in (await client.list_tools()).tools}
    assert "caption_image" in with_endpoint
    # Vision alone is a valid deployment: the speech tool stays absent.
    assert "transcribe_audio" not in with_endpoint


@pytest.mark.security
@pytest.mark.anyio
async def test_the_prompt_a_caller_never_writes_is_what_reaches_the_endpoint(tmp_path) -> None:
    """What we actually send, asserted once at this layer so the tool's own wiring is covered.

    The client's own tests own the payload shape. What this adds is that the *tool* sends the approved
    profile's text and the artifact's own bytes, under the media type the record names.
    """
    context = _context(tmp_path)
    frame = await _publish_frame(WorkspaceArtifactStore(), context)
    gateway = _Gateway(httpx2.Response(200, json=_reply("A rim and a ball.")))

    await _service(context, gateway).caption(_request(context, frame))

    request = gateway.only_request
    assert str(request.url) == "https://gateway.invalid/v1/chat/completions"
    sent = json.loads(request.content)
    assert sent["model"] == VISION_MODEL
    (text_part, image_part) = sent["messages"][0]["content"]
    # frame-caption-v2, the default, as a model that follows instructions reads it: steady and bounded.
    assert text_part["text"] == DENSE_CAPTION_TEXT
    assert (sent["temperature"], sent["max_tokens"]) == (0.0, 320)
    assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")
    # No workspace path may travel to another team's service.
    assert str(context.workspace_root) not in request.content.decode()


#: Two selectable vision models, as an installer configures them: the first is the default.
LARGER_VISION_MODEL = "a-larger-vision-model"
TWO_VISION_MODELS = (
    HostedModel("fast-captions", VISION_MODEL),
    HostedModel("dense-captions", LARGER_VISION_MODEL),
)


def _two_model_gateway(*responses: httpx2.Response) -> _Gateway:
    return _Gateway(*responses, endpoint=_endpoint(vision_profiles=TWO_VISION_MODELS))


@pytest.mark.anyio
async def test_a_chosen_vision_model_is_the_one_asked_and_the_one_lineage_names(tmp_path) -> None:
    context = _context(tmp_path)
    frame = await _publish_frame(WorkspaceArtifactStore(), context)
    gateway = _two_model_gateway(httpx2.Response(200, json=_reply("A rim.", model=LARGER_VISION_MODEL)))

    result = await _service(context, gateway).caption(_request(context, frame, model_profile="dense-captions"))

    assert result.status == "ok", result.error
    assert json.loads(gateway.only_request.content)["model"] == LARGER_VISION_MODEL
    assert result.execution is not None
    assert result.execution.model_profile == "dense-captions"
    assert result.execution.model == LARGER_VISION_MODEL


@pytest.mark.anyio
async def test_naming_no_vision_model_asks_the_first_listed_one(tmp_path) -> None:
    context = _context(tmp_path)
    frame = await _publish_frame(WorkspaceArtifactStore(), context)
    gateway = _two_model_gateway()

    result = await _service(context, gateway).caption(_request(context, frame))

    assert result.status == "ok", result.error
    assert json.loads(gateway.only_request.content)["model"] == VISION_MODEL
    assert result.execution is not None
    assert result.execution.model_profile == "fast-captions"


@pytest.mark.security
@pytest.mark.anyio
async def test_a_vision_model_the_deployment_does_not_offer_is_refused_before_a_client_exists(
    tmp_path,
) -> None:
    """The caller learns the names that would have worked, and nothing was sent anywhere."""
    context = _context(tmp_path)
    frame = await _publish_frame(WorkspaceArtifactStore(), context)
    gateway = _two_model_gateway()

    result = await _service(context, gateway).caption(_request(context, frame, model_profile="another-model"))

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "ANALYSIS_PROFILE_UNSUPPORTED"
    assert result.error.retryable is False
    assert "fast-captions, dense-captions" in result.error.message
    assert gateway.clients_opened == 0
    assert result.execution is None


@pytest.mark.anyio
async def test_the_same_key_with_another_vision_model_is_a_conflict_not_a_replay(tmp_path) -> None:
    """A retry must never return a description another model wrote."""
    context = _context(tmp_path)
    frame = await _publish_frame(WorkspaceArtifactStore(), context)
    service = _service(context, _two_model_gateway())

    first = await service.caption(_request(context, frame, key="same-key", model_profile="fast-captions"))
    second = await service.caption(_request(context, frame, key="same-key", model_profile="dense-captions"))

    assert first.status == "ok", first.error
    assert second.status == "error"
    assert second.error is not None
    assert second.error.code == "IDEMPOTENCY_CONFLICT"


@pytest.mark.anyio
async def test_naming_the_default_vision_model_replays_a_call_that_omitted_it(tmp_path) -> None:
    """Omitted and named-as-the-default are one request, as they are for the prompt profile."""
    context = _context(tmp_path)
    frame = await _publish_frame(WorkspaceArtifactStore(), context)
    gateway = _two_model_gateway()
    service = _service(context, gateway)

    first = await service.caption(_request(context, frame, key="same-key"))
    second = await service.caption(_request(context, frame, key="same-key", model_profile="fast-captions"))

    assert first.status == "ok", first.error
    assert second.status == "ok", second.error
    assert second.operation_id == first.operation_id
    assert gateway.clients_opened == 1


@pytest.mark.security
@pytest.mark.anyio
async def test_the_offered_vision_models_are_named_in_the_description_and_the_resource(tmp_path) -> None:
    """The description is what an agent reads; the resource is what a UI reads to offer a choice."""
    context = _context(tmp_path)

    async with Client(_server(context, _two_model_gateway()), mode=PROTOCOL_VERSION) as client:
        listing = await client.list_tools()
        resources = await client.list_resources()
        read = await client.read_resource(MODEL_PROFILES_URI)

    description = {tool.name: tool for tool in listing.tools}["caption_image"].description or ""
    assert "Models offered as options.model_profile: fast-captions (default), dense-captions." in description
    assert [str(resource.uri) for resource in resources.resources] == [MODEL_PROFILES_URI]
    contents = read.contents[0]
    assert isinstance(contents, TextResourceContents)
    document = json.loads(contents.text)
    # Nothing has answered yet, so no speed is known, and the deadline rule is the default one.
    assert document == {
        "caption_image": {
            "default": "fast-captions",
            "profiles": [
                {"name": "fast-captions", "model": VISION_MODEL, "default": True, "concurrency": 1, "speed": None},
                {
                    "name": "dense-captions",
                    "model": LARGER_VISION_MODEL,
                    "default": False,
                    "concurrency": 1,
                    "speed": None,
                },
            ],
        },
        "deadline": {"factor": 3.0, "slack_seconds": 10.0, "floor_seconds": 30.0, "ceiling_seconds": 3600.0},
    }
    # Choosing a model is all the resource is for: nothing about where the gateway is or how to reach it.
    assert "gateway.invalid" not in contents.text
    assert "secret-key" not in contents.text


def _measured_service(context, gateway: _Gateway, book: SpeedBook) -> CaptionImageService:
    return CaptionImageService(
        execution_context=context,
        caption=replace(gateway.dependencies(), speed=book),
        idempotency_repository=InMemoryIdempotencyRepository(),
    )


def _caption_key(model: str = VISION_MODEL) -> str:
    return speed_key("caption_image", model, concurrency=1)


@pytest.mark.security
@pytest.mark.anyio
async def test_a_batch_that_cannot_fit_its_budget_is_refused_before_a_client_exists(tmp_path) -> None:
    """Measured at 10 s an image here, two images cannot fit in 15 s: refused up front, saying how many fit."""
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    first = await _publish_frame(store, context)
    second = await _publish_frame(store, context, name="af_frame_0002", start_ns=SECOND_FRAME_NS)
    book = SpeedBook()
    book.record(_caption_key(), Observation(1, 10.0))
    gateway = _Gateway()
    request = CaptionImageRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            **_payload(first, second),
            "execution": {"timeout_seconds": 15},
        }
    )

    result = await _measured_service(context, gateway, book).caption(request)

    assert result.status == "error"
    assert result.error is not None
    assert (result.error.code, result.error.category, result.error.retryable) == (
        "DEADLINE_TOO_SHORT",
        "execution",
        False,
    )
    assert "about 1 images fit" in result.error.message
    assert gateway.clients_opened == 0


@pytest.mark.anyio
async def test_with_no_budget_the_deadline_follows_the_models_measured_speed(tmp_path) -> None:
    """Measured at half a second an image, two images get the 30 s floor, less the close-out second."""
    context = _context(tmp_path)
    frame = await _publish_frame(WorkspaceArtifactStore(), context)
    book = SpeedBook()
    book.record(_caption_key(), Observation(2, 1.0))
    gateway = _Gateway()

    result = await _measured_service(context, gateway, book).caption(_request(context, frame))

    assert result.status == "ok", result.error
    read_timeout = gateway.only_request.extensions["timeout"]["read"]
    assert 28 < read_timeout <= 29


@pytest.mark.anyio
async def test_every_batch_is_timed_for_the_next_deadline(tmp_path) -> None:
    context = _context(tmp_path)
    frame = await _publish_frame(WorkspaceArtifactStore(), context)
    book = SpeedBook()

    result = await _measured_service(context, _Gateway(), book).caption(_request(context, frame))

    assert result.status == "ok", result.error
    known = book.estimate(_caption_key())
    assert known is not None and known.observations == 1


def test_a_model_that_cannot_take_the_default_concurrency_gets_its_own() -> None:
    dependencies = CaptionDependencies(endpoint=_endpoint(), concurrency=32, profile_concurrency={"large-model": 2})

    assert dependencies.concurrency_for("large-model") == 2
    assert dependencies.concurrency_for("image-captioning") == 32


def _sent_image(request: httpx2.Request) -> bytes:
    url = json.loads(request.content)["messages"][0]["content"][1]["image_url"]["url"]
    return base64.b64decode(url.partition(",")[2])


@pytest.mark.anyio
async def test_florence_is_sent_its_densest_task_token_and_nothing_it_would_ignore(tmp_path) -> None:
    """Florence-2 reads a task token, not an instruction: v2 sends its densest description task."""
    context = _context(tmp_path)
    frame = await _publish_frame(WorkspaceArtifactStore(), context)
    florence = "microsoft/Florence-2-base"
    gateway = _Gateway(
        httpx2.Response(200, json=_reply("A rim and a ball.", model=florence)),
        endpoint=_endpoint(vision_model=florence),
    )

    result = await _service(context, gateway).caption(_request(context, frame))

    assert result.status == "ok", result.error
    sent = json.loads(gateway.only_request.content)
    assert sent["messages"][0]["content"][0]["text"] == FLORENCE_DENSE_CAPTION_TASK
    assert "temperature" not in sent and "max_tokens" not in sent
    assert result.execution is not None
    assert (
        result.execution.prompt_profile_sha256
        == caption_prompt_profile(DEFAULT_CAPTION_PROMPT_PROFILE, "florence").sha256
    )


@pytest.mark.anyio
async def test_a_region_is_cut_out_and_described_rather_than_pointed_at(tmp_path) -> None:
    """The model sees only the region's pixels, under the whole-image instruction, whatever the model."""
    context = _context(tmp_path)
    frame = await _publish_frame(WorkspaceArtifactStore(), context)
    region = NormalizedBox(x_min=0.25, y_min=0.0, x_max=0.75, y_max=0.5)
    gateway = _Gateway()

    result = await _service(context, gateway).caption(_request(context, frame.model_copy(update={"region": region})))

    assert result.status == "ok", result.error
    assert json.loads(gateway.only_request.content)["messages"][0]["content"][0]["text"] == DENSE_CAPTION_TEXT
    sent = cv2.imdecode(np.frombuffer(_sent_image(gateway.only_request), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert sent is not None
    assert sent.shape[:2] == (18, 32), "half the 64x36 frame each way"
    assert result.data is not None and result.data.observations[0].region == region


@pytest.mark.anyio
async def test_the_first_prompt_profile_still_sends_what_it_always_did(tmp_path) -> None:
    context = _context(tmp_path)
    frame = await _publish_frame(WorkspaceArtifactStore(), context)
    region = NormalizedBox(x_min=0.25, y_min=0.0, x_max=0.75, y_max=0.5)
    gateway = _Gateway()

    await _service(context, gateway).caption(
        _request(context, frame.model_copy(update={"region": region}), prompt_profile=FIRST_CAPTION_PROMPT_PROFILE)
    )

    sent = json.loads(gateway.only_request.content)
    assert sent["messages"][0]["content"][0]["text"].startswith("Describe what is visible inside the region")
    assert "temperature" not in sent
    assert _sent_image(gateway.only_request).startswith(JPEG_BYTES), "v1 sends the whole frame"


@pytest.mark.anyio
async def test_a_reply_in_markdown_is_stored_as_one_plain_paragraph(tmp_path) -> None:
    context = _context(tmp_path)
    frame = await _publish_frame(WorkspaceArtifactStore(), context)
    reply = "## Scene\n\n- A **red** ball on a court.\n- Two `players` near the rim.\n"
    gateway = _Gateway(httpx2.Response(200, json=_reply(reply)))

    result = await _service(context, gateway).caption(_request(context, frame))

    assert result.data is not None
    assert result.data.observations[0].description == "Scene A red ball on a court. Two players near the rim."


def test_each_family_has_its_own_checksum_and_the_first_profile_keeps_its_own() -> None:
    chat = caption_prompt_profile(DEFAULT_CAPTION_PROMPT_PROFILE, "chat")
    florence = caption_prompt_profile(DEFAULT_CAPTION_PROMPT_PROFILE, "florence")
    first = caption_prompt_profile(FIRST_CAPTION_PROMPT_PROFILE)

    assert len({chat.sha256, florence.sha256, first.sha256}) == 3
    # Unchanged from before v2 existed, so a stored v1 caption still names the words that produced it.
    assert (
        first.sha256
        == "sha256:"
        + sha256(
            json.dumps(
                {"region_text": first.region_text, "text": first.text},
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
    )
    assert vision_family("microsoft/Florence-2-base") == "florence"
    assert vision_family("Qwen/Qwen3-VL-30B-A3B-Instruct") == "chat"


@pytest.mark.anyio
async def test_a_retry_replays_its_result_even_after_the_estimate_has_risen(tmp_path) -> None:
    """Admission is decided after the reservation, so the same key and body replay what the first call
    returned instead of being refused against measurements that have moved since."""
    context = _context(tmp_path)
    frame = await _publish_frame(WorkspaceArtifactStore(), context)
    book = SpeedBook()
    service = _measured_service(context, _Gateway(), book)
    request = CaptionImageRequest.model_validate(
        {"workspace_id": context.workspace_handle.workspace_id, **_payload(frame), "execution": {"timeout_seconds": 60}}
    )

    first = await service.caption(request)
    for _ in range(10):
        book.record(_caption_key(), Observation(1, 500.0))
    replayed = await service.caption(request)

    assert first.status == "ok", first.error
    assert replayed.status == "ok"
    assert replayed.operation_id == first.operation_id


@pytest.mark.anyio
async def test_images_the_endpoint_refused_at_once_are_not_counted_as_work(tmp_path) -> None:
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    frames = [
        await _publish_frame(store, context),
        await _publish_frame(store, context, name="af_frame_0002", start_ns=SECOND_FRAME_NS),
    ]
    book = SpeedBook()
    gateway = _Gateway(httpx2.Response(200, json=_reply("A rim.")), httpx2.Response(429, json={"error": "slow down"}))

    result = await _measured_service(context, gateway, book).caption(_request(context, *frames))

    assert result.status == "partial"
    calls = book._calls[_caption_key()]  # pylint: disable=protected-access
    assert [call.units for call in calls] == [1], "only the described image measured the model"
