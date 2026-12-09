# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
"""`run_frame_ocr` in process: the service's ordering, its typed failures, and its replay protocol.

Every collaborator here is hand-written, and the ones that must not be reached fail the test when they
are. The recogniser answers from the plan it was handed rather than from media, so what is under test
is the service: which profile it resolves, what it refuses before any pipeline, how it turns reads
into a result, and what it records for a replay.
"""

import json
from collections.abc import Sequence
from hashlib import sha256
from itertools import product
from pathlib import Path
from typing import cast

import anyio
import pytest
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError
from mcp.client import Client

from media_mcp.contracts.ocr import (
    MAX_OCR_CHARACTERS,
    RunFrameOcrRequest,
    RunFrameOcrResult,
)
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.mcp.server import PROTOCOL_VERSION, InferenceDependencies, create_server
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.ctc import CtcRead
from media_mcp.pipelines.discover import DiscoveredMedia, DiscoveredVideoStream
from media_mcp.pipelines.models import (
    ModelCompatibility,
    ModelFileSpec,
    ModelFingerprint,
    ModelInferenceSpec,
    ModelProcSpec,
    ModelProfile,
    ModelProfileResolver,
    ProfileSource,
    ResolvedModelProfile,
    StaticInputShape,
)
from media_mcp.pipelines.ocr import (
    FrameOcrCancelled,
    FrameOcrError,
    FrameRecognition,
    InstantRecognition,
    OcrPlan,
    RecogniserSpec,
)
from media_mcp.pipelines.run_frame_ocr import (
    FrameOcrDependencies,
    RunFrameOcrService,
    SourceAccess,
)
from media_mcp.sources.workspace import WorkspaceSourceResolver

#: A fixture identity, not the committed one: every field of the profile below is fabricated, and its
#: alphabet is small enough to read.
PROFILE_ID = "example-recognition-v1"
#: Digits, capitals and a colon, which is what a score overlay's lines hold.
SYMBOLS = tuple("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ:")
#: The decoded frame one discovery reports, and the offset at which a requested instant is answered.
WIDTH, HEIGHT = 1280, 720
FRAME_OFFSET_NS = 10_000_000


def _model_proc(tmp_path: Path, symbols: Sequence[str]) -> tuple[Path, str]:
    document = {
        "json_schema_version": "2.2.0",
        "input_preproc": [
            {"format": "image", "layer_name": "x", "params": {"color_space": "BGR", "range": [-1.0, 1.0]}}
        ],
        "output_postproc": [{"converter": "paddle_ocr_ctc", "character_dict": list(symbols), "use_space_char": True}],
    }
    path = tmp_path / "model-proc.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path, sha256(path.read_bytes()).hexdigest()


def _profile(tmp_path: Path, symbols: Sequence[str] = SYMBOLS) -> ResolvedModelProfile:
    model_proc_path, model_proc_sha256 = _model_proc(tmp_path, symbols)
    manifest = ModelProfile(
        profile_id=PROFILE_ID,
        profile_version=1,
        role="text_recognition",
        model_family="test-recogniser",
        precision="FP32",
        source=ProfileSource(
            provider="test",
            revision="1",
            license="Apache-2.0",
            license_url="https://example.invalid/license",
            model_card_url="https://example.invalid/card",
        ),
        files=[
            ModelFileSpec(role="network", path="r/model.xml", size_bytes=1, sha256="1" * 64),
            ModelFileSpec(role="weights", path="r/model.bin", size_bytes=1, sha256="2" * 64),
        ],
        model_proc=ModelProcSpec(path="model-proc.json", sha256=model_proc_sha256),
        input=StaticInputShape(kind="static", width=192, height=48, layout="NCHW", color_order="BGR"),
        fingerprint=ModelFingerprint(digest="4" * 64, model_type="paddle_ocr", labels=[]),
        inference=ModelInferenceSpec(
            device="CPU",
            preprocessing_backend="ie",
            batch_size=1,
            inference_interval=1,
            threshold=None,
        ),
        compatibility=ModelCompatibility(image="pinned-image", gstreamer="1.28.2", dl_streamer="2026.2.0"),
        pin="toolchain",
    )
    return ResolvedModelProfile(
        manifest=manifest,
        network_path=tmp_path / "r" / "model.xml",
        model_proc_path=model_proc_path,
        network_sha256="1" * 64,
        weights_sha256="2" * 64,
        model_proc_sha256=model_proc_sha256,
    )


class StubProfileResolver:
    def __init__(self, tmp_path: Path, symbols: Sequence[str] = SYMBOLS) -> None:
        self._profile = _profile(tmp_path, symbols)
        self.calls: list[tuple[str, int | None]] = []

    async def resolve(self, profile_id: str, *, profile_version=None) -> ResolvedModelProfile:
        self.calls.append((profile_id, profile_version))
        return self._profile


class FailingProfileResolver:
    """Fails the test if reached: proves a refusal was decided before any profile was touched."""

    async def resolve(self, profile_id: str, *, profile_version=None):
        raise AssertionError("the profile resolver must not be reached")


class FakeVideoDiscoverer:
    def __init__(self, *, video_streams: tuple[DiscoveredVideoStream, ...] | None = None) -> None:
        self.calls = 0
        self.video_streams = (
            video_streams
            if video_streams is not None
            else (
                DiscoveredVideoStream(
                    index=0,
                    codec="video/x-h264",
                    width=WIDTH,
                    height=HEIGHT,
                    frame_rate_numerator=30,
                    frame_rate_denominator=1,
                    pixel_aspect_ratio_numerator=1,
                    pixel_aspect_ratio_denominator=1,
                ),
            )
        )

    async def discover(self, source_path: Path, timeout_seconds: float) -> DiscoveredMedia:
        self.calls += 1
        return DiscoveredMedia(
            container="video/quicktime, variant=iso",
            duration_ns=10_000_000_000,
            seekable=True,
            video_streams=self.video_streams,
            audio_streams=(),
        )


class FailingDiscoverer:
    async def discover(self, source_path: Path, timeout_seconds: float) -> DiscoveredMedia:
        raise AssertionError("discovery must not be reached")


def _read(text: str) -> CtcRead:
    # On the contract's 1e-6 grid, as the decoder rounds them.
    confidences = tuple(round(0.9 - 0.01 * index, 6) for index in range(len(text)))
    return CtcRead(status="read", text=text, confidence=min(confidences), character_confidences=confidences)


class StubRecogniser:
    """Answers each region from `answer(region_id)`, each instant from the frame just after it."""

    def __init__(self, answer=lambda region_id: _read("HOME:14"), *, error=None, blocks=False) -> None:
        self._answer = answer
        self._error = error
        #: Never released by the test: only a deadline or a cancellation can end such a call.
        self._blocks = blocks
        self.plans: list[OcrPlan] = []
        self.specs: list[RecogniserSpec] = []

    async def recognise(self, source_path, plan, recogniser, timeout_seconds) -> FrameRecognition:
        self.plans.append(plan)
        self.specs.append(recogniser)
        if self._blocks:
            await anyio.sleep_forever()
        if self._error is not None:
            raise self._error
        return FrameRecognition(
            instants=tuple(
                InstantRecognition(
                    source_pts_ns=instant.requested_pts_ns + FRAME_OFFSET_NS,
                    reads=tuple(self._answer(region.region_id) for region in instant.regions),
                )
                for instant in plan.instants
            ),
            decoded_frame_count=7,
            recognised_region_count=plan.region_count,
            bus_outcome="eos",
            pipeline_final_state="NULL",
            gstreamer_version="1.28.2",
        )


class FailingRecogniser:
    async def recognise(self, source_path, plan, recogniser, timeout_seconds):
        raise AssertionError("the recogniser must not be reached")


def _provision(tmp_path: Path):
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / "clip.mp4"
    source_path.write_bytes(b"controlled media")
    digest = sha256(source_path.read_bytes()).hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"), workspace_root
    )
    return context, digest


def _payload(context, digest: str, *, key: str = "ocr-call", mode: str = "text", **options) -> dict:
    instants = options.pop(
        "instants",
        [
            {
                "requested_pts_ns": 1_000_000_000,
                "regions": [
                    {"region_id": "home", "box": {"x_min": 0.05, "y_min": 0.88, "x_max": 0.2, "y_max": 0.92}},
                    {"region_id": "away", "box": {"x_min": 0.05, "y_min": 0.92, "x_max": 0.2, "y_max": 0.96}},
                ],
            },
            {
                "requested_pts_ns": 2_000_000_000,
                "regions": [{"region_id": "home", "box": {"x_min": 0.05, "y_min": 0.88, "x_max": 0.2, "y_max": 0.92}}],
            },
        ],
    )
    return {
        "workspace_id": context.workspace_handle.workspace_id,
        "idempotency_key": key,
        "source": {"uri": "workspace://inputs/clip.mp4", "expected_sha256": digest},
        "options": {
            "recognition_profile_id": options.pop("profile_id", PROFILE_ID),
            "recognition_profile_version": options.pop("profile_version", 1),
            "mode": mode,
            "instants": instants,
        },
        "execution": {"timeout_seconds": options.pop("timeout_seconds", 10)},
    }


def _service(context, tmp_path: Path | None = None, **overrides) -> RunFrameOcrService:
    """The service over stubs, with any of `resolver`, `discoverer`, `recogniser`, `capacity` replaced."""
    resolver = overrides.get("resolver")
    if resolver is None:
        assert tmp_path is not None, "a service without a `resolver` override needs a `tmp_path` for the stub"
        resolver = StubProfileResolver(tmp_path)
    return RunFrameOcrService(
        execution_context=context,
        source=SourceAccess(
            resolver=WorkspaceSourceResolver(max_source_bytes=1024),
            discoverer=overrides.get("discoverer") or FakeVideoDiscoverer(),
        ),
        frame_ocr=FrameOcrDependencies(
            # The stub is a duck-typed resolver, which the concrete class cannot express.
            profiles={(PROFILE_ID, 1): cast(ModelProfileResolver, resolver)},
            recogniser=overrides.get("recogniser") or StubRecogniser(),
        ),
        idempotency_repository=InMemoryIdempotencyRepository(),
        capacity=overrides.get("capacity") or MediaOperationCapacity(1),
    )


def _request(payload: dict) -> RunFrameOcrRequest:
    return RunFrameOcrRequest.model_validate(payload)


@pytest.mark.anyio
async def test_an_uninstalled_recognition_profile_is_refused_before_any_media_work(tmp_path) -> None:
    context, digest = _provision(tmp_path)
    service = _service(
        context,
        resolver=FailingProfileResolver(),
        discoverer=FailingDiscoverer(),
        recogniser=FailingRecogniser(),
    )

    for profile_id, version in (("text-recognition-v9", 1), (PROFILE_ID, 2)):
        result = await service.read(_request(_payload(context, digest, profile_id=profile_id, profile_version=version)))

        assert result.status == "error"
        assert result.error is not None
        assert result.error.code == "ANALYSIS_PROFILE_UNSUPPORTED"
        assert result.error.category == "inference"
        assert result.error.retryable is False
        assert result.source is None and result.data is None and result.lineage is None
        assert result.pipeline is None
        assert result.metrics.bus_outcome is None and result.metrics.pipeline_final_state is None
        assert result.execution.reproducibility == "model_bound"
        assert result.execution.model_profile == profile_id


@pytest.mark.anyio
async def test_reads_come_back_in_request_order_with_both_timestamps_and_lineage(tmp_path) -> None:
    context, digest = _provision(tmp_path)
    recogniser = StubRecogniser(answer=lambda region_id: _read({"home": "HOME:14", "away": "AWAY:9"}[region_id]))
    resolver = StubProfileResolver(tmp_path)

    result = await _service(context, resolver=resolver, recogniser=recogniser).read(_request(_payload(context, digest)))

    assert result.status == "ok", result.error
    assert resolver.calls == [(PROFILE_ID, 1)]
    (plan,) = recogniser.plans  # pylint: disable=unbalanced-tuple-unpacking  # the run fills the list; pylint sees only its empty start
    # The regions reach the recogniser in the decoded frame's pixels, rounded to whole pixels.
    home = plan.instants[0].regions[0]
    assert (plan.frame_width, plan.frame_height) == (WIDTH, HEIGHT)
    assert (home.region_id, home.box.left, home.box.top, home.box.right, home.box.bottom) == ("home", 64, 634, 256, 662)
    (spec,) = recogniser.specs  # pylint: disable=unbalanced-tuple-unpacking  # the run fills the list; pylint sees only its empty start
    assert spec.mode == "text" and spec.alphabet.symbols == (*SYMBOLS, " ")
    assert (spec.input_width, spec.input_height, spec.preprocessing_backend) == (192, 48, "ie")
    data = result.data
    assert data is not None
    assert (data.mode, data.frame_width, data.frame_height) == ("text", WIDTH, HEIGHT)
    assert [(instant.requested_pts_ns, instant.source_pts_ns) for instant in data.instants] == [
        (1_000_000_000, 1_000_000_000 + FRAME_OFFSET_NS),
        (2_000_000_000, 2_000_000_000 + FRAME_OFFSET_NS),
    ]
    assert [[(region.region_id, region.text) for region in instant.regions] for instant in data.instants] == [
        [("home", "HOME:14"), ("away", "AWAY:9")],
        [("home", "HOME:14")],
    ]
    first = data.instants[0].regions[0]
    assert first.status == "read"
    assert first.confidence == min(first.character_confidences) == pytest.approx(0.84)
    lineage = result.lineage
    assert lineage is not None
    assert (lineage.profile_id, lineage.profile_version, lineage.model_family) == (PROFILE_ID, 1, "test-recogniser")
    assert (lineage.network_sha256, lineage.weights_sha256) == ("1" * 64, "2" * 64)
    assert lineage.alphabet_sha256 == sha256("\n".join([*SYMBOLS, " "]).encode("utf-8")).hexdigest()
    assert lineage.alphabet_size == len(SYMBOLS) + 1
    assert (lineage.decoder, lineage.input_width, lineage.input_height) == ("ctc-greedy-v1", 192, 48)
    assert (lineage.canvas_fill, lineage.device) == (128, "CPU")
    assert result.pipeline is not None
    assert (result.pipeline.gstreamer, result.pipeline.dl_streamer) == ("1.28.2", "2026.2.0")
    assert result.metrics.decoded_frame_count == 7
    assert result.metrics.recognised_region_count == 3
    assert (result.metrics.bus_outcome, result.metrics.pipeline_final_state) == ("eos", "NULL")
    assert result.source is not None and result.source.sha256 == digest
    assert result.execution.model_profile == PROFILE_ID


@pytest.mark.anyio
async def test_a_region_with_no_whole_pixel_is_refused_before_any_pipeline(tmp_path) -> None:
    context, digest = _provision(tmp_path)
    # A fortieth of a pixel wide at 1280: area as fractions, none once rounded.
    sliver = {"region_id": "sliver", "box": {"x_min": 0.5, "y_min": 0.1, "x_max": 0.50002, "y_max": 0.2}}

    result = await _service(context, recogniser=FailingRecogniser(), tmp_path=tmp_path).read(
        _request(_payload(context, digest, instants=[{"requested_pts_ns": 0, "regions": [sliver]}]))
    )

    assert result.status == "error" and result.error is not None
    assert (result.error.code, result.error.category) == ("UNSUPPORTED_MEDIA", "media")
    assert result.pipeline is None and result.metrics.pipeline_final_state is None
    # The profile resolved, so the refusal still names what would have read it.
    assert result.lineage is not None and result.lineage.profile_id == PROFILE_ID
    assert result.source is not None


@pytest.mark.anyio
async def test_digits_mode_on_a_profile_without_every_digit_is_refused_before_the_source_is_read(
    tmp_path,
) -> None:
    context, digest = _provision(tmp_path)
    resolver = StubProfileResolver(tmp_path, symbols=list("ABCDEFG0123"))

    result = await _service(
        context, resolver=resolver, discoverer=FailingDiscoverer(), recogniser=FailingRecogniser()
    ).read(_request(_payload(context, digest, mode="digits")))

    assert result.status == "error" and result.error is not None
    assert (result.error.code, result.error.category) == ("ANALYSIS_PROFILE_UNSUPPORTED", "inference")
    assert result.source is None


@pytest.mark.security
@pytest.mark.anyio
async def test_a_model_proc_that_changed_after_verification_is_an_unavailable_profile(tmp_path) -> None:
    context, digest = _provision(tmp_path)
    resolver = StubProfileResolver(tmp_path)
    assert resolver._profile.model_proc_path is not None
    resolver._profile.model_proc_path.write_text("{}", encoding="utf-8")

    result = await _service(
        context, resolver=resolver, discoverer=FailingDiscoverer(), recogniser=FailingRecogniser()
    ).read(_request(_payload(context, digest)))

    assert result.status == "error" and result.error is not None
    assert (result.error.code, result.error.category) == ("MODEL_PROFILE_UNAVAILABLE", "inference")


@pytest.mark.anyio
async def test_a_source_with_no_video_stream_is_refused_before_any_pipeline(tmp_path) -> None:
    context, digest = _provision(tmp_path)

    result = await _service(
        context,
        tmp_path=tmp_path,
        discoverer=FakeVideoDiscoverer(video_streams=()),
        recogniser=FailingRecogniser(),
    ).read(_request(_payload(context, digest)))

    assert result.status == "error" and result.error is not None
    assert (result.error.code, result.error.category) == ("NO_VIDEO_STREAM", "media")
    assert result.metrics.pipeline_final_state is None


@pytest.mark.anyio
@pytest.mark.parametrize("code", ["MODEL_PROFILE_UNAVAILABLE", "FRAME_NOT_FOUND", "MEDIA_CORRUPT"])
async def test_a_recogniser_failure_keeps_its_code_and_its_pipeline_diagnostics(tmp_path, code) -> None:
    context, digest = _provision(tmp_path)
    error = FrameOcrError(code, "failed", bus_outcome="error", pipeline_final_state="NULL", gstreamer_version="1.28.2")

    result = await _service(context, recogniser=StubRecogniser(error=error), tmp_path=tmp_path).read(
        _request(_payload(context, digest))
    )

    assert result.status == "error" and result.error is not None
    assert (result.error.code, result.error.category, result.error.retryable) == (code, "inference", False)
    assert (result.metrics.bus_outcome, result.metrics.pipeline_final_state) == ("error", "NULL")
    assert result.pipeline is not None and result.pipeline.gstreamer == "1.28.2"
    assert result.lineage is not None and result.data is None


@pytest.mark.security
@pytest.mark.anyio
async def test_a_reply_past_the_character_bound_is_refused_rather_than_shortened(tmp_path) -> None:
    context, digest = _provision(tmp_path)
    # 4,096 regions of six characters each: past the bound by about a tenth, and every region legal.
    box = {"x_min": 0.0, "y_min": 0.0, "x_max": 0.05, "y_max": 0.05}
    instants = [
        {"requested_pts_ns": index, "regions": [{"region_id": f"r{slot}", "box": box} for slot in range(16)]}
        for index in range(256)
    ]
    assert 256 * 16 * 6 > MAX_OCR_CHARACTERS

    result = await _service(
        context, recogniser=StubRecogniser(answer=lambda _: _read("AB:123")), tmp_path=tmp_path
    ).read(_request(_payload(context, digest, instants=instants)))

    assert result.status == "error" and result.error is not None
    assert (result.error.code, result.error.category) == ("UNSUPPORTED_MEDIA", "inference")
    assert result.data is None
    assert (result.metrics.bus_outcome, result.metrics.pipeline_final_state) == ("eos", "NULL")


@pytest.mark.anyio
async def test_digits_mode_reports_not_digits_and_no_text_as_answers(tmp_path) -> None:
    context, digest = _provision(tmp_path)
    answers = {
        "home": _read("14"),
        "away": CtcRead(status="not_digits", text=None, confidence=None, character_confidences=()),
    }

    result = await _service(
        context,
        recogniser=StubRecogniser(
            answer=lambda region_id: answers.get(
                region_id, CtcRead(status="no_text", text=None, confidence=None, character_confidences=())
            )
        ),
        tmp_path=tmp_path,
    ).read(_request(_payload(context, digest, mode="digits")))

    assert result.status == "ok", result.error
    assert result.data is not None
    statuses = [(region.region_id, region.status, region.text) for region in result.data.instants[0].regions]
    assert statuses == [("home", "read", "14"), ("away", "not_digits", None)]


@pytest.mark.anyio
async def test_one_key_replays_its_result_and_refuses_different_arguments(tmp_path) -> None:
    context, digest = _provision(tmp_path)
    recogniser = StubRecogniser()
    service = _service(context, recogniser=recogniser, tmp_path=tmp_path)

    first = await service.read(_request(_payload(context, digest, key="same")))
    replay = await service.read(_request(_payload(context, digest, key="same")))
    conflict = await service.read(_request(_payload(context, digest, key="same", mode="digits")))

    assert first.status == "ok"
    assert replay == first
    assert len(recogniser.plans) == 1
    assert conflict.status == "error" and conflict.error is not None
    assert conflict.error.code == "IDEMPOTENCY_CONFLICT"
    assert conflict.operation_id == first.operation_id


@pytest.mark.security
@pytest.mark.anyio
async def test_a_busy_media_slot_is_refused_as_retryable_and_not_recorded(tmp_path) -> None:
    context, digest = _provision(tmp_path)
    capacity = MediaOperationCapacity(1)
    recogniser = StubRecogniser()
    service = _service(context, recogniser=recogniser, capacity=capacity, tmp_path=tmp_path)

    held, release = anyio.Event(), anyio.Event()

    async def hold_the_slot() -> None:
        async with capacity.admit():
            held.set()
            await release.wait()

    refused = None
    async with anyio.create_task_group() as group:
        group.start_soon(hold_the_slot)
        await held.wait()
        refused = await service.read(_request(_payload(context, digest, key="busy")))
        release.set()
    retried = await service.read(_request(_payload(context, digest, key="busy")))

    assert refused is not None
    assert refused.status == "error" and refused.error is not None
    assert (refused.error.code, refused.error.retryable) == ("CAPACITY_EXCEEDED", True)
    assert retried.status == "ok"
    assert len(recogniser.plans) == 1


@pytest.mark.security
@pytest.mark.anyio
async def test_the_deadline_is_a_retryable_failure(tmp_path) -> None:
    context, digest = _provision(tmp_path)

    result = await _service(context, recogniser=StubRecogniser(blocks=True), tmp_path=tmp_path).read(
        _request(_payload(context, digest, timeout_seconds=1))
    )

    assert result.status == "error" and result.error is not None
    assert (result.error.code, result.error.category, result.error.retryable) == (
        "DEADLINE_EXCEEDED",
        "execution",
        True,
    )


@pytest.mark.anyio
async def test_a_recogniser_cancelled_by_the_deadline_reports_the_deadline(tmp_path) -> None:
    # The adapter observes the scope's cancellation between polls and raises its own cancellation
    # type; the service asks which scope fired, so its own deadline is not mistaken for a caller's cancel.
    context, digest = _provision(tmp_path)

    class CancelledAtTheDeadline:
        async def recognise(self, source_path, plan, recogniser, timeout_seconds):
            try:
                await anyio.sleep_forever()
            except anyio.get_cancelled_exc_class() as cancelled:
                raise FrameOcrCancelled(
                    cancelled, bus_outcome="cancelled", pipeline_final_state="NULL", gstreamer_version="1.28.2"
                ) from None

    result = await _service(context, recogniser=CancelledAtTheDeadline(), tmp_path=tmp_path).read(
        _request(_payload(context, digest, timeout_seconds=1))
    )

    assert result.status == "error" and result.error is not None
    assert result.error.code == "DEADLINE_EXCEEDED"
    assert (result.metrics.bus_outcome, result.metrics.pipeline_final_state) == ("cancelled", "NULL")


@pytest.mark.anyio
async def test_a_caller_cancellation_is_recorded_without_a_code_and_replayed(tmp_path) -> None:
    context, digest = _provision(tmp_path)
    started = anyio.Event()

    class SlowRecogniser(StubRecogniser):
        async def recognise(self, source_path, plan, recogniser, timeout_seconds):
            started.set()
            return await super().recognise(source_path, plan, recogniser, timeout_seconds)

    service = _service(context, recogniser=SlowRecogniser(blocks=True), tmp_path=tmp_path)
    request = _request(_payload(context, digest, key="cancelled"))

    async with anyio.create_task_group() as group:
        group.start_soon(service.read, request)
        await started.wait()
        group.cancel_scope.cancel()

    replay = await service.read(request)
    assert isinstance(replay, RunFrameOcrResult)
    assert replay.status == "cancelled"
    assert replay.error is not None and replay.error.code is None


def _server(context, tmp_path: Path, **overrides):
    """A server registering only `run_frame_ocr`, over the same stubs as `_service`."""
    return create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=overrides.get("discoverer") or FakeVideoDiscoverer(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        inference=InferenceDependencies(
            frame_ocr=FrameOcrDependencies(
                # The stub is a duck-typed resolver, which the concrete class cannot express.
                profiles={
                    (PROFILE_ID, 1): cast(
                        ModelProfileResolver, overrides.get("resolver") or StubProfileResolver(tmp_path)
                    )
                },
                recogniser=overrides.get("recogniser") or StubRecogniser(),
            )
        ),
    )


def _arguments(payload: dict) -> dict:
    """A request as a client sends it: the workspace is the server's, so it is left out."""
    return {key: value for key, value in payload.items() if key != "workspace_id"}


@pytest.mark.anyio
async def test_an_uninstalled_recognition_profile_is_refused_through_a_client_too(tmp_path) -> None:
    context, digest = _provision(tmp_path)
    server = _server(
        context,
        tmp_path,
        resolver=FailingProfileResolver(),
        discoverer=FailingDiscoverer(),
        recogniser=FailingRecogniser(),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "run_frame_ocr", _arguments(_payload(context, digest, profile_id="text-recognition-v9"))
        )

    result = RunFrameOcrResult.model_validate(response.structured_content)
    assert response.is_error is True
    assert result.error is not None and result.error.code == "ANALYSIS_PROFILE_UNSUPPORTED"
    assert result.pipeline is None and result.metrics.pipeline_final_state is None


@pytest.mark.anyio
async def test_direct_service_and_mcp_results_have_equivalent_typed_semantics(tmp_path) -> None:
    """The translation drops nothing: status, reads, both timestamps, lineage, metrics, final state."""
    context, digest = _provision(tmp_path)
    recogniser = StubRecogniser(answer=lambda region_id: _read({"home": "HOME:14", "away": "AWAY:9"}[region_id]))

    direct = await _service(context, tmp_path, recogniser=recogniser).read(
        _request(_payload(context, digest, key="direct"))
    )
    async with Client(_server(context, tmp_path, recogniser=recogniser), mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("run_frame_ocr", _arguments(_payload(context, digest, key="through-mcp")))

    through_mcp = RunFrameOcrResult.model_validate(response.structured_content)
    assert response.is_error is False
    assert direct.status == "ok"
    assert through_mcp.model_dump(exclude={"operation_id", "metrics"}) == direct.model_dump(
        exclude={"operation_id", "metrics"}
    )
    assert through_mcp.metrics.model_dump(exclude={"elapsed_ns"}) == direct.metrics.model_dump(exclude={"elapsed_ns"})
    assert (through_mcp.metrics.bus_outcome, through_mcp.metrics.pipeline_final_state) == ("eos", "NULL")


@pytest.mark.anyio
async def test_run_frame_ocr_is_discoverable_and_annotated_as_read_only(tmp_path) -> None:
    """It publishes nothing and changes nothing, so an interactive client need not prompt for it."""
    context, _ = _provision(tmp_path)

    async with Client(_server(context, tmp_path), mode=PROTOCOL_VERSION) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    advertised = tools["run_frame_ocr"]
    assert advertised.annotations is not None
    assert advertised.annotations.read_only_hint is True
    assert advertised.annotations.destructive_hint is False
    assert advertised.annotations.idempotent_hint is True
    assert advertised.annotations.open_world_hint is False
    schema = advertised.input_schema
    assert set(schema["required"]) == {"idempotency_key", "source", "options"}
    assert "workspace_id" not in schema["required"]
    assert schema["$defs"]["RunFrameOcrOptions"]["properties"]["instants"]["maxItems"] == 256


@pytest.mark.anyio
async def test_advertised_schema_enforces_the_result_truth_table(tmp_path) -> None:
    """Read from a live server: the envelope admits exactly the four legal status-and-payload states.

    Hand-written rather than generated, because the schema export builds a server with no model cache,
    which does not advertise this tool at all.
    """
    context, _ = _provision(tmp_path)

    async with Client(_server(context, tmp_path), mode=PROTOCOL_VERSION) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    schema = tools["run_frame_ocr"].output_schema
    assert schema is not None
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    data = {
        "mode": "digits",
        "frame_width": 1280,
        "frame_height": 720,
        "instants": [
            {
                "requested_pts_ns": 0,
                "source_pts_ns": 33_333_333,
                "regions": [
                    {
                        "region_id": "home",
                        "status": "read",
                        "text": "14",
                        "confidence": 0.9,
                        "character_confidences": [0.9, 0.95],
                    }
                ],
            }
        ],
    }
    error = {
        "code": "ANALYSIS_PROFILE_UNSUPPORTED",
        "category": "inference",
        "message": "The recognition profile is not installed.",
        "retryable": False,
    }
    payload = {
        "status": "ok",
        "operation_id": "operation-1",
        "source": None,
        "data": data,
        "lineage": None,
        "pipeline": None,
        "warnings": [],
        "execution": {
            "tool_contract": "run_frame_ocr@0.1.0",
            "pipeline": "frame-ocr",
            "configuration": "grey-canvas-gvainference-ctc-greedy-finite-video-v1",
            "reproducibility": "model_bound",
            "model_profile": PROFILE_ID,
        },
        "metrics": {"elapsed_ns": 123_456},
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


def _described(root: dict, field: dict) -> bool:
    """A description beside the field, or on the one shape it refers to: the generated page's rule."""
    if field.get("description"):
        return True
    branches = [branch for branch in field.get("anyOf", ()) if branch.get("type") != "null"]
    reference = branches[0].get("$ref") if len(branches) == 1 else field.get("$ref")
    if not isinstance(reference, str):
        return False
    return bool(root.get("$defs", {}).get(reference.rsplit("/", 1)[-1], {}).get("description"))


@pytest.mark.anyio
async def test_every_advertised_run_frame_ocr_field_carries_a_description(tmp_path) -> None:
    """The contract suite's description ratchet reads a server with no model cache, which does not
    advertise this tool, so the same rule is applied here to the live schema."""
    context, _ = _provision(tmp_path)

    async with Client(_server(context, tmp_path), mode=PROTOCOL_VERSION) as client:
        tool = {tool.name: tool for tool in (await client.list_tools()).tools}["run_frame_ocr"]

    assert tool.description and tool.description.strip()
    assert tool.output_schema is not None
    gaps = [
        f"{side}: {owner}.{name}"
        for side, schema in (("request", tool.input_schema), ("result", tool.output_schema))
        for owner, definition in [("<root>", schema), *schema.get("$defs", {}).items()]
        for name, field in definition.get("properties", {}).items()
        if not _described(schema, field)
    ]
    assert not gaps, gaps


@pytest.mark.security
@pytest.mark.anyio
async def test_another_workspace_is_refused_before_any_profile_source_or_model_work(tmp_path) -> None:
    context, digest = _provision(tmp_path)
    payload = _payload(context, digest) | {"workspace_id": "another-workspace"}

    result = await _service(
        context, resolver=FailingProfileResolver(), discoverer=FailingDiscoverer(), recogniser=FailingRecogniser()
    ).read(_request(payload))

    assert result.status == "error" and result.error is not None
    assert (result.error.code, result.error.category) == ("SOURCE_UNAVAILABLE", "source")
    assert result.source is None and result.lineage is None and result.pipeline is None


@pytest.mark.security
@pytest.mark.anyio
async def test_a_read_longer_than_one_region_may_hold_is_refused_typed(tmp_path) -> None:
    """The decoder cannot emit more characters than its steps, but a profile with more steps than the
    contract's 40 could: the reply is refused, never raised as a validation error past the service."""
    context, digest = _provision(tmp_path)
    recogniser = StubRecogniser(answer=lambda region_id: _read("A" * 41 if region_id == "home" else "AWAY:9"))

    result = await _service(context, tmp_path, recogniser=recogniser).read(_request(_payload(context, digest)))

    assert result.status == "error" and result.error is not None
    assert (result.error.code, result.error.category) == ("UNSUPPORTED_MEDIA", "inference")
    assert result.data is None
    assert (result.metrics.bus_outcome, result.metrics.pipeline_final_state) == ("eos", "NULL")


@pytest.mark.anyio
async def test_text_mode_on_a_digits_only_profile_is_refused_before_the_source_is_read(tmp_path) -> None:
    context, digest = _provision(tmp_path)
    resolver = StubProfileResolver(tmp_path, symbols=list("0123456789"))

    result = await _service(
        context, resolver=resolver, discoverer=FailingDiscoverer(), recogniser=FailingRecogniser()
    ).read(_request(_payload(context, digest, mode="text")))

    assert result.status == "error" and result.error is not None
    assert (result.error.code, result.error.category) == ("ANALYSIS_PROFILE_UNSUPPORTED", "inference")
    assert result.source is None


@pytest.mark.anyio
async def test_the_profiles_precision_hint_reaches_the_recogniser(tmp_path) -> None:
    context, digest = _provision(tmp_path)
    resolver = StubProfileResolver(tmp_path)
    hinted = resolver._profile.manifest.model_copy(
        update={"inference": resolver._profile.manifest.inference.model_copy(update={"precision_hint": "bf16"})}
    )
    resolver._profile = resolver._profile.__class__(**{**resolver._profile.__dict__, "manifest": hinted})
    recogniser = StubRecogniser()

    result = await _service(context, resolver=resolver, recogniser=recogniser).read(_request(_payload(context, digest)))

    assert result.status == "ok", result.error
    assert recogniser.specs[0].inference_precision == "bf16"


@pytest.mark.anyio
async def test_a_profile_on_any_backend_but_ie_is_refused_before_the_source_is_read(tmp_path) -> None:
    """Measured in the pinned image: only `ie` applies a model-proc's input pre-processing. `opencv`
    either ignores it or fails pre-processing in a way that leaves the element wedged in PAUSED, which
    no teardown order releases, so such a profile never reaches an element."""
    context, digest = _provision(tmp_path)
    resolver = StubProfileResolver(tmp_path)
    manifest = resolver._profile.manifest
    opencv = manifest.model_copy(
        update={"inference": manifest.inference.model_copy(update={"preprocessing_backend": "opencv"})}
    )
    resolver._profile = resolver._profile.__class__(**{**resolver._profile.__dict__, "manifest": opencv})

    result = await _service(
        context, resolver=resolver, discoverer=FailingDiscoverer(), recogniser=FailingRecogniser()
    ).read(_request(_payload(context, digest)))

    assert result.status == "error" and result.error is not None
    assert (result.error.code, result.error.category) == ("ANALYSIS_PROFILE_UNSUPPORTED", "inference")
    assert result.source is None
