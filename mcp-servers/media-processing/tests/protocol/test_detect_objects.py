# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
# One module for the tool's whole protocol layer; splitting it by concern is a separate change.
# pylint: disable=too-many-lines
# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

from collections.abc import Callable
from hashlib import sha256
from itertools import product
from pathlib import Path, PurePosixPath

import anyio
import pytest
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError
from mcp.client import Client
from mcp.types import ToolAnnotations  # noqa: F401  (imported for parity with sibling tests)
from pydantic import ValidationError

from media_mcp.artifacts.provenance import ArtifactOrigin
from media_mcp.artifacts.read import WorkspaceArtifactReader
from media_mcp.artifacts.workspace import ArtifactPublication, WorkspaceArtifactStore
from media_mcp.contracts.artifact import SourceTimeRange
from media_mcp.contracts.common import SourceIdentity
from media_mcp.contracts.detections import (
    MAX_DETECTIONS_PER_FRAME,
    DetectionImageRef,
    DetectObjectsRequest,
    DetectObjectsResult,
)
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.mcp.server import (
    DetectionDependencies,
    InferenceDependencies,
    create_server,
)
from media_mcp.pipelines import detect_objects as detect_objects_module
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.detect_objects import DetectObjectsService
from media_mcp.pipelines.detections import (
    DetectedObject,
    DetectorSpec,
    ImageAnalysis,
    ImageDetectionCancelled,
    ImageDetectionError,
)
from media_mcp.pipelines.models import (
    ModelCompatibility,
    ModelFileSpec,
    ModelFingerprint,
    ModelInferenceSpec,
    ModelProcSpec,
    ModelProfile,
    ProfileSource,
    ResolvedModelProfile,
    StaticInputShape,
)
from media_mcp.sources.workspace import WorkspaceSourceResolver

PROTOCOL_VERSION = "2026-07-28"
#: A fixture identity, not a catalog one. `_profile` below fabricates every field — a static 960x960
#: input, a model-proc, two labels — so naming it after a committed profile would make the module read
#: as evidence about that profile's document, which it is not. `_model_proc_less_profile` deliberately
#: does the opposite: it names `coco-detection-v1` because it reproduces that document's real shape.
PROFILE_ID = "example-detection-v1"
FRAME_PTS_NS = 42_033_333_333


class StubImageDetector:
    """Records what it was asked to do, so a test can assert it was never asked at all."""

    def __init__(self, detections=(), *, width=1280, height=720, error=None) -> None:
        self._detections = tuple(detections)
        self._width = width
        self._height = height
        self._error = error
        self.detect_calls: list[Path] = []
        self.detector_specs: list[DetectorSpec] = []
        self.crop_calls: list[Path] = []

    async def detect(self, image_path, detector, timeout_seconds) -> ImageAnalysis:
        self.detect_calls.append(image_path)
        self.detector_specs.append(detector)
        if self._error is not None:
            raise self._error
        return ImageAnalysis(
            detections=self._detections,
            width=self._width,
            height=self._height,
            bus_outcome="eos",
            pipeline_final_state="NULL",
        )

    async def crop(self, request, timeout_seconds) -> None:
        self.crop_calls.append(request.output_path)
        request.output_path.write_bytes(b"\xff\xd8\xff-a-crop")


class StubProfileResolver:
    def __init__(self, tmp_path: Path, *, version: int = 1) -> None:
        self._tmp_path = tmp_path
        self._version = version
        self.calls: list[tuple[str, int | None]] = []

    async def resolve(self, profile_id: str, *, profile_version=None):
        self.calls.append((profile_id, profile_version))
        return _profile(self._tmp_path, version=self._version)


class FailingProfileResolver:
    """Fails the test if it is reached. Proves the profile gate ran before any model work."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def resolve(self, profile_id: str, *, profile_version=None):
        self.calls.append(profile_id)
        raise AssertionError("the profile resolver must not be reached")


def _profile(tmp_path: Path, *, version: int = 1) -> ResolvedModelProfile:
    manifest = ModelProfile(
        profile_id=PROFILE_ID,
        profile_version=version,
        role="object_detection",
        model_family="test-detector",
        precision="FP32",
        source=ProfileSource(
            provider="test",
            revision="1",
            license="Apache-2.0",
            license_url="https://example.invalid/license",
            model_card_url="https://example.invalid/card",
        ),
        files=[
            ModelFileSpec(
                role="network",
                path="model.xml",
                url="https://example.invalid/model.xml",
                size_bytes=1,
                sha256="1" * 64,
            ),
            ModelFileSpec(
                role="weights",
                path="model.bin",
                url="https://example.invalid/model.bin",
                size_bytes=1,
                sha256="2" * 64,
            ),
        ],
        model_proc=ModelProcSpec(path="model-proc.json", sha256="3" * 64),
        input=StaticInputShape(kind="static", width=960, height=960, layout="NCHW", color_order="BGR"),
        # The two labels this fixture's model emits, in the order it emits them: what used to be a
        # list of id-and-name pairs is now the ordered list the network or its model-proc declares.
        fingerprint=ModelFingerprint(digest="4" * 64, model_type=None, labels=["ball", "rim"]),
        inference=ModelInferenceSpec(
            device="CPU",
            preprocessing_backend="auto",
            batch_size=1,
            inference_interval=1,
            threshold=0.25,
        ),
        compatibility=ModelCompatibility(image="pinned-image", gstreamer="1.28.2", dl_streamer="2026.1.0"),
        # Both files record their origin URL above, which is what a content hash pins.
        pin="content_hash",
    )
    return ResolvedModelProfile(
        manifest=manifest,
        network_path=tmp_path / "model.xml",
        model_proc_path=tmp_path / "model-proc.json",
        network_sha256="1" * 64,
        weights_sha256="2" * 64,
        model_proc_sha256="3" * 64,
    )


def _model_proc_less_profile(tmp_path: Path) -> ResolvedModelProfile:
    """A profile shaped like the generalist detector: dynamic input shape, no model-proc.

    The contract refuses a dynamic shape *with* a model-proc, so this is the only shape such an
    export can take, and it is what makes three of `ModelLineage`'s fields unfillable.
    """
    committed = _profile(tmp_path).manifest.model_dump(mode="json")
    committed["profile_id"] = "coco-detection-v1"
    committed["model_proc"] = None
    committed["input"] = {"kind": "dynamic", "layout": "NCHW", "color_order": "BGR"}
    committed["inference"]["preprocessing_backend"] = "auto"
    return ResolvedModelProfile(
        manifest=ModelProfile.model_validate(committed),
        network_path=tmp_path / "model.xml",
        model_proc_path=None,
        network_sha256="1" * 64,
        weights_sha256="2" * 64,
        model_proc_sha256=None,
    )


class ModelProcLessResolver:
    def __init__(self, tmp_path: Path) -> None:
        self._tmp_path = tmp_path

    async def resolve(self, profile_id: str, *, profile_version=None):
        return _model_proc_less_profile(self._tmp_path)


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
    store, context, *, name: str, payload: bytes, source: SourceIdentity | None = None
) -> DetectionImageRef:
    """Publish one frame the way `sample_frames` does, and return the reference a caller holds."""
    async with store.stage(context) as staged:
        staged.path.write_bytes(payload)
        (stored,) = await store.finalize_many(
            context,
            (
                ArtifactPublication(
                    staged=staged,
                    relative_path=PurePosixPath("frames", f"{name}.jpg"),
                    origin=ArtifactOrigin(
                        artifact_id=name,
                        media_type="image/jpeg",
                        source_range=SourceTimeRange(start_ns=FRAME_PTS_NS, end_ns=FRAME_PTS_NS + 33_333_333),
                        source=source or _source(),
                        tool_contract="sample_frames@0.1.0",
                    ),
                ),
            ),
        )
    return DetectionImageRef(artifact_uri=stored.uri, expected_sha256=f"sha256:{stored.sha256}")


def _service(context, resolver, detector, *, version=1, capacity=None, profile_id=PROFILE_ID):
    return DetectObjectsService(
        execution_context=context,
        artifact_reader=WorkspaceArtifactReader(),
        detection_profiles={(profile_id, version): resolver},
        detector=detector,
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        capacity=capacity or MediaOperationCapacity(1),
    )


def _server(context, resolver, detector, *, version=1):
    # The factory pairs an execution context with a source resolver whatever tools are registered,
    # so both are supplied. No source tool is registered here: nothing else is configured for one.
    return create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        inference=InferenceDependencies(
            detection=DetectionDependencies(profiles={(PROFILE_ID, version): resolver}, detector=detector)
        ),
    )


def _payload(images, key="call-1", profile_id=PROFILE_ID, **options):
    return {
        "idempotency_key": key,
        "images": [image.model_dump() for image in images],
        "options": {
            "detection_profile_id": profile_id,
            "detection_profile_version": 1,
            **options,
        },
    }


def _request(context, images, key="call-1", profile_id=PROFILE_ID, **options) -> DetectObjectsRequest:
    return DetectObjectsRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            **_payload(images, key, profile_id, **options),
        }
    )


@pytest.mark.anyio
async def test_an_uninstalled_profile_version_is_refused_before_any_model_work(
    tmp_path,
) -> None:
    """Version 2 of an installed profile is not the installed profile.

    Both collaborators fail the test if reached, which is the only way to prove the gate ran *before*
    the model stage rather than after it.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    image = await _publish_frame(store, context, name="frame1", payload=b"\xff\xd8\xff-1")
    resolver = FailingProfileResolver()
    detector = StubImageDetector(error=AssertionError("the detector must not be reached"))

    result = await _service(context, resolver, detector).detect(_request(context, [image], detection_profile_version=2))

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "ANALYSIS_PROFILE_UNSUPPORTED"
    assert result.error.category == "inference"
    assert result.error.retryable is False
    assert result.data is None
    assert result.model is None
    assert result.pipeline is None
    assert result.metrics.bus_outcome is None
    assert resolver.calls == []
    assert detector.detect_calls == []


@pytest.mark.anyio
async def test_an_uninstalled_profile_id_is_refused_before_any_model_work(tmp_path) -> None:
    """The identity half of the same gate, now that one cache can install several profiles.

    A caller names a profile the server does not have — a misspelling, or one installed in another
    deployment — and both collaborators fail the test if reached, so this asserts the ordering rather
    than merely that an error came back.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    image = await _publish_frame(store, context, name="frame1", payload=b"\xff\xd8\xff-1")
    resolver = FailingProfileResolver()
    detector = StubImageDetector(error=AssertionError("the detector must not be reached"))

    result = await _service(context, resolver, detector).detect(
        DetectObjectsRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "call-1",
                "images": [image.model_dump()],
                "options": {
                    "detection_profile_id": "coco-detection-v1",
                    "detection_profile_version": 1,
                },
            }
        )
    )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "ANALYSIS_PROFILE_UNSUPPORTED"
    assert result.error.category == "inference"
    assert result.error.retryable is False
    assert result.data is None
    assert resolver.calls == []
    assert detector.detect_calls == []


@pytest.mark.security
def test_a_source_uri_in_the_images_argument_is_refused() -> None:
    """The images argument is an artifact channel, and only an artifact channel.

    Refused by the contract rather than by the reader, so a source URI never reaches a filesystem
    lookup at all. This is what keeps the tool from becoming a second source path.
    """
    for uri in (
        "workspace://inputs/basketball.mp4",
        "workspace://artifacts/../inputs/basketball.mp4",
        "/tmp/basketball.mp4",
    ):
        with pytest.raises(ValidationError):
            DetectionImageRef(artifact_uri=uri, expected_sha256=f"sha256:{'a' * 64}")

    # A bare digest is the *source* form, and accepting it here would invite the confusion the
    # prefix exists to prevent.
    with pytest.raises(ValidationError):
        DetectionImageRef(artifact_uri="workspace://artifacts/frames/f.jpg", expected_sha256="a" * 64)


@pytest.mark.anyio
async def test_min_confidence_filters_the_reply_without_changing_the_model_threshold(
    tmp_path,
) -> None:
    """Two numbers that are easy to confuse, reported separately so a caller cannot."""
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    image = await _publish_frame(store, context, name="frame1", payload=b"\xff\xd8\xff-1")
    detector = StubImageDetector(
        [
            DetectedObject("ball", 0, 0.77, 0.58, 0.31, 0.62, 0.36),
            DetectedObject("rim", 1, 0.94, 0.61, 0.18, 0.71, 0.27),
            DetectedObject("ball", 0, 0.28, 0.10, 0.10, 0.20, 0.20),
        ]
    )

    result = await _service(context, StubProfileResolver(tmp_path), detector).detect(
        _request(context, [image], min_confidence=0.3)
    )

    assert result.status == "ok"
    assert result.data is not None
    detections = result.data.images[0].detections
    assert [found.label for found in detections] == ["rim", "ball"]
    assert [found.confidence for found in detections] == [0.94, 0.77]
    assert result.data.min_confidence == 0.3
    assert result.model is not None
    assert result.model.threshold == 0.25
    assert (result.model.profile_id, result.model.profile_version) == (PROFILE_ID, 1)
    assert result.data.images[0].source_pts_ns == FRAME_PTS_NS
    assert result.execution.reproducibility == "model_bound"
    assert result.execution.model_profile == PROFILE_ID


@pytest.mark.anyio
async def test_lineage_names_which_version_of_the_profile_answered(tmp_path) -> None:
    """A profile is selected by id **and** version everywhere else, so lineage has to carry both.

    Without the version a stored detection cannot be told apart from one made by v1 of the same
    profile except by comparing checksums against a document the reader may no longer have — and the
    two versions may differ in threshold, labels or input geometry. The version comes from the
    resolved profile document rather than from the request, so it reports what actually answered.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    image = await _publish_frame(store, context, name="frame1", payload=b"\xff\xd8\xff-1")
    detector = StubImageDetector([DetectedObject("rim", 1, 0.94, 0.6, 0.1, 0.7, 0.2)])

    result = await _service(context, StubProfileResolver(tmp_path, version=2), detector, version=2).detect(
        _request(context, [image], key="v2", detection_profile_version=2)
    )

    assert result.status == "ok", result.error
    assert result.model is not None
    assert (result.model.profile_id, result.model.profile_version) == (PROFILE_ID, 2)


@pytest.mark.anyio
async def test_a_model_proc_less_profile_reports_where_post_processing_came_from(
    tmp_path,
) -> None:
    """Three nulls a caller must be able to interpret, plus the field that interprets them.

    A model whose network declares its own post-processing has no model-proc to checksum and no fixed
    input geometry, so those three lineage fields are null. `post_processing` is what makes that
    informative rather than mysterious, and it is read from the profile rather than inferred from the
    null. The adapter is also handed no model-proc path at all, because supplying one would suppress
    the metadata that selects post-processing.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    image = await _publish_frame(store, context, name="frame1", payload=b"\xff\xd8\xff-1")
    detector = StubImageDetector([DetectedObject("car", 2, 0.83, 0.1, 0.2, 0.3, 0.4)])

    result = await _service(context, ModelProcLessResolver(tmp_path), detector, profile_id="coco-detection-v1").detect(
        _request(context, [image], key="embedded", profile_id="coco-detection-v1")
    )

    assert result.status == "ok", result.error
    assert result.model is not None
    assert result.model.post_processing == "embedded_metadata"
    assert result.model.model_proc_sha256 is None
    assert result.model.input_width is None
    assert result.model.input_height is None
    assert result.model.input_layout == "NCHW"
    assert result.model.input_color_order == "BGR"
    assert result.model.preprocessing_backend == "auto"
    assert len(detector.detector_specs) == 1
    spec = detector.detector_specs[0]
    assert spec.model_proc_path is None
    assert spec.color_order == "BGR"
    assert spec.preprocessing_backend == "auto"


@pytest.mark.anyio
async def test_a_profile_with_a_model_proc_reports_it_and_hands_it_to_the_adapter(
    tmp_path,
) -> None:
    """The other side of the same pair, so neither value can be a constant."""
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    image = await _publish_frame(store, context, name="frame1", payload=b"\xff\xd8\xff-1")
    detector = StubImageDetector([DetectedObject("rim", 1, 0.94, 0.6, 0.1, 0.7, 0.2)])

    result = await _service(context, StubProfileResolver(tmp_path), detector).detect(
        _request(context, [image], key="model-proc")
    )

    assert result.status == "ok", result.error
    assert result.model is not None
    assert result.model.post_processing == "model_proc"
    assert result.model.model_proc_sha256 == "3" * 64
    assert (result.model.input_width, result.model.input_height) == (960, 960)
    assert len(detector.detector_specs) == 1
    spec = detector.detector_specs[0]
    assert spec.model_proc_path == tmp_path / "model-proc.json"


@pytest.mark.anyio
async def test_an_image_with_no_detection_is_ok_rather_than_a_failure(tmp_path) -> None:
    """Empty is an answer. The model looked and reported nothing."""
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    first = await _publish_frame(store, context, name="frame1", payload=b"\xff\xd8\xff-1")
    second = await _publish_frame(store, context, name="frame2", payload=b"\xff\xd8\xff-2")
    detector = StubImageDetector()

    result = await _service(context, StubProfileResolver(tmp_path), detector).detect(_request(context, [first, second]))

    assert result.status == "ok"
    assert result.data is not None
    assert result.data.image_count == 2
    assert [image.artifact_uri for image in result.data.images] == [
        first.artifact_uri,
        second.artifact_uri,
    ]
    assert all(image.detections == [] for image in result.data.images)
    assert all(image.truncated is False for image in result.data.images)
    assert result.artifacts == []
    assert result.metrics.analysed_image_count == 2
    assert result.metrics.bus_outcome == "eos"
    assert result.metrics.pipeline_final_state == "NULL"


@pytest.mark.security
@pytest.mark.anyio
async def test_a_result_past_the_detection_bound_is_refused_rather_than_truncated(
    tmp_path,
) -> None:
    """A shortened list reads exactly like a complete one, so the run is refused instead.

    Checked against what the model reported rather than what the filter kept: the response cannot
    carry the image either way.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    image = await _publish_frame(store, context, name="frame1", payload=b"\xff\xd8\xff-1")
    detector = StubImageDetector(
        [DetectedObject("ball", 0, 0.5, 0.1, 0.1, 0.2, 0.2) for _ in range(MAX_DETECTIONS_PER_FRAME + 1)]
    )

    result = await _service(context, StubProfileResolver(tmp_path), detector).detect(
        _request(context, [image], min_confidence=0.9)
    )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "UNSUPPORTED_MEDIA"
    # The category names the *stage* that failed, not the code, so this arrives as `inference`
    # rather than the `media` a decode-only tool reports for the same code. `error-codes.md`
    # documents that divergence and nothing else pins it, which is how the registry came to
    # describe this refusal as `media` for a while.
    assert result.error.category == "inference"
    assert result.data is None


@pytest.mark.anyio
async def test_images_from_two_sources_are_refused_before_any_model_work(tmp_path) -> None:
    """One call answers about one video, checked against recorded provenance.

    The refusal reads the record rather than the request, so relabelling cannot get around it.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    first = await _publish_frame(store, context, name="frame1", payload=b"\xff\xd8\xff-1")
    second = await _publish_frame(
        store,
        context,
        name="frame2",
        payload=b"\xff\xd8\xff-2",
        source=_source("d4" * 32),
    )
    detector = StubImageDetector()

    result = await _service(context, StubProfileResolver(tmp_path), detector).detect(_request(context, [first, second]))

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "SOURCE_SET_INCONSISTENT"
    assert result.error.category == "source"
    assert result.error.retryable is False
    assert detector.detect_calls == []


@pytest.mark.anyio
async def test_crops_publish_all_or_none_and_carry_the_frame_instant(tmp_path) -> None:
    """Every retained detection gets a crop, or the call publishes nothing.

    Each crop's range is the frame's own instant, which is what keeps a crop locatable on the video
    timeline rather than only inside a file.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    image = await _publish_frame(store, context, name="frame1", payload=b"\xff\xd8\xff-1")
    detector = StubImageDetector(
        [
            DetectedObject("rim", 1, 0.94, 0.61, 0.18, 0.71, 0.27),
            DetectedObject("ball", 0, 0.77, 0.58, 0.31, 0.62, 0.36),
        ]
    )

    result = await _service(context, StubProfileResolver(tmp_path), detector).detect(
        _request(context, [image], publish_crops=True)
    )

    assert result.status == "ok"
    assert result.data is not None
    assert len(result.artifacts) == 2
    assert len(detector.crop_calls) == 2
    published = {artifact.artifact_id for artifact in result.artifacts}
    cited = {detection.crop_artifact_id for detection in result.data.images[0].detections}
    assert cited == published
    for artifact in result.artifacts:
        assert artifact.media_type == "image/jpeg"
        assert artifact.source_range.start_ns == FRAME_PTS_NS
        assert artifact.uri.startswith("workspace://artifacts/crops/")


@pytest.mark.anyio
async def test_a_crop_failure_publishes_nothing(tmp_path) -> None:
    """The crop set is one transaction, so a failure part-way leaves no artifact behind."""
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    image = await _publish_frame(store, context, name="frame1", payload=b"\xff\xd8\xff-1")

    class FailingCropDetector(StubImageDetector):
        async def crop(self, request, timeout_seconds) -> None:
            self.crop_calls.append(request.output_path)
            raise ImageDetectionError("MEDIA_CORRUPT", "The crop could not be written.")

    detector = FailingCropDetector([DetectedObject("rim", 1, 0.94, 0.61, 0.18, 0.71, 0.27)])
    result = await _service(context, StubProfileResolver(tmp_path), detector).detect(
        _request(context, [image], publish_crops=True)
    )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "MEDIA_CORRUPT"
    assert result.artifacts == []
    crop_root = context.workspace_root / "artifacts" / "crops"
    assert not crop_root.exists() or list(crop_root.iterdir()) == []
    staging_root = context.workspace_root / "artifacts" / ".staging"
    assert not staging_root.exists() or list(staging_root.iterdir()) == []


@pytest.mark.anyio
async def test_direct_service_and_mcp_results_have_equivalent_typed_semantics(
    tmp_path,
) -> None:
    """The translation drops nothing: status, detections, lineage, metrics, and final state."""
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    image = await _publish_frame(store, context, name="frame1", payload=b"\xff\xd8\xff-1")
    detections = [DetectedObject("rim", 1, 0.94, 0.61, 0.18, 0.71, 0.27)]

    direct = await _service(context, StubProfileResolver(tmp_path), StubImageDetector(detections)).detect(
        _request(context, [image], key="direct")
    )

    server = _server(context, StubProfileResolver(tmp_path), StubImageDetector(detections))
    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("detect_objects", _payload([image], key="through-mcp"))

    through_mcp = DetectObjectsResult.model_validate(response.structured_content)
    assert response.is_error is False
    assert through_mcp.model_dump(exclude={"operation_id", "metrics"}) == direct.model_dump(
        exclude={"operation_id", "metrics"}
    )
    assert through_mcp.metrics.bus_outcome == direct.metrics.bus_outcome == "eos"


@pytest.mark.anyio
async def test_detect_objects_is_discoverable_and_its_schema_is_honest(tmp_path) -> None:
    """The advertised schema is what a calling model reads, so it is read from a live server."""
    context = _context(tmp_path)
    server = _server(context, StubProfileResolver(tmp_path), StubImageDetector())

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        listing = await client.list_tools()

    tools = {tool.name: tool for tool in listing.tools}
    assert "detect_objects" in tools
    advertised = tools["detect_objects"]
    assert advertised.annotations is not None
    # It publishes crop artifacts when asked, so read-only would be a lie that stops an interactive
    # client prompting for a side effect that really happens.
    assert advertised.annotations.read_only_hint is False
    assert advertised.annotations.idempotent_hint is True
    assert advertised.annotations.open_world_hint is False
    schema = advertised.input_schema
    assert schema["properties"]["images"]["maxItems"] == 32
    assert "workspace_id" not in schema.get("required", [])
    assert set(schema["required"]) == {"idempotency_key", "images", "options"}


@pytest.mark.anyio
async def test_a_replayed_call_returns_the_recorded_result(tmp_path) -> None:
    """The tool publishes artifacts, so it owns an idempotency record worth replaying."""
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    image = await _publish_frame(store, context, name="frame1", payload=b"\xff\xd8\xff-1")
    detector = StubImageDetector([DetectedObject("rim", 1, 0.94, 0.61, 0.18, 0.71, 0.27)])
    service = _service(context, StubProfileResolver(tmp_path), detector)

    first = await service.detect(_request(context, [image], key="same", publish_crops=True))
    second = await service.detect(_request(context, [image], key="same", publish_crops=True))

    assert first.status == second.status == "ok"
    assert first.operation_id == second.operation_id
    assert first.artifacts == second.artifacts
    # One execution, replayed. The detector ran once.
    assert len(detector.detect_calls) == 1


@pytest.mark.anyio
async def test_a_conflicting_reuse_of_one_key_is_refused(tmp_path) -> None:
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    first = await _publish_frame(store, context, name="frame1", payload=b"\xff\xd8\xff-1")
    second = await _publish_frame(store, context, name="frame2", payload=b"\xff\xd8\xff-2")
    service = _service(context, StubProfileResolver(tmp_path), StubImageDetector())

    await service.detect(_request(context, [first], key="same"))
    conflicting = await service.detect(_request(context, [second], key="same"))

    assert conflicting.status == "error"
    assert conflicting.error is not None
    assert conflicting.error.code == "IDEMPOTENCY_CONFLICT"


@pytest.mark.security
@pytest.mark.anyio
async def test_capacity_refusal_releases_the_slot_for_a_following_operation(
    tmp_path,
) -> None:
    """A refused call must not keep the single pipeline slot it never got."""

    class BlockingDetector(StubImageDetector):
        def __init__(self) -> None:
            super().__init__()
            self.started = anyio.Event()
            self.release = anyio.Event()

        async def detect(self, *args, **kwargs):
            self.started.set()
            await self.release.wait()
            return await super().detect(*args, **kwargs)

    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    image = await _publish_frame(store, context, name="frame1", payload=b"\xff\xd8\xff-1")
    detector = BlockingDetector()
    service = _service(
        context,
        StubProfileResolver(tmp_path),
        detector,
        capacity=MediaOperationCapacity(1),
    )

    refused: DetectObjectsResult | None = None
    async with anyio.create_task_group() as task_group:
        task_group.start_soon(lambda: service.detect(_request(context, [image], key="active")))
        await detector.started.wait()
        refused = await service.detect(_request(context, [image], key="excess"))
        detector.release.set()

    assert refused is not None
    assert refused.status == "error"
    assert refused.error is not None
    assert refused.error.code == "CAPACITY_EXCEEDED"
    assert refused.error.retryable is True
    assert len(detector.detect_calls) == 1

    accepted = await service.detect(_request(context, [image], key="accepted"))
    assert accepted.status == "ok"
    assert len(detector.detect_calls) == 2


@pytest.mark.security
@pytest.mark.anyio
async def test_a_tampered_artifact_is_refused_before_the_detector(tmp_path) -> None:
    """The bytes analysed are the ones the store measured, or the call fails."""
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    image = await _publish_frame(store, context, name="frame1", payload=b"\xff\xd8\xff-1")
    published = context.workspace_root / "artifacts" / "frames" / "frame1.jpg"
    published.chmod(0o600)
    published.write_bytes(b"\xff\xd8\xff-tampered")
    detector = StubImageDetector()

    result = await _service(context, StubProfileResolver(tmp_path), detector).detect(_request(context, [image]))

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "SOURCE_CHECKSUM_MISMATCH"
    assert detector.detect_calls == []
    assert sha256(published.read_bytes()).hexdigest() != image.expected_sha256


@pytest.mark.anyio
async def test_advertised_schema_enforces_the_result_truth_table_and_box_order(
    tmp_path,
) -> None:
    """Read from a live server, because a hand-written copy can disagree with the code.

    Two properties. The envelope admits exactly the four legal status-and-payload combinations, so a
    half-visible result is impossible rather than merely unusual. And the box ordering is documented on
    every axis, because a caller reading one field's description is the only place it is visible.
    """
    context = _context(tmp_path)
    server = _server(context, StubProfileResolver(tmp_path), StubImageDetector())

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    schema = tools["detect_objects"].output_schema
    assert schema is not None
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    data = {
        "detection_profile_id": PROFILE_ID,
        "detection_profile_version": 1,
        "min_confidence": None,
        "image_count": 1,
        "images": [
            {
                "artifact_uri": "workspace://artifacts/frames/frame1.jpg",
                "source_pts_ns": FRAME_PTS_NS,
                "width": 1280,
                "height": 720,
                "truncated": False,
                "detections": [],
            }
        ],
    }
    error = {
        "code": "ANALYSIS_PROFILE_UNSUPPORTED",
        "category": "inference",
        "message": "The detection profile is not installed.",
        "retryable": False,
    }
    payload = {
        "status": "ok",
        "operation_id": "operation-1",
        "source": None,
        "data": data,
        "artifacts": [],
        "model": None,
        "pipeline": None,
        "warnings": [],
        "execution": {
            "tool_contract": "detect_objects@0.1.0",
            "pipeline": "image-object-detector",
            "configuration": "jpeg-still-gvadetect-normalized-boxes-finite-video-poc-v1",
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

    box_schema = schema["$defs"]["NormalizedBox"]
    assert "Both axes are ordered" in box_schema["description"]
    for field, expected in (
        ("x_min", "Left edge, 0 to 1, and never greater than x_max."),
        ("y_min", "Top edge, 0 to 1, and never greater than y_max."),
        ("x_max", "Right edge, 0 to 1, and never less than x_min."),
        ("y_max", "Bottom edge, 0 to 1, and never less than y_min."),
    ):
        assert box_schema["properties"][field]["description"] == expected


@pytest.mark.security
@pytest.mark.anyio
async def test_the_operation_deadline_covers_model_profile_resolution(tmp_path) -> None:
    """Resolving and verifying the profile happens *inside* the deadline, not before it.

    Verification hashes model files, so a slow or hostile cache could otherwise consume unbounded time
    while the caller's budget sat unused. The blocking resolver is never released by this test: the only
    thing that can end the call is the deadline, which is what makes the outcome the assertion.
    """

    class BlockingProfileResolver:
        def __init__(self) -> None:
            self.entered = anyio.Event()

        async def resolve(self, profile_id: str, *, profile_version=None):
            self.entered.set()
            await anyio.sleep_forever()

    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    image = await _publish_frame(store, context, name="frame1", payload=b"\xff\xd8\xff-1")
    resolver = BlockingProfileResolver()
    detector = StubImageDetector()

    result = await _service(context, resolver, detector).detect(
        DetectObjectsRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                **_payload([image], key="slow-profile"),
                "execution": {"timeout_seconds": 1},
            }
        )
    )

    assert resolver.entered.is_set(), "the resolver must be reached inside the deadline"
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "DEADLINE_EXCEEDED"
    assert result.error.retryable is True
    # Never reached, because the profile never resolved: the ordering the service promises.
    assert detector.detect_calls == []
    assert result.model is None
    assert result.pipeline is None


@pytest.mark.anyio
async def test_unreadable_inference_metadata_becomes_a_typed_result_and_the_next_call_succeeds(
    tmp_path,
) -> None:
    """Metadata the adapter cannot parse is the profile's failure, reported with its teardown state.

    Then a healthy call runs in the same service. Native state crosses operation boundaries, so the
    second call is the assertion that catches a pipeline the first one left behind — the first call
    failing correctly proves nothing about its own cleanup.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    image = await _publish_frame(store, context, name="frame1", payload=b"\xff\xd8\xff-1")

    class MetadataFailingDetector(StubImageDetector):
        def __init__(self) -> None:
            super().__init__([DetectedObject("rim", 1, 0.94, 0.61, 0.18, 0.71, 0.27)])
            self.attempts = 0

        async def detect(self, *args, **kwargs):
            self.attempts += 1
            if self.attempts == 1:
                raise ImageDetectionError(
                    "MODEL_PROFILE_UNAVAILABLE",
                    "The inference metadata is unavailable.",
                    bus_outcome="eos",
                    pipeline_final_state="NULL",
                )
            return await super().detect(*args, **kwargs)

    detector = MetadataFailingDetector()
    service = _service(context, StubProfileResolver(tmp_path), detector)

    failed = await service.detect(_request(context, [image], key="malformed"))
    assert failed.status == "error"
    assert failed.error is not None
    assert failed.error.code == "MODEL_PROFILE_UNAVAILABLE"
    assert failed.error.category == "inference"
    assert failed.error.retryable is False
    assert failed.data is None
    assert failed.artifacts == []

    healthy = await service.detect(_request(context, [image], key="healthy"))
    assert healthy.status == "ok", healthy.error
    assert healthy.data is not None
    assert healthy.data.images[0].detections
    assert detector.attempts == 2


class NativeWorkDetector:
    """Stands in for the adapter while native work runs: a cancel reaches the worker, which reports
    it as the adapter does, with the pipeline's terminal state, through `run_native`'s translation."""

    def __init__(self, on_entry: Callable[[], None] = lambda: None) -> None:
        self.entered = anyio.Event()
        self.on_entry = on_entry

    async def detect(self, image_path, detector, timeout_seconds) -> ImageAnalysis:
        self.on_entry()
        self.entered.set()
        try:
            await anyio.sleep_forever()
        except anyio.get_cancelled_exc_class() as cancelled:
            raise ImageDetectionCancelled(cancelled, pipeline_final_state="NULL") from cancelled
        raise AssertionError("unreachable")

    async def crop(self, request, timeout_seconds) -> None:
        raise AssertionError("no crop was asked for")


@pytest.mark.security
@pytest.mark.anyio
async def test_the_services_own_deadline_during_native_work_is_a_typed_deadline(
    tmp_path, monkeypatch, native_work_deadline
) -> None:
    """Measured in the pinned image at load 2.8: with the model still loading inside `set_state` when
    the budget ran out, the adapter's cancellation escaped the service as a bare `CancelledError`.

    The deadline expires as the detector starts its work rather than after a fixed time, so it fires
    inside that work on every run, whatever the host's load. A fixed 0.05 s budget also covered reading
    and hashing the published frame, and a loaded runner could spend it before the detector was reached.
    """
    monkeypatch.setattr(detect_objects_module, "fail_after", native_work_deadline.fail_after)
    context = _context(tmp_path)
    image = await _publish_frame(WorkspaceArtifactStore(), context, name="frame1", payload=b"\xff\xd8\xff-1")
    detector = NativeWorkDetector(on_entry=native_work_deadline.expire)

    result = await _service(context, StubProfileResolver(tmp_path), detector).detect(
        _request(context, [image], key="slow-model")
    )

    assert detector.entered.is_set()
    assert result.status == "error"
    assert result.error is not None
    assert (result.error.code, result.error.retryable) == ("DEADLINE_EXCEEDED", True)
    assert result.metrics.pipeline_final_state == "NULL"


@pytest.mark.anyio
async def test_a_callers_own_cancel_during_native_work_stays_a_cancellation(tmp_path) -> None:
    """The other half of the discrimination: only the service's own deadline becomes a failure."""
    context = _context(tmp_path)
    image = await _publish_frame(WorkspaceArtifactStore(), context, name="frame1", payload=b"\xff\xd8\xff-1")
    detector = NativeWorkDetector()
    service = _service(context, StubProfileResolver(tmp_path), detector)
    cancelled: list[BaseException] = []

    async def call(scope: anyio.CancelScope) -> None:
        with scope:
            try:
                await service.detect(_request(context, [image], key="cancelled"))
            except anyio.get_cancelled_exc_class() as error:
                cancelled.append(error)
                raise

    scope = anyio.CancelScope()
    async with anyio.create_task_group() as group:
        group.start_soon(call, scope)
        await detector.entered.wait()
        scope.cancel()

    assert cancelled, "the caller's cancellation must propagate, not become a failure"
    replay = await service.detect(_request(context, [image], key="cancelled"))
    assert replay.status == "cancelled" and replay.error is not None and replay.error.code is None


@pytest.mark.anyio
async def test_a_batch_capable_detector_analyses_the_whole_set_in_one_request(tmp_path) -> None:
    """One model load per call: the adapter is handed every image at once, in request order, and
    each answer lands on its own image."""

    class BatchingDetector(StubImageDetector):
        def __init__(self) -> None:
            super().__init__()
            self.batches: list[tuple[Path, ...]] = []

        async def detect_many(self, image_paths, detector, timeout_seconds):
            self.batches.append(tuple(image_paths))
            return tuple(
                ImageAnalysis(
                    detections=(DetectedObject("rim", 1, 0.9 - index / 10, 0.1, 0.1, 0.2, 0.2),),
                    width=100 + index,
                    height=50,
                    bus_outcome="eos",
                    pipeline_final_state="NULL",
                )
                for index in range(len(image_paths))
            )

    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    images = [
        await _publish_frame(store, context, name=f"frame{index}", payload=b"\xff\xd8\xff-%d" % index)
        for index in range(3)
    ]
    detector = BatchingDetector()

    result = await _service(context, StubProfileResolver(tmp_path), detector).detect(
        _request(context, images, key="batch")
    )

    assert result.status == "ok", result.error
    assert len(detector.batches) == 1
    assert len(detector.batches[0]) == 3
    assert detector.detect_calls == []
    assert result.data is not None
    assert [image.width for image in result.data.images] == [100, 101, 102]
    assert [image.artifact_uri for image in result.data.images] == [image.artifact_uri for image in images]
