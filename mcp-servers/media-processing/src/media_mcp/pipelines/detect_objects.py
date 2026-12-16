# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The `detect_objects` service: local detection over frame artifacts this server published.

Three orderings here are contractual rather than incidental.

The **profile is resolved from the installed set before any artifact is opened**, so an unknown
identifier or version is refused with no bytes read and no pipeline to report. The **artifacts are read
and their provenance checked before the detector is built**, which is what lets the result report where
each detection sits on the original video's timeline without taking a timestamp from the request. And a
**set of images spanning two sources is refused before any model work**, because the result envelope
carries exactly one verified source and a detection that cannot be joined to one asset is not worth
returning.

Crops are published as one transaction over the whole set, the way a chunk set is: a failure part-way
publishes nothing rather than a prefix, so the detection list and the artifact list can never disagree.
"""

import json
from collections.abc import Callable, Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass
from hashlib import sha256
from pathlib import PurePosixPath
from secrets import token_urlsafe
from time import monotonic_ns
from typing import Literal, cast

from anyio import CancelScope, current_time, fail_after

from media_mcp.artifacts.provenance import ArtifactOrigin
from media_mcp.artifacts.read import ResolvedArtifact, WorkspaceArtifactReader
from media_mcp.artifacts.workspace import (
    ArtifactPublication,
    ArtifactStore,
    ArtifactStoreError,
)
from media_mcp.contracts.artifact import ArtifactRef
from media_mcp.contracts.common import ExecutionRef, SourceIdentity
from media_mcp.contracts.detections import (
    MAX_CROPS_PER_REQUEST,
    MAX_DETECTIONS_PER_FRAME,
    DetectedImage,
    DetectObjectsData,
    DetectObjectsMetrics,
    DetectObjectsRequest,
    DetectObjectsResult,
    ImageDetection,
    ModelLineage,
    NormalizedBox,
    PipelineLineage,
)
from media_mcp.execution import LocalExecutionContext
from media_mcp.idempotency.memory import IdempotencyRepository, IdempotencyScope
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.detections import (
    CropRequest,
    DetectedObject,
    DetectorSpec,
    ImageAnalysis,
    ImageDetectionCancelled,
    ImageDetectionError,
    ImageDetector,
    detect_images,
)
from media_mcp.pipelines.models import (
    ModelProfileError,
    ModelProfileResolver,
    ResolvedModelProfile,
)
from media_mcp.pipelines.operation import OperationFailure, run_idempotent_operation
from media_mcp.sources.workspace import SourcePolicyError

TOOL_CONTRACT = "detect_objects@0.1.0"
#: What the metrics contract admits. The graph runner reports either value as a plain `str`; the
#: contract model validates it when the metrics are built, so the casts below only tell the type
#: checker what that validation already enforces.
_BusOutcome = Literal["eos", "error", "cancelled"]
_FinalState = Literal["NULL"]
RUNTIME_IMAGE = "intel/dlstreamer@sha256:2380ef0ae8564e63e07bb8764d198bddee0f872ac675f52f158989a1087b34cb"
#: One configuration identity for the one thing this tool does: decode a published still and run one
#: detector over it. Hashed into every crop's artifact id, so changing how a crop is produced changes
#: every id a caller may have recorded.
CONFIGURATION = "jpeg-still-gvadetect-normalized-boxes-finite-video-poc-v1"


class DetectionProfileUnsupported(RuntimeError):
    """An identifier or version outside the installed set, refused before any artifact is opened."""

    code = "ANALYSIS_PROFILE_UNSUPPORTED"
    retryable = False


@dataclass(frozen=True)
class _Run:
    """Everything one call carries, so the stages pass a value instead of eight parameters."""

    request: DetectObjectsRequest
    profile: ResolvedModelProfile
    images: tuple[ResolvedArtifact, ...]
    source: SourceIdentity
    operation_id: str
    remaining_seconds: Callable[[], float]


class DetectObjectsService:
    def __init__(  # pylint: disable=too-many-arguments  # keyword-only collaborators, one per dependency
        self,
        *,
        execution_context: LocalExecutionContext,
        artifact_reader: WorkspaceArtifactReader,
        detection_profiles: Mapping[tuple[str, int], ModelProfileResolver],
        detector: ImageDetector,
        artifact_store: ArtifactStore,
        idempotency_repository: IdempotencyRepository,
        capacity: MediaOperationCapacity | None = None,
    ) -> None:
        self._execution_context = execution_context
        self._artifact_reader = artifact_reader
        self._detection_profiles = dict(detection_profiles)
        self._detector = detector
        self._artifact_store = artifact_store
        self._idempotency_repository = idempotency_repository
        self._capacity = capacity or MediaOperationCapacity(1)

    async def detect(self, request: DetectObjectsRequest) -> DetectObjectsResult:
        started_ns = monotonic_ns()
        execution = self._execution_ref(request)

        def error_result(operation_id: str, failure: OperationFailure) -> DetectObjectsResult:
            return self._error_result(operation_id, execution, started_ns, failure)

        if request.workspace_id != self._execution_context.workspace_handle.workspace_id:
            return error_result(token_urlsafe(18), OperationFailure.source_unavailable())
        resolver = self._detection_profiles.get(
            (
                request.options.detection_profile_id,
                request.options.detection_profile_version,
            )
        )
        if resolver is None:
            return error_result(
                token_urlsafe(18),
                OperationFailure.inference_stage(
                    DetectionProfileUnsupported("The detection profile is not installed.")
                ),
            )

        return await run_idempotent_operation(
            repository=self._idempotency_repository,
            scope=IdempotencyScope(
                principal_id=self._execution_context.identity.principal_id,
                tenant_id=self._execution_context.identity.tenant_id,
                workspace_id=request.workspace_id,
                tool_contract=TOOL_CONTRACT,
                key=request.idempotency_key,
            ),
            request_hash=self._request_hash(request),
            capacity=self._capacity,
            execute=lambda operation_id: self._execute(request, resolver, operation_id, execution, started_ns),
            error_result=error_result,
            cancelled_error_type=ImageDetectionCancelled,
        )

    async def _execute(
        self,
        request: DetectObjectsRequest,
        resolver: ModelProfileResolver,
        operation_id: str,
        execution: ExecutionRef,
        started_ns: int,
    ) -> DetectObjectsResult:
        # Held across the except arms so a failure raised past the reads still names the source those
        # artifacts came from. A null `source` means nothing was verified.
        verified: SourceIdentity | None = None
        deadline: CancelScope | None = None

        def failed(failure: OperationFailure) -> DetectObjectsResult:
            return self._error_result(operation_id, execution, started_ns, failure, source=verified)

        try:
            with fail_after(request.execution.timeout_seconds) as deadline:
                profile = await resolver.resolve(
                    request.options.detection_profile_id,
                    profile_version=request.options.detection_profile_version,
                )
                async with AsyncExitStack() as stack:
                    images = tuple(
                        [
                            await stack.enter_async_context(
                                self._artifact_reader.lease(
                                    self._execution_context,
                                    artifact_uri=image.artifact_uri,
                                    expected_sha256=image.expected_sha256,
                                )
                            )
                            for image in request.images
                        ]
                    )
                    verified = self._one_source(images)
                    run = _Run(
                        request=request,
                        profile=profile,
                        images=images,
                        source=verified,
                        operation_id=operation_id,
                        remaining_seconds=lambda: deadline.deadline - current_time(),
                    )
                    return await self._analyse(run, execution, started_ns)
        except ImageDetectionCancelled as error:
            # **Our own deadline, or the caller's cancel: only the scope can say.** When the budget
            # runs out during native work the adapter reports the cancellation it observed, which is
            # not the scope's own exception, so `fail_after` passes it through rather than raising
            # `TimeoutError`, and it would leave this service as a bare cancellation of a scope that
            # has already exited. Measured in the pinned image at load 2.8: the model still loading
            # inside `set_state` when a 1 s budget expired, 3 of 3 runs.
            if deadline is None or not deadline.cancel_called:
                raise
            return failed(OperationFailure.deadline_exceeded(error))
        except SourcePolicyError as error:
            return failed(OperationFailure.source_policy(error.code, str(error)))
        except (ModelProfileError, ImageDetectionError) as error:
            return failed(OperationFailure.inference_stage(error))
        # **`TimeoutError` is a subclass of `OSError`, so it is caught first or not at all.**
        # Ordered the other way round a deadline is reported as a non-retryable artifact-write
        # failure: the caller is told its bytes could not be persisted and that retrying is
        # pointless, when its own budget ran out and a retry is exactly the remedy.
        except TimeoutError:
            return failed(OperationFailure.deadline_exceeded())
        except (ArtifactStoreError, OSError) as error:
            return failed(OperationFailure.artifact_write_error(error))

    @staticmethod
    def _one_source(images: tuple[ResolvedArtifact, ...]) -> SourceIdentity:
        """One call answers about one video, checked against recorded provenance.

        Read from what publication recorded rather than from anything the request asserts, so a caller
        cannot present frames from two videos as one asset by relabelling them.
        """
        sources = {image.provenance.source.source_id for image in images}
        if len(sources) != 1:
            raise SourcePolicyError(
                "SOURCE_SET_INCONSISTENT",
                "Every image in one call must come from the same source.",
            )
        return images[0].provenance.source

    async def _analyse(self, run: _Run, execution: ExecutionRef, started_ns: int) -> DetectObjectsResult:
        detector = self._detector_spec(run.profile)
        # One batch for the whole set where the adapter offers it: the model is then loaded and
        # compiled once per call rather than once per image, which was nearly all of the time.
        analyses = list(
            await detect_images(
                self._detector,
                [image.path for image in run.images],
                detector,
                run.remaining_seconds,
            )
        )
        retained = tuple(self._retained(analysis, run.request.options.min_confidence) for analysis in analyses)
        self._refuse_unreportable(analyses, retained, run.request.options.publish_crops)
        crops = await self._publish_crops(run, retained)
        last = analyses[-1]
        return DetectObjectsResult(
            status="ok",
            operation_id=run.operation_id,
            source=run.source,
            data=DetectObjectsData(
                detection_profile_id=run.request.options.detection_profile_id,
                detection_profile_version=run.request.options.detection_profile_version,
                min_confidence=run.request.options.min_confidence,
                image_count=len(run.images),
                images=[
                    self._image_record(index, image, analysis, kept, crops)
                    for index, (image, analysis, kept) in enumerate(zip(run.images, analyses, retained, strict=True))
                ],
            ),
            artifacts=[crop for _, crop in sorted(crops.items())],
            model=self._model_lineage(run.profile),
            pipeline=PipelineLineage(
                image=RUNTIME_IMAGE,
                gstreamer=run.profile.manifest.compatibility.gstreamer,
                dl_streamer=run.profile.manifest.compatibility.dl_streamer,
            ),
            execution=execution,
            metrics=DetectObjectsMetrics(
                elapsed_ns=monotonic_ns() - started_ns,
                analysed_image_count=len(analyses),
                bus_outcome=cast(_BusOutcome, last.bus_outcome),
                pipeline_final_state=cast(_FinalState, last.pipeline_final_state),
            ),
            warnings=[],
            error=None,
        )

    @staticmethod
    def _retained(analysis: ImageAnalysis, min_confidence: float | None) -> tuple[DetectedObject, ...]:
        """The reply's list: filtered by the caller's floor, then ordered by descending confidence.

        A pure decision, so the unit layer proves it without a pipeline. The filter never changes what
        the model did — `model.threshold` still reports the model's own floor.
        """
        floor = 0.0 if min_confidence is None else min_confidence
        kept = [detection for detection in analysis.detections if detection.confidence >= floor]
        return tuple(sorted(kept, key=lambda found: -found.confidence))

    @staticmethod
    def _refuse_unreportable(
        analyses: list[ImageAnalysis],
        retained: tuple[tuple[DetectedObject, ...], ...],
        publish_crops: bool,
    ) -> None:
        """Refuse a run whose answer does not fit the result, rather than shortening a list.

        Two bounds, and both are refusals for the same reason `chunk_video` refuses an overflowing
        fragment set: a shortened list reads exactly like a complete one. The detection bound is
        checked against what the **model reported**, not against what the filter kept, because the
        result describes an image the response cannot carry either way.
        """
        if any(len(analysis.detections) > MAX_DETECTIONS_PER_FRAME for analysis in analyses):
            raise ImageDetectionError(
                "UNSUPPORTED_MEDIA",
                "An image holds more detections than one result can carry.",
            )
        if publish_crops and sum(len(kept) for kept in retained) > MAX_CROPS_PER_REQUEST:
            raise ImageDetectionError(
                "UNSUPPORTED_MEDIA",
                "The retained detections would exceed the crop bound for one call.",
            )

    async def _publish_crops(
        self, run: _Run, retained: tuple[tuple[DetectedObject, ...], ...]
    ) -> dict[tuple[int, int], ArtifactRef]:
        """Cut and publish every crop, or none of them.

        Keyed by image and detection index so the record builder can find each crop without depending
        on publication order, which the store is free to change.
        """
        if not run.request.options.publish_crops:
            return {}
        planned = [
            (image_index, detection_index, image, detection)
            for image_index, (image, kept) in enumerate(zip(run.images, retained))
            for detection_index, detection in enumerate(kept)
        ]
        if not planned:
            return {}
        published: dict[tuple[int, int], ArtifactRef] = {}
        async with AsyncExitStack() as stack:
            publications = []
            for image_index, detection_index, image, detection in planned:
                staged = await stack.enter_async_context(self._artifact_store.stage(self._execution_context))
                await self._detector.crop(
                    CropRequest(
                        image_path=image.path,
                        output_path=staged.path,
                        x_min=detection.x_min,
                        y_min=detection.y_min,
                        x_max=detection.x_max,
                        y_max=detection.y_max,
                    ),
                    run.remaining_seconds(),
                )
                artifact_id = self._crop_id(run, image, detection_index)
                publications.append(
                    (
                        (image_index, detection_index),
                        artifact_id,
                        ArtifactPublication(
                            staged=staged,
                            relative_path=PurePosixPath("crops", f"{artifact_id}.jpg"),
                            origin=ArtifactOrigin(
                                artifact_id=artifact_id,
                                media_type="image/jpeg",
                                # The crop shows the same instant as the frame it came from, which is
                                # what keeps it locatable on the video's timeline.
                                source_range=image.reference.source_range,
                                source=run.source,
                                tool_contract=TOOL_CONTRACT,
                            ),
                        ),
                    )
                )
            stored = await self._artifact_store.finalize_many(
                self._execution_context,
                tuple(publication for _, _, publication in publications),
            )
        for (key, artifact_id, publication), item in zip(publications, stored, strict=True):
            published[key] = ArtifactRef(
                artifact_id=artifact_id,
                uri=item.uri,
                media_type="image/jpeg",
                size_bytes=item.size_bytes,
                sha256=f"sha256:{item.sha256}",
                source_range=publication.origin.source_range,
            )
        return published

    def _image_record(
        self,
        image_index: int,
        image: ResolvedArtifact,
        analysis: ImageAnalysis,
        retained: tuple[DetectedObject, ...],
        crops: dict[tuple[int, int], ArtifactRef],
    ) -> DetectedImage:
        return DetectedImage(
            artifact_uri=image.reference.uri,
            # Read from the record rather than from the request: this is what makes the detection
            # locatable on the original video rather than only inside a file.
            source_pts_ns=image.provenance.source_range.start_ns,
            width=analysis.width,
            height=analysis.height,
            detections=[
                ImageDetection(
                    detection_id=f"det_{index + 1:04d}",
                    label=detection.label,
                    label_id=detection.label_id,
                    confidence=detection.confidence,
                    box=NormalizedBox(
                        x_min=detection.x_min,
                        y_min=detection.y_min,
                        x_max=detection.x_max,
                        y_max=detection.y_max,
                    ),
                    crop_artifact_id=self._crop_artifact_id(crops, image_index, index),
                )
                for index, detection in enumerate(retained)
            ],
        )

    @staticmethod
    def _crop_artifact_id(
        crops: dict[tuple[int, int], ArtifactRef],
        image_index: int,
        detection_index: int,
    ) -> str | None:
        crop = crops.get((image_index, detection_index))
        return None if crop is None else crop.artifact_id

    def _crop_id(self, run: _Run, image: ResolvedArtifact, detection_index: int) -> str:
        """Deterministic under the frame, the profile, and the detection's position in the reply."""
        payload = {
            "artifact_id": image.reference.artifact_id,
            "artifact_sha256": image.reference.sha256,
            "configuration": CONFIGURATION,
            "detection_index": detection_index,
            "profile_id": run.request.options.detection_profile_id,
            "profile_version": run.request.options.detection_profile_version,
            "tool_contract": TOOL_CONTRACT,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return sha256(canonical).hexdigest()

    @staticmethod
    def _detector_spec(profile: ResolvedModelProfile) -> DetectorSpec:
        """What the adapter runs, taken entirely from the verified profile.

        Built once per call rather than once per image: it is the same model for every image in one
        request, and rebuilding it per image would invite the settings to diverge across a set.
        """
        manifest = profile.manifest
        return DetectorSpec(
            network_path=profile.network_path,
            model_proc_path=profile.model_proc_path,
            device=manifest.inference.device,
            threshold=DetectObjectsService._threshold(profile),
            color_order=manifest.input.color_order,
            preprocessing_backend=manifest.inference.preprocessing_backend,
        )

    @staticmethod
    def _threshold(profile: ResolvedModelProfile) -> float:
        """The detector's own floor. An object-detection profile does not validate without one."""
        threshold = profile.manifest.inference.threshold
        if threshold is None:
            raise ModelProfileError("the detection profile records no threshold")
        return threshold

    @staticmethod
    def _model_lineage(profile: ResolvedModelProfile) -> ModelLineage:
        manifest = profile.manifest
        shape = manifest.input
        return ModelLineage(
            profile_id=manifest.profile_id,
            # From the document rather than from the request: the resolver refuses a version mismatch,
            # so these agree today, and a lineage that echoed the request would say what was asked for
            # rather than what answered.
            profile_version=manifest.profile_version,
            model_family=manifest.model_family,
            precision=manifest.precision,
            network_sha256=profile.network_sha256,
            weights_sha256=profile.weights_sha256,
            # Named from the profile rather than inferred from the null, so a caller reading a null
            # checksum is told which of the two supply routes produced these detections.
            post_processing=("embedded_metadata" if manifest.model_proc is None else "model_proc"),
            model_proc_sha256=profile.model_proc_sha256,
            device=manifest.inference.device,
            threshold=DetectObjectsService._threshold(profile),
            preprocessing_backend=manifest.inference.preprocessing_backend,
            # A dynamic shape has no fixed geometry to report. The discriminated union is what makes
            # that a null rather than a zero: `width` does not exist on the dynamic member at all.
            input_width=shape.width if shape.kind == "static" else None,
            input_height=shape.height if shape.kind == "static" else None,
            input_layout=shape.layout,
            input_color_order=shape.color_order,
        )

    @staticmethod
    def _request_hash(request: DetectObjectsRequest) -> str:
        payload = request.model_dump(mode="json", exclude={"idempotency_key"})
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return sha256(canonical).hexdigest()

    @staticmethod
    def _execution_ref(request: DetectObjectsRequest) -> ExecutionRef:
        """Built before the first possible failure, so even the earliest error carries lineage.

        The profile identity comes from the request rather than from a resolved profile, because an
        error result exists for calls that never resolved one — and a `model_bound` result that named
        no profile would be lineage a caller cannot act on.
        """
        return ExecutionRef(
            tool_contract=TOOL_CONTRACT,
            pipeline="image-object-detector",
            configuration=CONFIGURATION,
            reproducibility="model_bound",
            model_profile=request.options.detection_profile_id,
        )

    @staticmethod
    def _error_result(
        operation_id: str,
        execution: ExecutionRef,
        started_ns: int,
        failure: OperationFailure,
        source: SourceIdentity | None = None,
    ) -> DetectObjectsResult:
        return DetectObjectsResult(
            status=failure.status,
            operation_id=operation_id,
            source=source,
            data=None,
            execution=execution,
            # The pipeline's diagnostics travel on the failure path too: they matter most there.
            metrics=DetectObjectsMetrics(
                elapsed_ns=monotonic_ns() - started_ns,
                bus_outcome=cast(_BusOutcome | None, failure.bus_outcome),
                pipeline_final_state=cast(_FinalState | None, failure.pipeline_final_state),
            ),
            warnings=[],
            error=failure.structured_error,
        )
