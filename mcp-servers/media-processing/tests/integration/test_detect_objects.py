# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`detect_objects` against real CPU inference, in the pinned container.

The chain this proves is the whole point of the tool: `sample_frames` publishes a frame, the artifact
store records where it came from, and `detect_objects` reads that frame back and says what is in it *at
the source timestamp the record carries*. Nothing here takes a timestamp from a request.

The expected label and confidence floor are the fixture manifest's own recorded values, not numbers
chosen here.
"""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from media_mcp.artifacts.read import WorkspaceArtifactReader
from media_mcp.artifacts.workspace import WorkspaceArtifactStore
from media_mcp.contracts.detections import DetectObjectsRequest
from media_mcp.contracts.frames import SampleFramesRequest
from media_mcp.execution import LocalExecutionContext, LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.detect_objects import DetectObjectsService
from media_mcp.pipelines.gst_detections import GstImageDetector
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.pipelines.gst_frames import GstFrameSampler
from media_mcp.pipelines.models import (
    InstalledProfiles,
    ModelProfileResolver,
    operator_profile_id,
    profiles_directory,
)
from media_mcp.pipelines.sample_frames import SampleFramesService
from media_mcp.sources.workspace import WorkspaceSourceResolver

POSITIVE_FIXTURE = Path(__file__).parents[1] / "media" / "h264-omz-crossroad-1f.mp4"
#: The generalist COCO-80 detector, and the only committed `object_detection` profile. Its document
#: carries **no model-proc**: an Ultralytics export declares its own post-processing in `rt_info`, and
#: handing the element a model-proc as well would suppress it.
PROFILE_ID = "coco-detection-v1"
# Asked of the package rather than spelled as a container path: the document is package data, so it
# travels wherever the package is installed and no image layout is assumed here.
MODEL_MANIFEST = profiles_directory() / f"{PROFILE_ID}.json"
MODEL_CACHE = Path("/models")


def _expected_inference() -> dict:
    """What the fixture's own manifest records the pinned detector should find in it.

    Keyed by profile and checked, because an expectation recorded for a different detector would
    still be a dictionary with the right keys — and every assertion below would then be measuring
    nothing. `test_the_recorded_expectation_agrees_with_the_committed_profile` covers the other half.
    """
    manifest = POSITIVE_FIXTURE.with_suffix(".json")
    expected = json.loads(manifest.read_text(encoding="utf-8"))["expected_inference"]
    assert expected["profile_id"] == PROFILE_ID, (
        f"{manifest.name} records an expectation for {expected['profile_id']!r}, not for the "
        f"profile under test — record one for {PROFILE_ID!r} rather than asserting another "
        "detector's numbers"
    )
    return expected


def _workspace(tmp_path: Path) -> tuple[Path, LocalExecutionContext, str]:
    workspace_root = tmp_path / "workspace"
    (workspace_root / "inputs").mkdir(parents=True)
    source_path = workspace_root / "inputs" / POSITIVE_FIXTURE.name
    source_path.write_bytes(POSITIVE_FIXTURE.read_bytes())
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    return workspace_root, context, sha256(source_path.read_bytes()).hexdigest()


async def _publish_one_frame(context, digest: str):
    """Sample one real frame, so the artifact under test is one this server actually produced."""
    service = SampleFramesService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(),
        discoverer=GstPbutilsMediaDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        frame_sampler=GstFrameSampler(),
        capacity=MediaOperationCapacity(1),
    )
    result = await service.sample(
        SampleFramesRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "sample-one",
                "source": {
                    "uri": f"workspace://inputs/{POSITIVE_FIXTURE.name}",
                    "expected_sha256": digest,
                },
                "options": {
                    "source_range": {"start_ns": 0, "end_ns": 1_000_000_000},
                    "interval_ns": 1_000_000_000,
                    "max_frames": 1,
                },
                "execution": {"timeout_seconds": 120},
            }
        )
    )
    assert result.status == "ok", result.error
    assert result.data is not None
    return result.data.frames[0]


def _detect_service(context, *, detector=None, profiles=None) -> DetectObjectsService:
    resolver = ModelProfileResolver(manifest_path=MODEL_MANIFEST, cache_root=MODEL_CACHE)
    return DetectObjectsService(
        execution_context=context,
        artifact_reader=WorkspaceArtifactReader(),
        detection_profiles=(profiles if profiles is not None else {(PROFILE_ID, 1): resolver}),
        detector=detector or GstImageDetector(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        capacity=MediaOperationCapacity(1),
    )


def _request(context, frame, key="detect", timeout_seconds: int = 120, **options) -> DetectObjectsRequest:
    return DetectObjectsRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": key,
            "images": [
                {
                    "artifact_uri": frame.artifact.uri,
                    "expected_sha256": frame.artifact.sha256,
                }
            ],
            "options": {
                "detection_profile_id": PROFILE_ID,
                "detection_profile_version": 1,
                **options,
            },
            "execution": {"timeout_seconds": timeout_seconds},
        }
    )


@pytest.mark.integration
@pytest.mark.anyio
async def test_real_cpu_detection_over_a_published_frame_maps_detections_to_source_time(
    tmp_path,
) -> None:
    """The whole chain: sample a frame, then detect in it, placed on the source's own timeline.

    **Never rc, never end of stream, never merely a non-empty list.** A `gvadetect` pipeline reaching
    end of stream having detected nothing is this repository's known silent failure, so the assertion
    is the named COCO class the fixture manifest records, above the confidence floor it records, with
    a box that is inside the image and not degenerate.

    **Where the recorded floor comes from, because a tolerance nobody measured is a guess.** Five runs
    of this node in the pinned image, same fixture and same cached bytes, put the top `car` confidence
    at 0.83224, 0.83441 (twice) and 0.83548 (twice) — so **CPU inference here is not bit-reproducible**
    and a floor within that 0.0032 spread would flake. 0.80 sits an order of magnitude clear of it
    while staying 0.30 above the profile's own threshold, so a real regression in the label or the
    preprocessing still fails. Seeded at 0.90 and watched to fail before it was recorded.

    It also pins the lineage a model-proc-less profile publishes — a null model-proc checksum, null
    input geometry, and `embedded_metadata` naming where post-processing came from — because a null
    that says nothing about *why* is worse for a caller than the field being absent.
    """
    _, context, digest = _workspace(tmp_path)
    frame = await _publish_one_frame(context, digest)
    expected = _expected_inference()

    result = await _detect_service(context).detect(_request(context, frame))

    assert result.status == "ok", result.error
    assert result.data is not None
    assert result.data.image_count == 1
    image = result.data.images[0]
    assert image.artifact_uri == frame.artifact.uri
    # Read from the artifact's recorded provenance, never from the request.
    assert image.source_pts_ns == frame.source_pts_ns
    assert (image.width, image.height) == (frame.width, frame.height)
    assert image.truncated is False

    named = [detection for detection in image.detections if detection.label == expected["required_label"]]
    assert named, (
        f"the detector reported {sorted({d.label for d in image.detections})} and no "
        f"{expected['required_label']!r}; an empty or wrong-label result here is the silent failure "
        "this test exists for, not a reason to widen the assertion"
    )
    best = max(named, key=lambda detection: detection.confidence)
    assert best.confidence >= expected["confidence_floor"]
    assert all(detection.label_id == expected["required_label_id"] for detection in named)
    assert 0 <= best.box.x_min < best.box.x_max <= 1
    assert 0 <= best.box.y_min < best.box.y_max <= 1
    # Ordered by descending confidence, and every box normalized and ordered on both axes.
    confidences = [detection.confidence for detection in image.detections]
    assert confidences == sorted(confidences, reverse=True)
    for detection in image.detections:
        assert 0 <= detection.box.x_min <= detection.box.x_max <= 1
        assert 0 <= detection.box.y_min <= detection.box.y_max <= 1

    assert result.model is not None
    assert result.model.profile_id == PROFILE_ID
    assert result.model.threshold == expected["threshold"]
    # The three fields a model-proc-less profile cannot fill, and the one that explains them.
    assert result.model.post_processing == "embedded_metadata"
    assert result.model.model_proc_sha256 is None
    assert result.model.input_width is None
    assert result.model.input_height is None
    assert result.model.preprocessing_backend == "auto"
    assert result.pipeline is not None
    assert result.metrics.bus_outcome == "eos"
    assert result.metrics.pipeline_final_state == "NULL"
    assert result.metrics.analysed_image_count == 1
    assert result.execution.reproducibility == "model_bound"


@pytest.mark.integration
@pytest.mark.anyio
async def test_crops_are_published_from_real_detections(tmp_path) -> None:
    """Every retained detection yields a readable JPEG crop, locatable on the video timeline.

    No `min_confidence`, so every detection the model returned is retained and the all-or-nothing
    correspondence is asserted over several crops rather than over one.
    """
    _, context, digest = _workspace(tmp_path)
    frame = await _publish_one_frame(context, digest)

    result = await _detect_service(context).detect(_request(context, frame, key="crops", publish_crops=True))

    assert result.status == "ok", result.error
    assert result.data is not None
    detections = result.data.images[0].detections
    assert detections, "the fixture holds detections above the profile's own threshold"
    assert len(result.artifacts) == len(detections)
    reader = WorkspaceArtifactReader()
    for artifact in result.artifacts:
        assert artifact.source_range.start_ns == frame.source_pts_ns
        # A positive open, not a size check: a crop that will not read back is not a crop.
        async with reader.lease(context, artifact_uri=artifact.uri, expected_sha256=artifact.sha256) as resolved:
            assert resolved.path.read_bytes().startswith(b"\xff\xd8\xff")
            assert result.source is not None
            assert resolved.provenance.source.source_id == result.source.source_id


@pytest.mark.security
@pytest.mark.integration
@pytest.mark.anyio
async def test_verified_bytes_are_analyzed_after_a_hard_link_mutation(tmp_path) -> None:
    """The detector reads the verified snapshot, not whatever the path resolves to at open time.

    The published artifact is replaced through a hard link *after* the reference is handed out, the
    way a hostile or merely careless writer would. The read must fail on the checksum rather than
    analyse bytes nobody verified.
    """
    workspace_root, context, digest = _workspace(tmp_path)
    frame = await _publish_one_frame(context, digest)
    published = workspace_root / "artifacts" / "frames" / f"{frame.frame_id}.jpg"
    replacement = tmp_path / "replacement.jpg"
    replacement.write_bytes(b"\xff\xd8\xff-not-the-verified-frame")
    published.chmod(0o600)
    published.unlink()
    published.hardlink_to(replacement)

    result = await _detect_service(context).detect(_request(context, frame, key="mutated"))

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "SOURCE_CHECKSUM_MISMATCH"


@pytest.mark.security
@pytest.mark.integration
@pytest.mark.anyio
async def test_model_checksum_mismatch_fails_before_pipeline_construction(tmp_path) -> None:
    """A tampered manifest is refused where every other profile fact is checked: before any element.

    The generalist profile has no model-proc to tamper with, so the recorded hash of the **network**
    is moved instead. That is the same ordering claim over the same verifier — the cached bytes no
    longer match the committed document — and it is the strongest form the check can take for a
    profile whose post-processing lives inside the network file.
    """
    _, context, digest = _workspace(tmp_path)
    frame = await _publish_one_frame(context, digest)
    tampered = tmp_path / "tampered-manifest.json"
    manifest = json.loads(MODEL_MANIFEST.read_text(encoding="utf-8"))
    assert manifest["model_proc"] is None, (
        "this profile grew a model-proc: tamper with that instead, since it selects post-processing"
    )
    network = next(file_spec for file_spec in manifest["files"] if file_spec["role"] == "network")
    network["sha256"] = "0" * 64
    tampered.write_text(json.dumps(manifest), encoding="utf-8")

    class FailIfCalledDetector:
        def __init__(self) -> None:
            self.calls = 0

        async def detect(self, *args, **kwargs):
            self.calls += 1
            raise AssertionError("the detector must not be reached")

        async def crop(self, *args, **kwargs):
            raise AssertionError("the detector must not be reached")

    detector = FailIfCalledDetector()
    service = _detect_service(
        context,
        detector=detector,
        profiles={(PROFILE_ID, 1): ModelProfileResolver(manifest_path=tampered, cache_root=MODEL_CACHE)},
    )

    result = await service.detect(_request(context, frame, key="tampered-model"))

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "MODEL_PROFILE_UNAVAILABLE"
    assert result.error.category == "inference"
    assert detector.calls == 0
    assert result.pipeline is None


@pytest.mark.integration
@pytest.mark.anyio
async def test_timeout_and_cancellation_each_release_the_pipeline(tmp_path) -> None:
    """A deadline is proved by advancing an injected clock, never by waiting one out.

    The clock jumps the moment the pipeline reports it reached the running state, so the deadline
    fires inside the adapter's own polling loop. Then a healthy run follows in the same process: native
    state crosses operation boundaries, so a pipeline the timeout left alive breaks the *second* call
    rather than the first, and that is the assertion that catches it.

    **The real budget is the contract's ceiling, so only the injected clock can end the call.** With a
    one-second budget the service's own deadline sometimes fired first, while the model still loaded
    inside `set_state` (about 0.9 s at load 2.8, 3 of 3 runs), and the run never reached the polling
    loop this test is about. That race is the service's to report correctly, and
    `tests/protocol/test_detect_objects.py` proves it does without depending on the host's speed.
    """
    _, context, digest = _workspace(tmp_path)
    frame = await _publish_one_frame(context, digest)
    resolved_frame = frame

    now_ns = 0
    lifecycle: list[str] = []

    def clock() -> int:
        return now_ns

    def observe(state: str) -> None:
        nonlocal now_ns
        lifecycle.append(state)
        if state == "PLAYING":
            now_ns = 10 * 60 * 1_000_000_000

    timing_out = _detect_service(context, detector=GstImageDetector(observe, clock=clock))
    # The full budget in real time, and the clock jumps ten minutes the moment the pipeline reports
    # it is running, so the deadline fires inside the adapter's own polling loop on every host.
    timed_out = await timing_out.detect(_request(context, resolved_frame, key="timeout", timeout_seconds=120))

    assert timed_out.status == "error"
    assert timed_out.error is not None
    assert timed_out.error.code == "DEADLINE_EXCEEDED"
    assert timed_out.error.retryable is True
    # Built, started, and torn down: the shape proves how far it got.
    assert lifecycle == ["PLAYING", "NULL"]

    healthy = await _detect_service(context).detect(_request(context, resolved_frame, key="follow-up"))
    assert healthy.status == "ok", healthy.error
    assert healthy.metrics.pipeline_final_state == "NULL"


@pytest.mark.integration
@pytest.mark.anyio
async def test_detection_survives_a_width_that_is_not_stride_aligned(tmp_path) -> None:
    """The named guard for the trap that cost a container run to find.

    Without an explicit format filter between the decoder and `gvadetect`, the detector returns an
    **empty result rather than an error** on any image whose width is not 4-aligned. Measured on
    2026-08-26, with the Open Model Zoo profile since retired: 1280x434 found seven objects, and a
    1278x434 crop of the same picture found none, reproducibly. The trap is a property of the graph
    rather than of the profile, so it still applies to the generalist detector.

    This is not a hypothetical width. `sample_frames` publishes 1278x434 for this fixture, so the
    composition a caller would naturally write — sample, then detect — is exactly the case that
    silently returned nothing. The assertion is therefore doubled: the width really is unaligned, *and*
    detections came back. Asserting only the second would pass for the wrong reason the day the sampler
    starts emitting an aligned width.
    """
    _, context, digest = _workspace(tmp_path)
    frame = await _publish_one_frame(context, digest)
    expected = _expected_inference()

    result = await _detect_service(context).detect(_request(context, frame, key="unaligned"))

    assert result.status == "ok", result.error
    assert result.data is not None
    image = result.data.images[0]
    assert image.width % 4 != 0, (
        f"this test guards the unaligned-width path and the sampler emitted {image.width}, "
        "which is aligned — re-establish the case rather than deleting the test"
    )
    assert image.detections, (
        "an empty list at an unaligned width is the defect this test exists for: the decoded still "
        "must reach the detector through an explicit format filter"
    )
    assert expected["required_label"] in {detection.label for detection in image.detections}


def _images_request(context, images, key: str) -> DetectObjectsRequest:
    """A request over several published images (`(uri, sha256)` pairs), in that order."""
    return DetectObjectsRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": key,
            "images": [{"artifact_uri": uri, "expected_sha256": digest} for uri, digest in images],
            "options": {"detection_profile_id": PROFILE_ID, "detection_profile_version": 1},
            "execution": {"timeout_seconds": 120},
        }
    )


def _answer(image) -> tuple:
    """What one image's analysis says, without the per-call detection identifiers."""
    return (
        image.width,
        image.height,
        [detection.model_dump(exclude={"detection_id", "crop_artifact_id"}) for detection in image.detections],
    )


@pytest.mark.integration
@pytest.mark.anyio
async def test_one_call_over_images_of_different_sizes_answers_each_as_a_call_of_its_own(tmp_path) -> None:
    """One graph serves the whole call, so its caps renegotiate whenever the image size changes.

    `detect_objects` is public, and a caller may mix a sampled frame with crops of it. Each image of a
    mixed call must come back with its own pixel size and exactly the detections a call over that image
    alone returns; the order goes large, small, smaller-or-other, large, so the size changes both ways.
    """
    _, context, digest = _workspace(tmp_path)
    frame = await _publish_one_frame(context, digest)
    service = _detect_service(context)
    cropped = await service.detect(_request(context, frame, key="mixed-crops", publish_crops=True))
    assert cropped.status == "ok", cropped.error
    assert len(cropped.artifacts) >= 2, "the fixture yields several crops"
    images = [(frame.artifact.uri, frame.artifact.sha256)]
    images += [(artifact.uri, artifact.sha256) for artifact in cropped.artifacts[:2]]
    images.append(images[0])

    alone = []
    for index, image in enumerate(images[:3]):
        result = await service.detect(_images_request(context, [image], key=f"alone-{index}"))
        assert result.status == "ok", result.error
        assert result.data is not None
        alone.append(_answer(result.data.images[0]))
    mixed = await service.detect(_images_request(context, images, key="mixed"))

    assert len({(width, height) for width, height, _ in alone}) == 3, f"three sizes are needed, got {alone}"
    assert mixed.status == "ok", mixed.error
    assert mixed.data is not None
    assert [image.artifact_uri for image in mixed.data.images] == [uri for uri, _ in images]
    assert [_answer(image) for image in mixed.data.images] == [*alone, alone[0]]
    assert alone[0][2], "the frame's own detections are what the comparison stands on"


def test_the_recorded_expectation_agrees_with_the_committed_profile() -> None:
    """The premise every assertion above rests on, checked rather than asserted in a comment.

    No container and no model: it reads the fixture manifest and the committed document. A recorded
    label the catalog cannot spell, or a label id that is not that label's position in the committed
    ordering, would leave the container nodes asserting something the profile could never satisfy —
    and this fails on the host instead, in the change that caused it.
    """
    expected = _expected_inference()
    profile = json.loads(MODEL_MANIFEST.read_text(encoding="utf-8"))

    labels = profile["fingerprint"]["labels"]
    assert expected["required_label"] in labels
    # `label_id` is the class index the network emits, which is the position in the committed
    # ordering — the ordering check `fingerprint.labels` exists for.
    assert labels[expected["required_label_id"]] == expected["required_label"]
    assert expected["threshold"] == profile["inference"]["threshold"]
    assert expected["confidence_floor"] >= expected["threshold"], (
        "a floor below the model's own threshold asserts nothing: every returned detection clears it"
    )
    # The whole reason this profile needed the adapter change: post-processing lives in the network.
    assert profile["model_proc"] is None
    assert profile["input"]["kind"] == "dynamic"


@pytest.mark.integration
@pytest.mark.anyio
async def test_an_operator_profile_over_the_committed_bytes_detects_as_the_committed_one_does(
    tmp_path,
) -> None:
    """A deployment's own model reaches the real detector through the operator tier.

    The operator document is the committed detector's, re-identified as an operator one, so the bytes
    and the expected answer are both already recorded: the same named class above the same floor, and
    lineage naming the operator identifier with the committed network and weights hashes. What this
    proves is the path, discovery from an operator root to a real `gvadetect` run, and not any model
    other than the committed one.
    """
    document = json.loads(MODEL_MANIFEST.read_text(encoding="utf-8"))
    document["pin"] = "operator_supplied"
    document["profile_id"] = operator_profile_id("coco-copy", document)
    operator_root = tmp_path / "operator"
    operator_root.mkdir()
    (operator_root / f"{document['profile_id']}.json").write_text(json.dumps(document), encoding="utf-8")
    installed = InstalledProfiles.discover(MODEL_CACHE, operator_root=operator_root)
    operator_key = (document["profile_id"], document["profile_version"])
    resolvers = installed.resolvers_for_role("object_detection")
    assert operator_key in resolvers, sorted(resolvers)

    _, context, digest = _workspace(tmp_path)
    frame = await _publish_one_frame(context, digest)
    expected = _expected_inference()
    service = _detect_service(context, profiles={operator_key: resolvers[operator_key]})

    result = await service.detect(
        _request(
            context,
            frame,
            detection_profile_id=operator_key[0],
            detection_profile_version=operator_key[1],
        )
    )

    assert result.status == "ok", result.error
    assert result.data is not None
    named = [
        detection for detection in result.data.images[0].detections if detection.label == expected["required_label"]
    ]
    assert named, "the operator profile ran and detected nothing it should have"
    assert max(detection.confidence for detection in named) >= expected["confidence_floor"]
    committed_files = {
        file_spec["role"]: file_spec["sha256"]
        for file_spec in json.loads(MODEL_MANIFEST.read_text(encoding="utf-8"))["files"]
    }
    assert result.model is not None
    assert (result.model.profile_id, result.model.profile_version) == operator_key
    assert result.model.network_sha256 == committed_files["network"]
    assert result.model.weights_sha256 == committed_files["weights"]
    assert result.metrics.pipeline_final_state == "NULL"
