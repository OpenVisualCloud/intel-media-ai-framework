# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The caption batch's shapes: what an entry may say, and what the envelope may claim about them.

Two rules here are the reason this file exists rather than only a service test. **An observation must
cite its own frame**, so a description can never be attributed to a frame it did not come from. And
**the envelope and its entries must agree**: a result reporting `ok` while one of its entries failed
would be invisible to a caller that branches on status, which is exactly what `partial` is for.
"""

import pytest
from pydantic import ValidationError

from media_mcp.contracts.artifact import ArtifactRef
from media_mcp.contracts.caption import (
    MAX_CAPTION_IMAGES_PER_REQUEST,
    MAX_DESCRIPTION_CHARACTERS,
    CaptionImageData,
    CaptionImageResult,
    FrameObservation,
    VisualExecutionLineage,
    json_escaped_text_bytes,
    require_within_caption_text_budget,
)
from media_mcp.contracts.common import ExecutionMetrics, StructuredError
from media_mcp.contracts.frames import FrameEvidence

#: The 1 MiB serialized-JSON response ceiling from the frozen media operating envelope, which nothing
#: between a reply and a caller measures — so the contract's own budget is the whole enforcement.
RESPONSE_CEILING_BYTES = 1024 * 1024

#: The four text kinds a provider could return, chosen for what each costs **serialized** rather than
#: raw: an ASCII character costs 1 byte either way, a CJK character 3 either way, a quote 1 raw and 2
#: serialized, and a control character 1 raw and 6. So CJK is the worst case for raw bytes and the
#: *best* case for escaping — measuring it alone proves the opposite of what the ceiling needs.
TEXT_KINDS = {"ascii": "x", "cjk": "あ", "quote": '"', "control": "\x01"}


def _frame_artifact(name: str = "frame-7", start_ns: int = 7_000_000_000) -> ArtifactRef:
    return ArtifactRef.model_validate(
        {
            "artifact_id": name,
            "uri": f"workspace://artifacts/frames/{name}.jpg",
            "media_type": "image/jpeg",
            "size_bytes": 12_345,
            "sha256": f"sha256:{'b' * 64}",
            "source_range": {"start_ns": start_ns, "end_ns": start_ns + 40_000_000},
        }
    )


def _execution() -> VisualExecutionLineage:
    return VisualExecutionLineage(
        contract_version="openai-chat-completions-vision-text@1",
        tool_contract="caption_image@0.1.0",
        model="fake-vlm-model",
        model_revision="test-revision",
        model_profile="image-captioning",
        prompt_profile="frame-caption-v1",
        prompt_profile_version="1",
        prompt_profile_sha256=f"sha256:{'c' * 64}",
    )


def _evidence(name: str = "frame-7", start_ns: int = 7_000_000_000) -> FrameEvidence:
    """Evidence citing the frame `_frame_artifact` describes, which the entry validator requires."""
    return FrameEvidence(
        source_id=f"sha256:{'a' * 64}",
        artifact_id=name,
        source_pts_ns=start_ns,
    )


def _described(
    name: str = "frame-7",
    start_ns: int = 7_000_000_000,
    description: str = "A cyclist waits beside a car at an intersection.",
    **overrides,
) -> FrameObservation:
    return FrameObservation.model_validate(
        {
            "status": "ok",
            "observation_id": "obs_0001",
            "description": description,
            "frame_artifact": _frame_artifact(name, start_ns),
            "evidence": _evidence(name, start_ns),
            **overrides,
        }
    )


def _failed(name: str = "frame-9", start_ns: int = 9_000_000_000) -> FrameObservation:
    return FrameObservation(
        status="error",
        error=StructuredError(
            code="EXTERNAL_RATE_LIMITED",
            category="external",
            message="The inference endpoint rate-limited the request.",
            retryable=True,
        ),
        frame_artifact=_frame_artifact(name, start_ns),
    )


def _result(*observations: FrameObservation, **overrides) -> CaptionImageResult:
    failed = [entry for entry in observations if entry.status == "error"]
    return CaptionImageResult.model_validate(
        {
            "status": "partial" if failed else "ok",
            "operation_id": "operation-1",
            "source": None,
            "data": CaptionImageData(
                image_count=len(observations),
                succeeded_count=len(observations) - len(failed),
                failed_count=len(failed),
                observations=list(observations),
            ),
            "execution": _execution(),
            "metrics": ExecutionMetrics(elapsed_ns=1),
            "error": (
                StructuredError(
                    code="EXTERNAL_RATE_LIMITED",
                    category="external",
                    message="1 of 2 images could not be described.",
                    retryable=True,
                )
                if failed
                else None
            ),
            **overrides,
        }
    )


@pytest.mark.security
@pytest.mark.parametrize(
    "description",
    [
        "data:image/png,%89PNG%0D%0A",
        "Frame payload: DATA:VIDEO/MP4;codecs=avc1;BASE64,AAAA",
        "Frame payload: data:audio/wav;charset=binary;base64,AAAA",
        "Frame payload: data:application/octet-stream;base64,AAAA",
        "Frame payload: data:application/mp4;base64,AAAA",
        "Frame payload: data:model/gltf-binary;base64,AAAA",
    ],
    ids=[
        "percent-image",
        "base64-video",
        "base64-audio",
        "octet-stream",
        "application-mp4",
        "model-gltf-binary",
    ],
)
def test_caption_rejects_inline_media_data_uris(description: str) -> None:
    with pytest.raises(ValidationError):
        _described(description=description)


@pytest.mark.security
def test_caption_allows_ordinary_data_prose() -> None:
    observation = _described(description="Data: shows a cyclist waiting beside a car.")

    assert observation.description is not None
    assert observation.description.startswith("Data:")


def test_frame_evidence_requires_non_empty_source_id() -> None:
    with pytest.raises(ValidationError):
        FrameEvidence(source_id="", artifact_id="frame-7", source_pts_ns=7_000_000_000)


def test_caption_cites_exact_frame_and_source_time() -> None:
    """Every entry is validated against **its own** frame, which is why the batch needs no key.

    The second entry is a different frame at a different instant, so a validator that compared each
    observation with the first frame — or with the result's single artifact, as the single-image shape
    used to — would pass this only by accident.
    """
    result = _result(
        _described(),
        _described(
            "frame-8",
            8_000_000_000,
            observation_id="obs_0002",
            description="A white hatchback parked at the kerb.",
        ),
    )

    assert result.data is not None
    for entry in result.data.observations:
        assert entry.evidence is not None
        assert entry.evidence.artifact_id == entry.frame_artifact.artifact_id
        assert entry.evidence.source_pts_ns == entry.frame_artifact.source_range.start_ns
        assert entry.evidence.time_domain == "source"
    assert result.data.observations[1].evidence.source_pts_ns == 8_000_000_000  # type: ignore[union-attr]
    assert result.execution is not None
    assert result.execution.reproducibility == "model_bound"

    for wrong in (
        {"artifact_id": "different-frame"},
        {"source_pts_ns": 7_000_000_001},
    ):
        with pytest.raises(ValidationError):
            _described(evidence=_evidence().model_copy(update=wrong))


def test_a_caption_may_describe_one_region_and_echoes_it() -> None:
    """A region is optional, echoed, and validated like any other normalized box.

    Describing one object without publishing a crop is the cheap path: pass the detection's box. The
    echo is what stops a stored observation being read as though it were about the whole frame.
    """
    assert _described().region is None

    one_object = _described(
        description="A white hatchback parked at the kerb.",
        region={"x_min": 0.006, "y_min": 0.098, "x_max": 0.078, "y_max": 0.235},
    )
    assert one_object.region is not None
    assert one_object.region.x_max == 0.078

    # The box rules are the detection contract's, not a second copy: an unordered axis is refused.
    with pytest.raises(ValidationError):
        _described(region={"x_min": 0.9, "y_min": 0.1, "x_max": 0.2, "y_max": 0.3})


def test_a_failed_entry_carries_its_frame_and_nothing_that_would_read_as_an_observation() -> None:
    """A failed image is present, so indexes hold — but it must not look like a description.

    An observation identifier or an evidence block on a failed entry would be a citation for a
    description that does not exist, which a consumer storing evidence could not tell from a real one.
    """
    failed = _failed()
    assert failed.frame_artifact.artifact_id == "frame-9"
    assert (failed.observation_id, failed.description, failed.evidence) == (None, None, None)

    for invented in (
        {"observation_id": "obs_0002"},
        {"description": "Something the model never said."},
        {"evidence": _evidence("frame-9", 9_000_000_000)},
    ):
        with pytest.raises(ValidationError):
            FrameObservation.model_validate(failed.model_dump() | invented)

    # And the inverse: a described entry may not also carry a failure.
    with pytest.raises(ValidationError):
        _described(error=failed.error)

    # A failure with no error at all says nothing a caller could act on.
    with pytest.raises(ValidationError):
        FrameObservation(status="error", frame_artifact=_frame_artifact())


def test_the_counts_summarize_the_entries_rather_than_being_asserted() -> None:
    """Three numbers a caller reads instead of counting, so they may not disagree with the list."""
    data = CaptionImageData(
        image_count=2,
        succeeded_count=1,
        failed_count=1,
        observations=[_described(), _failed()],
    )
    assert (data.image_count, data.succeeded_count, data.failed_count) == (2, 1, 1)

    for wrong in (
        {"image_count": 3},
        {"succeeded_count": 2},
        {"failed_count": 0},
    ):
        with pytest.raises(ValidationError):
            CaptionImageData.model_validate(data.model_dump() | wrong)

    # Data is the usable subset, so it is never present with nothing usable in it: no successes at all
    # is an error envelope carrying no data.
    with pytest.raises(ValidationError):
        CaptionImageData(image_count=1, succeeded_count=0, failed_count=1, observations=[_failed()])


def test_a_partial_result_carries_both_halves_and_agrees_with_its_entries() -> None:
    """The one status in this repository that carries data **and** an error, and what it must mean.

    A failed entry reported under `ok` is the failure mode this guards: a caller branching only on
    status would store one image's absence as though every image had been described.
    """
    partial = _result(_described(), _failed())
    assert partial.status == "partial"
    assert partial.data is not None and partial.error is not None

    payload = partial.model_dump()
    with pytest.raises(ValidationError, match="reported as partial"):
        CaptionImageResult.model_validate(payload | {"status": "ok", "error": None})
    with pytest.raises(ValidationError, match="reported as ok"):
        # `partial` with an error but nothing failed: the shared rule is satisfied and the claim is
        # still false, which is why this tool checks the two against each other.
        CaptionImageResult.model_validate(
            _result(_described()).model_dump() | {"status": "partial", "error": partial.error.model_dump()}
        )
    # And the shared envelope rule still holds: partial without an error is not partial.
    with pytest.raises(ValidationError):
        CaptionImageResult.model_validate(payload | {"error": None})
    # This tool publishes nothing, so the list is not merely empty by convention.
    with pytest.raises(ValidationError):
        CaptionImageResult.model_validate(payload | {"artifacts": [_frame_artifact().model_dump()]})
    # Described images without lineage cannot be reproduced or invalidated.
    with pytest.raises(ValidationError):
        CaptionImageResult.model_validate(payload | {"execution": None})


def _full_batch(filler: str) -> list[FrameObservation]:
    """Sixty-four described entries, every one carrying `filler`, in submitted order."""
    return [
        _described(
            f"frame-{index}",
            index * 1_000_000_000 + 1,
            description=filler,
            observation_id=f"obs_{index + 1:04d}",
        )
        for index in range(MAX_CAPTION_IMAGES_PER_REQUEST)
    ]


def _longest_admitted_fill(character: str) -> str:
    """The longest run of `character` a full batch may carry, found by **asking** the contract.

    Derived rather than computed from the budget constant on purpose: this test then states no opinion
    about how the budget is denominated, and measures whatever the contract actually admits. A test that
    sized its own filler would only ever measure the shape its author had in mind, which is how the
    escaping gap survived a green suite.
    """
    low, high = 0, MAX_DESCRIPTION_CHARACTERS
    while low < high:
        candidate = (low + high + 1) // 2
        try:
            require_within_caption_text_budget([character * candidate] * MAX_CAPTION_IMAGES_PER_REQUEST)
        except ValueError:
            high = candidate - 1
        else:
            low = candidate
    assert low, f"a full batch admits no {character!r} at all"
    return character * low


@pytest.mark.security
def test_descriptions_that_together_outgrow_one_response_are_refused() -> None:
    """The bound that actually delivers the response ceiling, and why neither other bound can.

    Sixty-four descriptions at the character bound are 640,000 characters, which is 2.4 MiB in a
    three-byte script — every entry legal and the response impossible. So the budget is over the total.
    """
    entries = _full_batch("あ" * (MAX_DESCRIPTION_CHARACTERS // 2))
    with pytest.raises(ValidationError, match="one response can carry"):
        CaptionImageData(
            image_count=len(entries),
            succeeded_count=len(entries),
            failed_count=0,
            observations=entries,
        )


@pytest.mark.parametrize("character", TEXT_KINDS.values(), ids=TEXT_KINDS.keys())
def test_the_budget_charges_a_description_what_the_serializer_actually_emits(
    character: str,
) -> None:
    """Every ceiling measurement here rests on our accounting matching the serializer's escaping.

    `json_escaped_text_bytes` asks `json.dumps`; the bytes a caller receives are emitted by
    pydantic-core. Where those two disagreed the budget would be wrong in the direction that matters —
    admitting a batch that does not fit — and **no measurement above would notice**, because they all
    size their filler with the same helper. So this compares the charge against the growth of a real
    serialized result, which the helper does not author. It stands for the transcript budget too: the
    helper and the serializer are shared.
    """
    baseline, filled = "a", character * 1_000
    measured = len(_result(_described(description=filled)).model_dump_json().encode("utf-8")) - len(
        _result(_described(description=baseline)).model_dump_json().encode("utf-8")
    )
    charged = json_escaped_text_bytes(filled) - json_escaped_text_bytes(baseline)

    assert measured == charged, (
        f"1,000 {character!r} grow the serialized result by {measured} bytes and are charged {charged}"
    )


@pytest.mark.security
@pytest.mark.parametrize("character", TEXT_KINDS.values(), ids=TEXT_KINDS.keys())
def test_a_batch_at_the_budget_stays_inside_the_response_ceiling(character: str) -> None:
    """The ceiling is 1 MiB of *serialized* JSON, so the worst admitted batch is measured serialized.

    Parametrized over the four text kinds because JSON escaping is not in a raw byte count and the
    kinds cost different amounts of it. Measuring CJK alone said the ceiling was cleared while a batch
    of quote characters at the same raw weight serialized to 1,090,895 bytes — admitted by the raw byte
    budget this replaced, every entry inside the per-description character bound, and past a frozen
    ceiling with nothing between the reply and a caller to measure it.

    The filler is the longest run the contract admits, so this pins the property rather than an example:
    no batch that passes the budget can serialize past the ceiling, for any text a provider can return.
    """
    filler = _longest_admitted_fill(character)
    at_the_budget = _result(*_full_batch(filler))

    # Measured the way `tests/contract/test_transcript_contract.py` measures the same ceiling, so the
    # two tools cannot disagree about what "1 MiB serialized JSON" counts.
    serialized = len(at_the_budget.model_dump_json().encode("utf-8"))
    assert serialized < RESPONSE_CEILING_BYTES, (
        f"a batch of {len(filler)} {character!r} per description serializes to {serialized} bytes, "
        "past the response ceiling"
    )
    # Well inside it rather than barely: there has to be room for a field to be added to an entry.
    assert serialized < RESPONSE_CEILING_BYTES * 3 // 4

    # And it really is at the budget: one more character in every description is refused.
    with pytest.raises(ValidationError, match="one response can carry"):
        CaptionImageData(
            image_count=MAX_CAPTION_IMAGES_PER_REQUEST,
            succeeded_count=MAX_CAPTION_IMAGES_PER_REQUEST,
            failed_count=0,
            observations=_full_batch(filler + character),
        )
