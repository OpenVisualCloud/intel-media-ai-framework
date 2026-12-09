# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The `run_frame_ocr` contract: what one call may ask and return, and that every bound is enforced.

The bounds exist for the 1 MiB serialized-JSON response ceiling, which nothing between a reply and a
caller measures. So each is tested the way `test_tracks_contract.py` tests its own: the
maximal reply is built from the longest values the contract admits and measured, each per-item cost the
arithmetic charges is measured as a difference, and one more of anything is refused.
"""

import json
import re
from typing import Any

import pytest
from pydantic import ValidationError

from media_mcp.contracts.ocr import (
    MAX_OCR_CHARACTERS,
    MAX_OCR_INSTANTS,
    MAX_OCR_REGIONS,
    MAX_REGIONS_PER_INSTANT,
    MAX_TEXT_CHARACTERS,
    OCR_READ_BYTE_BUDGET,
    WORST_CHARACTER_BYTES,
    WORST_INSTANT_BYTES,
    WORST_REGION_BYTES,
    RunFrameOcrExecution,
    RunFrameOcrRequest,
    RunFrameOcrResult,
)
from media_mcp.transcripts import MAX_TIME_NS

RESPONSE_CEILING_BYTES = 1024 * 1024

#: The latest instants a maximal reply can hold, so every timestamp carries the most digits it can.
LATEST_PTS_NS = MAX_TIME_NS - MAX_OCR_INSTANTS

#: The longest serialization of each admitted value: a character of four UTF-8 bytes, a confidence on
#: the 1e-6 grid, and a region identifier at its 32-character limit.
LONG_CHARACTER = "\U0002a6a5"
LONG_CONFIDENCE = 0.123457


def _region_id(index: int) -> str:
    return f"{index:032d}"


def _box() -> dict[str, float]:
    return {"x_min": 0.1, "y_min": 0.2, "x_max": 0.3, "y_max": 0.4}


def _request_instant(pts_ns: int, regions: int = 1) -> dict[str, Any]:
    return {
        "requested_pts_ns": pts_ns,
        "regions": [{"region_id": _region_id(index), "box": _box()} for index in range(regions)],
    }


def _request(instants: list[dict[str, Any]] | None = None, **options: object) -> dict[str, Any]:
    return {
        "workspace_id": "workspace-1",
        "idempotency_key": "attempt-1",
        "source": {"uri": "workspace://inputs/segment-0001.mp4", "expected_sha256": "c" * 64},
        "options": {
            "recognition_profile_id": "text-recognition-v1",
            "recognition_profile_version": 1,
            "mode": "digits",
            "instants": instants if instants is not None else [_request_instant(0)],
            **options,
        },
    }


def _read(index: int, characters: int, character: str = LONG_CHARACTER) -> dict[str, Any]:
    return {
        "region_id": _region_id(index),
        "status": "read",
        "text": character * characters,
        "confidence": LONG_CONFIDENCE,
        "character_confidences": [LONG_CONFIDENCE] * characters,
    }


def _unread(index: int, status: str) -> dict[str, Any]:
    return {
        "region_id": _region_id(index),
        "status": status,
        "text": None,
        "confidence": None,
        "character_confidences": [],
    }


def _instant(index: int, regions: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "requested_pts_ns": LATEST_PTS_NS + index,
        "source_pts_ns": LATEST_PTS_NS + index,
        "regions": regions,
    }


def _result(instants: list[dict[str, Any]], mode: str = "text") -> dict[str, Any]:
    return {
        "status": "ok",
        "operation_id": "operation-1",
        "source": {
            "uri": "workspace://inputs/segment-0001.mp4",
            "source_id": f"sha256:{'c' * 64}",
            "sha256": "c" * 64,
            "size_bytes": 48_221_904,
        },
        "data": {"mode": mode, "frame_width": 1920, "frame_height": 1080, "instants": instants},
        "lineage": {
            "profile_id": "p" * 128,
            "profile_version": 1,
            "model_family": "m" * 128,
            "network_sha256": "a" * 64,
            "weights_sha256": "b" * 64,
            "alphabet_sha256": "d" * 64,
            "alphabet_size": 18_384,
            "decoder": "ctc-greedy-v1",
            "input_width": 320,
            "input_height": 48,
            "canvas_fill": 128,
            "device": "CPU",
        },
        "pipeline": {"image": "i" * 64, "gstreamer": "1.26.6", "dl_streamer": "2026.2.0"},
        "warnings": [],
        "execution": {
            "tool_contract": "run_frame_ocr@0.1.0",
            "pipeline": "run-frame-ocr-gst-v1",
            "configuration": "run-frame-ocr-config-v1",
            "reproducibility": "model_bound",
            "model_profile": "p" * 128,
        },
        "metrics": {
            "elapsed_ns": MAX_TIME_NS,
            "decoded_frame_count": MAX_TIME_NS,
            "recognised_region_count": MAX_OCR_REGIONS,
            "bus_outcome": "eos",
            "pipeline_final_state": "NULL",
        },
        "error": None,
    }


def _serialized_bytes(payload: dict[str, Any]) -> int:
    return len(RunFrameOcrResult.model_validate(payload).model_dump_json().encode("utf-8"))


def _maximal_instants(
    instants: int = MAX_OCR_INSTANTS,
    regions: int = MAX_OCR_REGIONS,
    characters: int = MAX_OCR_CHARACTERS,
) -> list[dict[str, Any]]:
    """`instants` instants sharing `regions` read regions and `characters` characters as evenly as
    their bounds allow."""
    per_instant, extra_regions = divmod(regions, instants)
    assert per_instant + (1 if extra_regions else 0) <= MAX_REGIONS_PER_INSTANT
    per_region, extra_characters = divmod(characters, regions)
    assert 1 <= per_region and per_region + (1 if extra_characters else 0) <= MAX_TEXT_CHARACTERS
    built, region = [], 0
    for index in range(instants):
        reads = []
        for slot in range(per_instant + (1 if index < extra_regions else 0)):
            reads.append(_read(slot, per_region + (1 if region < extra_characters else 0)))
            region += 1
        built.append(_instant(index, reads))
    return built


def test_a_maximal_ocr_result_stays_inside_the_response_ceiling() -> None:
    """Every count at its bound and every value at its longest serialization, measured.

    The reads fit `OCR_READ_BYTE_BUDGET`, the share of the ceiling the bounds were derived from, and
    with the envelope around them the reply fits the ceiling.
    """
    instants = _maximal_instants()
    empty = _result([_instant(0, [_unread(0, "no_text")])])
    reads = _serialized_bytes(_result(instants)) - _serialized_bytes(empty)
    assert reads <= OCR_READ_BYTE_BUDGET, (
        f"the reads serialize to {reads} bytes, past the {OCR_READ_BYTE_BUDGET}-byte budget"
    )
    whole = _serialized_bytes(_result(instants))
    assert whole < RESPONSE_CEILING_BYTES, f"the maximal reply serializes to {whole} bytes"


def test_the_per_item_costs_the_bound_was_derived_from_are_true() -> None:
    """Each cost the arithmetic charges is the measured cost of one more longest item.

    Measured as differences between replies, so the envelope cancels. A region is charged at its
    longest form, whichever status that is, beyond the characters it carries.
    """
    one = _serialized_bytes(_result([_instant(0, [_read(0, 1)])]))
    character = _serialized_bytes(_result([_instant(0, [_read(0, 2)])])) - one
    forms = {
        "read": _serialized_bytes(_result([_instant(0, [_read(0, 1), _read(1, 1)])])) - one - character,
        "no_text": _serialized_bytes(_result([_instant(0, [_read(0, 1), _unread(1, "no_text")])])) - one,
        "not_digits": _serialized_bytes(
            _result([_instant(0, [_read(0, 1, "7"), _unread(1, "not_digits")])], mode="digits")
        )
        - _serialized_bytes(_result([_instant(0, [_read(0, 1, "7")])], mode="digits")),
    }
    instant = (
        _serialized_bytes(_result([_instant(0, [_read(0, 1)]), _instant(1, [_read(0, 1)])]))
        - one
        - forms["read"]
        - character
    )

    assert (instant, max(forms.values()), character) == (
        WORST_INSTANT_BYTES,
        WORST_REGION_BYTES,
        WORST_CHARACTER_BYTES,
    ), forms
    assert MAX_OCR_CHARACTERS >= MAX_OCR_REGIONS, "the bounds must admit one character per region"


@pytest.mark.security
def test_one_more_region_than_the_bound_is_refused() -> None:
    """At each region bound is an answer; one past it is refused rather than truncated."""
    # The request, per instant.
    RunFrameOcrRequest.model_validate(_request([_request_instant(0, MAX_REGIONS_PER_INSTANT)]))
    with pytest.raises(ValidationError, match=f"at most {MAX_REGIONS_PER_INSTANT} items"):
        RunFrameOcrRequest.model_validate(_request([_request_instant(0, MAX_REGIONS_PER_INSTANT + 1)]))

    # The request, across instants.
    per_instant = MAX_OCR_REGIONS // MAX_OCR_INSTANTS
    instants = [_request_instant(index, per_instant) for index in range(MAX_OCR_INSTANTS)]
    RunFrameOcrRequest.model_validate(_request(instants))
    instants[0] = _request_instant(0, per_instant + 1)
    with pytest.raises(ValidationError, match="MAX_OCR_REGIONS"):
        RunFrameOcrRequest.model_validate(_request(instants))

    # The result, across instants.
    at_bound = _maximal_instants(characters=MAX_OCR_REGIONS)
    RunFrameOcrResult.model_validate(_result(at_bound))
    at_bound[0]["regions"].append(_read(per_instant, 1))
    with pytest.raises(ValidationError, match="MAX_OCR_REGIONS"):
        RunFrameOcrResult.model_validate(_result(at_bound))


@pytest.mark.security
def test_one_more_instant_than_the_bound_is_refused() -> None:
    instants = [_request_instant(index) for index in range(MAX_OCR_INSTANTS)]
    RunFrameOcrRequest.model_validate(_request(instants))
    with pytest.raises(ValidationError, match=f"at most {MAX_OCR_INSTANTS} items"):
        RunFrameOcrRequest.model_validate(_request([*instants, _request_instant(MAX_OCR_INSTANTS)]))

    reads = [_instant(index, [_read(0, 1)]) for index in range(MAX_OCR_INSTANTS)]
    RunFrameOcrResult.model_validate(_result(reads))
    with pytest.raises(ValidationError, match=f"at most {MAX_OCR_INSTANTS} items"):
        RunFrameOcrResult.model_validate(_result([*reads, _instant(MAX_OCR_INSTANTS, [_read(0, 1)])]))


@pytest.mark.security
def test_one_more_character_than_the_bound_is_refused() -> None:
    at_bound = _maximal_instants()
    RunFrameOcrResult.model_validate(_result(at_bound))
    shortest = min(
        (read for instant in at_bound for read in instant["regions"]),
        key=lambda read: len(read["text"]),
    )
    shortest.update(_read(int(shortest["region_id"]), len(shortest["text"]) + 1))
    with pytest.raises(ValidationError, match="MAX_OCR_CHARACTERS"):
        RunFrameOcrResult.model_validate(_result(at_bound))

    RunFrameOcrResult.model_validate(_result([_instant(0, [_read(0, MAX_TEXT_CHARACTERS)])]))
    with pytest.raises(ValidationError):
        RunFrameOcrResult.model_validate(_result([_instant(0, [_read(0, MAX_TEXT_CHARACTERS + 1)])]))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"confidence": 0.1234567, "character_confidences": [0.1234567]}, "6 decimal places"),
        ({"confidence": 1.000001, "character_confidences": [1.000001]}, "less than or equal to 1"),
        ({"region_id": "r" * 33}, "pattern"),
        ({"region_id": "Home"}, "pattern"),
        ({"text": "\x07"}, "control character"),
    ],
    ids=[
        "off-grid-confidence",
        "confidence-past-one",
        "region-id-too-long",
        "region-id-not-lowercase",
        "control-character",
    ],
)
def test_a_value_longer_than_the_arithmetic_assumed_is_refused(changes: dict[str, Any], message: str) -> None:
    """The arithmetic assumed a longest serialization for each value; a longer one is refused.

    Matched on the refusal's own message, so a read refused for another reason cannot pass.
    """
    read = {**_read(0, 1), **changes}
    with pytest.raises(ValidationError, match=message):
        RunFrameOcrResult.model_validate(_result([_instant(0, [read])]))


def test_a_timestamp_past_the_ceiling_is_refused() -> None:
    instant = _instant(0, [_read(0, 1)])
    instant["source_pts_ns"] = MAX_TIME_NS + 1
    with pytest.raises(ValidationError):
        RunFrameOcrResult.model_validate(_result([instant]))
    with pytest.raises(ValidationError):
        RunFrameOcrRequest.model_validate(_request([_request_instant(MAX_TIME_NS + 1)]))


def test_requested_instants_are_strictly_increasing_on_both_sides() -> None:
    with pytest.raises(ValidationError, match="strictly increasing"):
        RunFrameOcrRequest.model_validate(_request([_request_instant(5), _request_instant(5)]))
    reads = [_instant(1, [_read(0, 1)]), _instant(0, [_read(0, 1)])]
    with pytest.raises(ValidationError, match="strictly increasing"):
        RunFrameOcrResult.model_validate(_result(reads))


def test_a_read_comes_from_a_frame_at_or_after_its_requested_instant() -> None:
    """Requested and actual are both reported, and actual never precedes requested."""
    late = {"requested_pts_ns": 1_000_000_000, "source_pts_ns": 1_033_366_667, "regions": [_read(0, 1)]}
    RunFrameOcrResult.model_validate(_result([late]))

    early = {**late, "source_pts_ns": 999_999_999}
    with pytest.raises(ValidationError, match="at or after"):
        RunFrameOcrResult.model_validate(_result([early]))


def test_two_instants_may_land_on_one_frame_and_still_answer_twice() -> None:
    """Each requested instant gets its own record even when one decoded frame serves both."""
    first = {"requested_pts_ns": 10, "source_pts_ns": 33_366_667, "regions": [_read(0, 1)]}
    second = {**first, "requested_pts_ns": 20}
    RunFrameOcrResult.model_validate(_result([first, second]))

    first["source_pts_ns"] = 66_733_333
    with pytest.raises(ValidationError, match="source_pts_ns must not decrease"):
        RunFrameOcrResult.model_validate(_result([first, second]))


def test_region_ids_are_unique_within_an_instant_on_both_sides() -> None:
    twice = _request_instant(0, 2)
    twice["regions"][1]["region_id"] = twice["regions"][0]["region_id"]
    with pytest.raises(ValidationError, match="unique"):
        RunFrameOcrRequest.model_validate(_request([twice]))
    with pytest.raises(ValidationError, match="unique"):
        RunFrameOcrResult.model_validate(_result([_instant(0, [_read(0, 1), _read(0, 1)])]))


@pytest.mark.parametrize(
    "box",
    [
        {"x_min": 0.3, "y_min": 0.2, "x_max": 0.3, "y_max": 0.4},
        {"x_min": 0.1, "y_min": 0.4, "x_max": 0.3, "y_max": 0.4},
    ],
    ids=["no-width", "no-height"],
)
def test_a_region_with_no_area_is_refused(box: dict[str, float]) -> None:
    instant = _request_instant(0)
    instant["regions"][0]["box"] = box
    with pytest.raises(ValidationError, match="area"):
        RunFrameOcrRequest.model_validate(_request([instant]))


@pytest.mark.parametrize(
    "changes",
    [
        {"text": None},
        {"confidence": None},
        {"character_confidences": []},
        {"character_confidences": [LONG_CONFIDENCE, LONG_CONFIDENCE]},
        {"confidence": 0.9},
        {"status": "no_text"},
    ],
    ids=[
        "read-without-text",
        "read-without-confidence",
        "read-without-character-confidences",
        "more-confidences-than-characters",
        "confidence-above-its-weakest-character",
        "no-text-carrying-text",
    ],
)
def test_a_region_read_says_one_thing(changes: dict[str, Any]) -> None:
    """A read carries text, one confidence per character, and its weakest as the read's; nothing
    else carries any of them."""
    read = {**_read(0, 1), **changes}
    with pytest.raises(ValidationError):
        RunFrameOcrResult.model_validate(_result([_instant(0, [read])]))


def test_digits_mode_carries_only_digits_and_text_mode_never_refuses_a_read() -> None:
    RunFrameOcrResult.model_validate(_result([_instant(0, [_read(0, 2, "7")])], mode="digits"))
    with pytest.raises(ValidationError, match="digits"):
        RunFrameOcrResult.model_validate(_result([_instant(0, [_read(0, 1, "a")])], mode="digits"))
    with pytest.raises(ValidationError, match="not_digits"):
        RunFrameOcrResult.model_validate(_result([_instant(0, [_unread(0, "not_digits")])]))


def test_an_error_result_carries_no_data() -> None:
    payload = _result([_instant(0, [_read(0, 1)])])
    payload["status"] = "error"
    payload["error"] = {
        "code": "FRAME_NOT_FOUND",
        "category": "media",
        "message": "an instant past the end of the source",
        "retryable": False,
    }
    with pytest.raises(ValidationError):
        RunFrameOcrResult.model_validate(payload)
    payload["data"] = None
    RunFrameOcrResult.model_validate(payload)


def test_a_successful_result_names_its_lineage() -> None:
    payload = _result([_instant(0, [_read(0, 1)])])
    payload["lineage"] = None
    with pytest.raises(ValidationError, match="lineage"):
        RunFrameOcrResult.model_validate(payload)


@pytest.mark.parametrize(
    ("reproducibility", "model_profile"),
    [("model_bound", None), ("deterministic", None), ("model_bound", "another-recogniser")],
)
def test_lineage_requires_a_model_bound_execution_naming_its_profile(
    reproducibility: str, model_profile: str | None
) -> None:
    payload = _result([_instant(0, [_read(0, 1)])])
    payload["execution"].update(reproducibility=reproducibility, model_profile=model_profile)
    with pytest.raises(ValidationError):
        RunFrameOcrResult.model_validate(payload)


def test_the_schema_names_its_refusals_and_stays_domain_neutral() -> None:
    request = RunFrameOcrRequest.model_json_schema()
    result = RunFrameOcrResult.model_json_schema()
    text = json.dumps([request, result]).lower()
    for word in ("game", "jersey", "basket", "player", "score", "court"):
        assert not re.search(rf"\b{word}", text), word
    instants_text = json.dumps(request["$defs"]["RunFrameOcrOptions"]["properties"]["instants"])
    assert "FRAME_NOT_FOUND" in instants_text and "UNSUPPORTED_MEDIA" in instants_text
    profile_text = json.dumps(request["$defs"]["RunFrameOcrOptions"]["properties"]["recognition_profile_id"])
    assert "ANALYSIS_PROFILE_UNSUPPORTED" in profile_text
    alphabet_text = json.dumps(result["$defs"]["OcrLineage"]["properties"]["alphabet_sha256"])
    assert "comparable" in alphabet_text


def test_the_deadline_default_is_the_most_a_caller_may_ask_for() -> None:
    """`docs/using/contract-semantics.md` freezes `default == le`, so a timeout can only be lowered."""
    field = RunFrameOcrExecution.model_fields["timeout_seconds"]  # pylint: disable=unsubscriptable-object  # pydantic's model_fields is a dict
    (maximum,) = [item.le for item in field.metadata if getattr(item, "le", None) is not None]

    assert field.default == maximum == 120
