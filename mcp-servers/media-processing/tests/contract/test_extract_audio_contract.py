# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
from typing import Any

import pytest
from pydantic import ValidationError

from media_mcp.contracts.audio import (
    MAX_AUDIO_PIECES_PER_RESULT,
    NS_PER_AUDIO_SAMPLE,
    RECOMMENDED_OVERLAP_NS,
    RECOMMENDED_PIECE_DURATION_NS,
    ExtractAudioOptions,
    ExtractAudioResult,
    quantize_to_sample,
)

_SECOND = 1_000_000_000
#: The set from the proposal's worked example: 120 second pieces overlapping by 60 over the range 90 s
#: to 300 s. Three pieces rather than four, the interior overlaps exactly 60 s, and only the last piece
#: is short. Every span is a whole number of samples, because a piece's covered range *is* its sample
#: count at 16 kHz.
_PIECES = ((90, 210), (150, 270), (210, 300))


def _artifact(index: int, span: tuple[int, int]) -> dict[str, object]:
    return {
        "artifact_id": f"{index}" * 64,
        "uri": f"workspace://artifacts/audio/{index}.wav",
        "media_type": "audio/wav",
        "size_bytes": 3_840_044,
        "sha256": "sha256:" + f"{index}" * 64,
        "source_range": {"start_ns": span[0] * _SECOND, "end_ns": span[1] * _SECOND},
    }


def _data(
    *,
    piece_count: int = 3,
    duration_ns: int = 120 * _SECOND,
    requested_duration_ns: int | None = None,
    overlap_ns: int = 60 * _SECOND,
    covered: tuple[int, int] = (90, 300),
) -> dict[str, object]:
    return {
        "piece_count": piece_count,
        "requested_piece_duration_ns": requested_duration_ns or duration_ns,
        "piece_duration_ns": duration_ns,
        "overlap_ns": overlap_ns,
        "requested_source_range": {"start_ns": 90 * _SECOND, "end_ns": 300 * _SECOND},
        "actual_source_range": {"start_ns": covered[0] * _SECOND, "end_ns": covered[1] * _SECOND},
    }


def _extract_audio_result_payload(*, status: str, has_data: bool, has_error: bool) -> dict[str, object]:
    return {
        "status": status,
        "operation_id": "operation-1",
        "source": None,
        "data": _data() if has_data else None,
        "artifacts": ([_artifact(n, span) for n, span in enumerate(_PIECES)] if has_data else []),
        "warnings": [],
        "execution": {
            "tool_contract": "extract_audio@0.1.0",
            "pipeline": "gstreamer-audio-extraction",
            "configuration": "pcm-s16le-mono-16000-finite-video-poc-v1",
            "reproducibility": "deterministic",
        },
        "pipeline": None,
        "metrics": {"elapsed_ns": 123_456},
        "error": (
            {
                "code": "NO_AUDIO_STREAM",
                "category": "media",
                "message": "The source carries no audio stream.",
                "retryable": False,
            }
            if has_error
            else None
        ),
    }


@pytest.mark.parametrize(
    ("status", "has_data", "has_error"),
    [
        pytest.param("ok", True, False, id="ok"),
        pytest.param("partial", True, True, id="partial"),
        pytest.param("cancelled", False, True, id="cancelled"),
        pytest.param("error", False, True, id="error"),
    ],
)
def test_extract_audio_result_accepts_consistent_status_states(status: str, has_data: bool, has_error: bool) -> None:
    result = ExtractAudioResult.model_validate(
        _extract_audio_result_payload(status=status, has_data=has_data, has_error=has_error)
    )

    assert result.status == status


@pytest.mark.parametrize(
    ("status", "has_data", "has_error"),
    [
        pytest.param("ok", False, False, id="ok-without-data"),
        pytest.param("ok", False, True, id="ok-with-only-error"),
        pytest.param("ok", True, True, id="ok-with-data-and-error"),
        pytest.param("partial", False, False, id="partial-with-neither"),
        pytest.param("partial", True, False, id="partial-without-error"),
        pytest.param("partial", False, True, id="partial-without-data"),
        pytest.param("cancelled", False, False, id="cancelled-without-error"),
        pytest.param("cancelled", True, False, id="cancelled-with-only-data"),
        pytest.param("cancelled", True, True, id="cancelled-with-data-and-error"),
        pytest.param("error", False, False, id="error-without-error"),
        pytest.param("error", True, False, id="error-with-only-data"),
        pytest.param("error", True, True, id="error-with-data-and-error"),
    ],
)
def test_extract_audio_result_rejects_contradictory_status_states(status: str, has_data: bool, has_error: bool) -> None:
    with pytest.raises(ValidationError):
        ExtractAudioResult.model_validate(
            _extract_audio_result_payload(status=status, has_data=has_data, has_error=has_error)
        )


def test_extract_audio_result_json_schema_preserves_strict_public_fields() -> None:
    schema = ExtractAudioResult.model_json_schema()
    audio_data_schema = schema["$defs"]["ExtractAudioData"]

    assert schema["additionalProperties"] is False
    assert audio_data_schema["additionalProperties"] is False
    assert set(audio_data_schema["properties"]) == {
        "sample_rate_hz",
        "channels",
        "sample_format",
        "piece_count",
        "requested_piece_duration_ns",
        "piece_duration_ns",
        "overlap_ns",
        "requested_source_range",
        "actual_source_range",
    }
    # There is no per-piece record. The pieces are the `artifacts` list, so a record here would restate
    # the URI, the checksum and the covered span that entry already carries.
    assert "chunks" not in audio_data_schema["properties"]
    # The envelope's own field set and status vocabulary, asserted the way every sibling contract test
    # asserts them. Without this, dropping `status` from the result model passes the contract layer —
    # and a result model with no status field silently reports success on every error.
    assert set(schema["properties"]) == {
        "status",
        "operation_id",
        "source",
        "data",
        "artifacts",
        "warnings",
        "execution",
        "pipeline",
        "metrics",
        "error",
    }
    assert schema["properties"]["status"]["enum"] == ["ok", "partial", "cancelled", "error"]


def test_the_pieces_are_admitted_when_the_geometry_matches_what_the_block_says() -> None:
    """Uniform pieces are the case the design exists for, so this is the test that proves it fits.

    Three pieces of 120 s over a 210 s range, overlapping by exactly 60 s, with only the last one
    short. If the coverage rule were ever loosened to "the pieces merely touch", this test would still
    pass and the four refusals below would not, which is why they are written as a group.
    """
    result = ExtractAudioResult.model_validate(
        _extract_audio_result_payload(status="ok", has_data=True, has_error=False)
    )

    assert result.data is not None
    assert result.data.piece_count == len(result.artifacts) == 3
    assert result.data.overlap_ns == 60 * _SECOND
    # The interior pieces are exactly the stated length; the last is shorter and says so itself.
    assert result.artifacts[0].source_range.end_ns - result.artifacts[0].source_range.start_ns == (
        result.data.piece_duration_ns
    )
    assert result.artifacts[-1].source_range.end_ns - result.artifacts[-1].source_range.start_ns == (90 * _SECOND)


@pytest.mark.parametrize(
    ("pieces", "data", "expected"),
    [
        pytest.param(
            ((90, 210), (160, 280), (220, 300)),
            _data(),
            "overlap by exactly overlap_ns",
            id="an uneven overlap makes the stated one a lie",
        ),
        pytest.param(
            ((90, 180), (120, 240), (180, 300)),
            _data(),
            "must cover exactly piece_duration_ns",
            id="a short interior piece is not the length the block claims",
        ),
        pytest.param(
            _PIECES,
            _data(piece_count=2),
            "piece_count must be the number of published pieces",
            id="a count that disagrees with the list",
        ),
        pytest.param(
            _PIECES,
            _data(covered=(90, 420)),
            "span exactly the published pieces",
            id="a covered range wider than the pieces was not measured",
        ),
        pytest.param(
            ((90, 300),),
            _data(piece_count=1, duration_ns=60 * _SECOND, overlap_ns=0),
            "cannot cover more than piece_duration_ns",
            id="a piece longer than the stated length",
        ),
    ],
)
def test_extract_audio_result_refuses_a_set_that_is_not_the_geometry_it_describes(
    pieces: tuple[tuple[int, int], ...], data: dict[str, object], expected: str
) -> None:
    payload = _extract_audio_result_payload(status="ok", has_data=True, has_error=False) | {
        "data": data,
        "artifacts": [_artifact(n, span) for n, span in enumerate(pieces)],
    }

    with pytest.raises(ValidationError, match=expected):
        ExtractAudioResult.model_validate(payload)


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        pytest.param(
            _data(duration_ns=120 * _SECOND + 1),
            "whole number of samples",
            id="a piece length off the sample grid names a boundary no sample sits on",
        ),
        pytest.param(
            _data(duration_ns=180 * _SECOND, requested_duration_ns=120 * _SECOND),
            "cannot exceed the length that was requested",
            id="rounding may only ever shorten a piece",
        ),
    ],
)
def test_extract_audio_data_refuses_a_piece_length_it_could_not_have_produced(
    data: dict[str, object], expected: str
) -> None:
    payload = _extract_audio_result_payload(status="ok", has_data=True, has_error=False)
    with pytest.raises(ValidationError, match=expected):
        ExtractAudioResult.model_validate(payload | {"data": data})


def test_extract_audio_defaults_to_one_piece_so_a_bare_request_never_needs_splitting() -> None:
    """Omitting the piece length has to mean one piece, not a length the tool picked for you.

    A default length turns every source longer than that length into a split set, which for a tool
    that publishes one piece per call means a bare request is *refused* on most of the admissible
    duration range. The whole-range answer is also the one a caller who is not fighting a
    transcription deadline wants, so it is the honest default rather than only the safe one.
    """
    options = ExtractAudioOptions()

    assert options.piece_duration_ns is None
    assert options.overlap_ns is None
    assert options.source_range is None
    assert options.stream_index == 0


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        pytest.param(
            {"piece_duration_ns": 6 * _SECOND, "overlap_ns": 4 * _SECOND},
            "at most half of piece_duration_ns",
            id="an overlap past half the piece leaves it barely advancing",
        ),
        pytest.param(
            {"overlap_ns": 0},
            "overlap_ns requires piece_duration_ns",
            id="an overlap without a piece length has nothing to overlap",
        ),
        pytest.param(
            {"piece_duration_ns": 120 * _SECOND},
            "requires overlap_ns",
            id="splitting without saying whether pieces overlap is the lossy default in disguise",
        ),
        pytest.param(
            {"piece_duration_ns": 500_000_000},
            "greater than or equal to 1000000000",
            id="a piece shorter than a second is a fragment of a word",
        ),
        pytest.param(
            {"piece_duration_ns": 901 * _SECOND},
            "less than or equal to 900000000000",
            id="a piece longer than the longest admissible source",
        ),
    ],
)
def test_extract_audio_options_refuse_a_geometry_that_would_lose_or_repeat_speech(
    options: dict[str, Any], expected: str
) -> None:
    with pytest.raises(ValidationError, match=expected):
        ExtractAudioOptions(**options)


def test_no_overlap_is_a_legal_answer_rather_than_an_unsafe_one() -> None:
    """Zero is a setting a caller may choose, and the contract has to admit it.

    **There is no lower bound on an overlap**, and the 60-second minimum an earlier draft carried is
    withdrawn: it was sized against a whole transcript segment, and placing speech by segment time is
    not available on the measured route. So zero is not a special case that survived a floor — every
    value up to half the piece is legal, and this one says plainly what it buys: the pieces butt-join,
    nothing is transcribed twice, and a word on a cut arrives as two fragments.
    """
    options = ExtractAudioOptions(overlap_ns=0, piece_duration_ns=30 * _SECOND)

    assert options.overlap_ns == 0
    assert options.piece_duration_ns == 30 * _SECOND


def test_short_pieces_with_a_small_overlap_are_the_case_this_serves() -> None:
    """Six second pieces repeating three seconds, which is the geometry the recommendation names.

    The only bound left on an overlap is that it may not exceed half the piece. There is no lower
    bound, because an overlap only has to outlast the longest **word** that can land on a cut, and
    nothing in this contract knows how long that is for a caller's audio. An earlier draft required 60
    seconds, sized against a whole transcript segment, which forbade every geometry in this test.
    """
    options = ExtractAudioOptions(piece_duration_ns=RECOMMENDED_PIECE_DURATION_NS, overlap_ns=RECOMMENDED_OVERLAP_NS)

    assert options.piece_duration_ns == 6 * _SECOND
    assert options.overlap_ns == 3 * _SECOND
    assert RECOMMENDED_OVERLAP_NS == RECOMMENDED_PIECE_DURATION_NS // 2

    # Smaller still, and a single sample of overlap, are both legal geometries.
    assert ExtractAudioOptions(piece_duration_ns=2 * _SECOND, overlap_ns=_SECOND).overlap_ns == _SECOND
    assert (
        ExtractAudioOptions(piece_duration_ns=_SECOND, overlap_ns=NS_PER_AUDIO_SAMPLE).overlap_ns == NS_PER_AUDIO_SAMPLE
    )


def test_an_accepted_request_can_always_be_published() -> None:
    """The request bound and the published bound have to be the same number.

    An off-grid piece length is quantized down before publication, so bounding the overlap against the
    raw half admitted a request whose own result could not be serialized: the data block refused an
    overlap that was exactly half of what the caller asked for but more than half of what was
    published. That surfaced as an untyped error after the artifact had already been written.
    """
    off_grid = 120 * _SECOND + 2

    with pytest.raises(ValidationError, match="at most half of piece_duration_ns"):
        ExtractAudioOptions(piece_duration_ns=off_grid, overlap_ns=off_grid // 2)

    accepted = ExtractAudioOptions(piece_duration_ns=off_grid, overlap_ns=quantize_to_sample(off_grid) // 2)
    assert accepted.piece_duration_ns is not None
    assert accepted.overlap_ns is not None
    # Whatever the request accepted, the block the service builds from it validates.
    ExtractAudioResult.model_validate(
        _extract_audio_result_payload(status="ok", has_data=True, has_error=False)
        | {
            "data": _data(
                duration_ns=quantize_to_sample(accepted.piece_duration_ns),
                requested_duration_ns=accepted.piece_duration_ns,
                overlap_ns=accepted.overlap_ns,
            )
        }
    )


def test_the_result_refuses_a_geometry_no_request_could_have_asked_for() -> None:
    """A rule enforced only on the way in is a rule a service can publish past.

    An overlap wider than half a piece means the set barely advances, and the request refuses it. The
    result has to refuse it too, because the result is what a caller reads and nothing downstream
    re-checks the request that produced it.
    """
    payload = _extract_audio_result_payload(status="ok", has_data=True, has_error=False)

    with pytest.raises(ValidationError, match="at most half of piece_duration_ns"):
        ExtractAudioResult.model_validate(payload | {"data": _data(duration_ns=6 * _SECOND, overlap_ns=4 * _SECOND)})


def test_quantizing_a_piece_length_only_ever_removes_a_partial_sample() -> None:
    assert quantize_to_sample(120 * _SECOND) == 120 * _SECOND
    assert quantize_to_sample(1_000_000) == 1_000_000
    assert quantize_to_sample(NS_PER_AUDIO_SAMPLE - 1) == 0
    assert quantize_to_sample(120 * _SECOND + NS_PER_AUDIO_SAMPLE - 1) == 120 * _SECOND


@pytest.mark.security
@pytest.mark.parametrize(
    "piece_count",
    [
        pytest.param(MAX_AUDIO_PIECES_PER_RESULT, id="the ceiling itself is publishable"),
        pytest.param(MAX_AUDIO_PIECES_PER_RESULT + 1, id="one piece past it is not a result at all"),
    ],
)
def test_the_piece_ceiling_is_the_largest_set_a_result_can_carry(piece_count: int) -> None:
    """The bound the service refuses against and the bound the model enforces are one number.

    Each piece costs one artifact reference, so the count is what the response budget bounds, and the
    two halves of that rule live in different files: the service refuses a geometry needing more pieces
    than this, and `artifacts` refuses to hold more. A service ceiling above the model's would turn a
    refusable request into an unserializable reply *after* the bytes were written.
    """
    pieces = [
        {
            "artifact_id": f"{index:064x}",
            "uri": f"workspace://artifacts/audio/{index:064x}.wav",
            "media_type": "audio/wav",
            "size_bytes": 64_044,
            "sha256": f"sha256:{index:064x}",
            "source_range": {
                "start_ns": index * _SECOND,
                "end_ns": (index + 2) * _SECOND,
            },
        }
        for index in range(piece_count)
    ]
    payload = _extract_audio_result_payload(status="ok", has_data=True, has_error=False) | {
        "data": {
            "piece_count": piece_count,
            "requested_piece_duration_ns": 2 * _SECOND,
            "piece_duration_ns": 2 * _SECOND,
            "overlap_ns": _SECOND,
            "requested_source_range": None,
            "actual_source_range": {
                "start_ns": 0,
                "end_ns": (piece_count + 1) * _SECOND,
            },
        },
        "artifacts": pieces,
    }

    if piece_count > MAX_AUDIO_PIECES_PER_RESULT:
        with pytest.raises(ValidationError, match="at most"):
            ExtractAudioResult.model_validate(payload)
        return
    result = ExtractAudioResult.model_validate(payload)
    assert result.data is not None
    assert result.data.piece_count == len(result.artifacts) == piece_count


def test_a_tail_that_folds_back_inside_its_predecessor_is_refused() -> None:
    """The endpoint checks alone do not prove the set reaches where it says it does.

    Two pieces where the last is one sample long: the pair overlaps by exactly `overlap_ns`, the first
    piece is exactly `piece_duration_ns`, the last is shorter, and both endpoints of
    `actual_source_range` match the chain's ends. Every check passes, yet piece 0 covers a full minute
    past the range the block claims the set covers, because the tail ends before its own predecessor
    does. The missing rule is that the last piece has to extend the chain.
    """
    pieces = [
        _artifact(0, (0, 0))
        | {
            "source_range": {"start_ns": 0, "end_ns": 120 * _SECOND},
        },
        _artifact(1, (0, 0))
        | {
            "source_range": {
                "start_ns": 60 * _SECOND,
                "end_ns": 60 * _SECOND + NS_PER_AUDIO_SAMPLE,
            },
        },
    ]
    data = {
        "piece_count": 2,
        "requested_piece_duration_ns": 120 * _SECOND,
        "piece_duration_ns": 120 * _SECOND,
        "overlap_ns": 60 * _SECOND,
        "requested_source_range": None,
        "actual_source_range": {
            "start_ns": 0,
            "end_ns": 60 * _SECOND + NS_PER_AUDIO_SAMPLE,
        },
    }
    payload = _extract_audio_result_payload(status="ok", has_data=True, has_error=False) | {
        "data": data,
        "artifacts": pieces,
    }

    with pytest.raises(ValidationError, match="must end after the piece before it"):
        ExtractAudioResult.model_validate(payload)
