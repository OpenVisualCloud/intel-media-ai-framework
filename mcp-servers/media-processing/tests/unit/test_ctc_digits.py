# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Greedy CTC decoding of a recogniser's raw output, and the digits mode that keeps one digit.

The element's own decoders cannot carry a jersey number: `paddle_ocr` drops any read of two bytes or
fewer and `paddle_ocr_ctc` drops a single character, so
`run_frame_ocr` decodes the tensor itself. Every tensor here is generated: a step is a probability row
over the alphabet's columns, column 0 the CTC blank, as PaddleOCR recognisers emit them.
"""

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

import hashlib

import numpy as np
import pytest

from media_mcp.contracts.ocr import OcrRegionRead
from media_mcp.pipelines.ctc import CtcAlphabet, CtcInputError, ctc_decode

#: A PaddleOCR-style dictionary: letters, digits, and the space the converter appends.
ALPHABET = CtcAlphabet(tuple("ABab0123456789:") + (" ",))

#: The reduced digit recogniser the proof of concept exported: ten digits, then one column standing for
#: every other symbol (`make_digit_model.py`), which the converter names as a space.
DIGIT_MODEL_ALPHABET = CtcAlphabet(tuple("0123456789") + (" ",))

BLANK = ""


def _steps(alphabet: CtcAlphabet, path: list[tuple[str, float]]) -> np.ndarray:
    """One row per step: `probability` on the named symbol, the rest spread evenly over the others."""
    columns = alphabet.class_count
    rows = np.zeros((len(path), columns), dtype=np.float32)
    for row, (symbol, probability) in enumerate(path):
        column = 0 if symbol == BLANK else alphabet.symbols.index(symbol) + 1
        rows[row, :] = (1.0 - probability) / (columns - 1)
        rows[row, column] = probability
    return rows


def test_a_single_digit_survives_the_digit_decode() -> None:
    """The one-character read both element decoders discard comes back, with its confidence."""
    tensor = _steps(ALPHABET, [(BLANK, 0.99), ("7", 0.93), ("7", 0.97), (BLANK, 0.99)])

    read = ctc_decode(tensor, ALPHABET, mode="digits")

    assert read.status == "read"
    assert read.text == "7"
    assert read.character_confidences == (pytest.approx(0.93, abs=1e-6),)
    assert read.confidence == read.character_confidences[0]


def test_a_letter_is_not_read_as_the_digit_that_came_second() -> None:
    """Letters that together outweigh every digit are "not digits", not the likeliest digit.

    The step below is 0.4 on 0 and 0.28 each on A and B: a decode restricted to digits would read a
    0, and text mode does read one. Digits mode folds A and B into one column worth more than the 0.
    """
    tensor = np.zeros((3, ALPHABET.class_count), dtype=np.float32)
    tensor[0, 0] = tensor[2, 0] = 1.0
    for symbol, probability in (("0", 0.40), ("A", 0.28), ("B", 0.28), ("a", 0.04)):
        tensor[1, ALPHABET.symbols.index(symbol) + 1] = probability

    digits = ctc_decode(tensor, ALPHABET, mode="digits")
    assert (digits.status, digits.text, digits.confidence) == ("not_digits", None, None)
    assert digits.character_confidences == ()

    text = ctc_decode(tensor, ALPHABET, mode="text")
    assert (text.status, text.text) == ("read", "0")


def test_a_number_beside_other_text_is_not_reported_as_its_digits() -> None:
    """ "1:4" is not "14": once a step is not a digit, no part of the read is."""
    tensor = _steps(ALPHABET, [("1", 0.9), (":", 0.9), ("4", 0.9)])
    assert ctc_decode(tensor, ALPHABET, mode="digits").status == "not_digits"
    assert ctc_decode(tensor, ALPHABET, mode="text").text == "1:4"


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ([("1", 0.9), ("1", 0.8)], "1"),
        ([("1", 0.9), (BLANK, 0.9), ("1", 0.8)], "11"),
        ([(BLANK, 0.9), ("2", 0.6), ("3", 0.9), ("3", 0.95), (BLANK, 0.9)], "23"),
    ],
    ids=["a-run-is-one-character", "a-blank-separates-repeats", "two-digits"],
)
def test_runs_collapse_and_the_blank_separates_repeats(path: list[tuple[str, float]], expected: str) -> None:
    assert ctc_decode(_steps(ALPHABET, path), ALPHABET, mode="digits").text == expected


def test_a_reads_confidence_is_its_least_confident_character() -> None:
    """Each character is scored at the first step of its run, and the read at its weakest character."""
    tensor = _steps(ALPHABET, [("2", 0.61), ("2", 0.99), (BLANK, 0.9), ("4", 0.88)])
    read = ctc_decode(tensor, ALPHABET, mode="digits")
    assert read.character_confidences == (
        pytest.approx(0.61, abs=1e-6),
        pytest.approx(0.88, abs=1e-6),
    )
    assert read.confidence == min(read.character_confidences)
    assert all(round(value, 6) == value for value in read.character_confidences)


@pytest.mark.parametrize("mode", ["digits", "text"])
def test_an_all_blank_tensor_is_no_text(mode: str) -> None:
    read = ctc_decode(_steps(ALPHABET, [(BLANK, 0.99)] * 40), ALPHABET, mode=mode)  # type: ignore[arg-type]
    assert (read.status, read.text, read.confidence, read.character_confidences) == (
        "no_text",
        None,
        None,
        (),
    )


def test_text_mode_keeps_a_single_character() -> None:
    """The element's own decoder would have dropped this: one byte."""
    read = ctc_decode(_steps(ALPHABET, [(BLANK, 0.9), ("a", 0.8)]), ALPHABET, mode="text")
    assert (read.status, read.text) == ("read", "a")


def test_the_reduced_digit_model_decodes_with_its_other_column() -> None:
    """The proof of concept's twelve-column export: its space column is the "other" class."""
    single = _steps(DIGIT_MODEL_ALPHABET, [(BLANK, 0.9), ("9", 0.95), (BLANK, 0.9)])
    assert ctc_decode(single, DIGIT_MODEL_ALPHABET, mode="digits").text == "9"
    other = _steps(DIGIT_MODEL_ALPHABET, [("9", 0.95), (" ", 0.9)])
    assert ctc_decode(other, DIGIT_MODEL_ALPHABET, mode="digits").status == "not_digits"


def test_every_column_spelling_a_digit_counts_towards_it() -> None:
    """A dictionary listing one digit twice splits its probability; digits mode adds it back up."""
    alphabet = CtcAlphabet(tuple("0123456789") + ("7", "x"))
    tensor = np.zeros((1, alphabet.class_count), dtype=np.float32)
    first_seven, second_seven = (column for column, symbol in enumerate(alphabet.symbols, start=1) if symbol == "7")
    tensor[0, first_seven] = tensor[0, second_seven] = 0.3
    tensor[0, alphabet.symbols.index("x") + 1] = 0.4
    read = ctc_decode(tensor, alphabet, mode="digits")
    assert (read.status, read.text) == ("read", "7")
    assert read.confidence == pytest.approx(0.6, abs=1e-6)


def _logits() -> np.ndarray:
    return np.full((2, ALPHABET.class_count), 3.0, dtype=np.float32)


def _with_nan() -> np.ndarray:
    tensor = _steps(ALPHABET, [("1", 0.9)])
    tensor[0, 3] = np.nan
    return tensor


@pytest.mark.parametrize(
    ("tensor", "message"),
    [
        (np.full((2, ALPHABET.class_count + 1), 1 / (ALPHABET.class_count + 1)), "classes"),
        (_logits(), "outside"),
        (_steps(ALPHABET, [("1", 0.9)]) * 0.5, "sum to 1"),
        (_with_nan(), "not finite"),
        (_steps(ALPHABET, [("1", 0.9)])[np.newaxis], r"\[T, C\]"),
        (np.zeros((0, ALPHABET.class_count)), r"\[T, C\]"),
    ],
    ids=["width-differs-from-alphabet", "logits", "not-normalised", "nan", "batched", "no-steps"],
)
def test_a_tensor_the_decoder_cannot_read_honestly_is_refused(tensor: np.ndarray, message: str) -> None:
    """A width that disagrees with the alphabet decodes into confident wrong text, so it is refused."""
    with pytest.raises(CtcInputError, match=message):
        ctc_decode(tensor, ALPHABET, mode="text")


@pytest.mark.parametrize(
    "symbols",
    [(), ("ab",), ("a", "\x00"), ("",)],
    ids=["empty", "two-characters", "control-character", "empty-symbol"],
)
def test_an_alphabet_whose_text_would_not_line_up_is_refused(symbols: tuple[str, ...]) -> None:
    with pytest.raises(CtcInputError):
        CtcAlphabet(symbols)


def test_digits_mode_needs_every_digit_in_the_alphabet() -> None:
    alphabet = CtcAlphabet(tuple("012345678"))
    with pytest.raises(CtcInputError, match="every digit"):
        ctc_decode(_steps(alphabet, [("1", 0.9)]), alphabet, mode="digits")


def test_the_alphabet_identity_is_its_symbols_in_order() -> None:
    assert ALPHABET.sha256 == hashlib.sha256("\n".join(ALPHABET.symbols).encode()).hexdigest()
    reordered = CtcAlphabet(tuple(reversed(ALPHABET.symbols)))
    assert reordered.class_count == ALPHABET.class_count
    assert reordered.sha256 != ALPHABET.sha256


def test_a_confidence_never_leaves_the_unit_interval() -> None:
    """Float rounding inside the tolerance can put a probability a hair past 1; the read cannot."""
    tensor = np.zeros((1, ALPHABET.class_count), dtype=np.float64)
    tensor[0, ALPHABET.symbols.index("7") + 1] = 1.0004
    tensor[0, ALPHABET.symbols.index("A") + 1] = -0.0004
    for mode in ("digits", "text"):
        read = ctc_decode(tensor, ALPHABET, mode=mode)  # type: ignore[arg-type]
        assert read.text == "7"
        assert read.confidence == 1.0


@pytest.mark.parametrize(
    "path",
    [
        [("1", 0.6123456789), (BLANK, 0.9), ("2", 0.7)],
        [(BLANK, 0.99)],
        [("1", 0.9), ("A", 0.9)],
    ],
    ids=["read", "no-text", "not-digits"],
)
def test_every_decode_is_a_region_the_contract_accepts(path: list[tuple[str, float]]) -> None:
    """The decoder's output drops straight into the result's region read: grid, weakest-character
    confidence, and status coherence all hold without the service adjusting anything."""
    read = ctc_decode(_steps(ALPHABET, path), ALPHABET, mode="digits")
    OcrRegionRead(
        region_id="r1",
        status=read.status,
        text=read.text,
        confidence=read.confidence,
        character_confidences=list(read.character_confidences),
    )
