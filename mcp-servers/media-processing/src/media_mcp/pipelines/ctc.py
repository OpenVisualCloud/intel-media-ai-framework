# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Greedy CTC decoding of a text recogniser's raw output, with a digits mode.

`run_frame_ocr` decodes the recogniser's tensor itself rather than reading a label off the element,
because neither DL Streamer decoder can carry a short read: `paddle_ocr` discards any sequence of two
bytes or fewer and `paddle_ocr_ctc` discards a single character. A jersey number, a period, or one
box of a score overlay is exactly that short.

The input is one region's output, `[T, C]`: T time steps, each a probability row over C classes, class
0 the CTC blank and class i the alphabet's symbol i - 1. That is PaddleOCR's layout. **The alphabet is
an input**, never a constant here, because the PP-OCRv4 and v5 dictionaries differ and which one the
digit profile derives from is still to be measured.

Greedy decoding takes the most probable class per step, collapses runs of one class, and drops the
blank. A character's confidence is the probability at the first step of its run, which is PaddleOCR's
selection, and a read's confidence is its lowest character confidence: one doubtful glyph makes a
doubtful number.
"""

import hashlib
import unicodedata
from dataclasses import dataclass

import numpy as np

from media_mcp.contracts.ocr import DIGIT_SYMBOLS, OcrMode, OcrReadStatus
from media_mcp.contracts.tracks import GRID_DECIMALS

#: How far a probability row may stray from summing to 1 before it is refused as not probabilities. A
#: softmax row misses 1 only by float rounding, and a row of logits misses it by whole units, so the
#: margin tells the two apart without being tuned to either.
PROBABILITY_TOLERANCE = 1e-3


class CtcInputError(ValueError):
    """A tensor or an alphabet the decoder cannot read honestly.

    Raised instead of decoding, because a tensor of the wrong width against an alphabet decodes into
    confident wrong text rather than failing — the defect the compiled `paddle_ocr` constants already
    have. Whoever calls the decoder maps this to a profile failure: the model did not produce what
    its profile declares.
    """


@dataclass(frozen=True)
class CtcAlphabet:
    """The symbols of classes 1 to C - 1, in class order. Class 0 is the CTC blank and is not listed.

    Each symbol is exactly one character that is not a control character, so the decoded text has
    one character per emitted class and its per-character confidences line up with it.
    """

    symbols: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.symbols:
            raise CtcInputError("an alphabet needs at least one symbol")
        for index, symbol in enumerate(self.symbols):
            if len(symbol) != 1 or unicodedata.category(symbol) == "Cc":
                raise CtcInputError(f"alphabet symbol {index} must be one character that is not a control character")

    @property
    def class_count(self) -> int:
        """C: the symbols plus the blank."""
        return len(self.symbols) + 1

    @property
    def sha256(self) -> str:
        """The alphabet's identity: SHA-256 of its symbols joined by newlines, as UTF-8, in hex.

        Reads are comparable only between results that decoded against the same alphabet, and two
        dictionaries of one size are not the same alphabet.
        """
        return hashlib.sha256("\n".join(self.symbols).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CtcRead:
    """One region's decode.

    `text` and `confidence` are null unless `status` is `read`. In digits mode `not_digits` means a
    step's best class was a symbol other than a digit, so the region holds something that is not
    only a number; the digits around it are not reported, because "1?4" is not "14".
    """

    status: OcrReadStatus
    text: str | None
    confidence: float | None
    character_confidences: tuple[float, ...]


def ctc_decode(probabilities: np.ndarray, alphabet: CtcAlphabet, *, mode: OcrMode) -> CtcRead:
    """Decode one region's `[T, C]` probability tensor against `alphabet`.

    **Digits mode** folds the classes into twelve before taking any maximum: the blank, each digit
    (summing every column that spells it), and one column for everything else. A step whose
    letters together outweigh every digit is then "something else" rather than whichever digit
    happened to come second, which is what stops an O becoming a 0. Text mode decodes every class.
    """
    rows = _checked_probabilities(probabilities, alphabet)
    if mode == "digits":
        rows, symbols = _fold_to_digits(rows, alphabet)
    else:
        symbols = alphabet.symbols
    emitted = _greedy_path(rows)
    if not emitted:
        return CtcRead(status="no_text", text=None, confidence=None, character_confidences=())
    text = "".join(symbols[column - 1] for column, _ in emitted)
    if mode == "digits" and _OTHER in text:
        return CtcRead(status="not_digits", text=None, confidence=None, character_confidences=())
    # Clamped first: a probability inside the tolerance may sit a hair past 1, and a confidence may not.
    confidences = tuple(round(min(max(probability, 0.0), 1.0), GRID_DECIMALS) for _, probability in emitted)
    return CtcRead(status="read", text=text, confidence=min(confidences), character_confidences=confidences)


def _checked_probabilities(probabilities: np.ndarray, alphabet: CtcAlphabet) -> np.ndarray:
    rows = np.asarray(probabilities, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[0] < 1:
        raise CtcInputError(f"expected a [T, C] tensor with T >= 1, got shape {rows.shape}")
    if rows.shape[1] != alphabet.class_count:
        raise CtcInputError(
            f"the tensor has {rows.shape[1]} classes and the alphabet {alphabet.class_count} "
            "(its symbols plus the blank)"
        )
    if not np.isfinite(rows).all():
        raise CtcInputError("the tensor holds a value that is not finite")
    low, high = -PROBABILITY_TOLERANCE, 1 + PROBABILITY_TOLERANCE
    if rows.min() < low or rows.max() > high:
        raise CtcInputError("the tensor holds a value outside [0, 1], so it is not probabilities")
    if np.abs(rows.sum(axis=1) - 1).max() > PROBABILITY_TOLERANCE:
        raise CtcInputError("a step's probabilities do not sum to 1; pass the softmax output")
    return rows


#: The folded layout's symbols, for classes 1 to 11: the ten digits, then the column for anything else.
_OTHER = "\N{REPLACEMENT CHARACTER}"
_FOLDED_SYMBOLS = (*DIGIT_SYMBOLS, _OTHER)


def _fold_to_digits(rows: np.ndarray, alphabet: CtcAlphabet) -> tuple[np.ndarray, tuple[str, ...]]:
    missing = [digit for digit in DIGIT_SYMBOLS if digit not in alphabet.symbols]
    if missing:
        raise CtcInputError(f"digits mode needs every digit in the alphabet; missing {missing}")
    groups = np.full(alphabet.class_count, len(_FOLDED_SYMBOLS), dtype=np.intp)
    groups[0] = 0
    for column, symbol in enumerate(alphabet.symbols, start=1):
        if symbol in DIGIT_SYMBOLS:
            groups[column] = DIGIT_SYMBOLS.index(symbol) + 1
    folded = np.zeros((rows.shape[0], len(_FOLDED_SYMBOLS) + 1), dtype=np.float64)
    np.add.at(folded.T, groups, rows.T)
    return folded, _FOLDED_SYMBOLS


def _greedy_path(rows: np.ndarray) -> list[tuple[int, float]]:
    """The emitted classes, each with its probability at the first step of its run."""
    best = rows.argmax(axis=1)
    emitted: list[tuple[int, float]] = []
    previous = -1
    for step, column in enumerate(best.tolist()):
        if column not in (previous, 0):
            emitted.append((column, float(rows[step, column])))
        previous = column
    return emitted
