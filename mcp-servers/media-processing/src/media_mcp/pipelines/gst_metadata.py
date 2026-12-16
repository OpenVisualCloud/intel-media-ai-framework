# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The inference metadata `gvametaconvert` attaches, validated once for every adapter that reads it.

Three adapters read this JSON, and until 2026-08-26 two of them defined their own reading of it: one
strict and one built from `dict.get` with silent defaults. The loose one is what the media-pipeline
rule means by ad-hoc JSON handling — a profile emitting a differently shaped payload produced zeros
rather than a failure. One definition, validated strictly, removes that.

**What each adapter still owns is the mapping**, not the parsing. DL Streamer reports a box twice, and
the two consumers want different halves: normalized fractions for a result contract, pixel top-left
and extent for a reducer that reasons in pixels. Both come off the same validated object here.

**One claim about strictness was made here and was wrong, so it is corrected rather than deleted.** A
real `person-vehicle-bike-detection-crossroad-0078` reply carries the pixel region as JSON *integers*
(`"x":8,"w":92`) and the normalized box as floats. That looks like a reason to drop `strict=True` from
the numeric fields, and it is not: pydantic accepts an integer for a `float` field in both JSON and
Python mode even under strict validation, because strict rejects *strings*, not numeric widening. The
fields stay strict, and `tests/unit/test_gst_metadata.py` settles it against a recorded reply so nobody
has to reason about it again.

**What the payload really constrains is which fields may be *required*.** `label_id` and `bounding_box`
are required because the pinned detector sends both; the pixel region is optional because only the
normalized box is load-bearing for a result contract, and an adapter that needs pixels asks and gets a
failure rather than a silent zero.
"""

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StrictStr, TypeAdapter, model_validator


class _MetadataModel(BaseModel):
    # Permissive about *extra* fields and strict about the ones named: the metadata stage adds keys
    # per profile and per element, and refusing an unknown one would couple every adapter to the
    # exact element set that produced it.
    model_config = ConfigDict(extra="allow")


class MetadataBoundingBox(_MetadataModel):
    """The normalized box, in fractions of the analysed image."""

    x_min: float = Field(strict=True, ge=0, le=1, allow_inf_nan=False)
    y_min: float = Field(strict=True, ge=0, le=1, allow_inf_nan=False)
    x_max: float = Field(strict=True, ge=0, le=1, allow_inf_nan=False)
    y_max: float = Field(strict=True, ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_axis_order(self) -> Self:
        if self.x_min > self.x_max or self.y_min > self.y_max:
            raise ValueError("bounding box axes must be ordered")
        return self


class MetadataDetection(_MetadataModel):
    label: StrictStr
    label_id: int = Field(strict=True)
    confidence: float = Field(strict=True, ge=0, le=1, allow_inf_nan=False)
    bounding_box: MetadataBoundingBox


class MetadataObject(_MetadataModel):
    """One detected region, carrying both forms of its position.

    The pixel fields are optional because only the normalized box is load-bearing for a result
    contract: an adapter that needs pixels asks for them and gets a failure rather than a zero.
    """

    detection: MetadataDetection
    x: float | None = Field(default=None, strict=True, allow_inf_nan=False)
    y: float | None = Field(default=None, strict=True, allow_inf_nan=False)
    w: float | None = Field(default=None, strict=True, allow_inf_nan=False)
    h: float | None = Field(default=None, strict=True, allow_inf_nan=False)

    def pixel_region(self) -> tuple[float, float, float, float]:
        """Top-left corner and extent in pixels, as DL Streamer reports it."""
        if self.x is None or self.y is None or self.w is None or self.h is None:
            raise ValueError("the inference metadata carries no pixel region")
        return self.x, self.y, self.w, self.h


class FrameMetadata(_MetadataModel):
    objects: list[MetadataObject] = Field(default_factory=list)


_MESSAGES = TypeAdapter(Annotated[list[StrictStr], Field(min_length=1)])


def parse_frames(messages: object) -> tuple[FrameMetadata, ...]:
    """Validate every message the metadata stage produced, or raise.

    Raises `ValidationError`, `TypeError` or `ValueError`, all of which each adapter catches and
    reports as its own registered failure — the code differs per operation, so the choice is not
    this module's to make. At least one message is required: an empty list means the metadata stage
    posted nothing, which `add-empty-results` exists to prevent and which must not read as "found
    nothing".
    """
    validated = _MESSAGES.validate_python(messages, strict=True)
    return tuple(FrameMetadata.model_validate_json(message, strict=True) for message in validated)
