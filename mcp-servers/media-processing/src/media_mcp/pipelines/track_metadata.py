# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The two tensors `track_objects` reads off each person, validated before anything uses them.

`gvametaconvert add-tensor-data=true` attaches them to every detected region, beside the detection the
shared parser in `gst_metadata.py` already validates. Their shape, as measured in the pinned image on
`person-pose-v1` and `person-reid-v1` (2026-10-12):

- **keypoints**, from the pose detector: `"name": "keypoints"`, `"format": "body-pose/coco-17"`,
  `"dims": [17, 2]`, `data` 34 numbers and `confidence` 17. The positions are fractions **of the
  person's box**, not of the frame, and may lie outside [0, 1] — a raised hand leaves its box.
- **the re-ID vector**, from `gvainference`: `"type": "tensor"`, `"dims": [1, 256]`, `data` 256
  numbers. It carries no stable name of its own (the measured reply names its layer
  `reid_embedding` and its model `torch-jit-export`), so it is recognised by its shape, and exactly
  one such tensor must be present.

A region missing either, or carrying two candidates for one, is refused: a person with no vector
would be tracked differently from one with, and a silent zero is what the shared parser exists to
prevent.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, ClassVar, Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from media_mcp.contracts.tracks import APPEARANCE_DIMENSIONS, KEYPOINT_COUNT
from media_mcp.pipelines.gst_metadata import FrameMetadata, MetadataObject

_Finite = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class _Tensor(BaseModel):
    # Permissive about extra keys, as the shared parser is: the element adds per-model fields.
    model_config = ConfigDict(extra="allow")

    dims: list[Annotated[int, Field(strict=True)]]
    data: list[_Finite]

    #: The shape this tensor must declare, checked against both `dims` and the data length.
    expected_dims: ClassVar[tuple[int, ...]] = ()

    @model_validator(mode="after")
    def validate_shape(self) -> Self:
        if tuple(self.dims) != self.expected_dims or len(self.data) != int(np.prod(self.dims)):
            raise ValueError(f"a tensor must have dims {list(self.expected_dims)}")
        return self


class KeypointsTensor(_Tensor):
    expected_dims: ClassVar[tuple[int, ...]] = (KEYPOINT_COUNT, 2)
    name: Literal["keypoints"]
    format: Literal["body-pose/coco-17"]
    confidence: list[_Finite] = Field(min_length=KEYPOINT_COUNT, max_length=KEYPOINT_COUNT)


class ReidTensor(_Tensor):
    expected_dims: ClassVar[tuple[int, ...]] = (1, APPEARANCE_DIMENSIONS)
    type: Literal["tensor"]


_TENSORS = TypeAdapter(list[dict[str, object]])
_KEYPOINTS = TypeAdapter(KeypointsTensor)
_REID = TypeAdapter(ReidTensor)


@dataclass(frozen=True)
class PersonMetadata:
    """One region's box, confidence, keypoints and unit re-ID vector, all in frame pixels."""

    #: (x, y, width, height).
    box: np.ndarray
    confidence: float
    #: 17 x 3: x, y and confidence per COCO point.
    keypoints: np.ndarray
    embedding: np.ndarray


def people(frames: tuple[FrameMetadata, ...]) -> list[PersonMetadata]:
    """Every region of one frame's validated metadata, or `ValueError` for one that cannot be read."""
    return [_person(item) for frame in frames for item in frame.objects]


def _person(item: MetadataObject) -> PersonMetadata:
    x, y, w, h = item.pixel_region()
    try:
        tensors = _TENSORS.validate_python((item.model_extra or {}).get("tensors", []))
        keypoints = _one(tensors, _KEYPOINTS, lambda t: t.get("name") == "keypoints")
        reid = _one(tensors, _REID, lambda t: t.get("dims") == [1, APPEARANCE_DIMENSIONS])
    except ValidationError as error:
        raise ValueError("a region's tensors do not have the measured shape") from error
    relative = np.asarray(keypoints.data, np.float64).reshape(KEYPOINT_COUNT, 2)
    points = np.empty((KEYPOINT_COUNT, 3))
    points[:, 0] = x + relative[:, 0] * w
    points[:, 1] = y + relative[:, 1] * h
    points[:, 2] = keypoints.confidence
    vector = np.asarray(reid.data, np.float64)
    length = float(np.linalg.norm(vector))
    if not length > 0:  # pylint: disable=unnecessary-negation  # NaN must be refused too, and `length <= 0` would admit it
        raise ValueError("a re-ID vector has no direction")
    return PersonMetadata(
        box=np.array([x, y, w, h], np.float64),
        confidence=item.detection.confidence,
        keypoints=points,
        embedding=vector / length,
    )


def _one[T](
    tensors: list[dict[str, object]],
    adapter: TypeAdapter[T],
    selects: Callable[[dict[str, object]], bool],
) -> T:
    candidates = [tensor for tensor in tensors if selects(tensor)]
    if len(candidates) != 1:
        raise ValueError(f"a region carries {len(candidates)} candidate tensors where one is expected")
    return adapter.validate_python(candidates[0])
