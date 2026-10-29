"""The image-detection port: what a detector is handed, and what it returns.

`detect_objects` analyses a **published artifact** rather than a video source, so this port carries no
source path, no stream index, and no timestamp: the instant an image shows is already recorded in its
provenance, and the detector's only job is to say what is in the pixels it was given.

The normalized box is the public shape's, not a pixel centre-form like the event port's, because the
detector reads the same `gvametaconvert` JSON in both cases and only one of the two needs converting.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from media_mcp.pipelines.operation import MediaOperationCancelled


class ImageDetectionCancelled(MediaOperationCancelled):
    message = "Image detection was cancelled."


class ImageDetectionError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        bus_outcome: str | None = None,
        pipeline_final_state: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.bus_outcome = bus_outcome
        self.pipeline_final_state = pipeline_final_state


@dataclass(frozen=True)
class DetectedObject:
    """One detection, already normalized to fractions of the analysed image."""

    label: str
    label_id: int
    confidence: float
    x_min: float
    y_min: float
    x_max: float
    y_max: float


@dataclass(frozen=True)
class ImageAnalysis:
    """One image's answer, and how the pipeline that produced it ended."""

    detections: tuple[DetectedObject, ...]
    width: int
    height: int
    bus_outcome: str
    pipeline_final_state: str


@dataclass(frozen=True)
class DetectorSpec:
    """The verified profile's own settings, as the adapter needs them.

    One value rather than a widening parameter list: the settings all come from the same resolved
    profile and travel together, so a profile that learns something new must not make every caller
    of `detect` learn a new argument. `gst_events.py` passes its profile the same way.
    """

    network_path: Path
    #: Null where the network's own metadata declares post-processing. The adapter must then leave the
    #: element's `model-proc` unset: supplying one *suppresses* that metadata, which yields no result
    #: or a confidently wrong one rather than an error.
    model_proc_path: Path | None
    device: str
    threshold: float
    #: The pixel format handed to the inference element, from the profile. Measured in the pinned
    #: image: `gvadetect` accepts only `BGRx, BGRA, BGR, NV12, I420`, so a profile naming anything
    #: else fails to link rather than mis-ordering channels silently.
    color_order: str
    #: `auto` means "name no backend and let the element choose", which is what the element's own
    #: default does. It is **not** a value the element accepts: measured, `pre-process-backend=auto`
    #: fails initialization with `base_inference plugin initialization failed`.
    preprocessing_backend: str


@dataclass(frozen=True)
class CropRequest:
    """One crop to cut from an analysed image, in the same normalized coordinates."""

    image_path: Path
    output_path: Path
    x_min: float
    y_min: float
    x_max: float
    y_max: float


class ImageDetector(Protocol):
    async def detect(
        self, image_path: Path, detector: DetectorSpec, timeout_seconds: float
    ) -> ImageAnalysis: ...

    async def crop(self, request: CropRequest, timeout_seconds: float) -> None:
        """Write one JPEG crop. Called only when a request asked for crops."""
        ...
