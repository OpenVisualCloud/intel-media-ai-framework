# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What `detect_objects`' adapter tells `gvadetect`, for the two properties it must sometimes omit.

Both are the same trap seen twice: **more configuration is the defect**. A network declaring its own
post-processing has that metadata suppressed when a `model-proc` is named as well, and the element's
`pre-process-backend` has no `auto` value — measured in the pinned image, `pre-process-backend=auto`
fails initialization with `base_inference plugin initialization failed`, so the profile's `auto` means
"name nothing" and is the one spelling that must not reach the element.

Neither branch is reachable from a real pipeline run today: every committed profile and every
integration fixture says `auto`, so the *setting* branch had never executed anywhere, and a property
name and a value spelling that must both be exactly right had never been observed at all. `configure`
only sets properties, so a recording double proves it on a bare host — the claim is what the adapter
asks for, not what the element does with it.
"""

from pathlib import Path
from types import SimpleNamespace

from media_mcp.pipelines.detections import DetectorSpec
from media_mcp.pipelines.gst_detections import _DetectImages

_ELEMENT_NAMES = ("source", "caps", "detect", "metadata", "sink")


class _RecordingElement:
    """Records the properties set on it, which is all `configure` does to an element."""

    def __init__(self) -> None:
        self.properties: dict[str, object] = {}

    def set_property(self, name, value):
        self.properties[name] = value


def _spec(*, preprocessing_backend: str = "auto", model_proc_path: Path | None = None) -> DetectorSpec:
    return DetectorSpec(
        network_path=Path("/models/detector.xml"),
        model_proc_path=model_proc_path,
        device="CPU",
        threshold=0.5,
        color_order="BGR",
        preprocessing_backend=preprocessing_backend,
    )


def _configured_detector(spec: DetectorSpec) -> _RecordingElement:
    """The `gvadetect` element after `configure`, with a fake toolkit handle for the caps string."""
    elements = {name: _RecordingElement() for name in _ELEMENT_NAMES}
    operation = _DetectImages((Path("/images/frame-1.jpg"),), spec, video_frame=lambda _buffer: None)
    operation.configure(
        SimpleNamespace(
            Caps=SimpleNamespace(from_string=lambda text: text),
            Format=SimpleNamespace(TIME="time"),
        ),
        elements,
    )
    return elements["detect"]


def test_an_automatic_preprocessing_backend_names_no_backend_at_all() -> None:
    """`auto` is the element's unset default spelled explicitly, not a value it accepts."""
    detector = _configured_detector(_spec(preprocessing_backend="auto"))

    assert "pre-process-backend" not in detector.properties
    # The rest of the profile still reaches the element, so the absence above is an omission of one
    # property rather than a configure step that did nothing.
    assert detector.properties["device"] == "CPU"


def test_a_named_preprocessing_backend_reaches_the_element_verbatim() -> None:
    """The branch no profile has ever taken: both the property name and the value must be exact.

    A profile naming a backend is what makes the declared preprocessing the effective one, so the
    value is passed through unchanged rather than mapped.
    """
    detector = _configured_detector(_spec(preprocessing_backend="opencv"))

    assert detector.properties["pre-process-backend"] == "opencv"


def test_a_profile_without_a_model_proc_leaves_the_property_unset() -> None:
    """Naming one would suppress the network's own post-processing metadata.

    The failure that follows is no detections or confidently wrong ones rather than an error, which is
    why this is asserted as an absence rather than inferred from a pipeline completing.
    """
    detector = _configured_detector(_spec(model_proc_path=None))

    assert "model-proc" not in detector.properties


def test_a_profile_with_a_model_proc_names_it() -> None:
    """The other side of the same pair, so the absence above cannot be a constant."""
    detector = _configured_detector(_spec(model_proc_path=Path("/models/detector.json")))

    assert detector.properties["model-proc"] == "/models/detector.json"
