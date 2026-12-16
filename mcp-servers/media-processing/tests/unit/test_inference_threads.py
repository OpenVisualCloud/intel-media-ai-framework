# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What a per-role inference thread count asks of a DL Streamer inference element.

The setting is validated at the configuration boundary (`test_configuration.py`); this file pins the
other half: the one `ie-config` spelling it becomes, that an unset role adds nothing at all, and that
both adapters building `gvadetect` today apply it to the role their element runs. `configure` only sets
properties, so a recording double proves what the adapter *asks for* on a bare host. Whether the pinned
element accepts that value is a claim only the container can make, in
`tests/integration/test_inference_threads.py`.

The spelling is measured rather than chosen (in the pinned image): `INFERENCE_NUM_THREADS` is the
one thread key the element passes to OpenVINO, and it is harmful without `ENABLE_CPU_PINNING=NO` once
several instances share a process, so the two travel together and pinning is not a separate knob.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from media_mcp.composition import detection_dependencies, installed_profiles
from media_mcp.configuration import ServerConfiguration
from media_mcp.pipelines.detections import DetectorSpec
from media_mcp.pipelines.events import AnalysisProfile
from media_mcp.pipelines.gst_detections import GstImageDetector, _DetectImages
from media_mcp.pipelines.gst_events import GstVideoEventAnalyzer, _EventFrameAnalysis
from media_mcp.pipelines.gst_support import (
    INFERENCE_ROLES,
    InferenceThreads,
    configure_inference_threads,
    inference_engine_config,
)
from media_mcp.pipelines.models import ModelProfile, profiles_directory

_ENGINE_CONFIG = "ie-config"


class _RecordingElement:
    """Records the properties set on it, so a property never set is distinguishable from any value."""

    def __init__(self) -> None:
        self.properties: dict[str, object] = {}

    def set_property(self, name, value):
        self.properties[name] = value


_FAKE_GST = SimpleNamespace(Caps=SimpleNamespace(from_string=lambda text: text), Format=SimpleNamespace(TIME="time"))


def _configured_image_detector(threads: InferenceThreads) -> _RecordingElement:
    elements = {name: _RecordingElement() for name in ("source", "caps", "detect", "metadata", "sink")}
    _DetectImages(
        (Path("/images/frame-1.jpg"),),
        DetectorSpec(
            network_path=Path("/models/detector.xml"),
            model_proc_path=None,
            device="CPU",
            threshold=0.5,
            color_order="BGR",
            preprocessing_backend="auto",
        ),
        video_frame=lambda _buffer: None,
        inference_threads=threads,
    ).configure(_FAKE_GST, elements)
    return elements["detect"]


def _configured_event_detector(threads: InferenceThreads) -> _RecordingElement:
    elements = {name: _RecordingElement() for name in ("source", "caps", "sink", "rate_caps", "detect", "metadata")}
    _EventFrameAnalysis(
        source_path=Path("/tmp/source.mp4"),
        profile=cast(
            AnalysisProfile,
            SimpleNamespace(
                analysis_fps=15,
                analysis_width=1280,
                analysis_height=720,
                threshold=0.5,
                labels=("ball",),
                network_path="/models/detector.xml",
                model_proc_path=None,
            ),
        ),
        requested_range_ns=(0, 1_000_000_000),
        video_frame=lambda _buffer: None,
        inference_threads=threads,
    ).configure(_FAKE_GST, elements)
    return elements["detect"]


def test_a_thread_count_becomes_one_engine_config_with_pinning_off() -> None:
    assert inference_engine_config(32) == "INFERENCE_NUM_THREADS=32,ENABLE_CPU_PINNING=NO"


def test_an_unset_count_is_no_engine_config_at_all() -> None:
    assert inference_engine_config(None) is None


def test_a_precision_hint_alone_is_the_one_key_it_names() -> None:
    assert inference_engine_config(None, precision="f32") == "INFERENCE_PRECISION_HINT=f32"


def test_a_precision_hint_follows_the_thread_keys_in_one_engine_config() -> None:
    """The exact string measured in the pinned image: it read 600/600 the same as f32 alone."""
    assert inference_engine_config(8, precision="f32") == (
        "INFERENCE_NUM_THREADS=8,ENABLE_CPU_PINNING=NO,INFERENCE_PRECISION_HINT=f32"
    )


def test_a_profile_precision_reaches_an_element_whose_role_has_no_thread_count() -> None:
    element = _RecordingElement()

    configure_inference_threads(element, InferenceThreads(), "text_recognition", precision="f32")

    assert element.properties == {_ENGINE_CONFIG: "INFERENCE_PRECISION_HINT=f32"}


def test_a_profile_precision_joins_its_roles_thread_count() -> None:
    element = _RecordingElement()

    configure_inference_threads(
        element, InferenceThreads({"text_recognition": 8}), "text_recognition", precision="bf16"
    )

    assert element.properties == {
        _ENGINE_CONFIG: "INFERENCE_NUM_THREADS=8,ENABLE_CPU_PINNING=NO,INFERENCE_PRECISION_HINT=bf16"
    }


def test_the_roles_are_the_image_model_roles() -> None:
    assert set(INFERENCE_ROLES) == {
        "object_detection",
        "text_detection",
        "text_recognition",
        "pose_estimation",
        "person_reidentification",
    }


def test_a_configured_role_sets_the_engine_config_on_its_element() -> None:
    element = _RecordingElement()

    configure_inference_threads(element, InferenceThreads({"pose_estimation": 32}), "pose_estimation")

    assert element.properties == {_ENGINE_CONFIG: "INFERENCE_NUM_THREADS=32,ENABLE_CPU_PINNING=NO"}


def test_an_unconfigured_role_leaves_its_element_untouched() -> None:
    """Another role's count is not this element's, and an empty setting touches nothing."""
    for threads in (InferenceThreads(), InferenceThreads({"pose_estimation": 32})):
        element = _RecordingElement()

        configure_inference_threads(element, threads, "person_reidentification")

        assert not element.properties


@pytest.mark.parametrize(
    "counts",
    [
        {"ball_detection": 16},
        {"speech_recognition": 8},
        {"pose_estimation": 0},
        {"pose_estimation": -1},
        {"pose_estimation": True},
        {"pose_estimation": 1.5},
        {"pose_estimation": "32"},
    ],
)
def test_a_value_built_in_code_is_held_to_the_same_rules(counts) -> None:
    """The new pipelines build this value directly in tests, and must not bypass the boundary's rules."""
    with pytest.raises(ValueError):
        InferenceThreads(counts)


def test_the_value_cannot_be_changed_after_validation() -> None:
    source = {"pose_estimation": 32}
    threads = InferenceThreads(source)
    source["pose_estimation"] = 0

    assert threads.for_role("pose_estimation") == 32
    with pytest.raises(TypeError):
        threads.counts["pose_estimation"] = 0  # type: ignore[index]


@pytest.mark.parametrize(
    ("configure", "role"),
    [
        (_configured_image_detector, "object_detection"),
        (_configured_event_detector, "object_detection"),
    ],
)
def test_both_gvadetect_adapters_apply_the_object_detection_count(configure, role) -> None:
    """`detect_objects` and `detect_video_events` both run an object detector in `gvadetect`."""
    configured = configure(InferenceThreads({role: 16}))
    other_role_only = configure(InferenceThreads({"pose_estimation": 32}))
    unset = configure(InferenceThreads())

    assert configured.properties[_ENGINE_CONFIG] == ("INFERENCE_NUM_THREADS=16,ENABLE_CPU_PINNING=NO")
    assert _ENGINE_CONFIG not in other_role_only.properties
    # Today's element exactly: the same properties, and no engine configuration among them.
    assert _ENGINE_CONFIG not in unset.properties
    assert set(configured.properties) - set(unset.properties) == {_ENGINE_CONFIG}


def _install_detection_profile(cache_root: Path) -> None:
    """Every file of the committed detector at its recorded size, sparse: discovery reads sizes only."""
    document = profiles_directory() / "coco-detection-v1.json"
    profile = ModelProfile.model_validate_json(document.read_text(encoding="utf-8"))
    for file_spec in profile.files:
        path = cache_root / file_spec.path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            handle.truncate(file_spec.size_bytes)


def test_the_configured_counts_reach_the_detect_objects_adapter(tmp_path: Path) -> None:
    """The wiring half: a count validated at startup is the one the served adapter builds with."""
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    _install_detection_profile(cache_root)
    configuration = ServerConfiguration.from_environment(
        {
            "MEDIA_MCP_WORKSPACE_ROOT": str(workspace_root),
            "MEDIA_MCP_MODEL_CACHE_ROOT": str(cache_root),
            "MEDIA_MCP_INFERENCE_THREADS": "object_detection:16",
        }
    )

    detection = detection_dependencies(
        installed_profiles(configuration.model_cache_root), configuration.inference_threads
    )

    assert detection is not None
    assert isinstance(detection.detector, GstImageDetector)
    assert _threads_of(detection.detector).for_role("object_detection") == 16
    # And the default wiring is the empty value, so an unconfigured server builds today's element.
    default = detection_dependencies(installed_profiles(configuration.model_cache_root))
    assert default is not None
    assert isinstance(default.detector, GstImageDetector)
    assert _threads_of(default.detector) == InferenceThreads()


def _threads_of(detector: GstImageDetector) -> InferenceThreads:
    return detector.inference_threads


def test_the_event_analyzer_carries_the_counts_it_was_given() -> None:
    """`detect_video_events`' analyzer is built by whoever installs an analysis profile."""
    threads = InferenceThreads({"object_detection": 16})

    assert GstVideoEventAnalyzer(inference_threads=threads).inference_threads is threads
    assert GstVideoEventAnalyzer().inference_threads == InferenceThreads()
