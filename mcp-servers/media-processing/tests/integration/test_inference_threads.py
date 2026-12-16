# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The per-role inference thread setting against the pinned `gvadetect`, in the container.

The unit layer proves what the adapter *asks for*; only the element can say whether it accepts it, and
it says so late. DL Streamer checks an engine configuration key when it creates the inference instance,
during caps negotiation, so a value the element refuses is a pipeline that never starts — not an error
when the property is set (a measurement tried `CACHE_DIR`, a lower-case key, and an invented one, and all
three failed that way). So acceptance is proven by a run that reaches its terminal state cleanly, and the
negative control below is what keeps that proof honest: a refused key on the same graph must fail.

The subject is `detect_video_events`' analysis graph, on the one committed detector, because it is a
real `gvadetect` built by a real adapter and needs no published artifact first. The value read back off
the element is recorded by wrapping the adapter's own helper, so the assertion is about the property the
native element holds rather than about what the helper was called with.
"""

from dataclasses import dataclass
from pathlib import Path

import anyio
import pytest

from media_mcp.pipelines import gst_events
from media_mcp.pipelines.events import VideoEventAnalysisError
from media_mcp.pipelines.gst_events import GstVideoEventAnalyzer
from media_mcp.pipelines.gst_support import InferenceThreads
from media_mcp.pipelines.models import ModelProfileResolver, profiles_directory

pytestmark = pytest.mark.integration

FIXTURE = Path(__file__).parents[1] / "media" / "h264-omz-crossroad-1f.mp4"
MODEL_CACHE = Path("/models")
PROFILE_ID = "coco-detection-v1"
#: One second of a one-frame source, filled forward to the profile's rate: five inference frames.
RANGE_NS = (0, 1_000_000_000)
ENGINE_CONFIG = "ie-config"
#: Taken before any node patches it, so each run wraps the real helper rather than a previous wrapper.
_configure_inference_threads = gst_events.configure_inference_threads


@dataclass(frozen=True)
class _DetectorProfile:
    """The analysis-profile port over the committed detector, with no reducer: nothing reduces here."""

    network_path: Path
    model_proc_path: Path | None
    threshold: float
    labels: tuple[str, ...]
    analysis_fps: int = 5
    analysis_width: int = 1280
    analysis_height: int = 720


def _profile() -> _DetectorProfile:
    resolver = ModelProfileResolver(manifest_path=profiles_directory() / f"{PROFILE_ID}.json", cache_root=MODEL_CACHE)
    resolved = anyio.run(lambda: resolver.resolve(PROFILE_ID, profile_version=1))
    threshold = resolved.manifest.inference.threshold
    assert threshold is not None
    return _DetectorProfile(
        network_path=resolved.network_path,
        model_proc_path=resolved.model_proc_path,
        threshold=threshold,
        labels=tuple(resolved.manifest.fingerprint.labels),
    )


def _analyse(profile, threads: InferenceThreads, monkeypatch, *, helper=None):
    """Run the analysis graph once, recording the engine configuration the element ended up holding."""
    held: list[str] = []
    configure = helper or _configure_inference_threads

    def recording(element, inference_threads, role):
        configure(element, inference_threads, role)
        held.append(element.get_property(ENGINE_CONFIG))

    monkeypatch.setattr(gst_events, "configure_inference_threads", recording)
    observed: list[str] = []

    async def run():
        analyzer = GstVideoEventAnalyzer(lifecycle_observer=observed.append, inference_threads=threads)
        return await analyzer.analyze(FIXTURE, profile, *RANGE_NS, 120.0)

    try:
        return anyio.run(run), held, observed
    except VideoEventAnalysisError as error:
        return error, held, observed


def _labels(analysis) -> list[list[str]]:
    return [sorted(item.label for item in frame.observations) for frame in analysis.frames]


def test_the_pinned_detector_accepts_the_thread_count_and_detects_the_same_objects(
    monkeypatch,
) -> None:
    profile = _profile()

    configured, configured_held, configured_cycle = _analyse(
        profile, InferenceThreads({"object_detection": 2}), monkeypatch
    )
    default, default_held, default_cycle = _analyse(profile, InferenceThreads(), monkeypatch)

    assert configured_held == ["INFERENCE_NUM_THREADS=2,ENABLE_CPU_PINNING=NO"]
    # Unset adds nothing: the element keeps its own empty default rather than any value of ours.
    assert default_held == [""]
    for analysis, cycle in ((configured, configured_cycle), (default, default_cycle)):
        assert not isinstance(analysis, Exception), analysis
        assert analysis.bus_outcome == "eos"
        assert analysis.pipeline_final_state == "NULL"
        assert cycle == ["PLAYING", "NULL"], cycle
    assert not isinstance(configured, Exception)
    assert not isinstance(default, Exception)
    assert len(configured.frames) == len(default.frames) == 5
    # The thread count changes scheduling, not what is found: the same labels in every frame.
    assert _labels(configured) == _labels(default)
    assert any(_labels(configured)), "the fixture's recorded objects must be detected at all"


def test_a_refused_engine_key_fails_the_same_graph_at_startup(monkeypatch) -> None:
    """The negative control: without it, a passing run above could mean the property is ignored."""

    def refused_key(element, _threads, _role):
        element.set_property(ENGINE_CONFIG, "INFERENCE_NUM_THREADS=2,NOT_A_REAL_KEY=1")

    failure, held, cycle = _analyse(
        _profile(), InferenceThreads({"object_detection": 2}), monkeypatch, helper=refused_key
    )

    assert held == ["INFERENCE_NUM_THREADS=2,NOT_A_REAL_KEY=1"]
    assert isinstance(failure, VideoEventAnalysisError), failure
    assert failure.pipeline_final_state == "NULL"
    # Built and never started: the terminal entry alone.
    assert cycle == ["NULL"], cycle
