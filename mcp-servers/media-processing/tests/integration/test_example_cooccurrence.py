# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The example analysis profile against real CPU inference, in the pinned container.

**This is the gate the fast suite cannot be.** An analysis profile can be wired perfectly, pass every
unit and protocol check, and still produce nothing at all on real video, because the two ways it fails
are both silent: an inference element that refuses to load reports a pipeline that would not start, and
a label vocabulary that matches nothing reports an empty event list with `status: "ok"`. Neither is
visible without a model and a decoder.

One of those was a live defect until 2026-09-01. `AnalysisProfile.model_proc_path` was not optional and
the adapter always set the property, so a profile over a network carrying its own post-processing — the
normal case, and the only committed detection profile here — handed `gvadetect` the literal string
`"None"` as a file to open. Measured in this container: the pipeline never left its startup transition
and the tool reported `The media pipeline failed to start.` That is what these nodes exist to catch.

What is proven here and what is not, stated plainly because the difference matters:

- **Proven**: the profile builds from verified bytes, the graph loads a dynamic-shape network with no
  model-proc, the requested range is analysed at the *profile's* rate rather than the source's, the
  label filter passes the fixture's own recorded label, and both pipelines reach a clean terminal state.
- **Not proven**: that an event ever fires on real video. No committed fixture holds two distinct COCO
  classes above this detector's threshold, so the positive path is covered against synthetic frames in
  `tests/unit/test_example_cooccurrence.py` and nowhere else. A reader who needs that evidence has to
  admit media that carries it, with the provenance that requires.
"""

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

import json
from pathlib import Path

import anyio
import pytest

from examples.cooccurrence.profile import MODEL_PROFILE_ID, CooccurrenceProfile
from examples.cooccurrence.reducer import CooccurrenceRule
from media_mcp.pipelines.gst_events import GstVideoEventAnalyzer
from media_mcp.pipelines.models import profiles_directory

pytestmark = pytest.mark.integration

#: The same crossroad still frame `test_detect_objects.py` uses, and for the same reason: its manifest
#: records what the pinned detector finds in it, so nothing here is a number chosen by this file.
FIXTURE = Path(__file__).parents[1] / "media" / "h264-omz-crossroad-1f.mp4"
MODEL_CACHE = Path("/models")
#: One second of source. The fixture holds a single frame at 1 fps, which `videorate` fills forward to
#: the profile's analysis rate — so the frame count below is a statement about the profile's geometry
#: rather than about the source's.
RANGE_NS = (0, 1_000_000_000)


def _recorded_label() -> str:
    """The label the fixture's own manifest says this detector finds, checked against the profile."""
    manifest = FIXTURE.with_suffix(".json")
    expected = json.loads(manifest.read_text(encoding="utf-8"))["expected_inference"]
    assert expected["profile_id"] == MODEL_PROFILE_ID, (
        f"{manifest.name} records an expectation for {expected['profile_id']!r} rather than for the "
        f"model this example binds, {MODEL_PROFILE_ID!r} — asserting it would measure nothing"
    )
    return expected["required_label"]


def _profile(*labels: str) -> CooccurrenceProfile:
    """The example profile over `labels`, built from the mounted cache with its bytes verified."""
    return CooccurrenceProfile.from_cache(MODEL_CACHE, CooccurrenceRule.over(*labels, min_confidence=0.3))


def _analyse(profile: CooccurrenceProfile):
    observed: list[str] = []

    async def run():
        analyzer = GstVideoEventAnalyzer(lifecycle_observer=observed.append)
        # pyright reads the frozen example profile as read-only against the port's writable attributes.
        return await analyzer.analyze(FIXTURE, profile, *RANGE_NS, 120.0)  # pyright: ignore[reportArgumentType]

    return anyio.run(run), observed


def test_the_profile_binds_a_network_that_carries_its_own_post_processing() -> None:
    """A verified build whose `model_proc_path` is null, which is what the next node then loads."""
    profile = _profile(_recorded_label(), "person")

    assert profile.network_path.is_file()
    assert profile.model_proc_path is None
    # From the committed document rather than from this file, so a re-cut profile moves the assertion.
    committed = json.loads((profiles_directory() / f"{MODEL_PROFILE_ID}.json").read_text(encoding="utf-8"))
    assert profile.threshold == committed["inference"]["threshold"]
    assert committed["model_proc"] is None, (
        "the committed model now declares a model-proc, so this example no longer covers the "
        "embedded-metadata case it exists to cover"
    )


def test_the_analysis_graph_loads_and_tears_down_with_no_model_proc() -> None:
    """The startup gate. A stringified `None` model-proc fails here and passes every host suite.

    Teardown is asserted positively rather than inferred from the absence of an exception: the bus
    outcome names why the run ended, the final state proves the pipeline is not still alive, and the
    lifecycle sequence is the only available evidence that the graph's watchers were released.
    """
    analysis, observed = _analyse(_profile(_recorded_label(), "person"))

    assert analysis.bus_outcome == "eos"
    assert analysis.pipeline_final_state == "NULL"
    # A start-then-terminal pair is the shape of one full clean cycle. The operation announces reaching
    # `PLAYING` after its own bounded wait confirms it; the controller announces `NULL` only once it
    # truly reached it, after releasing every watcher and probe the graph registered. A lone `NULL`
    # would mean the graph was built and never started.
    assert observed == ["PLAYING", "NULL"], observed


def test_the_range_is_analysed_at_the_profiles_rate_not_the_sources() -> None:
    """Five frames from a one-frame, one-second source, because the profile asks for 5 fps.

    This is the assertion that catches a profile whose geometry is quietly ignored — the failure would
    otherwise look like a correct run over a source that simply had fewer frames.
    """
    analysis, _ = _analyse(_profile(_recorded_label(), "person"))

    assert len(analysis.frames) == 5
    assert [frame.source_pts_ns for frame in analysis.frames] == [index * 200_000_000 for index in range(5)]


def test_the_declared_label_is_the_only_one_that_reaches_the_reducer() -> None:
    """Both directions of the filter, on real detections rather than on a fake metadata string.

    The scene holds several cars and nothing else this detector reports above its own threshold, so the
    negative half is real rather than contrived: a profile that declares a label the scene lacks gets an
    empty observation set from a run that completed cleanly. **That is the answer a caller cannot
    distinguish from a broken profile**, which is why the terminal state above is asserted separately.
    """
    recorded = _recorded_label()

    present, _ = _analyse(_profile(recorded, "person"))
    absent, absent_observed = _analyse(_profile("toothbrush", "hair_drier"))

    assert {observation.label for observation in present.frames[0].observations} == {recorded}
    assert all(frame.observations == () for frame in absent.frames)
    # The empty result came from a healthy run, not from a graph that fell over.
    assert absent.pipeline_final_state == "NULL"
    assert absent_observed == ["PLAYING", "NULL"], absent_observed


def test_an_incomplete_pair_reports_no_events_from_a_healthy_run() -> None:
    """The legitimate empty answer, end to end: cars are seen, no person is, so nothing fires.

    Worth pinning precisely because it is the shape of the silent failure. What makes this reply
    trustworthy is not the empty list but everything around it — a clean terminal state, frames actually
    analysed, and observations actually made.
    """
    profile = _profile(_recorded_label(), "person")

    analysis, _ = _analyse(profile)
    events = profile.reduce(analysis.frames)

    assert analysis.frames and analysis.frames[0].observations
    assert events == ()
