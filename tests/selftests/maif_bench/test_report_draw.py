# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""report.py's pure drawing: the F1 timeline and F2 answer split as SVG text, and the table writer."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from maif_bench import report

NS = "{http://www.w3.org/2000/svg}"
MARKERS = {"first searchable": 12.0, "fully searchable": 40.0}


def _call(stage: str, tool: str, start: float, end: float) -> dict:
    return {"stage": stage, "tool": tool, "start_s": start, "end_s": end}


CALLS = [
    _call("probe", "probe_video", 101.0, 103.0),
    _call("probe", "probe_audio", 102.0, 104.0),
    _call("caption", "caption_image", 105.0, 130.0),
    _call("index", "index_chunk", 131.0, 140.0),
]
TURNS = {
    "q1": {"llm queue": 0.2, "llm prefill": 1.0, "llm decode": 3.0, "search": 0.8, "rest": 0.5},
    "q2": {"llm decode": 2.0, "rest": 0.1},
}


def _root(svg: str) -> ET.Element:
    return ET.fromstring(svg)


def _bars(svg: str) -> list[ET.Element]:
    """The marks inside tooltip groups: one per call or segment (the background rect and legend have none)."""
    groups = [g for g in _root(svg).iter(f"{NS}g") if g[0].tag == f"{NS}title"]
    return [g[1] for g in groups if g[1].tag == f"{NS}rect"]


def _attr(mark: ET.Element, name: str) -> str:
    return mark.get(name) or ""


def _texts(svg: str) -> list[str]:
    return ["".join(t.itertext()) for t in _root(svg).iter(f"{NS}text")]


def test_num_gives_three_significant_digits_and_no_exponent() -> None:
    assert [report.num(v) for v in (0, 1234.5, 12.34, 1.234, 0.01234, 0.000123)] == [
        "0", "1,234", "12.3", "1.23", "0.0123", "0.000123",
    ]  # fmt: skip


def test_md_table_escapes_pipes_and_dashes_empty_cells() -> None:
    lines = report.md_table(["a", "b"], [["x|y", None], [1.5, ""]])
    assert lines.splitlines() == ["| a | b |", "|---|---|", "| x\\|y | - |", "| 1.50 | - |"]


def test_nice_ticks_are_round_and_cover_the_top() -> None:
    assert report.nice_ticks(0) == [0.0, 1.0]
    assert report.nice_ticks(10) == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    ticks = report.nice_ticks(37.2)
    assert ticks[0] == 0 and ticks[-1] >= 37.2 and len(ticks) <= 8


def test_fit_truncates_with_an_ellipsis_only_when_needed() -> None:
    assert report.fit("short", 200) == "short"
    cut = report.fit("a very long label indeed", 60)
    assert cut.endswith("…") and report.text_px(cut) <= 60 + report.CHAR_PX


def test_lanes_stack_overlapping_spans_and_reuse_free_lanes() -> None:
    assert report._lanes([(0, 5), (1, 6), (5.5, 7)], 10.0) == [0, 1, 0]
    full = report._lanes([(0, 100)] * 9, 10.0)
    assert max(full) == 5


def test_component_of_tools() -> None:
    assert report._component_of("probe_video") == "mp"
    assert report._component_of("media_processing-probe_video") == "mp"
    assert report._component_of("search") == "vcs"
    assert report._component_of("something_else") == "other"
    assert report.swatch_of("nope") == report.swatch_of("other")


def test_timeline_has_one_rect_per_call_and_a_label_per_marker() -> None:
    svg = report.timeline_svg(CALLS, 100.0, MARKERS)
    _root(svg)
    assert len(_bars(svg)) == len(CALLS)
    texts = _texts(svg)
    for label, value in MARKERS.items():
        assert any(t.startswith(label) and report.num(value) in t for t in texts)
    assert {"probe", "caption", "index"} <= set(texts)
    assert "prefers-color-scheme: dark" in svg


def test_timeline_places_calls_by_time_since_t0() -> None:
    bars = _bars(report.timeline_svg(CALLS, 100.0, {}))
    xs = [float(_attr(b, "x")) for b in bars]
    assert xs[0] < xs[2] < xs[3]  # calls 0, 2 and 3 start at 1, 5 and 31 s


def test_timeline_is_deterministic() -> None:
    assert report.timeline_svg(CALLS, 100.0, MARKERS) == report.timeline_svg(list(CALLS), 100.0, dict(MARKERS))


def test_timeline_with_no_calls_is_still_valid_svg() -> None:
    svg = report.timeline_svg([], 0.0, {})
    assert _bars(svg) == []
    svg = report.timeline_svg([], 0.0, MARKERS)
    assert any(t.startswith("first searchable") for t in _texts(svg))


def test_timeline_survives_a_zero_length_call() -> None:
    svg = report.timeline_svg([_call("probe", "probe_video", 5.0, 5.0)], 5.0, {})
    bars = _bars(svg)
    assert len(bars) == 1 and float(_attr(bars[0], "width")) >= 1.0


def test_split_has_one_segment_per_part_and_a_total_per_question() -> None:
    svg = report.answer_split_svg(TURNS)
    assert len(_bars(svg)) == sum(len(p) for p in TURNS.values())
    texts = _texts(svg)
    assert "q1" in texts and "q2" in texts
    assert any(t.endswith(f"{report.num(sum(TURNS['q1'].values()))} s") and "E2E" in t for t in texts)
    assert {"llm decode", "search", "rest"} <= set(texts)  # the legend names every part


def test_split_gives_a_part_the_same_colour_in_every_bar() -> None:
    svg = report.answer_split_svg(TURNS)
    fills: dict[str, set[str]] = {}
    for g in _root(svg).iter(f"{NS}g"):
        if g[0].tag == f"{NS}title" and len(g) > 1:
            for part in ("llm decode", "rest"):
                if f": {part} " in (g[0].text or ""):
                    fills.setdefault(part, set()).add(_attr(g[1], "fill"))
    assert all(len(v) == 1 for v in fills.values()) and len(fills) == 2


def test_split_is_deterministic() -> None:
    assert report.answer_split_svg(TURNS) == report.answer_split_svg({q: dict(p) for q, p in TURNS.items()})


def test_split_with_a_single_question() -> None:
    svg = report.answer_split_svg({"q1": {"llm decode": 2.0}})
    assert len(_bars(svg)) == 1
    _root(svg)


def test_split_with_no_question_or_only_zero_seconds_is_valid_svg() -> None:
    assert _bars(report.answer_split_svg({})) == []
    assert len(_bars(report.answer_split_svg({"q1": {"rest": 0.0}}))) == 0


@pytest.mark.parametrize("name", ["a<b&c", 'q"1'])
def test_labels_are_escaped(name: str) -> None:
    assert name in _texts(report.answer_split_svg({name: {"rest": 1.0}}))


def test_failed_calls_are_faded_and_the_figure_says_so() -> None:
    calls = [_call("probe", "probe_video", 1.0, 3.0), {**_call("probe", "probe_audio", 1.0, 3.0), "ok": False}]
    svg = report.timeline_svg(calls, 0.0, {})
    ok, failed = (float(_attr(b, "opacity")) for b in _bars(svg))
    assert failed < ok == 1.0
    assert "faded: failed" in _texts(svg)
    assert "faded: failed" not in _texts(report.timeline_svg(CALLS, 100.0, {}))
