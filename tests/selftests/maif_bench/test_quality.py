# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""quality.py: the think rule, the answer rules, the caption checklist, WER, coverage and probes, on v1's gold
data and small hand-built records."""

from __future__ import annotations

import math
from typing import Any

import pytest

from maif_bench import quality
from maif_bench.records import FORMAT_VERSION, Metric, Record
from maif_tests.expect import check_keywords

SRT = """1
00:00:01,000 --> 00:00:03,000
This is pretty freaky.

2
00:01:16,000 --> 00:01:18,000
It's not my fault, you know.
"""


@pytest.mark.parametrize(
    ("text", "left", "leak"),
    [
        ("<think>plan</think>The answer.", "The answer.", False),
        ("<THINK>a</THINK> one <think>b</think> two", "one  two", False),
        ("<think>the user asks</think>  ", "", False),
        ("<think>", "", True),
        ("<think>I should search first. It is at 1:17.", "I should search first. It is at 1:17.", True),
        ("reasoning in the template</think>\nAt 1:17.", "At 1:17.", False),
        ("plain", "plain", False),
    ],
)
def test_the_think_rule_removes_closed_blocks_and_flags_unclosed_ones(text: str, left: str, leak: bool) -> None:
    assert quality.strip_think(text) == (left, leak)


def _answer(text: str, question: str = "T2.1") -> dict[str, Any]:
    return {"question": question, "text": text, "sent_s": 0.0, "last_byte_s": 1.0}


def test_a_turn_fails_when_empty_but_not_for_a_leak() -> None:
    assert quality.turn_failure(None) == "no answer was recorded"
    assert "empty" in (quality.turn_failure(_answer("<think>x</think> ")) or "")
    assert quality.turn_failure(_answer("<think>never closed, but text")) is None


def test_timecodes_parse_ranges_clocks_and_seconds() -> None:
    cited = quality.parse_timecodes("from 0:30 to 1:00, then 1:17.5 and 42 s; 1:02:03")
    assert [(c.start, c.end) for c in cited] == [(30.0, 60.0), (42.0, 42.0), (77.5, 77.5), (3723.0, 3723.0)]


def test_timecodes_skip_ids_file_names_and_the_clip_length() -> None:
    """Words the agent quotes are not cited times: a content id, the file name, how long the clip is."""
    text = (
        'I found "tos-90s.mp4", content_id "sha256:39ad3f33fd6e"; the video is about 90 seconds long. '
        "At 00:00:06.000-00:00:10.042 the title appears, and 12 s later a city."
    )
    assert [(c.start, c.end) for c in quality.parse_timecodes(text)] == [(6.0, 10.042), (12.0, 12.0)]


def _passes(question: str, text: str) -> bool:
    return quality.check_answer(text, quality.load_gold().rules[question])[0] == "pass"


def test_the_answer_rules_grade_v1_questions() -> None:
    rules = quality.load_gold().rules
    assert _passes("T2.1", 'At 1:17 someone says "It\'s not my fault, you know".')
    assert not _passes("T2.1", "At 0:10 someone says it's not my fault.")  # outside 71.9-83.4
    assert quality.check_answer("At 0:10 someone says it's not my fault.", rules["T2.1"])[0] == "partial"
    assert quality.check_answer("", rules["T2.1"])[0] == "fail"
    assert _passes("T2.2", "The title Tears of Steel appears at 0:05, after a scientist and a brain.")


def test_the_gold_has_each_probe_query_and_each_frame_time() -> None:
    gold = quality.load_gold()
    assert len(gold.probes) == 12 and all(query for _, _, query in gold.probes.values())
    assert set(gold.frame_t_s) == set(gold.checklist) and all(t >= 0 for t in gold.frame_t_s.values())


def test_the_caption_checklist_counts_essential_items_at_word_starts() -> None:
    checklist = quality.load_gold().checklist
    f02 = {"f02": "The words TEARS OF STEEL in silver letters on a black background."}
    assert quality.caption_accuracy(f02, checklist) == 1.0
    assert quality.caption_accuracy({"f02": "A dark screen."}, checklist) == 0.5
    assert not check_keywords("a woman", (("man",),))
    assert check_keywords("two ropes", (("rope",),))
    assert math.isnan(quality.caption_accuracy({}, checklist))


def test_wer_follows_the_v1_normalisation() -> None:
    assert quality.wer("It's not my fault, you know.", "its not my fault you know") == pytest.approx(1 / 6)
    assert quality.wer("[music] Hello, World!", "hello world") == 0.0
    assert quality.wer("one two", "") == 1.0
    with pytest.raises(ValueError):
        quality.wer("♪ ♪", "x")


def test_srt_coverage_and_probes() -> None:
    cues = quality.parse_srt(SRT)
    assert cues[1] == quality.Cue(76.0, 78.0, "It's not my fault, you know.")
    assert quality.speech_coverage([(1, 3), (76, 78)], [(0.8, 2.0), (76.5, 80)]) == pytest.approx(2.5 / 4)
    assert quality.visual_coverage([0.0, 4.9, 12.0, 90.1], 90.125) == pytest.approx(3 / 19)
    assert quality.probe_hit([(50, 60), (4.0, 5.0)], [(4.4, 10.0)])
    assert not quality.probe_hit([(0, 1)] * 5 + [(5, 6)], [(4.4, 10.0)])  # the 6th result does not count


def _record(seq: int, name: str, case: str, data: dict[str, Any], error: str | None = None) -> Record:
    return Record(
        FORMAT_VERSION, seq, name, case, 0.0, 0.0, 1.0, (0.0, 0.0), (0.0, 0.0), {}, {}, [], 1.0, "x", "", data, error
    )


def _ask(seq: int, answer: dict[str, Any] | None, error: str | None = None) -> Record:
    return _record(seq, f"ask.{seq}", "ask", {"answer": answer} if answer else {}, error)


MOMENTS = [
    {"content_id": "c1", "modality": "visual", "start_s": 1.0, "end_s": 2.0, "text": "a man"},
    {"content_id": "c1", "modality": "visual", "start_s": 46.0, "end_s": 47.0, "text": "a ship"},
    {"content_id": "c1", "modality": "speech", "start_s": 0.8, "end_s": 3.0, "text": "this is pretty freaky"},
    {"content_id": "c1", "modality": "speech", "start_s": 76.0, "end_s": 78.0, "text": "it's not my fault"},
]


def _by_name(metrics: list[Metric]) -> dict[tuple[str, str], Metric]:
    return {(m.name, m.subject): m for m in metrics}


def test_quality_metrics_over_hand_built_records() -> None:
    good = _answer('At 1:17 someone says "It\'s not my fault, you know".')
    records = [
        _ask(1, good),
        _ask(2, _answer("<think>unclosed but text", question="T9")),
        _record(3, "vision.checklist", "vision", {"captions": {"f02": "TEARS OF STEEL on black", "f01": ""}}),
        _record(4, "curate.index", "curate", {}),
        _record(5, "search.probes", "search", {"probes": [{"probe": "P02", "hits": [[5.0, 6.0]], "error": None}]}),
        _record(6, "search.again", "search", {"probes": [{"probe": "P10", "hits": [[0.0, 1.0]], "error": None}]}),
    ]
    got = _by_name(quality.quality_metrics(records, {"curate.moments": MOMENTS}, {}, SRT))
    assert got["scored_turns", ""].value == 2
    assert got["answers_pass", ""].value == 1 and got["answers_pass", ""].case == "ask"
    assert got["failed_turns", ""].value == 0
    assert got["think_leaks", ""].value == 1
    assert got["caption_accuracy", ""].value == 100.0 and got["caption_accuracy", ""].block == "vision.checklist"
    assert got["index_coverage", "visual"].value == pytest.approx(200 / 19)
    assert got["index_coverage", "speech"].value == pytest.approx(100.0)
    assert got["wer", ""].value == pytest.approx(100 * 2 / 10)  # "you know" deleted
    assert got["probes_hit", ""].value == 1 and got["probes_hit", ""].case == "search"
    assert got["critical_missed", ""].value == 3  # P04, P10, P11
    assert all(m.status == "valid" and m.why is None for m in got.values())


def test_a_failed_turn_counts_and_statuses_reach_the_metric() -> None:
    records = [_ask(1, _answer("fine")), _ask(2, _answer("also fine"), error="timeout"), _ask(3, None)]
    got = _by_name(quality.quality_metrics(records, {}, {2: "failed", 1: "unverified"}, None))
    assert got["failed_turns", ""].value == 2  # the error and the missing answer
    assert got["failed_turns", ""].status == "failed"
    assert got["scored_turns", ""].block == ""
    assert got["wer", ""].value is None and got["wer", ""].why == "no moment was read from the index"
    single = _by_name(quality.quality_metrics(records[:1], {}, {1: "unverified"}, None))
    assert single["scored_turns", ""].block == "ask.1" and single["scored_turns", ""].status == "unverified"


def test_no_subtitles_and_no_records_are_unavailable_with_reasons() -> None:
    got = _by_name(quality.quality_metrics([], {"curate.moments": MOMENTS}, {}, None))
    assert got["wer", ""].why == "no reference subtitles" and got["wer", ""].value is None
    assert got["index_coverage", "visual"].value is not None
    empty = quality.quality_metrics([], {}, {}, SRT)
    assert {m.name for m in empty} >= {"answers_pass", "caption_accuracy", "wer", "index_coverage", "probes_hit"}
    assert all(m.value is None and m.why for m in empty)
