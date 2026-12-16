# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Quality measures (the A/B gates) against v1's gold data (``data/*.yaml``): answer rules, the think rule,
caption checklist, WER (jiwer), index coverage and search probes. Pure functions; ``quality_metrics`` turns
the run's records into ``Metric`` values."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import jiwer
import yaml

from maif_bench.records import Metric, Record, worst
from maif_tests.expect import check_keywords

DATA_DIR = Path(__file__).with_name("data")
GROUNDTRUTH = DATA_DIR / "groundtruth.yaml"
PROBES = DATA_DIR / "search_probes.yaml"
CHECKLIST = DATA_DIR / "caption-checklist.yaml"
TOP_K = 5
BIN_S = 5.0

_CLOSED = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_OPEN = re.compile(r"<think>", re.IGNORECASE)
_CLOSE = re.compile(r"</think>", re.IGNORECASE)


def strip_think(text: str) -> tuple[str, bool]:
    """(the text left after the closed <think> blocks, a lone tag and whitespace go; True when an unclosed
    <think> leaks). A stray ``</think>`` closes everything before it. Empty means a FAILED turn."""
    rest = _CLOSED.sub("", text)
    if _CLOSE.search(rest):
        rest = _CLOSE.split(rest)[-1]
    leak = bool(_OPEN.search(rest))
    return _OPEN.sub("", rest).strip(), leak


def turn_failure(answer: Mapping[str, Any] | None) -> str | None:
    """Why a scored turn FAILED, or None: no answer, or nothing after the think rule. ``answer`` has a ``text``."""
    if answer is None:
        return "no answer was recorded"
    return None if strip_think(answer["text"])[0] else "the answer is empty after removing closed <think> blocks"


# [h:]m:ss[.f]   (3 parts = h:mm:ss, 2 parts = m:ss)
_CLOCK = r"(?:(\d{1,2}):)?(\d{1,3}):(\d{2})(?:\.(\d+))?"
# Not a cited time: a clock glued to a word ("sha256:39ad.." would read as 256:39), "<n>s" in a name ("tos-90s"),
# or the clip's length ("90 seconds long").
_CLOCK_RE = re.compile(rf"(?<![\w:.]){_CLOCK}(?![\d:])")
_RANGE_RE = re.compile(rf"(?<![\w:.]){_CLOCK}\s*(?:-|–|—|to)\s*{_CLOCK}(?![\d:])")
_SEC_RE = re.compile(r"(?<![\w:.-])(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b(?!\s+long)", re.IGNORECASE)


@dataclass(frozen=True)
class Cited:
    """A time an answer cites, in clip seconds (a range keeps both ends)."""

    start: float
    end: float
    raw: str


def _clock(hours: str | None, minutes: str, seconds: str, fraction: str | None) -> float:
    whole = (int(hours) * 3600 if hours else 0) + int(minutes) * 60 + int(seconds)
    return whole + (float("0." + fraction) if fraction else 0.0)


def _mask(text: str, match: re.Match[str]) -> str:
    return text[: match.start()] + " " * (match.end() - match.start()) + text[match.end() :]


def parse_timecodes(text: str) -> list[Cited]:
    """Every cited time: ranges first (then masked), clock times, then the "<n> s" forms."""
    out: list[Cited] = []
    masked = text
    for match in _RANGE_RE.finditer(text):
        first, second = _clock(*match.groups()[0:4]), _clock(*match.groups()[4:8])
        out.append(Cited(min(first, second), max(first, second), match.group(0)))
        masked = _mask(masked, match)
    for match in _CLOCK_RE.finditer(masked):
        value = _clock(*match.groups())
        out.append(Cited(value, value, match.group(0)))
        masked = _mask(masked, match)
    out += [Cited(float(m.group(1)), float(m.group(1)), m.group(0)) for m in _SEC_RE.finditer(masked)]
    return sorted(out, key=lambda c: c.start)


def _touches(item: Cited, low: float, high: float) -> bool:
    return item.end >= low and item.start <= high


def _time_checks(items: Sequence[Cited], rules: Mapping[str, Any]) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    if "cited_in" in rules:
        low, high, count = rules["cited_in"]
        checks["cited_in"] = sum(_touches(i, low, high) for i in items) >= count
    if "distinct_min" in rules:
        checks["distinct_min"] = len({round(i.start) for i in items}) >= rules["distinct_min"]
    if "frac_inside" in rules:
        low, high, frac = rules["frac_inside"]
        checks["frac_inside"] = bool(items) and sum(_touches(i, low, high) for i in items) / len(items) >= frac
    if "none_outside" in rules:
        low, high = rules["none_outside"]
        checks["none_outside"] = all(i.start >= low and i.end <= high for i in items)
    if "quarters" in rules:
        edges = rules["quarters"]["edges"]
        last = len(edges) - 2
        quarters = {
            k
            for k in range(len(edges) - 1)
            for i in items
            if edges[k] <= i.start < edges[k + 1] or (k == last and i.start == edges[-1])
        }
        checks["quarters"] = len(quarters) >= rules["quarters"]["min_covered"]
    return checks


def check_answer(text: str, rules: Mapping[str, Any]) -> tuple[str, dict[str, bool]]:
    """(``pass`` | ``partial`` | ``fail``, the checks) of one answer, after the think rule. Keyword groups match
    as case-insensitive substrings; pass = every check, partial = at least half; an empty answer fails."""
    body = strip_think(text)[0]
    low = body.lower()
    groups = rules.get("groups", [])
    hits = [any(w.lower() in low for w in g.get("any", [])) for g in groups]
    checks = {"groups": sum(hits) >= rules.get("min_groups", len(groups))}
    if rules.get("times"):
        checks |= _time_checks(parse_timecodes(body), rules["times"])
    passed = sum(checks.values())
    if body and passed == len(checks):
        return "pass", checks
    return ("partial" if body and passed * 2 >= len(checks) else "fail"), checks


@dataclass(frozen=True)
class Item:
    """One thing a checklist frame shows: covered when every keyword group has a keyword in the caption."""

    item: str
    essential: bool
    groups: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class Gold:
    """The gold files, parsed."""

    rules: Mapping[str, Mapping[str, Any]]  # question id -> answer rules
    duration_s: float
    # probe id -> (gold intervals, critical, query)
    probes: Mapping[str, tuple[tuple[tuple[float, float], ...], bool, str]]
    checklist: Mapping[str, tuple[Item, ...]]  # frame id -> items
    frame_t_s: Mapping[str, float]  # frame id -> the checklist's t_s (seconds into the clip)


def load_yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@cache
def load_gold() -> Gold:
    truth, probes, checklist = (load_yaml(p) for p in (GROUNDTRUTH, PROBES, CHECKLIST))
    return Gold(
        rules=truth["questions"],
        duration_s=float(truth["video_duration_s"]),
        probes={
            str(p["id"]): (tuple((float(a), float(b)) for a, b in p["gold"]), bool(p.get("critical")), str(p["query"]))
            for p in probes["probes"]
        },
        checklist={
            f["id"]: tuple(Item(i["item"], i["weight"] == "E", tuple(map(tuple, i["groups"]))) for i in f["items"])
            for f in checklist["frames"]
        },
        frame_t_s={f["id"]: float(f["t_s"]) for f in checklist["frames"]},
    )


def caption_accuracy(captions: Mapping[str, str], checklist: Mapping[str, tuple[Item, ...]]) -> float:
    """Fraction of the essential items of the captioned frames that the captions cover, 0-1 (nan when no
    captioned frame has an essential item)."""
    flags = [
        check_keywords(captions[f], i.groups)
        for f, items in checklist.items()
        if f in captions
        for i in items
        if i.essential
    ]
    return sum(flags) / len(flags) if flags else math.nan


_BRACKETS = re.compile(r"\[[^\]]*\]|\([^)]*\)|<[^>]*>|[♪♫]+")
_NOT_WORD = re.compile(r"[^a-z0-9' ]+")


def normalize_text(text: str) -> str:
    """Lower case; sound cues, music marks and punctuation dropped; apostrophes kept inside words (v1)."""
    text = _BRACKETS.sub(" ", text.lower().replace("’", "'").replace("‘", "'"))
    return " ".join(w for w in (word.strip("'") for word in _NOT_WORD.sub(" ", text).split()) if w)


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate, 0-1 (jiwer, after the v1 normalisation); an empty hypothesis is all deletions."""
    ref = normalize_text(reference)
    if not ref:
        raise ValueError("the reference has no words")
    hyp = normalize_text(hypothesis)
    return float(jiwer.wer(ref, hyp)) if hyp else 1.0


@dataclass(frozen=True)
class Cue:
    start_s: float
    end_s: float
    text: str


_SRT_TIME = r"(\d+):(\d{2}):(\d{2})[,.](\d{1,3})"
_SRT_ARROW = re.compile(rf"{_SRT_TIME}\s*-->\s*{_SRT_TIME}")


def _srt_s(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def parse_srt(text: str) -> tuple[Cue, ...]:
    """SubRip cues, in the clip's seconds."""
    out = []
    for chunk in re.split(r"\n\s*\n", text.replace("\r\n", "\n").lstrip("﻿").strip()):
        lines = chunk.split("\n")
        for pos, line in enumerate(lines):
            if match := _SRT_ARROW.search(line):
                times = match.groups()
                out.append(Cue(_srt_s(*times[:4]), _srt_s(*times[4:]), "\n".join(lines[pos + 1 :]).strip()))
                break
    return tuple(out)


def _union(intervals: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for low, high in sorted((lo, hi) for lo, hi in intervals if hi > lo):
        if merged and low <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    return merged


def visual_coverage(times: Iterable[float], duration_s: float) -> float:
    """Fraction of the 5 s bins of the clip holding at least one visual moment, 0-1."""
    bins = math.ceil(duration_s / BIN_S)
    return len({min(int(t // BIN_S), bins - 1) for t in times if 0 <= t <= duration_s}) / bins


def speech_coverage(reference: Iterable[tuple[float, float]], moments: Iterable[tuple[float, float]]) -> float:
    """Fraction of the subtitle seconds overlapped by speech moments, 0-1."""
    speech, spans = _union(reference), _union(moments)
    total = sum(b - a for a, b in speech)
    hit = sum(max(0.0, min(b, mb) - max(a, ma)) for a, b in speech for ma, mb in spans)
    return hit / total if total > 0 else math.nan


def probe_hit(results: Sequence[tuple[float, float]], gold: Sequence[tuple[float, float]], k: int = TOP_K) -> bool:
    """Whether any of the top ``k`` results overlaps any gold interval (the whole probe counts once)."""
    return any(hi >= g_lo and lo <= g_hi for lo, hi in results[:k] for g_lo, g_hi in gold)


@dataclass
class _Out:
    by_seq: Mapping[int, Record]
    statuses: Mapping[int, str]
    metrics: list[Metric] = field(default_factory=list)

    def add(self, name: str, case: str, seqs: Sequence[int], value: float | None, unit: str, **kw: str) -> None:
        """One metric; its status is the worst of ``seqs``, ``why`` is kept only when there is no value."""
        if value is not None and math.isnan(value):
            value = None
        names = {self.by_seq[s].name for s in seqs if s in self.by_seq}
        status = worst(self.statuses.get(s, "valid") for s in seqs)
        why = None if value is not None else kw.get("why") or "nothing to score"
        block = names.pop() if len(seqs) == 1 and len(names) == 1 else ""
        self.metrics.append(Metric(name, case, block, kw.get("sub", ""), value, unit, status, why))


def _answers(out: _Out, records: Sequence[Record], gold: Gold) -> None:
    turns = [(r, r.data.get("answer")) for r in records if r.case == "ask"]
    if not turns:
        for name in ("answers_pass", "failed_turns", "think_leaks", "scored_turns"):
            out.add(name, "ask", (), None, "turns", why="no ask turn in this run")
        return
    seqs = [r.seq for r, _ in turns]
    failed = {r.seq for r, a in turns if r.error or turn_failure(a)}
    passed = [
        a
        for r, a in turns
        if a is not None and r.seq not in failed and a["question"] in gold.rules
        if check_answer(a["text"], gold.rules[a["question"]])[0] == "pass"
    ]
    leaks = [a for _, a in turns if a is not None and strip_think(a["text"])[1]]
    out.add("answers_pass", "ask", seqs, float(len(passed)), "answers")
    out.add("failed_turns", "ask", seqs, float(len(failed)), "turns")
    out.add("think_leaks", "ask", seqs, float(len(leaks)), "turns")
    out.add("scored_turns", "ask", seqs, float(len(turns)), "turns")


def _captions(out: _Out, records: Sequence[Record], gold: Gold) -> None:
    found = [r for r in records if r.name == "vision.checklist"]
    captions = {f: c for r in found for f, c in r.data.get("captions", {}).items() if c}
    if not captions:
        out.add("caption_accuracy", "vision", (), None, "%", why="no checklist frame was captioned")
        return
    accuracy = caption_accuracy(captions, gold.checklist)
    out.add("caption_accuracy", "vision", [r.seq for r in found], accuracy * 100, "%")


def _index(out: _Out, records: Sequence[Record], saved: Mapping[str, Any], gold: Gold, cues: Sequence[Cue]) -> None:
    moments = saved.get("curate.moments") or []
    curate = [r.seq for r in records if r.case == "curate"]
    seqs = curate[-1:]
    if not moments:
        for name, sub in (("index_coverage", "visual"), ("index_coverage", "speech"), ("wer", "")):
            out.add(name, "curate", seqs, None, "%", sub=sub, why="no moment was read from the index")
        return
    visual = [m["start_s"] for m in moments if m["modality"] == "visual"]
    speech = sorted((m for m in moments if m["modality"] == "speech"), key=lambda m: m["start_s"])
    out.add("index_coverage", "curate", seqs, visual_coverage(visual, gold.duration_s) * 100, "%", sub="visual")
    if not cues:
        out.add("index_coverage", "curate", seqs, None, "%", sub="speech", why="no reference subtitles")
        out.add("wer", "curate", seqs, None, "%", why="no reference subtitles")
        return
    reference, spans = ([(c.start_s, c.end_s) for c in cues], [(m["start_s"], m["end_s"]) for m in speech])
    out.add("index_coverage", "curate", seqs, speech_coverage(reference, spans) * 100, "%", sub="speech")
    out.add("wer", "curate", seqs, wer(" ".join(c.text for c in cues), " ".join(m["text"] for m in speech)) * 100, "%")


def _probes(out: _Out, records: Sequence[Record], gold: Gold) -> None:
    first: dict[str, tuple[int, list[tuple[float, float]]]] = {}
    for r in sorted((r for r in records if r.case == "search"), key=lambda r: r.seq):
        for p in r.data.get("probes", []):
            first.setdefault(p["probe"], (r.seq, [(h[0], h[1]) for h in p["hits"]]))
    if not first:
        for name in ("probes_hit", "critical_missed"):
            out.add(name, "search", (), None, "probes", why="no search probe was run")
        return
    seqs = sorted({s for s, _ in first.values()})
    hits = {p for p, (g, _, _) in gold.probes.items() if p in first and probe_hit(first[p][1], g)}
    out.add("probes_hit", "search", seqs, float(len(hits)), "probes")
    missed = sum(c and p not in hits for p, (_, c, _) in gold.probes.items())
    out.add("critical_missed", "search", seqs, float(missed), "probes")


def quality_metrics(
    records: Sequence[Record], saved: Mapping[str, Any], statuses: Mapping[int, str], subtitles: str | None
) -> list[Metric]:
    """The measures: answers pass, failed/scored turns, think leaks, caption accuracy, WER, index coverage, probes
    hit, critical missed. ``statuses`` maps a record's seq to its status; ``subtitles`` is the clip's SRT (WER and
    speech coverage are unavailable without it)."""
    gold = load_gold()
    out = _Out({r.seq: r for r in records}, statuses)
    _answers(out, records, gold)
    _captions(out, records, gold)
    _index(out, records, saved, gold, parse_srt(subtitles) if subtitles else ())
    _probes(out, records, gold)
    return out.metrics
