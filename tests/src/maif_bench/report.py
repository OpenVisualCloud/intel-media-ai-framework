# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""report.md of a run folder and the comparison of two, from the folders only (#14 report.py).

The drawing part is pure (values in, SVG text out): F1 draws the curation calls in lanes per stage; F2 draws one
segmented bar per question. Every palette colour is a CSS variable with its light value as fallback, so the figure
follows prefers-color-scheme. ``report`` writes report.md and figures/; ``compare`` returns Markdown, no verdict.
"""

from __future__ import annotations

import html
import json
import math
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from maif_bench import formulas
from maif_bench.records import Metric, Record

WIDTH = 960
Quad = tuple[float, float, float, float]
CHAR_PX = 6.6  # a generous average advance of the 12 px sans, for fit tests
BAR_PX, GAP_PX, RADIUS_PX, MAX_LANES = 24, 2, 4, 6
SURFACE = ("#fcfcfb", "#1a1a19")
INK = {"t1": ("#0b0b0b", "#f0efec"), "t2": ("#52514e", "#c3c2b7"), "t3": ("#898781", "#898781")}
GRID, AXIS = ("#e1e0d9", "#2c2c2a"), ("#c3c2b7", "#383835")
WHITE = "#ffffff"


@dataclass(frozen=True)
class Swatch:
    label: str
    fill: tuple[str, str]  # light, dark
    inside: str = WHITE  # a label set inside the fill (light mode)


#: The categorical slots in fixed order (v1's validated palette).
SERIES: Mapping[str, Swatch] = {
    "mp": Swatch("media-processing", ("#2a78d6", "#3987e5")),
    "vcs": Swatch("video-curation-search", ("#eb6834", "#d95926")),
    "llm": Swatch("LLM (vLLM)", ("#1baf7a", "#199e70")),
    "agent": Swatch("Langflow (agent)", ("#eda100", "#c98500"), INK["t1"][0]),
    "cap": Swatch("captioner (VLM)", ("#e87ba4", "#d55181")),
    "emb": Swatch("embeddings", ("#008300", "#0ca30c")),
    "rr": Swatch("reranker", ("#6250d6", "#9085e9")),
    "asr": Swatch("ASR (Whisper)", ("#e34948", "#e66767")),
}
OTHER = Swatch("other", ("#898781", "#898781"), "#0b0b0a")
#: Light colour -> dark colour, for the prefers-color-scheme variables.
DARK = dict((SURFACE, *INK.values(), GRID, AXIS, *(s.fill for s in (*SERIES.values(), OTHER))))
MP_TOOLS = set(
    "list_workspace_inputs probe_video probe_audio extract_audio sample_frames clip_video chunk_video "
    "detect_video_events detect_objects run_frame_ocr track_objects transcribe_audio caption_image".split()
)
VCS_TOOLS = {"search", "retrieve_evidence", "get_index_state", "index_chunk", "delete_content", "embed_text"}


def num(value: float) -> str:
    """3 significant digits, thousands separated, never an exponent."""
    size = abs(value)
    if size >= 100:
        return f"{value:,.0f}"
    if size >= 10:
        return f"{value:.1f}"
    if size >= 1 or size == 0:
        return f"{value:.2f}" if size else "0"
    rounded = float(f"{value:.3g}")
    return f"{rounded:.{max(2, 2 - math.floor(math.log10(abs(rounded))))}f}"


def _dash(value: object) -> str:
    return "-" if value is None or value == "" else num(value) if isinstance(value, float) else str(value)


def md_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(_dash(c).replace("|", "\\|") for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _component_of(tool: str) -> str:
    """The colour key of the server a tool belongs to; ``other`` without a slot."""
    bare = tool.split("-", 1)[-1] if tool.startswith(("media_processing-", "video_curation_search-")) else tool
    return "mp" if bare in MP_TOOLS else "vcs" if bare in VCS_TOOLS else "other"


def swatch_of(key: str) -> Swatch:
    return SERIES.get(key, OTHER)


def nice_ticks(high: float, count: int = 5) -> list[float]:
    """0 .. a round top at or above ``high``, in 1/2/2.5/5 x 10^k steps."""
    if not high > 0:
        return [0.0, 1.0]
    raw = high / count
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw * (1 - 1e-9))
    return [round(i * step, 10) for i in range(math.ceil(high / step - 1e-9) + 1)]


def text_px(text: str, size: float = 12) -> float:
    return len(text) * CHAR_PX * size / 12


def fit(text: str, px: float) -> str:
    keep = int(px / CHAR_PX)
    return text if len(text) <= keep else text[: max(1, keep - 1)] + "…"


@dataclass
class Canvas:
    """One SVG figure in pixels (y down): a mark with a tooltip is ``<g><title>tip</title>mark</g>``."""

    title: str
    subtitle: str
    parts: list[str] = field(default_factory=list)
    used: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.text(16, 26, self.title, "t1", 15, font_weight="bold")
        self.text(16, 46, self.subtitle)

    def colour(self, value: str) -> str:
        if value not in DARK:
            return value
        self.used.add(value)
        return f"var(--c{value[1:]}, {value})"

    def add(self, tag: str, tip: str | None = None, inner: str = "", **attrs: object) -> None:
        shown = []
        for key, v in attrs.items():
            v = self.colour(str(v)) if key in ("fill", "stroke") else f"{v:.1f}" if isinstance(v, float) else v
            shown.append(f'{key.replace("_", "-")}="{v}"')
        attr = " ".join(shown)
        mark = f"<{tag} {attr}>{inner}</{tag}>" if inner else f"<{tag} {attr}/>"
        self.parts.append(f"<g><title>{html.escape(tip)}</title>{mark}</g>" if tip else mark)

    def text(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self, x: float, y: float, s: str, ink: str = "t2", size: float = 12, anchor: str = "start", **kw: str
    ) -> None:
        fill = INK[ink][0] if ink in INK else ink
        self.add("text", None, html.escape(s), x=x, y=y, fill=fill, font_size=size, text_anchor=anchor, **kw)

    def line(self, xy: Quad, colour: str, width: float = 1, tip: str | None = None) -> None:
        x1, y1, x2, y2 = xy
        self.add("line", tip, x1=x1, y1=y1, x2=x2, y2=y2, stroke=colour, stroke_width=width, stroke_linecap="round")

    def rect(self, box: Quad, swatch: Swatch, tip: str | None = None, *, opacity: float = 1.0) -> None:
        """A bar (1 px wide at least) with rounded corners."""
        x, y, x1, y1 = box
        w, h = max(1.0, x1 - x), y1 - y
        r = min(RADIUS_PX, w / 2, h / 2)
        self.add("rect", tip, x=x, y=y, width=w, height=h, rx=r, fill=swatch.fill[0], opacity=opacity)

    def xaxis(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self, x: float, top: float, w: float, h: float, ticks: Sequence[float], label: str
    ) -> Callable[[float], float]:
        """Hairline grid, baseline, tick labels and the axis label under the plot; returns seconds -> pixel x."""

        def at(v: float) -> float:
            return x + v * w / ticks[-1]

        for t in ticks:
            self.line((at(t), top, at(t), top + h), GRID[0])
            self.text(at(t), top + h + 18, f"{t:g}", "t3", 11, "middle")
        self.line((x, top + h, x + w, top + h), AXIS[0])
        self.text(x + w / 2, top + h + 38, label, "t3", anchor="middle")
        return at

    def legend(self, swatches: Iterable[Swatch], y: float) -> float:
        """Swatches and names from ``y``, wrapped at the figure's width; the y below the legend."""
        x = 16.0
        for swatch in dict.fromkeys(swatches):
            width = 36 + text_px(swatch.label)
            if x + width > WIDTH - 16 and x > 16:
                x, y = 16.0, y + 20
            self.rect((x, y - 9, x + 12, y + 3), swatch)
            self.text(x + 18, y + 1, swatch.label)
            x += width
        return y + 22

    def svg(self, height: float) -> str:
        """The figure ``height`` px tall; the dark values come in under prefers-color-scheme: dark."""
        back = self.colour(SURFACE[0])
        used = sorted(self.used)
        light = "".join(f"--c{c[1:]}:{c};" for c in used)
        dark = "".join(f"--c{c[1:]}:{DARK[c]};" for c in used)
        style = f"<style>svg{{{light}}}@media (prefers-color-scheme: dark){{svg{{{dark}}}}}</style>"
        size = f'width="{WIDTH}" height="{height:.0f}" viewBox="0 0 {WIDTH} {height:.0f}"'
        head = f'<svg xmlns="http://www.w3.org/2000/svg" {size} font-family="DejaVu Sans, sans-serif">{style}'
        return f'{head}<rect width="{WIDTH}" height="{height:.0f}" fill="{back}"/>{"".join(self.parts)}</svg>\n'


def _lanes(spans: Sequence[tuple[float, float]], px: float) -> list[int]:
    """The lane of each span (at most MAX_LANES: a full house reuses the lane that frees first)."""
    ends: list[float] = []
    out = []
    for a, b in spans:
        free = [i for i, e in enumerate(ends) if e + GAP_PX / px <= a]
        lane = free[0] if free else len(ends) if len(ends) < MAX_LANES else min(range(MAX_LANES), key=ends.__getitem__)
        ends += [0.0] * (lane == len(ends))
        ends[lane] = max(ends[lane], b)
        out.append(lane)
    return out


def timeline_svg(calls: list[dict], t0: float, markers: dict[str, float]) -> str:
    """F1: one bar per call, in stacked lanes per stage (lanes are concurrent calls), coloured by server."""
    calls = sorted(calls, key=lambda c: (c["start_s"], c["end_s"]))
    stages = list(dict.fromkeys(c["stage"] for c in calls))
    rows = {s: [c for c in calls if c["stage"] == s] for s in stages}
    ticks = nice_ticks(max([c["end_s"] - t0 for c in calls] + list(markers.values()) + [0.0]))
    label_w = min(220.0, max(90.0, max(map(text_px, stages), default=0.0) + 24))
    plot_x, plot_w = 16 + label_w, WIDTH - 32 - label_w
    px = plot_w / ticks[-1]
    lanes = {s: _lanes([(c["start_s"] - t0, c["end_s"] - t0) for c in r], px) for s, r in rows.items()}
    heights = {s: (max(lanes[s]) + 1) * 12 + 10 for s in stages}
    sub = "One bar per call, coloured by the server that ran it; stacked lanes are concurrent."
    canvas = Canvas("F1. Curation timeline", sub)
    y = canvas.legend((swatch_of(_component_of(c["tool"])) for c in calls), 72)
    failed = any(not c.get("ok", True) for c in calls)
    if failed:
        canvas.text(16, y + 2, "faded: failed", "t3")
    top, plot_h = y + 18 * failed + 6 + 18 * len(markers), sum(heights.values()) or 12
    x_of = canvas.xaxis(plot_x, top, plot_w, plot_h, ticks, "s since the job was submitted")
    row_y = 0.0
    for stage in stages:
        canvas.text(16, top + row_y + heights[stage] / 2 + 4, fit(stage, label_w - 12), "t1")
        for call, lane in zip(rows[stage], lanes[stage], strict=True):
            a, b = call["start_s"] - t0, call["end_s"] - t0
            tip = f"{stage}, {call['tool']}: {num(b - a)} s ({num(a)}-{num(b)} s)"
            ok = call.get("ok", True)
            tip += "" if ok else ", failed"
            y = top + row_y + 5 + lane * 12
            swatch = swatch_of(_component_of(call["tool"]))
            canvas.rect((x_of(a), y, x_of(b) - GAP_PX, y + 10), swatch, tip, opacity=0.4 + 0.6 * ok)
        row_y += heights[stage]
        canvas.line((plot_x, top + row_y, plot_x + plot_w, top + row_y), GRID[0])
    for i, (label, value) in enumerate(markers.items()):
        x, text = x_of(value), f"{label} {num(value)} s"
        up = top - 18 * (len(markers) - i)
        canvas.line((x, up + 4, x, top + plot_h), AXIS[0], 2, f"{label}: {num(value)} s")
        right = x + text_px(text) + 6 > WIDTH - 16
        canvas.text(x - 6 if right else x + 6, up + 14, text, "t1", anchor="end" if right else "start")
    return canvas.svg(top + plot_h + 48)


def answer_split_svg(turns: dict[str, dict[str, float]]) -> str:
    """F2: one horizontal segmented bar per question, parts in the given order, each labelled when it fits."""
    bars = {q: [(k, v) for k, v in parts.items() if v > 0] for q, parts in turns.items()}
    names = list(dict.fromkeys(k for parts in bars.values() for k, _ in parts))
    slots = iter(SERIES.values())
    swatches = {k: Swatch(k, next(slots, OTHER).fill) for k in names if k != "rest"}
    swatches |= {k: Swatch(k, OTHER.fill, OTHER.inside) for k in names if k == "rest"}
    totals = {q: sum(v for _, v in parts) for q, parts in bars.items()}
    biggest = max(totals.values(), default=0.0)
    label_w = min(260.0, max(80.0, max(map(text_px, bars), default=0.0) + 24))
    ticks = nice_ticks(biggest)
    plot_x, plot_w = 16 + label_w, WIDTH - 32 - label_w - text_px(f"E2E {num(biggest)} s", 11) - 16
    pitch = BAR_PX + 16
    canvas = Canvas("F2. Where the answer time goes", "Per question: the parts sum to the answer time.")
    top = canvas.legend(swatches.values(), 72) + 4
    plot_h = len(bars) * pitch + 8
    x_of = canvas.xaxis(plot_x, top, plot_w, plot_h, ticks, "s from the question sent to the answer's last byte")
    for i, (question, parts) in enumerate(bars.items()):
        y = top + i * pitch + 8
        canvas.text(16, y + BAR_PX / 2 + 4, fit(question, label_w - 12), "t1")
        done = 0.0
        for key, seconds in parts:
            x0, x1 = x_of(done), x_of(done + seconds)
            tip = f"{question}: {key} {num(seconds)} s ({seconds / totals[question]:.0%})"
            canvas.rect((x0, y, x1 - GAP_PX, y + BAR_PX), swatches[key], tip)
            if text_px(f"{num(seconds)} s", 11) + 10 <= x1 - x0 - GAP_PX:
                canvas.text(x0 + 5, y + BAR_PX / 2 + 4, f"{num(seconds)} s", swatches[key].inside, 11)
            done += seconds
        canvas.text(x_of(totals[question]) + 6, y + BAR_PX / 2 + 4, f"E2E {num(totals[question])} s", "t2", 11)
    return canvas.svg(top + plot_h + 48)


# ---------------------------------------------------------------------------------------- report and compare

STATUS_NOTE = {"invalid": "invalid", "failed": "failed", "unverified": "unverified"}


def _cell(m: Metric) -> str:
    """The value, greyed (in italics, with its status) when its block is not valid, with its mark (perf coverage);
    the reason when absent."""
    if m.value is None:
        return f"absent: {m.why}"
    text = f"{num(m.value)} {m.unit}" + (f" ({m.why})" if m.why else "")
    return f"*{text} ({m.status})*" if m.status in STATUS_NOTE else text


def _head(run: formulas.Loaded) -> list[str]:
    man = run.manifest
    commit = man["checkout"]["commit"][:12] + (" (dirty)" if man["checkout"]["dirty"] else "")
    lines = [f"# Benchmark run {man['run']}", "", f"Checkout {commit}; bench {man['bench_sha256'][:12]}; "
             f"perf: {man['perf']}; tenant {man.get('tenant') or '-'}.", ""]  # fmt: skip
    if man.get("absences"):
        lines += ["**Absent in this run:** " + "; ".join(man["absences"]) + ".", ""]
    features = ", ".join(f"{k} {'on' if v else 'OFF'}" for k, v in man["features"].items())
    return [*lines, f"Product features: {features}.", ""]


def _blocks(run: formulas.Loaded) -> list[str]:
    rows = [[r.name, r.case, run.status(r.seq), f"{r.t1 - r.t0:.1f} s", r.perf,
             "; ".join(run.validity[r.seq].reasons) if r.seq in run.validity else "no readings"]
            for r in run.records]  # fmt: skip
    return ["## Blocks", "", md_table(["block", "case", "status", "time", "perf", "why"], rows), ""]


def _tables(items: list[Metric]) -> list[str]:
    """One table per family, in catalogue order (quality last)."""
    families = list(dict.fromkeys([f for _, f in formulas.CATALOGUE.values()] + ["Quality"]))
    out = []
    for family in families:
        rows = [[m.name, m.block or m.case, m.subject, _cell(m)] for m in items
                if formulas.CATALOGUE.get(m.name, ("", "Quality"))[1] == family]  # fmt: skip
        if rows:
            out += [f"## {family}", "", md_table(["metric", "block", "subject", "value"], rows), ""]
    return out


def _gaps(run: formulas.Loaded) -> list[str]:
    """Between blocks (context): host cores outside the stack, stack cores, and requests each engine finished."""
    rows, ordered = [], sorted(run.records, key=lambda r: r.t0)
    tps = next(iter(run.edges.values()))[0].ticks_per_s if run.edges else 100
    for a, b in zip(ordered, ordered[1:]):
        s = [x for x in run.series if a.t1 <= x["mono_s"] <= b.t0]
        if len(s) < 2 or (dt := s[-1]["mono_s"] - s[0]["mono_s"]) <= 0:
            continue
        stack = sum(s[-1]["usage"].get(n, 0) - s[0]["usage"].get(n, 0) for n in s[0]["usage"]) / 1e6 / dt
        host = (s[-1].get("busy", 0) - s[0].get("busy", 0)) / tps / dt
        moved = {e: v - s[0].get("success", {}).get(e, v) for e, v in s[-1].get("success", {}).items()}
        rows.append([f"{a.name} - {b.name}", f"{dt:.0f} s", num(max(0.0, host - stack)), num(stack),
                     ", ".join(f"{e} {v:g}" for e, v in moved.items() if v) or "-"])  # fmt: skip
    head = ["gap", "length", "other cores", "stack cores", "requests"]
    return ["## Between blocks", "", md_table(head, rows), ""] if rows else []


def _figures(run: formulas.Loaded, items: list[Metric], out_dir: Path) -> list[str]:
    out_dir.mkdir(exist_ok=True)
    lines = []
    curate = next((r for r in run.records if r.case == "curate" and r.data.get("calls")), None)
    if curate is not None:
        job, wm = curate.data["job"], curate.data.get("wall_minus_mono", 0.0)
        calls = [
            {**c, "ok": c.get("status") == "ok"} for c in curate.data["calls"] if c.get("job") == job.get("job_id")
        ]
        t0 = job["submitted_wall"] - wm
        marks = {m.name.removeprefix("e1_").replace("_", " "): m.value for m in items
                 if m.name in ("e1_first_searchable", "e1_fully_searchable") and m.value is not None}  # fmt: skip
        (out_dir / "curation-timeline.svg").write_text(timeline_svg(calls, t0, marks), encoding="utf-8")
        lines += ["![F1. Curation timeline](figures/curation-timeline.svg)", ""]
    turns: dict[str, dict[str, float]] = {}
    for m in (m for m in items if m.name == "e2_turn_time" and m.value is not None):
        question, _, part = m.subject.partition(":")
        turns.setdefault(question, {})[part] = float(m.value or 0.0)
    if turns:
        (out_dir / "answer-split.svg").write_text(answer_split_svg(turns), encoding="utf-8")
        lines += ["![F2. Where the answer time goes](figures/answer-split.svg)", ""]
    return lines


def report(run_dir: Path) -> Path:
    """report.md and figures/ of one run folder, from the folder only."""
    run = formulas.load(run_dir)
    items = formulas.metrics(run)
    text = _head(run) + _figures(run, items, run_dir / "figures") + _blocks(run) + _tables(items) + _gaps(run)
    (run_dir / "report.md").write_text("\n".join(text), encoding="utf-8")
    return run_dir / "report.md"


def _flat(data: Any, prefix: str = "") -> dict[str, str]:
    if isinstance(data, dict):
        return {k: v for key, value in data.items() for k, v in _flat(value, f"{prefix}{key}.").items()}
    if isinstance(data, list) and data and isinstance(data[0], dict) and "name" in data[0]:
        return {k: v for item in data for k, v in _flat(item, f"{prefix}{item['name']}.").items()}
    return {prefix.rstrip("."): json.dumps(data, sort_keys=True)}


def _iqr(record: Record) -> float | None:
    walls = [r["last_byte_s"] - r["sent_s"] for r in record.data.get("requests") or [] if r.get("last_byte_s")]
    if len(walls) < 4:
        return None
    q = statistics.quantiles(walls, n=4)
    return q[2] - q[0]


def compare(a_dir: Path, b_dir: Path) -> str:
    """A against B: the manifest diff, every metric's A, B and Δ%, request IQRs, and flags. No verdict."""
    a, b = formulas.load(a_dir), formulas.load(b_dir)
    fa, fb = _flat(a.manifest), _flat(b.manifest)

    def shown(key: str) -> bool:  # per container only what identifies the code; never the run's own times
        if key.startswith("containers."):
            return key.endswith((".image", ".image_id", ".argv", ".env"))
        return not key.startswith(("run", "started_wall", "end.", "facts.", "harness_cpus"))

    diff = [[k, fa.get(k, "-"), fb.get(k, "-")] for k in sorted(fa.keys() | fb.keys()) if fa.get(k) != fb.get(k)
            and shown(k)]  # fmt: skip
    ma = {(m.name, m.block, m.subject): m for m in formulas.metrics(a)}
    mb = {(m.name, m.block, m.subject): m for m in formulas.metrics(b)}
    rows = []
    for key in sorted(ma.keys() | mb.keys()):
        x, y = ma.get(key), mb.get(key)
        va, vb = (m.value if m else None for m in (x, y))
        change = f"{100 * (vb - va) / va:+.1f} %" if va and vb is not None else "-"
        rows.append([*key, _cell(x) if x else "-", _cell(y) if y else "-", change])
    flags = [f"perf present in A, {r.perf} in B: {r.name}" for r in b.records if r.perf != "ok"
             and any(q.name == r.name and q.perf == "ok" for q in a.records)]  # fmt: skip
    flags += [f"{side}: {r.name}: index from another run" for side, run in (("A", a), ("B", b)) for r in run.records
              if r.case in ("search", "ask") and not r.data.get("index_job")]  # fmt: skip
    iqr = [[r.name, num(i) if (i := _iqr(r)) is not None else "-",
            num(j) if (j := next((_iqr(q) for q in b.records if q.name == r.name), None)) is not None else "-"]
           for r in a.records if _iqr(r) is not None]  # fmt: skip
    text = [f"# {a.manifest['run']} (A) against {b.manifest['run']} (B)", "", "## Manifest differences", "",
            md_table(["field", "A", "B"], diff) if diff else "None.", ""]  # fmt: skip
    text += ["## Flags", "", *(f"- {f}" for f in flags or ["None."]), ""]
    text += ["## Metrics", "", md_table(["metric", "block", "subject", "A", "B", "Δ"], rows), ""]
    text += ["## Request spread (IQR of request times, s)", "", md_table(["block", "A", "B"], iqr), ""] if iqr else []
    return "\n".join(text)
