"""Target 5: what an accepted curation plan commits a job to (threat model AV8).

Input: a JSON plan (UTF-8 bytes), resolved by `curation.plan.resolve` exactly as `start_curation`
does, then planned over every source duration the server admits (up to `MAX_SOURCE_DURATION_NS`).

Allowed: the plan's own refusal (`ValueError`, which includes pydantic's `ValidationError`, and
`TypeError` for a plan that is not an object). Findings, for a plan the server *accepts*:
- `window-budget`: more than `MAX_WINDOWS` frame windows (each is a job unit, a database row and
  at least one media-processing call);
- `frame-budget`: more than `MAX_FRAMES` sampled frames, i.e. faster than 30 fps over the
  longest admitted source;
- `tiling`: the windows `frame_windows` returns do not tile the range exactly, or an interval
  window is not a whole number of intervals.

The two budgets are this harness's assumption of a sane ceiling, not a documented limit; the code
has none, which is what the harness is here to show. Counts are computed arithmetically first, so a
plan that would allocate billions of windows is reported instead of exhausting the fuzzer's memory.
"""

import json

import atheris

with atheris.instrument_imports():
    from curation import limits
    from curation.pipeline import frame_windows
    from curation.plan import resolve

import fuzzlib

atheris.instrument_all()

FPS_CEILING = 30
MAX_FRAMES = limits.MAX_SOURCE_DURATION_NS * FPS_CEILING // 1_000_000_000
MAX_WINDOWS = 10_000


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _spans(plan) -> list[tuple[int, int]]:
    """The ranges a job can be asked to cover with this plan, from shortest to longest admitted."""
    start = plan.range.start_ns
    if plan.range.end_ns is not None:
        return [(start, plan.range.end_ns)] if plan.range.end_ns <= limits.MAX_SOURCE_DURATION_NS else []
    return [(start, end) for end in (start + 1, limits.MAX_SOURCE_DURATION_NS) if end > start]


def _check(plan, start: int, end: int) -> None:
    frames = plan.frames
    if frames.mode == "interval":
        width = frames.interval_ns * limits.MAX_SAMPLED_FRAMES
        sampled = _ceil_div(end - start, frames.interval_ns)
        if sampled > MAX_FRAMES:
            raise fuzzlib.violation("frame-budget", f"interval_ns={frames.interval_ns} samples {sampled} frames")
    else:
        width = frames.keyframe_window_ns
    count = _ceil_div(end - start, width)
    if count > MAX_WINDOWS:
        raise fuzzlib.violation("window-budget", f"{frames.mode} width {width} ns makes {count} windows")
    windows = frame_windows(start, end, plan)
    if len(windows) != count or windows[0][0] != start or windows[-1][1] != end:
        raise fuzzlib.violation("tiling", f"{len(windows)} windows for [{start}, {end}), expected {count}")
    for (a_start, a_end), (b_start, _) in zip(windows, windows[1:]):
        if a_end != b_start or a_end - a_start != width:
            raise fuzzlib.violation("tiling", f"window [{a_start}, {a_end}) then {b_start}, width {width}")


def test_one_input(data: bytes) -> None:
    try:
        document = json.loads(data.decode("utf-8", errors="replace"))
    except (ValueError, RecursionError):
        return
    plan = resolve(document)
    if plan.frames is None:
        return
    for start, end in _spans(plan):
        _check(plan, start, end)


if __name__ == "__main__":
    fuzzlib.main(test_one_input, allowed=(ValueError, TypeError))
