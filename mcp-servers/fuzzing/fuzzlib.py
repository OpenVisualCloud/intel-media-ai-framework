# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the Atheris harnesses in `mcp-servers/<server>/tests/fuzz/`.

A harness defines `test_one_input(data: bytes)` and calls `fuzzlib.main(test_one_input, ...)`.
Inside it, a *finding* is any exception the harness did not declare as allowed, including a
violated invariant (raise those with `fuzzlib.violation`). Each server's `tests/fuzz/test_fuzz.py`
starts its harnesses through `fuzzrun`.

Two modes:

- **Strict** (default): a finding propagates and libFuzzer stops with a crash file, as usual.
- **Collect** (`FUZZ_FINDINGS=<dir>`, which `fuzzrun` always sets): each finding is reduced to a
  signature (exception type and the innermost frame inside a service's own source tree, or the
  invariant's name for a violation). The first input for each new signature is written to `<dir>`
  with its traceback, and the run continues, so one campaign reports every distinct bug instead
  of the first.

A replay of the committed seeds (`FUZZ_REPLAY=1`) needs no coverage feedback, so `instrument_imports`
and `instrument_all` skip the instrumentation there, which is most of a harness's start-up time.
"""

from __future__ import annotations

import hashlib
import os
import sys
import traceback
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import atheris

_FINDINGS = os.environ.get("FUZZ_FINDINGS")
_REPLAY = os.environ.get("FUZZ_REPLAY") == "1"
_SEEN: set[str] = set()
_SOURCE_MARKER = "/src/"


class Violation(AssertionError):
    """An invariant the harness checks has failed; `key` names which one, for the signature."""

    def __init__(self, key: str, detail: str) -> None:
        self.key = key
        super().__init__(f"{key}: {detail}")


def instrument_imports() -> AbstractContextManager[object]:
    """``with fuzzlib.instrument_imports(): import target``: Atheris's import hook, except in a replay."""
    return nullcontext() if _REPLAY else atheris.instrument_imports()


def instrument_all() -> None:
    """Instrument every loaded function for coverage, except in a replay, which only runs the seeds."""
    if not _REPLAY:
        atheris.instrument_all()


def violation(key: str, detail: str) -> Violation:
    return Violation(key, detail)


def _innermost_source_frame(exc: BaseException) -> str:
    frames = traceback.extract_tb(exc.__traceback__)
    for frame in reversed(frames):
        if _SOURCE_MARKER in frame.filename and "/tests/" not in frame.filename:
            return f"{Path(frame.filename).name}:{frame.lineno}:{frame.name}"
    last = frames[-1] if frames else None
    return f"{Path(last.filename).name}:{last.lineno}:{last.name}" if last else "?"


def signature(exc: BaseException) -> str:
    if isinstance(exc, Violation):
        return f"Violation[{exc.key}]"
    # The message is left out: it usually echoes the input, so it would make one bug look like many.
    # One exception type escaping from one line of the service is one finding.
    return f"{type(exc).__name__} @ {_innermost_source_frame(exc)}"


def _record(exc: BaseException, data: bytes) -> None:
    sig = signature(exc)
    if sig in _SEEN:
        return
    _SEEN.add(sig)
    directory = Path(_FINDINGS)  # type: ignore[arg-type]
    directory.mkdir(parents=True, exist_ok=True)
    stem = hashlib.sha256(sig.encode()).hexdigest()[:12]
    detail = directory / f"{stem}.txt"
    try:
        fd = os.open(detail, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return
    try:
        (directory / f"{stem}.bin").write_bytes(data)
        trace = "".join(traceback.format_exception(exc))
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            handle.write(f"signature: {sig}\ninput: {data[:600]!r}\n\n{trace}")
    finally:
        if fd >= 0:
            os.close(fd)
    print(f"\n[fuzzlib] NEW FINDING {stem}: {sig}", file=sys.stderr, flush=True)


def main(
    test_one_input: Callable[[bytes], None],
    *,
    allowed: tuple[type[BaseException], ...] = (),
) -> None:
    """Run `test_one_input` under Atheris, treating `allowed` exceptions as normal outcomes."""

    def wrapped(data: bytes) -> None:
        try:
            test_one_input(data)
        except Violation as exc:
            if _FINDINGS is None:
                raise
            _record(exc, data)
        except allowed:
            return
        except Exception as exc:  # pylint: disable=broad-exception-caught
            if _FINDINGS is None:
                raise
            _record(exc, data)

    atheris.Setup(sys.argv, wrapped)
    atheris.Fuzz()
