# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""pytest support for a server's ``tests/fuzz/``: options, the run folder, the host lock and the report.

A server's ``tests/fuzz/conftest.py`` imports everything from here, and its ``test_fuzz.py`` calls the
``fuzz_check`` fixture once per harness (``fuzzrun.harnesses``). Without ``--fuzz-seconds`` a test replays the
harness's committed seeds once, in seconds, so the server's ordinary test runs check them; ``--fuzz-seconds N``
fuzzes each harness for N seconds. Under pytest-xdist the controller picks the run folder and holds the lock.

``--fuzz-seconds`` exists when ``tests/fuzz`` is named on the command line (its conftest is then loaded at
start-up); a run of the whole ``tests/`` directory replays.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest

import fuzzrun

_RUN_DIR = "FUZZ_RUN_DIR"  # set by the controller, read by the xdist workers it starts
_LOCK = pytest.StashKey[int]()


class KnownFinding(UserWarning):
    """A finding its server's test_fuzz.py lists as known, with the reason it stays."""


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("fuzz")
    group.addoption(
        "--fuzz-seconds",
        type=int,
        default=int(os.environ.get("FUZZ_SECONDS", "0")),
        help="seconds of fuzzing per harness; 0 (the default, FUZZ_SECONDS) replays the committed seeds once",
    )
    group.addoption(
        "--fuzz-workers",
        type=int,
        default=1,
        help="libFuzzer processes per harness (its -fork mode); more find more in the same time (default 1)",
    )


def _seconds(config: pytest.Config) -> int:
    return cast(int, config.getoption("--fuzz-seconds", default=0))


def _workers(config: pytest.Config) -> int:
    return cast(int, config.getoption("--fuzz-workers", default=1))


def _is_controller(config: pytest.Config) -> bool:
    return not hasattr(config, "workerinput")


def pytest_configure(config: pytest.Config) -> None:
    if not _is_controller(config):
        return
    seconds = _seconds(config)
    workers = _workers(config)
    if seconds < 0:
        raise pytest.UsageError(f"--fuzz-seconds must be >= 0, got {seconds}")
    if workers < 1:
        raise pytest.UsageError(f"--fuzz-workers must be >= 1, got {workers}")
    if getattr(config.option, "collectonly", False):
        return
    os.environ[_RUN_DIR] = str(fuzzrun.run_folder(config.rootpath.name))
    # Fuzzing keeps its cores busy for the whole run, so it takes the benchmarks' host lock. A replay is a few
    # seconds of work and takes none.
    if seconds > 0:
        try:
            config.stash[_LOCK] = fuzzrun.take_host_lock()
        except fuzzrun.HostBusy as busy:
            pytest.exit(f"fuzzing refused: {busy}", returncode=4)


def pytest_unconfigure(config: pytest.Config) -> None:
    lock = config.stash.get(_LOCK, None)
    if lock is not None:
        os.close(lock)


def pytest_report_header(config: pytest.Config) -> list[str]:
    seconds = _seconds(config)
    mode = "replay of the committed seeds" if seconds == 0 else f"{seconds} s per harness"
    return [f"fuzz: run {os.environ.get(_RUN_DIR, '?')}, {mode}, {_workers(config)} libFuzzer process(es) each"]


def pytest_terminal_summary(terminalreporter: Any, config: pytest.Config) -> None:
    """The run's report.md, written from the outcome each test left, by the controller."""
    run_dir = os.environ.get(_RUN_DIR)
    if not _is_controller(config) or run_dir is None:
        return
    outcomes = [
        fuzzrun.Outcome.from_json(p.read_text(encoding="utf-8")) for p in sorted(Path(run_dir).glob("*/outcome.json"))
    ]
    if outcomes:
        terminalreporter.write_sep("-", f"fuzz report: {fuzzrun.write_report(Path(run_dir), outcomes)}")


@pytest.fixture(scope="session", name="fuzz_run_dir")
def fuzz_run_dir_fixture(pytestconfig: pytest.Config) -> Path:
    """This session's run folder (created here when the conftest was not loaded at start-up)."""
    if _RUN_DIR not in os.environ:
        os.environ[_RUN_DIR] = str(fuzzrun.run_folder(pytestconfig.rootpath.name))
    return Path(os.environ[_RUN_DIR])


@pytest.fixture(name="fuzz_check")
def fuzz_check_fixture(
    pytestconfig: pytest.Config, fuzz_run_dir: Path, record_property: Callable[[str, object], None]
) -> Callable[[fuzzrun.Harness], None]:
    """Run one harness and fail on every finding that is not known; a known one is a ``KnownFinding`` warning."""

    def check(harness: fuzzrun.Harness) -> None:
        problem = fuzzrun.environment_problem()
        assert problem is None, problem
        out = fuzz_run_dir / harness.target
        outcome = fuzzrun.run(
            harness,
            out,
            fuzz_run_dir.parent / "corpus",
            seconds=_seconds(pytestconfig),
            workers=_workers(pytestconfig),
        )
        (out / "outcome.json").write_text(outcome.to_json(), encoding="utf-8")
        for name in ("runs", "coverage", "corpus"):
            record_property(name, getattr(outcome, name))
        record_property("findings", len(outcome.findings))
        for finding in outcome.findings:
            if finding.known:
                warnings.warn(KnownFinding(f"{harness.id}: {finding.signature} ({finding.known})"), stacklevel=2)
        assert not outcome.new, f"{harness.id} found {len(outcome.new)} new bug(s):\n" + fuzzrun.describe(outcome.new)
        assert outcome.returncode is not None, (
            f"{harness.id} did not finish within {outcome.seconds + fuzzrun.GRACE_S} s; its output is in {outcome.log}"
        )
        assert outcome.started, f"{harness.id} did not start; its output is in {outcome.log}"
        assert outcome.returncode == 0 or outcome.findings, (
            f"{harness.id} exited with status {outcome.returncode}; its output is in {outcome.log}"
        )

    return check
