# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run an MCP server's Atheris harnesses and read what they found.

Each server keeps its harnesses with its other test layers, in ``mcp-servers/<server>/tests/fuzz/fuzz_<target>.py``
with seeds in ``corpus/<target>/``, and its ``tests/fuzz/test_fuzz.py`` runs them through this module and
``fuzz_plugin``. A harness runs in the same environment as the server's tests (``uv sync --group fuzz``, which
``./check.sh --install-only`` does), as a subprocess, because libFuzzer owns its process. ``run`` reads the result
back: the runs and coverage libFuzzer reports, and one ``Finding`` per distinct bug. The harness records each bug
once, by signature, and keeps going (``fuzzlib``); a timeout, an out-of-memory or a crash libFuzzer itself catches
is a finding too.

Standard library only, so it imports in any server's environment.
"""

from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import re
import subprocess  # nosec B404 - the harness and git are started with argv lists, never through a shell
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

FUZZING = Path(__file__).resolve().parent
ROOT = FUZZING.parents[1]
#: Where runs go: ``<root>/<server>/<UTC>_<commit>/``, and the corpus each harness grows, ``<root>/<server>/corpus/``.
RESULTS = Path(os.environ.get("FUZZ_RESULTS") or ROOT / ".tools" / "fuzz")

#: libFuzzer's limits for one input: past them the input is reported as a timeout or out-of-memory finding.
INPUT_TIMEOUT_S = 10
RSS_LIMIT_MB = 3072
#: How long ``run`` waits beyond the fuzzing time before it treats the harness as hung.
GRACE_S = 300

#: libFuzzer's last line, ``#<runs> DONE cov: ... ft: ... corp: <inputs>/<bytes>``; without coverage
#: instrumentation (a replay) it has no cov, ft or corp.
_DONE = re.compile(r"^#(\d+)\s+DONE\b(?:\s+cov: (\d+) ft: (\d+) corp: (\d+)/)?", re.MULTILINE)
#: The files libFuzzer itself writes for an input it stopped on: ``<kind>-<sha1 of the input>``.
_LIBFUZZER_ARTIFACTS = ("crash", "timeout", "oom", "leak", "slow-unit")
#: The benchmarks' host lock (tests/src/maif_bench/results.py): fuzzing takes the same one, so a fuzzing run and a
#: benchmark never share a host.
HOST_LOCKS = (Path("/run/lock/maif-bench.lock"), Path("/tmp/maif-bench.lock"))  # nosec B108 - shared, mode 0666


@dataclass(frozen=True)
class Harness:
    """One harness: ``<directory>/fuzz_<target>.py`` and its seeds in ``<directory>/corpus/<target>/``."""

    directory: Path
    target: str
    #: Signatures that are known and deliberately not fixed, each with the reason. They are reported, not failed.
    known: Mapping[str, str] = field(default_factory=dict)

    @property
    def server(self) -> Path:
        """The server's directory: the harness directory is its ``tests/fuzz``."""
        return self.directory.parent.parent

    @property
    def id(self) -> str:
        return f"{self.server.name}/{self.target}"

    @property
    def path(self) -> Path:
        return self.directory / f"fuzz_{self.target}.py"

    @property
    def seeds(self) -> Path:
        return self.directory / "corpus" / self.target


def harnesses(directory: Path, known: Mapping[str, Mapping[str, str]] | None = None) -> list[Harness]:
    """Every ``fuzz_*.py`` in ``directory``, with the known findings ``known`` lists for its target."""
    known = known or {}
    found = sorted(path.stem.removeprefix("fuzz_") for path in directory.glob("fuzz_*.py"))
    unknown = sorted(set(known) - set(found))
    if unknown:
        raise ValueError(f"known findings for harnesses that do not exist: {', '.join(unknown)}")
    return [Harness(directory, target, known.get(target, {})) for target in found]


def import_roots(server: Path) -> list[Path]:
    """A server's harness import path: ``fuzzlib``'s directory, the ``pythonpath`` of the server's own pytest
    configuration, then its ``src/`` and ``tests/``, so a harness imports exactly what that server's tests do."""
    with (server / "pyproject.toml").open("rb") as pyproject:
        configured = tomllib.load(pyproject)["tool"]["pytest"]["ini_options"].get("pythonpath", [])
    roots = [FUZZING]
    for root in [*(server / entry for entry in configured), server / "src", server / "tests"]:
        root = root.resolve()
        if root.is_dir() and root not in roots:
            roots.append(root)
    return roots


@dataclass(frozen=True)
class Finding:
    """One distinct bug: its signature, the input that showed it, and the file with its traceback."""

    signature: str
    input: str
    detail: str | None = None
    known: str | None = None


@dataclass
class Outcome:  # pylint: disable=too-many-instance-attributes  # one field per number in the report
    """What one harness run did and found."""

    harness: str
    seconds: int
    returncode: int | None
    runs: int | None
    coverage: int | None
    corpus: int | None
    log: str
    findings: list[Finding] = field(default_factory=list)

    @property
    def started(self) -> bool:
        """Whether libFuzzer ran: it prints DONE on normal completion, or leaves finding artifacts on abort."""
        return self.runs is not None or bool(self.findings)

    @property
    def new(self) -> list[Finding]:
        return [f for f in self.findings if f.known is None]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> Outcome:
        data = json.loads(text)
        data["findings"] = [Finding(**f) for f in data["findings"]]
        return cls(**data)


def environment_problem() -> str | None:
    """Why harnesses cannot run in this interpreter, with the fix, or None when they can."""
    if importlib.util.find_spec("atheris") is None:
        return (
            f"{sys.executable} has no Atheris: run `uv sync --group fuzz` in the server's directory, or "
            "./check.sh --install-only for the tests' environments"
        )
    return None


def command(harness: Harness, findings: Path, corpus: Path, *, seconds: int, workers: int) -> list[str]:
    """The harness's argv. ``seconds=0`` replays the committed seeds once instead of fuzzing."""
    if seconds < 0:
        raise ValueError(f"seconds must be >= 0, got {seconds}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    argv = [sys.executable, str(harness.path)]
    if seconds == 0:
        argv += [str(harness.seeds), "-runs=0"]
    else:
        argv += [str(corpus), str(harness.seeds), f"-max_total_time={seconds}"]
    argv += [f"-timeout={INPUT_TIMEOUT_S}", f"-rss_limit_mb={RSS_LIMIT_MB}", f"-artifact_prefix={findings}/"]
    if seconds and workers > 1:
        argv += [f"-fork={workers}", "-ignore_crashes=1", "-ignore_timeouts=1", "-ignore_ooms=1"]
    return argv


def environment(harness: Harness, findings: Path, *, replay: bool) -> dict[str, str]:
    """The harness's environment; a replay skips coverage instrumentation, most of a harness's start-up time."""
    env = dict(os.environ)
    roots = [str(r) for r in import_roots(harness.server)]
    env["PYTHONPATH"] = os.pathsep.join(roots + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["FUZZ_FINDINGS"] = str(findings)
    if replay:
        env["FUZZ_REPLAY"] = "1"
    else:
        env.pop("FUZZ_REPLAY", None)
    return env


def run(harness: Harness, out: Path, corpus_root: Path, *, seconds: int, workers: int = 1) -> Outcome:
    """Fuzz ``harness`` for ``seconds`` (0: replay its seeds) and return what it found.

    ``out`` receives the log and the findings; ``corpus_root/<target>`` keeps the inputs the fuzzer adds, so the
    next run starts from the coverage this one reached.
    """
    findings = out / "findings"
    corpus = corpus_root / harness.target
    for directory in (findings, corpus):
        directory.mkdir(parents=True, exist_ok=True)
    log = out / "fuzz.log"
    returncode: int | None
    with log.open("w", encoding="utf-8") as sink:
        try:
            returncode = subprocess.run(  # nosec B603 - argv list from this module
                command(harness, findings, corpus, seconds=seconds, workers=workers),
                cwd=harness.server,
                env=environment(harness, findings, replay=seconds == 0),
                stdout=sink,
                stderr=subprocess.STDOUT,
                timeout=seconds + GRACE_S,
                check=False,
            ).returncode
        except subprocess.TimeoutExpired:
            returncode = None
            sink.write(f"\nfuzzrun: the harness did not finish within {seconds + GRACE_S} s\n")
    runs, coverage, corpus_size = parse_done(log.read_text(encoding="utf-8", errors="replace"))
    return Outcome(
        harness=harness.id,
        seconds=seconds,
        returncode=returncode,
        runs=runs,
        coverage=coverage,
        corpus=corpus_size,
        log=str(log),
        findings=read_findings(findings, harness.known),
    )


def parse_done(text: str) -> tuple[int | None, int | None, int | None]:
    """Runs, coverage and corpus size from libFuzzer's last DONE line, or Nones when it printed none."""
    matches = list(_DONE.finditer(text))
    if not matches:
        return None, None, None
    last = matches[-1]
    coverage, corpus = last.group(2), last.group(4)
    return int(last.group(1)), int(coverage) if coverage else None, int(corpus) if corpus else None


def read_findings(directory: Path, known: Mapping[str, str]) -> list[Finding]:
    """Every finding in ``directory``: the harness's signature files, then libFuzzer's own artifacts."""
    found: list[Finding] = []
    for detail in sorted(directory.glob("*.txt")):
        first = detail.read_text(encoding="utf-8", errors="replace").partition("\n")[0]
        signature = first.removeprefix("signature: ").strip()
        found.append(Finding(signature, str(detail.with_suffix(".bin")), str(detail), known.get(signature)))
    for artifact in sorted(directory.iterdir()):
        kind = next((k for k in _LIBFUZZER_ARTIFACTS if artifact.name.startswith(f"{k}-")), None)
        if kind is not None:
            found.append(Finding(f"libFuzzer {kind}", str(artifact), None, known.get(f"libFuzzer {kind}")))
    return found


def describe(findings: list[Finding]) -> str:
    """The findings as the lines of a failure message."""
    return "\n".join(
        f"- {f.signature}: input {f.input}" + (f", traceback {f.detail}" if f.detail else "") for f in findings
    )


def run_folder(server: str, root: Path = RESULTS) -> Path:
    """A new ``<root>/<server>/<UTC time>_<commit>[-dirty]`` folder, named the way the benchmarks name theirs."""
    commit, dirty = checkout_state(ROOT)
    folder = root / server / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}_{commit[:7]}{'-dirty' if dirty else ''}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def checkout_state(checkout: Path) -> tuple[str, bool]:
    """(HEAD commit, dirty) of the checkout; ("unknown", False) without git."""

    def git(*args: str) -> str:
        argv = ["git", "-c", f"safe.directory={checkout}", "-C", str(checkout), *args]
        done = subprocess.run(argv, capture_output=True, text=True, timeout=30, check=False)  # nosec B603 B607
        return done.stdout.strip() if done.returncode == 0 else ""

    try:
        return git("rev-parse", "HEAD") or "unknown", bool(git("status", "--porcelain"))
    except (OSError, subprocess.TimeoutExpired):
        return "unknown", False


class HostBusy(RuntimeError):
    """Another fuzzing run or a benchmark holds the host lock."""


def _open_lock(path: Path) -> int:
    """Open the lock file; create it (mode 0666) only when missing, never an existing one: with
    fs.protected_regular an O_CREAT open of another user's file in a sticky directory fails with EACCES."""
    for _ in range(2):
        try:
            return os.open(path, os.O_RDWR)
        except FileNotFoundError:
            pass
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:  # created by another user since the first open
            continue
        os.fchmod(fd, 0o666)  # the umask must not make it private
        return fd
    raise FileNotFoundError(path)


def take_host_lock(paths: tuple[Path, ...] = HOST_LOCKS) -> int:
    """The benchmarks' host lock, exclusive and without waiting: the first path whose directory works."""
    for path in paths:
        try:
            fd = _open_lock(path)
        except FileNotFoundError:
            continue  # the directory is missing: try the next path
        except OSError as exc:
            if path.exists():  # a lock that exists but cannot be opened is not a reason to take another one
                raise HostBusy(f"the lock file {path} exists but cannot be opened ({exc.strerror})") from None
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise HostBusy(f"another fuzzing run or a benchmark holds {path}; wait for it to finish") from None
        return fd
    raise HostBusy(f"no lock file can be created at {' or '.join(map(str, paths))}")


def write_report(run_dir: Path, outcomes: list[Outcome]) -> Path:
    """``report.md`` for one run: a row per harness, then each finding with its files."""
    rows = [
        "| Harness | Seconds | Runs | Coverage | Corpus | New findings | Known |",
        "|---|---|---|---|---|---|---|",
    ]
    for o in sorted(outcomes, key=lambda o: o.harness):
        runs = "did not start" if not o.started else ("aborted" if o.runs is None else f"{o.runs:,}")
        rows.append(
            f"| `{o.harness}` | {o.seconds or 'replay'} | {runs} | {'' if o.coverage is None else o.coverage} "
            f"| {'' if o.corpus is None else o.corpus} | {len(o.new)} | {len(o.findings) - len(o.new)} |"
        )
    details = []
    for o in sorted(outcomes, key=lambda o: o.harness):
        for f in o.findings:
            status = f"known: {f.known}" if f.known else "**new**"
            details.append(f"- `{o.harness}` {status}: `{f.signature}`")
            files = f"input `{_relative(f.input, run_dir)}`"
            if f.detail:
                files += f", traceback `{_relative(f.detail, run_dir)}`"
            details.append(f"  - {files}")
    body = ["# Fuzzing run", "", f"Run folder: `{run_dir}`. Paths below are relative to it.", "", *rows, ""]
    if details:
        body += ["## Findings", "", *details, ""]
    report = run_dir / "report.md"
    report.write_text("\n".join(body), encoding="utf-8")
    return report


def _relative(path: str, run_dir: Path) -> str:
    try:
        return str(Path(path).relative_to(run_dir))
    except ValueError:
        return path


def main(argv: list[str] | None = None) -> int:
    """``python fuzzrun.py report <run folder>``: write a run's report again from its outcome files."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2 or args[0] != "report":
        print("usage: python fuzzrun.py report <run folder>", file=sys.stderr)
        return 2
    run_dir = Path(args[1])
    outcomes = [Outcome.from_json(p.read_text(encoding="utf-8")) for p in sorted(run_dir.glob("*/outcome.json"))]
    print(write_report(run_dir, outcomes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
