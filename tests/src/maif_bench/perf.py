# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""perf in counting mode, one pair of sessions per block (#14 perf.py without interval rows).

``perf stat -a -D -1 -x , -o <file> --control fifo:ctl,ack``: core (per stack cgroup: cycles, instructions,
ref-cycles, cache-misses) and imc (per socket: uncore_imc CAS counts). The block pings for readiness, enables
and disables around the work, then SIGINTs perf for one block of totals. The mode (perf, ``sudo -n perf`` or
absent) is decided once per run. Any ack that does not come within 2 s abandons the session: the block's perf
is "lost", never reused. The mode comes from a trial block with the blocks' own argv, IMC events included, so a
host where those sessions cannot run is "absent", not "lost" in every block.
"""

from __future__ import annotations

import contextlib
import errno
import os
import re
import select
import shutil
import signal
import subprocess  # nosec B404 - argv lists only, never a shell; perf is the one program run here
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from maif_bench import host
from maif_bench.records import PerfTotals

CORE_EVENTS = ("cycles", "instructions", "ref-cycles", "cache-misses")
ACK_TIMEOUT_S = 2.0
START_TIMEOUT_S = 15.0
EXIT_TIMEOUT_S = 5.0
_SOCKET = re.compile(r"S\d+")
_PMU_EVENT = re.compile(r"^[\w.-]+/(.+?)/?$")


class PerfLost(RuntimeError):
    """perf did not start, ack or exit in time: the block's perf numbers are lost."""


def _runs(argv: list[str]) -> tuple[bool, str]:
    """(exit code 0, the last line of stderr, else of stdout)."""
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=20, check=False)  # nosec B603
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    return done.returncode == 0, ((done.stderr.strip() or done.stdout.strip()).splitlines() or [""])[-1]


def _trial(prefix: tuple[str, ...], imc_events: tuple[str, ...], instances: Mapping[str, int]) -> str | None:
    """Why one block's sessions cannot run with ``prefix`` (start, ping, enable, disable, totals), else None. The
    core session counts this process's own cgroup, which is busy while it runs, so it always has totals."""
    try:
        own = host.cgroup_of(Path("/proc/self/cgroup").read_text(encoding="utf-8"))
    except OSError:
        own = ""
    block = Perf(prefix, (own,) if own else (), imc_events, instances)
    try:
        block.start()
        block.enable()
        spin = time.monotonic() + 0.02
        while time.monotonic() < spin:
            pass
        block.disable()
        block.stop()
    except PerfLost as exc:
        block.stop(collect=False)
        return str(exc)
    return None


def decide_mode(  # pylint: disable=too-many-arguments
    paranoid: int,
    which: Callable[[str], str | None] = shutil.which,
    runs: Callable[[list[str]], tuple[bool, str]] = _runs,
    *,
    imc: tuple[tuple[str, ...], Mapping[str, int]] | None = None,
    trial: Callable[[tuple[str, ...]], str | None] | None = None,
) -> tuple[tuple[str, ...] | None, str]:
    """(perf's argv prefix, the mode): the first of perf and ``sudo -n perf`` (when ``sudo -n -l perf`` allows it,
    NOPASSWD) that runs one block's sessions as the blocks will (``_trial``, with the host's IMC events, ``imc``:
    (events, instances)), else absent. The mode ends with `` (perf version X)`` when ``perf --version`` answers."""
    if which("perf") is None:
        return None, "absent: perf is not installed"
    ok, said = runs(["perf", "--version"])
    version = f" ({said})" if ok and said else ""
    events, instances = imc if imc is not None else (host.imc_events(host.Roots()), host.imc_instances(host.Roots()))
    trial = trial or (lambda prefix: _trial(prefix, events, instances))
    if (why := trial(("perf",))) is None:
        return ("perf",), f"perf{version}"
    sudo = ("sudo", "-n", "perf")
    allowed = bool(which("sudo")) and runs(["sudo", "-n", "-l", "perf"])[0]
    if allowed and (why := trial(sudo)) is None:
        return sudo, f"sudo -n perf{version}"
    return None, (
        f"absent: perf cannot run the blocks' sessions ({why}); perf_event_paranoid={paranoid}, sudo -n perf "
        f"{'failed too' if allowed else 'is not allowed'}; fix: sudo sysctl kernel.perf_event_paranoid=0, or a "
        f"NOPASSWD sudo rule for perf{version}"
    )


def parse_totals(text: str, instances: Mapping[str, int] | None = None) -> dict[str, dict[str, list[float]]]:
    """perf's -x , totals (no time column) as scope -> event -> [value, running_ns, enabled_ns]. Both layouts:
    ``value,unit,event,cgroup,run,pct`` and ``S0,cpus,value,unit,event,run,pct``; ``<not counted>`` is skipped.
    ``instances`` (socket -> IMC PMUs summed into its row) divides the times: they are per PMU."""
    out: dict[str, dict[str, list[float]]] = {}
    for line in text.splitlines():
        f = line.strip().split(",")
        if len(f) < 6 or line.startswith("#"):
            continue
        if _SOCKET.fullmatch(f[0]):
            scope, raw, event, run, pct = f[0], f[2], f[4], f[5], f[6] if len(f) > 6 else ""
        else:
            raw, event, scope, run, pct = f[0], f[2], f[3], f[4], f[5]
        try:
            number, running = float(raw), int(float(run))
        except ValueError:
            continue
        share = float(pct) if pct.replace(".", "", 1).isdigit() and float(pct) > 0 else 100.0
        n = max(1, (instances or {}).get(scope, 1))
        match = _PMU_EVENT.match(event)
        out.setdefault(scope, {})[match.group(1) if match else event] = [
            number, float(running // n), float(round(running * 100 / share) // n)
        ]  # fmt: skip
    return out


class _Session:
    """One perf process: its control and ack fifos and its totals file."""

    def __init__(self, kind: str, argv: list[str], instances: Mapping[str, int]) -> None:
        self.kind, self.instances = kind, dict(instances)
        self.tmp = Path(tempfile.mkdtemp(prefix="maif-bench-perf-"))
        self.fds: list[int] = []
        try:
            self._spawn(argv)
        except BaseException as exc:  # a Ctrl-C while perf starts too: no perf may outlive the session
            if hasattr(self, "proc"):
                self.stop(collect=False)
            self.close()
            if isinstance(exc, OSError):
                raise PerfLost(f"{kind}: perf did not start: {exc}") from exc
            raise

    def _spawn(self, argv: list[str]) -> None:
        ctl, ack, self.out = self.tmp / "ctl", self.tmp / "ack", self.tmp / "totals.csv"
        os.mkfifo(ctl, 0o600)
        os.mkfifo(ack, 0o600)
        self.ack_fd = os.open(ack, os.O_RDONLY | os.O_NONBLOCK)
        self.fds.append(self.ack_fd)
        at = argv.index("stat") + 1
        cmd = [*argv[:at], "-o", str(self.out), "--control", f"fifo:{ctl},{ack}", *argv[at:]]
        with (self.tmp / "stderr").open("wb") as err:
            self.proc = subprocess.Popen(  # nosec B603  # pylint: disable=consider-using-with
                cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err, start_new_session=True
            )
        self.ctl_fd = self._open_ctl(ctl)
        self.fds.append(self.ctl_fd)

    def interrupt(self) -> None:
        """SIGINT (sudo relays it): perf writes its totals and exits."""
        if self.proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(self.proc.pid, signal.SIGINT)

    def close(self) -> None:
        """Close the fifos and remove the session's folder; idempotent."""
        while self.fds:
            with contextlib.suppress(OSError):
                os.close(self.fds.pop())
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _why(self) -> str:
        return (self.tmp / "stderr").read_text(encoding="utf-8", errors="replace").strip()[-300:]

    def _open_ctl(self, ctl: Path) -> int:
        deadline = time.monotonic() + START_TIMEOUT_S
        while True:
            if self.proc.poll() is not None:
                raise PerfLost(f"{self.kind}: perf stat exited: {self._why()}")
            try:
                return os.open(ctl, os.O_WRONLY | os.O_NONBLOCK)
            except OSError as exc:
                if exc.errno != errno.ENXIO or time.monotonic() > deadline:
                    raise PerfLost(f"{self.kind}: no control fifo: {exc}") from exc
            time.sleep(0.02)

    def send(self, text: str) -> None:
        """Drain stale acks, send ``text``. Raises PerfLost when perf has exited."""
        with contextlib.suppress(BlockingIOError):
            while os.read(self.ack_fd, 4096):
                pass
        if self.proc.poll() is not None:
            raise PerfLost(f"{self.kind}: perf exited before {text}: {self._why()}")
        try:
            os.write(self.ctl_fd, text.encode() + b"\n")
        except OSError as exc:  # no reader left on the fifo: EPIPE (Python ignores SIGPIPE)
            raise PerfLost(f"{self.kind}: perf exited before {text}: {self._why()}") from exc

    def ack(self, text: str, began: float, timeout_s: float) -> None:
        """Wait for the ack of ``text`` sent at ``began``. Raises PerfLost without one."""
        buf = b""
        while b"ack" not in buf:
            left = began + timeout_s - time.monotonic()
            if left <= 0 or not select.select([self.ack_fd], [], [], left)[0]:
                raise PerfLost(f"{self.kind}: no ack for {text} within {timeout_s:.0f} s")
            try:
                chunk = os.read(self.ack_fd, 64)
            except BlockingIOError:
                continue
            if not chunk:  # EOF: perf closed its end of the ack fifo
                raise PerfLost(f"{self.kind}: perf exited before it acked {text}: {self._why()}")
            buf += chunk

    def stop(self, collect: bool) -> PerfTotals | None:
        """SIGINT, wait for the exit, parse the totals; None when not ``collect``. Always closes."""
        try:
            self.interrupt()
            try:
                self.proc.wait(timeout=EXIT_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                self.proc.terminate()  # sudo relays SIGTERM; a SIGKILL would stop only sudo, not the root perf
                try:
                    self.proc.wait(timeout=EXIT_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=EXIT_TIMEOUT_S)
                if collect:
                    raise PerfLost(f"{self.kind}: perf did not exit {EXIT_TIMEOUT_S:.0f} s after SIGINT") from None
            text = self.out.read_text(encoding="utf-8", errors="replace") if self.out.exists() else ""
            values = parse_totals(text, self.instances)
            if collect and not values:
                raise PerfLost(f"{self.kind}: perf wrote no totals: {self._why()}")
            return PerfTotals(self.kind, values) if collect else None
        finally:
            self.close()


class Perf:
    """The two sessions of one block. ``start`` and every command raise PerfLost; ``stop`` always cleans up."""

    def __init__(self, prefix: tuple[str, ...], cgroups: tuple[str, ...], imc_events: tuple[str, ...],
                 instances: Mapping[str, int]) -> None:  # fmt: skip
        base = [*prefix, "stat", "-a", "-D", "-1", "-x", ","]
        self.argvs: list[tuple[str, list[str], Mapping[str, int]]] = []
        if cgroups:
            core = [*base, "--for-each-cgroup", ",".join(cgroups), "-e", ",".join(CORE_EVENTS)]
            self.argvs.append(("core", core, {}))
        if imc_events:
            events = ",".join(f"uncore_imc/{e}/" for e in imc_events)
            self.argvs.append(("imc", [*base, "--per-socket", "-e", events], instances))
        self.sessions: list[_Session] = []

    def start(self) -> None:
        for kind, argv, instances in self.argvs:
            self.sessions.append(_Session(kind, argv, instances))
        self._all("ping", START_TIMEOUT_S)  # the ack means every counter is open

    def _all(self, text: str, timeout_s: float | None = None) -> float:
        """Send to every session, then wait for each ack (#14's order: the sessions count the same span)."""
        began = time.monotonic()
        for s in self.sessions:
            s.send(text)
        for s in self.sessions:
            s.ack(text, began, timeout_s or ACK_TIMEOUT_S)
        return time.monotonic() - began

    def enable(self) -> float:
        return self._all("enable")

    def disable(self) -> float:
        return self._all("disable")

    def stop(self, collect: bool = True) -> dict[str, PerfTotals]:
        sessions, self.sessions = self.sessions, []
        for s in sessions:
            s.interrupt()  # all first: a Ctrl-C while waiting for one leaves none counting
        out, lost = {}, None
        try:
            for s in sessions:
                try:
                    if (totals := s.stop(collect and lost is None)) is not None:
                        out[s.kind] = totals
                except PerfLost as exc:
                    lost = lost or exc
        finally:
            for s in sessions:
                s.close()
        if lost is not None:
            raise lost
        return out
