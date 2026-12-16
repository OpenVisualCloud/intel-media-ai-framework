# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""``open_run``: one run folder, the host lock, the refusals, the manifest, harness pinning and the 1 Hz sampler.

The run is what every block reads and appends to (measure.Bench). Results go to ``<root>/<UTC>_<commit7>[-dirty]/``:
manifest.json, records.jsonl ("block" and "data" lines), readings.jsonl.gz, series.jsonl.gz and report.md.
"""

from __future__ import annotations

import fcntl
import gzip
import json
import os
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from maif_bench import manifest, readings, stack
from maif_bench.host import (
    HostFacts,
    Roots,
    cgroup_fstype,
    cgroup_of,
    host_view,
    pin_harness,
    read,
    read_host,
)
from maif_bench.perf import Perf, decide_mode
from maif_bench.records import Engine, PerfTotals, Reading, Record, RunFacts, to_json
from maif_bench.report import report
from maif_tests.clients import Langflow, McpClient

LOCKS = (Path("/run/lock/maif-bench.lock"), Path("/tmp/maif-bench.lock"))  # nosec B108 - a shared lock, mode 0666
FEATURE_FIX = {
    "call-log": "media-curation runs without CURATION_CALL_LOG=1; fix: IMF_CALL_LOG=1 ./installation.sh",
    "florence-metrics": "the vision engine has no /metrics; fix: re-run ./installation.sh (Florence-2 /metrics)",
    "deterministic": "the sampling engines do not decode at temperature 0; fix: IMF_DETERMINISTIC=1 ./installation.sh",
}


class Refused(Exception):
    """open_run will not measure here (exit 4 from the session fixture)."""


class Missing(AssertionError):
    """A required product feature or engine is missing: the case fails (exit 1) with the fix."""


def _open_lock(path: Path) -> int:
    """Open the lock file; create it (mode 0666) only when it is missing, never an existing one: with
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


def take_lock(paths: tuple[Path, ...] = LOCKS) -> int:
    """One lock per host, exclusive: the first path whose directory works, mode 0666 so every user shares it."""
    for path in paths:
        try:
            fd = _open_lock(path)
        except FileNotFoundError:
            continue  # the directory is missing: the next path
        except OSError as exc:
            if path.exists():  # a lock that exists but cannot be opened is not a reason to take another one
                raise Refused(f"the lock file {path} exists but cannot be opened ({exc.strerror})") from None
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise Refused(f"another benchmark or e2e session holds {path}; wait for it to finish") from None
        return fd
    raise Refused(f"no lock file can be created at {' or '.join(map(str, paths))}")


@dataclass
class Run:  # pylint: disable=too-many-instance-attributes
    """One benchmark run: what the blocks read (measure.Bench) and the helpers the cases use."""

    id: str
    dir: Path
    endpoints: Any  # #20's plugin Stack: MCP and Langflow URLs, health-checked once
    measured: tuple[stack.Container, ...]
    host: HostFacts
    facts: RunFacts
    engines: dict[str, stack.Engine]
    features: dict[str, bool]
    perf_mode: str
    perf_prefix: tuple[str, ...] | None
    roots: Roots = field(default_factory=Roots)
    docker: stack.DockerApi = field(default_factory=stack.DockerApi)
    seq: int = 0
    saved: dict[str, Any] = field(default_factory=dict)

    def engine(self, role: str) -> stack.Engine:
        if role not in self.engines:
            raise Missing(f"no deployed engine serves the {role} role; fix: re-run ./installation.sh")
        return self.engines[role]

    def container(self, service: str) -> str:
        return next(c.name for c in self.measured if c.service == service)

    def mcp(self, service: str, timeout_s: float = 600.0) -> McpClient:
        return McpClient(self.endpoints.require(service).mcp_url, timeout_s=timeout_s)

    def langflow(self) -> Langflow:
        config = self.endpoints.config
        client = Langflow(self.endpoints.require("langflow").url, config.langflow_api_key)
        client.login()
        return client

    def require(self, feature: str) -> None:
        if not self.features.get(feature):
            raise Missing(f"required product feature {feature} is off: {FEATURE_FIX[feature]}")

    def _line(self, name: str, obj: dict[str, Any]) -> None:
        with (self.dir / name).open("a", encoding="utf-8") as out:
            out.write(json.dumps(to_json(obj), sort_keys=True) + "\n")

    def save(self, name: str, data: Any) -> None:
        """A "data" line of records.jsonl (moments, subtitles, the curated job), also kept in ``saved``."""
        self.saved[name] = data
        self._line("records.jsonl", {"kind": "data", "name": name, "data": data})

    # measure.Bench
    def reading(self, threads: tuple[str, ...] = ()) -> Reading:
        return readings.read_edge(self.roots, self.facts.stack, None, os.getpid(), threads)

    def scrape(self) -> tuple[Engine, ...]:
        return readings.scrape({c.name: c.metrics_url for c in self.measured if c.metrics_url})

    def perf(self) -> Perf | None:
        if self.perf_prefix is None:
            return None
        cgroups = tuple(sorted(set(self.facts.stack.values())))
        return Perf(self.perf_prefix, cgroups, self.host.imc_events, self.host.imc_instances)

    def append(self, record: Record, r0: Reading, r1: Reading, perf: Mapping[str, PerfTotals]) -> int:
        seq, self.seq = self.seq, self.seq + 1
        r0, r1 = readings.compact(r0, r1)
        self._line("records.jsonl", {"kind": "block", **to_json(replace(record, seq=seq))})
        with gzip.open(self.dir / "readings.jsonl.gz", "at", encoding="utf-8") as out:
            out.write(json.dumps(to_json({"seq": seq, "r0": r0, "r1": r1, "perf": perf}), sort_keys=True) + "\n")
        return seq


def _check_host(roots: Roots, found: tuple[stack.Container, ...], docs: dict[str, Any]) -> None:
    mounts = read(roots.proc / "mounts") or ""
    pids = {c.name: (int((docs[c.name].get("State") or {}).get("Pid") or 0), c.container_id) for c in found}
    if why := host_view(roots, pids, cgroup_fstype(mounts)):
        raise Refused(f"this process cannot measure the host: {why}")
    own = cgroup_of(read(roots.proc / str(os.getpid()) / "cgroup"))
    _, _, daemons = readings.scan(roots, {}, os.getpid())
    if shared := stack.shared_cgroups(found, daemons, own):
        raise Refused(
            "containers have no cgroup of their own (" + "; ".join(shared) + "); run Docker with systemd cgroup "
            "delegation, so per-container numbers mean something"
        )


@contextmanager
def open_run(endpoints: Any, root: Path, *, restart_stack: bool = False, roots: Roots | None = None,
             docker: stack.DockerApi | None = None) -> Iterator[Run]:  # fmt: skip
    """Lock, refuse a host it cannot measure, optionally restart the stack, decide perf, write the manifest's
    start edge, pin the harness, start the sampler; at close the end edge and report.md."""
    roots, docker = roots or Roots(), docker or stack.DockerApi()
    lock = take_lock(LOCKS)  # read at call time, so a test's LOCKS applies
    relays: stack.Relays | None = None
    try:
        if running := stack.bench_running(docker):
            raise Refused(f"#14's benchmark is running ({', '.join(running)}); wait for it to finish")
        found, docs = stack.discover(docker, roots)
        _check_host(roots, found, docs)
        if restart_stack:
            stack.restart(docker, found)
            found, docs = stack.discover(docker, roots)
            _check_host(roots, found, docs)
        relays = stack.Relays(docker)
        found = relays.attach(found, docs)
        host = read_host(roots)
        prefix, perf_mode = decide_mode(host.perf_event_paranoid)
        commit, dirty = manifest.checkout_state(endpoints.config.checkout)
        run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}_{commit[:7]}{'-dirty' if dirty else ''}"
        folder = root / run_id
        folder.mkdir(parents=True, exist_ok=False)
        engines = stack.engines(found, docs)
        urls = {c.name: c.metrics_url for c in found if c.metrics_url}
        roles = {r: e.container for r, e in engines.items()}
        facts = RunFacts(len(host.online_cpus), {c.name: c.cgroup for c in found}, roles, tuple(urls))
        features = manifest.features(found, engines, readings.scrape(urls))
        run = Run(run_id, folder, endpoints, found, host, facts, engines, features, perf_mode, prefix, roots, docker)
        taken = {cpu for c in found if c.name in facts.engines.values() for cpus in c.narrowed.values() for cpu in cpus}
        pinned, why = pin_harness(host, taken)
        if why:
            run.host = replace(host, absences=(*host.absences, f"harness: {why}"))
        manifest.write_start(run, endpoints.config, commit, dirty, pinned)
        sampler = readings.Sampler(folder / "series.jsonl.gz", roots, facts.stack, urls)
        sampler.start()
        try:
            yield run
        finally:
            sampler.stop()
            manifest.write_end(run)
            try:
                report(folder)
            except Exception as exc:  # pylint: disable=broad-exception-caught  # the records stay; report again later
                print(f"maif_bench: report.md not written ({type(exc).__name__}: {exc}); "
                      f"run: python -m maif_bench report {folder}", file=sys.stderr)  # fmt: skip
    finally:
        try:
            if relays:
                relays.close()
        finally:
            os.close(lock)
