# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""manifest.json: what was measured, recorded and never refused (it replaces #14's identity accounts I1-I5).

Start edge: the deployed checkout's commit and dirty state, every measured container (image, argv, allowlisted
env, start time), the models served, the host facts, the perf mode, the product features, the tenant, the bench
source digest and the absences. End edge: restart and OOM counts. ``python -m maif_bench report A B`` diffs them.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess  # nosec B404 - git with argv lists only
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from maif_bench.media import clip_sha256
from maif_bench.readings import total
from maif_bench.records import Engine, to_json
from maif_bench.stack import Container, load_contracts

if TYPE_CHECKING:
    from maif_bench.results import Run

BENCH_ROOT = Path(__file__).resolve().parents[2]  # tests/: the bench sources are src/maif_bench and scenarios/bench


def checkout_state(checkout: Path) -> tuple[str, bool]:
    """(HEAD commit, dirty) of the deployed checkout; ("unknown", False) without git."""

    def git(*args: str) -> str:
        argv = ["git", "-c", f"safe.directory={checkout}", "-C", str(checkout), *args]
        done = subprocess.run(argv, capture_output=True, text=True, timeout=30, check=False)  # nosec B603 B607
        return done.stdout.strip() if done.returncode == 0 else ""

    try:
        return git("rev-parse", "HEAD") or "unknown", bool(git("status", "--porcelain"))
    except (OSError, subprocess.TimeoutExpired):
        return "unknown", False


def bench_digest(root: Path = BENCH_ROOT) -> str:
    """sha256 over the bench's own files (library and scenarios), so two runs show whether the bench changed."""
    digest = hashlib.sha256()
    for path in sorted([*(root / "src/maif_bench").rglob("*"), *(root / "scenarios/bench").rglob("*")]):
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def features(found: tuple[Container, ...], engines: Mapping[str, Any], scraped: tuple[Engine, ...]) -> dict[str, bool]:
    """The product features the suite needs: the curation call log, Florence-2 /metrics, IMF_DETERMINISTIC."""
    contracts = load_contracts()
    by_name = {c.name: c for c in found}
    curation = next((c for c in found if c.service == "media-curation"), None)
    vision = engines.get("vision")
    answered = {e.name for e in scraped if e.error is None and total(e, "vllm:num_requests_running") is not None}
    sampling = [by_name[e.container] for r, e in engines.items() if r in contracts["deterministic_roles"]]
    sampling = [c for c in sampling if "vllm" in c.image]  # the installer's flag is vLLM's; Florence-2 is greedy
    return {
        "call-log": curation is not None and curation.env.get(contracts["call_log_env"]) == "1",
        "florence-metrics": vision is not None and vision.container in answered,
        "deterministic": bool(sampling) and all(contracts["deterministic_arg"] in c.argv for c in sampling),
    }


def perf_version(mode: str) -> str:
    """The version ``decide_mode`` appends to the mode text as ``(perf version X)``, else "unknown"."""
    return found.group(1) if (found := re.search(r"\(perf version ([^)]*)\)$", mode)) else "unknown"


def _write(run: Run, data: dict[str, Any]) -> None:
    path = run.dir / "manifest.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(to_json(data), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_start(run: Run, config: Any, commit: str, dirty: bool, pinned: tuple[int, ...]) -> None:
    absences = list(run.host.absences) + ([f"perf: {run.perf_mode}"] if run.perf_mode.startswith("absent") else [])
    absences += [f"feature {k} is off" for k, on in run.features.items() if not on]
    _write(run, {
        "format": 1, "run": run.id, "started_wall": time.time(),
        "checkout": {"commit": commit, "dirty": dirty},
        "bench_sha256": bench_digest(),
        "containers": [
            {k: getattr(c, k) for k in ("name", "project", "service", "role", "image", "image_id", "started_at",
                                        "restart_count", "oom_killed", "argv", "env", "cpuset")}
            | {"narrowed_cpus": sorted({cpu for cpus in c.narrowed.values() for cpu in cpus})}
            for c in run.measured
        ],  # fmt: skip
        "engines": {r: {"container": e.container, "model": e.model, "max_model_len": e.max_model_len}
                    for r, e in run.engines.items()},  # fmt: skip
        "host": run.host.as_json(), "perf": run.perf_mode, "perf_version": perf_version(run.perf_mode),
        "harness_cpus": list(pinned),
        "features": run.features, "tenant": getattr(config, "agent_tenant", ""), "absences": absences,
        "facts": run.facts, "media": {"clip_sha256": clip_sha256()},
    })  # fmt: skip


def write_end(run: Run) -> None:
    data = json.loads((run.dir / "manifest.json").read_text(encoding="utf-8"))
    end = {}
    for c in run.measured:
        try:
            doc = run.docker.inspect(c.container_id)
            end[c.name] = {"restart_count": int(doc.get("RestartCount") or 0),
                           "oom_killed": bool((doc.get("State") or {}).get("OOMKilled")),
                           "started_at": str((doc.get("State") or {}).get("StartedAt", ""))}  # fmt: skip
        except Exception as exc:  # pylint: disable=broad-exception-caught  # the end edge records, never fails
            end[c.name] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
    media = {**data.get("media", {}), "indexed_sha256": run.saved.get("curate.sha256")}  # what curate indexed
    _write(run, {**data, "media": media, "end": {"wall": time.time(), "containers": end}})
