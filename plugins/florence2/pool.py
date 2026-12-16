# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""How the Florence-2 server splits the CPUs it may use among its worker processes (standard library only).

One generation keeps only a few cores busy: many threads barely speed up a single image.
Worker processes, each with its own model on its own few CPUs, caption that many images at once.
"""

from __future__ import annotations

import concurrent.futures
import concurrent.futures.process
import time
from collections.abc import Iterable
from typing import Any

CPUS_PER_WORKER = 4
GIB = 2**30
WORKER_BYTES = 2 * GIB  # a worker peaked at 1.44 GB in a 64-image burst; the rest is headroom for longer beams
SERVER_BYTES = 1 * GIB  # the routing process and the page cache of the model files
DEFAULT_LIMIT = 32 * GIB  # docker-compose.florence2.yml; used where the limit cannot be read (cgroup v1)
AVAILABLE_SHARE = 2  # use at most 1/2 of the host's MemAvailable: the other engines may still be loading


def parse_cpulist(text: str) -> list[int]:
    """CPU ids from a cpulist such as "0-63,128-191" (the form VLLM_CPU_OMP_THREADS_BIND takes)."""
    out: list[int] = []
    for part in text.replace(" ", "").split(","):
        if part:
            first, _, last = part.partition("-")
            out.extend(range(int(first), int(last or first) + 1))
    return out


def memory_available(meminfo: str | None) -> int | None:
    """Bytes of MemAvailable in the text of /proc/meminfo; None where it is not given."""
    for line in (meminfo or "").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return None


def memory_workers(limit: str | None, available: int | None = None) -> int:
    """How many workers fit the container's memory limit (the text of cgroup v2 memory.max) and a share of the
    host's free memory (``available`` bytes, when known), at least one.

    The limit alone is not enough: it is what Docker may give, not what the host has left, and a worker
    that no longer fits is killed by the host's OOM killer, which may pick another engine instead.
    """
    text = (limit or "").strip()
    room = int(text) if text.isdigit() else DEFAULT_LIMIT
    if available is not None:
        room = min(room, available // AVAILABLE_SHARE)
    return max(1, (room - SERVER_BYTES) // WORKER_BYTES)


LOADED: dict[str, Any] = {}  # in a worker process: the barrier its initializer announced itself at


def announce_loaded(barrier: Any) -> None:
    """In a worker's initializer, once its model is loaded: keep the barrier (a spawn-context Barrier of the
    pool's size) for ``_hold``."""
    LOADED["barrier"] = barrier


def _hold(timeout: float) -> None:
    LOADED["barrier"].wait(timeout)


def wait_until_loaded(pool: concurrent.futures.ProcessPoolExecutor, workers: int, timeout: float) -> None:
    """Return once ``workers`` worker processes have each run their initializer and announced it.

    The workers start only as work arrives, and an idle one takes any task: a task answered by one worker
    shows nothing of the others. So a task per worker waits at the barrier until all of them are there.
    Raises BrokenProcessPool as soon as an initializer fails, and TimeoutError after ``timeout`` seconds.
    """
    futures = [pool.submit(_hold, timeout) for _ in range(workers)]
    deadline = time.monotonic() + timeout
    while True:
        done, waiting = concurrent.futures.wait(futures, 1.0, concurrent.futures.FIRST_EXCEPTION)
        for future in done:
            future.result()
        if not waiting:
            return
        # A worker whose initializer failed exits; the executor does not always mark the pool broken while the
        # others wait at the barrier, so look at the processes too, and stop the ones left waiting.
        processes = list((getattr(pool, "_processes", None) or {}).values())
        if dead := [p for p in processes if p.exitcode is not None]:
            for process in processes:
                if process.exitcode is None:
                    process.terminate()
            raise concurrent.futures.process.BrokenProcessPool(
                f"a worker exited with code {dead[0].exitcode} while loading its model"
            )
        if time.monotonic() >= deadline:
            raise TimeoutError(f"the workers did not all load their model within {timeout:.0f} s")


def worker_cpus(cpus: Iterable[int], max_workers: int) -> list[list[int]]:
    """Contiguous CPU slices, one per worker: a worker per CPUS_PER_WORKER CPUs, at most ``max_workers``, at
    least one; the CPUs left over go one each to the first slices."""
    ordered = sorted(set(cpus))
    if not ordered:
        raise ValueError("no CPUs to split")
    workers = max(1, min(max_workers, len(ordered) // CPUS_PER_WORKER))
    size, extra = divmod(len(ordered), workers)
    out, start = [], 0
    for i in range(workers):
        end = start + size + (1 if i < extra else 0)
        out.append(ordered[start:end])
        start = end
    return out
