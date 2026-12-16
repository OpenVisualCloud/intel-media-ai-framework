# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The worker CPU slices of the Florence-2 server.

Standard library only: python3 -I -m unittest discover -s plugins/florence2/tests -t plugins/florence2
"""

from __future__ import annotations

import concurrent.futures
import logging
import multiprocessing
import time
import unittest
from concurrent.futures.process import BrokenProcessPool
from typing import Any

from pool import GIB, announce_loaded, memory_available, memory_workers, parse_cpulist, wait_until_loaded, worker_cpus


def _slow_load(barrier: Any, count: Any, delays: Any) -> None:
    """A worker initializer: the first worker loads at once, the others take seconds."""
    time.sleep(delays.get())
    with count.get_lock():
        count.value += 1
    announce_loaded(barrier)


def _failing_load(barrier: Any, count: Any, delays: Any) -> None:
    if delays.get():
        # The failure is the point of the test. The worker has no logging handler, so concurrent.futures'
        # "Exception in initializer" traceback would reach stderr through logging's lastResort and read as a
        # failed run; a handler of its own keeps it out.
        logging.getLogger("concurrent.futures").addHandler(logging.NullHandler())
        raise RuntimeError("no model")
    announce_loaded(barrier)


class WaitUntilLoadedTest(unittest.TestCase):
    def _start(self, load: Any, delays: list[float]) -> tuple[Any, Any]:
        spawn = multiprocessing.get_context("spawn")
        queue, barrier, count = spawn.Queue(), spawn.Barrier(len(delays)), spawn.Value("i", 0)
        for delay in delays:
            queue.put(delay)
        pool = concurrent.futures.ProcessPoolExecutor(
            len(delays), mp_context=spawn, initializer=load, initargs=(barrier, count, queue)
        )
        self.addCleanup(pool.shutdown, cancel_futures=True)
        return pool, count

    def test_returns_only_once_every_worker_has_loaded(self) -> None:
        pool, count = self._start(_slow_load, [0, 3, 3, 3])
        wait_until_loaded(pool, 4, timeout=60)
        self.assertEqual(count.value, 4)

    def test_a_worker_that_fails_to_load_breaks_the_wait(self) -> None:
        pool, _ = self._start(_failing_load, [0, 1])
        with self.assertRaises(BrokenProcessPool):
            wait_until_loaded(pool, 2, timeout=60)

    def test_gives_up_after_the_timeout(self) -> None:
        pool, _ = self._start(_slow_load, [0, 8])
        with self.assertRaises(TimeoutError):
            wait_until_loaded(pool, 2, timeout=2)


class WorkerCpusTest(unittest.TestCase):
    def test_four_cpus_per_worker(self) -> None:
        self.assertEqual(worker_cpus(range(16), 15), [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]])

    def test_at_most_the_workers_the_memory_holds(self) -> None:
        slices = worker_cpus(range(128), 15)
        self.assertEqual(len(slices), 15)
        self.assertEqual(sorted(c for s in slices for c in s), list(range(128)))

    def test_left_over_cpus_go_to_the_first_slices(self) -> None:
        self.assertEqual([len(s) for s in worker_cpus(range(10), 15)], [5, 5])
        self.assertEqual([len(s) for s in worker_cpus(range(18), 15)], [5, 5, 4, 4])

    def test_fewer_cpus_than_one_worker_needs_still_give_one_worker(self) -> None:
        self.assertEqual(worker_cpus([7, 3], 15), [[3, 7]])

    def test_cpu_lists_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(worker_cpus([130, 2, 129, 3, 2, 131, 128, 1, 0], 15), [[0, 1, 2, 3], [128, 129, 130, 131]])

    def test_no_cpus_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            worker_cpus([], 15)

    def test_cpulists_parse_like_vllms(self) -> None:
        self.assertEqual(parse_cpulist("0-3,8,10-11"), [0, 1, 2, 3, 8, 10, 11])
        self.assertEqual(parse_cpulist(""), [])

    def test_the_memory_limit_bounds_the_workers(self) -> None:
        self.assertEqual(memory_workers(str(32 * GIB)), 15)
        self.assertEqual(memory_workers(str(8 * GIB)), 3)
        self.assertEqual(memory_workers(str(1 * GIB)), 1)
        self.assertEqual(memory_workers("max\n"), 15)  # no limit: the compose file's 32 GB
        self.assertEqual(memory_workers(None), 15)

    def test_the_memory_the_host_has_free_bounds_the_workers_too(self) -> None:
        # Half of what is available, since the other engines may still be loading: (16 - 1) // 2 = 7.
        self.assertEqual(memory_workers(str(32 * GIB), 32 * GIB), 7)
        self.assertEqual(memory_workers(str(8 * GIB), 64 * GIB), 3)  # the limit is the smaller bound
        self.assertEqual(memory_workers(str(32 * GIB), 1 * GIB), 1)
        self.assertEqual(memory_workers(str(32 * GIB), None), 15)  # not readable: the limit alone

    def test_memory_available_is_read_from_meminfo(self) -> None:
        self.assertEqual(memory_available("MemTotal: 9 kB\nMemAvailable:   2048 kB\n"), 2048 * 1024)
        self.assertIsNone(memory_available("MemTotal: 9 kB\n"))
        self.assertIsNone(memory_available(None))


if __name__ == "__main__":
    unittest.main()
