# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Runs queued jobs in the background of the server process.

A job runs while its lease is renewed. Stopping the server abandons running jobs without finishing
them; their leases lapse and they resume, from their last completed unit, on the next claim.
"""

import asyncio
import contextlib
import logging
import socket
import uuid

from pydantic import ValidationError

from .jobs import JobStore, LeaseLost, StoredJob, final_status
from .pipeline import CurationPipeline, FatalJobError, JobCancelled, SourceRequest
from .plan import Plan
from .upstream import MediaCaller, ToolCaller

logger = logging.getLogger(__name__)


def _plan_refusal(error: ValidationError) -> str:
    """Which plan fields failed and why, without the values the plan held."""
    details = error.errors(include_url=False, include_context=False, include_input=False)
    shown = []
    for detail in details[:10]:
        loc = ".".join(str(part) for part in detail["loc"])[:80]
        shown.append(f"{loc}: {detail['msg']}" if loc else detail["msg"])
    more = len(details) - 10
    text = "; ".join(shown) + (f"; ... (+{more} more)" if more > 0 else "")
    return text[:500]


def worker_identity() -> str:
    return f"{socket.gethostname()}:{uuid.uuid4().hex[:12]}"


class Worker:
    # Wiring of the worker's collaborators and limits.
    def __init__(  # pylint: disable=too-many-arguments
        self,
        store: JobStore,
        media: MediaCaller,
        search: ToolCaller,
        *,
        concurrency: int,
        poll_interval_s: float,
        lease_s: float,
        index_timeout_s: float,
        owner: str | None = None,
    ):
        self._store = store
        self._media = media
        self._search = search
        self._concurrency = concurrency
        self._poll_interval_s = poll_interval_s
        self._lease_s = lease_s
        self._index_timeout_s = index_timeout_s
        self.owner = owner or worker_identity()
        self._loop_task: asyncio.Task | None = None
        self._running: set[asyncio.Task] = set()
        self._wake = asyncio.Event()

    def start(self) -> None:
        self._loop_task = asyncio.create_task(self._loop(), name="curation-worker")

    def wake(self) -> None:
        self._wake.set()

    async def stop(self) -> None:
        tasks = [t for t in (self._loop_task, *self._running) if t is not None]
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def _loop(self) -> None:
        while True:
            claimed = False
            if len(self._running) < self._concurrency:
                try:
                    row = await self._store.claim(self.owner, self._lease_s)
                # The database may be briefly unreachable.
                except Exception:  # pylint: disable=broad-exception-caught
                    logger.exception("claiming a curation job failed")
                    row = None
                if row is not None:
                    claimed = True
                    task = asyncio.create_task(self.run_job(row), name=f"curation-{row['job_id']}")
                    self._running.add(task)
                    task.add_done_callback(self._running.discard)
            if not claimed:
                self._wake.clear()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._wake.wait(), self._poll_interval_s)

    async def run_job(self, row: dict) -> dict | None:
        """Run one claimed job to a terminal status. Returns the finished row, or None when the
        lease was lost to another worker."""
        job = StoredJob(self._store, row, self.owner)
        try:
            plan = Plan.model_validate(row["plan"])
        except ValidationError as exc:
            # A job stored under looser limits than today's. Raised here it would leave the lease to
            # lapse and the next claim to fail the same way, for ever; fail it once instead.
            reason = _plan_refusal(exc)
            logger.warning("job %s holds a plan the current limits refuse: %s", job.job_id, reason)
            return await self._finish(job, fatal={"code": "INVALID_PLAN", "message": reason})
        pipeline = CurationPipeline(
            self._media,
            self._search,
            job,
            SourceRequest(row["source_uri"], row["source_sha256"]),
            plan,
            self._index_timeout_s,
        )
        work = asyncio.create_task(pipeline.run())
        heartbeat = asyncio.create_task(self._heartbeat(job, work))
        fatal: dict | None = None
        cancelled = False
        try:
            await work
        except FatalJobError as exc:
            fatal = {"code": exc.code, "message": exc.message}
        except JobCancelled:
            cancelled = True
        except LeaseLost:
            logger.warning("job %s was taken over by another worker", job.job_id)
            return None
        except asyncio.CancelledError:
            if heartbeat.done() and isinstance(heartbeat.exception(), LeaseLost):
                return None
            raise
        # Recorded on the job rather than lost.
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.exception("job %s failed", job.job_id)
            fatal = {"code": "INTERNAL", "message": f"{type(exc).__name__}: {exc}"}
        finally:
            heartbeat.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await heartbeat
        return await self._finish(job, fatal=fatal, cancelled=cancelled)

    async def _finish(self, job: StoredJob, *, fatal: dict | None, cancelled: bool = False) -> dict | None:
        try:
            current = await self._store.get(job.job_id)
            if current is None:
                raise LeaseLost(job.job_id)
            status = final_status(current, fatal=fatal is not None, cancelled=cancelled)
            return await self._store.finish(job.job_id, self.owner, status, fatal)
        except LeaseLost:
            return None

    async def _heartbeat(self, job: StoredJob, work: asyncio.Task) -> None:
        while True:
            await asyncio.sleep(self._lease_s / 3)
            try:
                job.observe(await self._store.renew(job.job_id, self.owner, self._lease_s))
            except LeaseLost:
                work.cancel()
                raise
            # One missed renewal is survivable within the lease.
            except Exception:  # pylint: disable=broad-exception-caught
                logger.exception("renewing the lease of job %s failed", job.job_id)
