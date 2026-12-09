# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A stored plan the current limits refuse fails its job once, instead of failing every claim."""

from typing import cast

import pytest

from curation.jobs import JobStore
from curation.upstream import ToolCaller
from curation.worker import Worker

OLD_PLAN = {"frames": {"mode": "interval", "interval_ns": 1}, "caption": {}}


class RecordingStore:
    def __init__(self):
        self.finished: list[tuple] = []

    async def get(self, job_id):
        return {"job_id": job_id, "indexed": 0, "failed": 0, "error_count": 0}

    async def finish(self, job_id, owner, status, fatal):
        self.finished.append((job_id, status, fatal))
        return {"job_id": job_id, "status": status}


@pytest.mark.security
async def test_a_job_stored_with_an_out_of_bound_plan_is_finished_failed():
    store = RecordingStore()
    worker = Worker(
        cast(JobStore, store),
        cast(ToolCaller, None),
        cast(ToolCaller, None),
        concurrency=1,
        poll_interval_s=1,
        lease_s=30,
        index_timeout_s=60,
    )
    row = {
        "job_id": "cur_old",
        "tenant": "local",
        "classification": "internal",
        "source_uri": "workspace://inputs/clip.mp4",
        "source_sha256": "a" * 64,
        "plan": OLD_PLAN,
        "completed_units": [],
        "cancel_requested": False,
    }
    finished = await worker.run_job(row)
    assert finished is not None
    assert len(store.finished) == 1
    job_id, status, fatal = store.finished[0]
    assert (job_id, status) == ("cur_old", "failed")
    assert fatal["code"] == "INVALID_PLAN"
    assert "interval_ns" in fatal["message"]
