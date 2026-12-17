# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Curation of the 90 s clip until fully searchable: the job's time, the first moment searchable and the split by
stage (from the curation call log), the stack's CPU work per second of video, and the index's moments (WER and
coverage). The asset is kept for search and ask."""

from __future__ import annotations

import time

from maif_bench import assert_valid, measure, media
from maif_bench.clients import call_lines, call_ok, caption_counts, job_record, read_moments
from maif_bench.records import Role
from maif_bench.results import Missing, Run
from maif_tests.wait import poll_curation_job

JOB_TIMEOUT_S = 1800.0
# Plan full detects objects, with a model the default install leaves out (AGPL-3.0).
NO_DETECTOR = (
    "media-processing serves no detect_objects, which plan full needs; fix: make -C mcp-servers/media-processing "
    "prepare-models MODELS=ultralytics, then docker compose -f mcp-servers/docker-compose.yaml restart media-processing"
)


def test_curate(run: Run, fresh_clip: media.Staged, cleanup, reference) -> None:  # noqa: ANN001  # maif_tests Cleanup, the reference fixture
    run.require("call-log")  # first searchable, the stage split and the foreign-job check need it
    if "detect_objects" not in run.mcp("media-processing", 30.0).list_tools():
        raise Missing(NO_DETECTOR)
    cur = run.mcp("media-curation", 120.0)
    engines: dict[str, Role] = {"vision": "product", "asr": "product", "embed": "product"}
    with measure("curate", run, case="curate", units=fresh_clip.duration_s, unit="video-s", engines=engines) as m:
        submitted = time.time()
        started = call_ok(cur, "start_curation", {"source_uri": fresh_clip.uri, "source_sha256": fresh_clip.sha256,
                                                  "classification": "public", "plan": "full"})  # fmt: skip
        job_id = str(started["job_id"])
        cleanup.add("cancel a running job", lambda: cur.call("cancel_curation_job", {"job_id": job_id}))
        if started.get("deduplicated"):
            m.fail("start_curation deduplicated: no fresh curation ran")
        else:
            job = poll_curation_job(cur, job_id, timeout_s=JOB_TIMEOUT_S, poll_s=1.0)
            m.stop()  # the block ends at the job's terminal state
            calls = call_lines(run.docker.logs(run.container("media-curation"), submitted - 2.0))
            m.data["job"] = job_record(job, submitted, fresh_clip.sha256)
            m.data["calls"] = calls  # every job's lines: the foreign-job check
            m.data["wall_minus_mono"] = time.time() - time.monotonic()
            sent, returned = caption_counts([c for c in calls if c.get("job") == job_id])
            m.data |= {"captions_sent": sent, "captions_returned": returned}
            if job["status"] == "succeeded":
                run.save("curate.job", job_id)  # search and ask copy it: only a run that built the index has one
                run.save("curate.sha256", fresh_clip.sha256)  # the id search and ask look for
                m.deliver(fresh_clip.duration_s)
            else:
                m.fail(f"the curation job ended {job['status']}")
    vcs = run.mcp("video-curation-search", 120.0)
    run.save("curate.moments", read_moments(vcs, fresh_clip.sha256, fresh_clip.duration_s))
    assert_valid(m.record)
