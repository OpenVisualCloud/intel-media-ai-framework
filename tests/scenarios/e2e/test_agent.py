# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Ask the Langflow agent, through the demo UI, to index a staged video."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Any

import pytest

from maif_tests.clients import AgentTurn
from maif_tests.expect import ok, strip_think
from maif_tests.media import StagedInput
from maif_tests.wait import purge_content, searchable

VIDEO = "h264-drawn-digits-2f.mp4"
PROMPT = "Index the video {name} from the workspace"
JOB_ID = re.compile(r"\bcur_[A-Za-z0-9_-]+\b")
# What the flow passes to start_curation (ui/langflow/flows/Default_Media_Curation_Flow.json). It names no
# tenant, so the job runs in the server's default tenant.
FLOW_PLAN = "frames-captioned"
FLOW_CLASSIFICATION = "internal"

pytestmark = [pytest.mark.agent, pytest.mark.slow]


@dataclass(frozen=True)
class AgentRun:
    staged: StagedInput
    shown_video: dict[str, Any]
    turn: AgentTurn
    answer: str
    job: dict[str, Any] | None


def _jobs_of(mcp, staged: StagedInput, answer: str) -> dict[str, dict[str, Any]]:
    """``{job id: job}`` for the jobs the answer names that curate ``staged``."""
    jobs = {}
    for job_id in dict.fromkeys(JOB_ID.findall(answer)):
        call = mcp.curation.call("get_curation_job", {"job_id": job_id})
        job = call.structured if not call.is_error and isinstance(call.structured, dict) else {}
        if job.get("source_uri") == staged.uri:
            jobs[job_id] = dict(job)
    return jobs


def _active_job(mcp, staged: StagedInput) -> str:
    """The id of the job curating ``staged`` when the answer named none.

    There is no tool to list jobs, but start_curation with the flow's own arguments returns the active job for
    them. When none is active it starts one, still queued, which the caller cancels at once.
    """
    args = {
        "source_uri": staged.uri,
        "source_sha256": staged.sha256,
        "classification": FLOW_CLASSIFICATION,
        "plan": FLOW_PLAN,
    }
    return str(ok(mcp.curation.call("start_curation", args))["job_id"])


@pytest.fixture(scope="module", name="agent_run")
def agent_run_fixture(stack, workspace, mcp, media, agent, langflow, module_cleanup) -> AgentRun:
    """One agent turn. The flow curates into the default tenant, so cleanup stops its job and deletes it."""
    tenant = stack.config.agent_tenant
    fixture = media(VIDEO)
    content_id = fixture.content_id
    if searchable(mcp.search, content_id, tenant):
        pytest.fail(
            f"{VIDEO} ({content_id}) is already indexed in tenant {tenant!r}, so the agent would not curate it; "
            f"fix: delete_content it from {tenant!r} on video-curation-search and re-run",
            pytrace=False,
        )

    staged = workspace.stage(fixture, module_cleanup)
    job_ids: list[str] = []
    module_cleanup.add(
        f"stop the curation of {staged.name}, then delete_content {content_id} in {tenant}",
        lambda: purge_content(mcp.search, mcp.curation, content_id, tenant, job_ids or [_active_job(mcp, staged)]),
    )
    shown = agent.video_info()
    session_id = f"maif-agent-{uuid.uuid4().hex[:8]}"
    module_cleanup.add(f"delete Langflow session {session_id}", lambda: langflow.delete_session(session_id))

    turn = agent.run(PROMPT.format(name=staged.name), session_id)
    answer = strip_think(turn.answer)
    jobs = _jobs_of(mcp, staged, answer)
    job_ids.extend(jobs)
    return AgentRun(staged, shown, turn, answer, next(iter(jobs.values()), None))


def test_agent_answers_about_the_staged_video(agent_run: AgentRun) -> None:
    assert agent_run.shown_video.get("name") == agent_run.staged.name, f"demo UI shows {agent_run.shown_video}"
    assert agent_run.turn.error is None, f"the demo UI stream sent an error event: {agent_run.turn.error}"
    assert agent_run.answer, "the agent returned an empty answer"


@pytest.mark.quality
def test_agent_started_curation_of_the_staged_video(agent_run: AgentRun) -> None:
    assert agent_run.job is not None, (
        f"the answer names no curation job of {agent_run.staged.uri}: {agent_run.answer!r}"
    )
