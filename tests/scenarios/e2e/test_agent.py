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

VIDEO = "h264-drawn-digits-2f.mp4"
PROMPT = "Index the video {name} from the workspace"
JOB_ID = re.compile(r"\bcur_[A-Za-z0-9_-]+\b")

pytestmark = [pytest.mark.agent, pytest.mark.slow]


@dataclass(frozen=True)
class AgentRun:
    staged: StagedInput
    shown_video: dict[str, Any]
    turn: AgentTurn
    answer: str
    job: dict[str, Any] | None


@pytest.fixture(scope="module", name="agent_run")
def agent_run_fixture(stack, workspace, mcp, media, agent, langflow, module_cleanup) -> AgentRun:
    """One agent turn. The flow curates into the default tenant, so cleanup deletes the video from it."""
    tenant = stack.config.agent_tenant
    fixture = media(VIDEO)
    content_id = fixture.content_id
    state = ok(mcp.search.call("get_index_state", {"content_id": content_id, "tenant": tenant}))
    if any(a.get("content_id") == content_id and int(a.get("searchable") or 0) for a in state.get("assets") or []):
        pytest.fail(
            f"{VIDEO} ({content_id}) is already indexed in tenant {tenant!r}, so the agent would not curate it; "
            f"fix: delete_content it from {tenant!r} on video-curation-search and re-run",
            pytrace=False,
        )

    staged = workspace.stage(fixture, module_cleanup)
    shown = agent.video_info()
    session_id = f"maif-agent-{uuid.uuid4().hex[:8]}"
    module_cleanup.add(f"delete Langflow session {session_id}", lambda: langflow.delete_session(session_id))
    module_cleanup.add(
        f"delete_content {content_id} in {tenant}",
        lambda: ok(mcp.search.call("delete_content", {"content_id": content_id, "tenant": tenant})),
    )

    turn = agent.run(PROMPT.format(name=staged.name), session_id)
    answer = strip_think(turn.answer)
    job = None
    if match := JOB_ID.search(answer):
        job_id = match.group(0)
        module_cleanup.add(
            f"cancel_curation_job {job_id}", lambda: ok(mcp.curation.call("cancel_curation_job", {"job_id": job_id}))
        )
        call = mcp.curation.call("get_curation_job", {"job_id": job_id})
        job = None if call.is_error else dict(call.structured)
    return AgentRun(staged, shown, turn, answer, job)


def test_agent_answers_about_the_staged_video(agent_run: AgentRun) -> None:
    assert agent_run.shown_video.get("name") == agent_run.staged.name, f"demo UI shows {agent_run.shown_video}"
    assert agent_run.turn.error is None, f"the demo UI stream sent an error event: {agent_run.turn.error}"
    assert agent_run.answer, "the agent returned an empty answer"


@pytest.mark.quality
def test_agent_started_curation_of_the_staged_video(agent_run: AgentRun) -> None:
    assert agent_run.job is not None, f"the answer names no existing curation job: {agent_run.answer!r}"
    assert agent_run.job.get("source_uri") == agent_run.staged.uri, f"the job curates another video: {agent_run.job}"
