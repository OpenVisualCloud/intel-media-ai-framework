# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The agent: one measured turn per question through Langflow, its answer time and its split (LLM, MCP tools,
Langflow) from vLLM's histograms and Langflow's spans, and the answer rules. Run one with
``pytest "scenarios/bench/test_90_ask.py::test_ask[T2.1]"``."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from maif_bench import assert_valid, measure, media
from maif_bench.clients import find_flow, load_questions, read_spans, run_flow, searchable
from maif_bench.records import Role
from maif_bench.results import Run

FLOW, WARMUP, QUESTIONS = load_questions(Path(__file__).with_name("data") / "questions.yaml")


@pytest.fixture(scope="module", name="agent")
def agent_fixture(run: Run, clip: media.Clip) -> SimpleNamespace:
    run.require("deterministic")
    if not searchable(run.mcp("video-curation-search", 120.0), run.saved.get("curate.sha256") or clip.sha256):
        pytest.skip("the bench clip is not indexed: run scenarios/bench/test_80_curate.py first")
    lf = run.langflow()
    flow_id = find_flow(lf, FLOW)
    run_flow(lf, flow_id, WARMUP["text"], f"maif-bench-{run.id}-warmup")  # unscored warm-up, unmeasured
    lf.delete_session(f"maif-bench-{run.id}-warmup")
    return SimpleNamespace(lf=lf, flow_id=flow_id)


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q["id"])
def test_ask(run: Run, agent: SimpleNamespace, q: dict[str, str]) -> None:
    session = f"maif-bench-{run.id}-{q['id']}"
    engines: dict[str, Role] = {"llm": "counted", "embed": "product", "rerank": "product"}
    with measure(f"ask.{q['id']}", run, case="ask", units=1, unit="turn", engines=engines) as m:
        sent = time.monotonic()
        try:
            text, run_id = run_flow(agent.lf, agent.flow_id, q["text"], session)
        except (httpx.HTTPError, RuntimeError) as error:
            text, run_id = "", session
            m.fail(f"the turn raised {type(error).__name__}: {error}"[:300])
        last = time.monotonic()
        m.stop()  # quiet at the end waits until vLLM has recorded the last request's histograms
        spans = read_spans(agent.lf, run_id)
        m.data["answer"] = {"question": q["id"], "text": text, "sent_s": sent, "last_byte_s": last}
        m.data["spans"] = spans
        m.data["index_job"] = run.saved.get("curate.job")
        m.expect("llm", requests=sum(s["kind"] == "llm" for s in spans))  # W2: #14's _w2_turn
        m.deliver(1 if text else 0)
    agent.lf.delete_session(session)
    assert_valid(m.record)
