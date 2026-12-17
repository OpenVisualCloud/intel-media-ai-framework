# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Bind logic of maif_model_selector. Run with `cd ui/langflow && uv run pytest -q`."""

import asyncio

from langchain_core.tools import StructuredTool
from lfx.base.tools.policy_tool import PolicyCheckedTool
from maif_model_selector import AGENT_DECIDES, bind, load_roles  # pyright: ignore[reportMissingImports]
from pydantic import BaseModel

ROLES = {
    "vlm": {
        "models": ["florence2-base"],
        "tools": ["caption_image.options.model_profile", "start_curation.vision_model"],
    },
    "asr": {"models": ["whisper-small"], "tools": ["start_curation.speech_model"]},
    "reranker": {"models": ["bge-reranker-base"], "tools": ["search.model_id"]},
}


class CaptionImageOptions(BaseModel):
    prompt_profile: str | None = None
    model_profile: str | None = None


class CaptionImage(BaseModel):
    image: str
    options: CaptionImageOptions | None = None


class StartCuration(BaseModel):
    source_uri: str
    vision_model: str | None = None
    speech_model: str | None = None


class Search(BaseModel):
    query: str
    model_id: str | None = None


def make(name, schema, calls):
    async def run(**kwargs):
        # lfx's MCP coroutine validates against the server's full schema, as here.
        calls.append((name, schema.model_validate(kwargs).model_dump(exclude_none=True)))
        return "ok"

    return StructuredTool(name=name, description=name, args_schema=schema, coroutine=run)


def tools(calls):
    return [
        make("media_processing-caption_image", CaptionImage, calls),
        make("start_curation", StartCuration, calls),
        make("search", Search, calls),
        make("probe_video", Search, calls),
    ]


def test_binds_hides_and_fills():
    calls = []
    bound = {
        t.name: t
        for t in bind(
            tools(calls), ROLES, {"vlm": "florence2-base", "asr": "whisper-small", "reranker": "bge-reranker-base"}
        )
    }

    caption = bound["media_processing-caption_image"]
    assert "model_profile" not in caption.args_schema.model_fields["options"].annotation.__args__[0].model_fields
    assert "vision_model" not in bound["start_curation"].args_schema.model_fields
    assert "speech_model" not in bound["start_curation"].args_schema.model_fields
    assert "model_id" not in bound["search"].args_schema.model_fields
    assert "model_id" in bound["probe_video"].args_schema.model_fields  # not in the YAML: unchanged

    asyncio.run(caption.ainvoke({"image": "x", "options": {"prompt_profile": "short"}}))
    asyncio.run(caption.ainvoke({"image": "x"}))
    asyncio.run(bound["start_curation"].ainvoke({"source_uri": "u"}))
    asyncio.run(bound["search"].ainvoke({"query": "q"}))
    assert calls == [
        (
            "media_processing-caption_image",
            {"image": "x", "options": {"prompt_profile": "short", "model_profile": "florence2-base"}},
        ),
        ("media_processing-caption_image", {"image": "x", "options": {"model_profile": "florence2-base"}}),
        ("start_curation", {"source_uri": "u", "vision_model": "florence2-base", "speech_model": "whisper-small"}),
        ("search", {"query": "q", "model_id": "bge-reranker-base"}),
    ]


def test_binds_inside_policy_wrapper():
    # Langflow 1.14+ hands components PolicyCheckedTool wrappers around the MCP tools.
    calls, checks = [], []

    async def check():
        checks.append(1)

    wrapped = PolicyCheckedTool(make("search", Search, calls), check)
    bound = bind([wrapped], ROLES, {"reranker": "bge-reranker-base"})[0]
    assert isinstance(bound, PolicyCheckedTool)
    assert "model_id" not in bound.args
    asyncio.run(bound.ainvoke({"query": "q"}))
    assert calls == [("search", {"query": "q", "model_id": "bge-reranker-base"})]
    assert checks == [1]


def test_agent_decides_passes_tools_through():
    original = tools([])
    assert bind(original, ROLES, {"vlm": AGENT_DECIDES, "asr": AGENT_DECIDES, "reranker": AGENT_DECIDES}) == original


def test_load_roles_ignores_missing_or_malformed_yaml(tmp_path):
    path = tmp_path / "model_list.yaml"
    assert load_roles(path) == {}
    for text in ("", "- a list\n", "roles: [vlm]\n"):
        path.write_text(text, encoding="utf-8")
        assert load_roles(path) == {}
    path.write_text("roles:\n  vlm: {models: [m]}\n", encoding="utf-8")
    assert load_roles(path) == {"vlm": {"models": ["m"]}}
