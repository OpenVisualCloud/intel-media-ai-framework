# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Every advertised tool, argument and result field must describe itself.

The schemas in search/contracts.py are the only text a calling model receives before it picks a tool
and fills in its arguments, so an undescribed field is a silent tool-selection hazard rather than a
documentation gap. These tests run against an in-process FastMCP client, which is exactly what a
remote client sees, and never open a database connection.
"""

import asyncio
import re

import pytest
from fastmcp import Client

from search import search as search_module
from search import search_server

# Storage vocabulary that must not reach a calling model. `video_event` is excluded: it is also a
# legitimate advertised source_type value.
INTERNAL_IDENTIFIERS = ("fusion_chunk", "text_observation", "source_asset", "artifact_ref")

REQUIRED_ANNOTATIONS = ("read_only_hint", "destructive_hint", "idempotent_hint", "open_world_hint")


def _advertised_tools():
    async def collect():
        async with Client(search_server.mcp) as client:
            return await client.list_tools()

    return asyncio.run(collect())


TOOLS = {tool.name: tool for tool in _advertised_tools()}
TOOL_NAMES = sorted(TOOLS)


def _resolve(schema: dict, defs: dict) -> dict:
    """Follow a $ref or a single-branch anyOf to the schema that carries the real field list."""
    if "$ref" in schema:
        return defs.get(schema["$ref"].rsplit("/", 1)[-1], {})
    branches = [b for b in schema.get("anyOf", []) if b.get("type") != "null"]
    if len(branches) == 1:
        return _resolve(branches[0], defs)
    return schema


def _unwrap_output(schema: dict) -> dict:
    """FastMCP wraps a non-object return in {"result": ...}; the wrapper itself is generated."""
    if schema.get("x-fastmcp-wrap-result"):
        return schema["properties"]["result"]
    return schema


def _described_properties(schema: dict) -> dict[str, dict]:
    """Collect every property a client could read, walking into nested models and array items."""
    defs = schema.get("$defs", {})
    collected: dict[str, dict] = {}
    seen: set[int] = set()

    def walk(node: dict, prefix: str) -> None:
        node = _resolve(node, defs)
        if id(node) in seen:
            return
        seen.add(id(node))
        if "items" in node:
            walk(node["items"], prefix)
            return
        for name, prop in node.get("properties", {}).items():
            path = f"{prefix}{name}"
            collected[path] = prop
            target = _resolve(prop, defs)
            if target is not prop or "items" in prop:
                walk(prop, f"{path}.")

    walk(schema, "")
    return collected


def _description(prop: dict, defs: dict) -> str:
    """A $ref target's own description counts; pydantic's generated `title` never does."""
    return (prop.get("description") or _resolve(prop, defs).get("description") or "").strip()


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_every_advertised_argument_carries_a_description(name):
    schema = TOOLS[name].input_schema
    defs = schema.get("$defs", {})
    undescribed = [arg for arg, prop in schema.get("properties", {}).items() if not _description(prop, defs)]
    assert not undescribed, f"{name} advertises arguments with no description: {undescribed}"


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_every_advertised_result_field_carries_a_description(name):
    tool = TOOLS[name]
    assert tool.output_schema, f"{name} advertises no outputSchema"
    payload = _unwrap_output(tool.output_schema)
    payload.setdefault("$defs", tool.output_schema.get("$defs", {}))

    properties = _described_properties(payload)
    assert properties, f"{name} advertises an opaque result: {tool.output_schema}"

    defs = payload["$defs"]
    undescribed = [path for path, prop in properties.items() if not _description(prop, defs)]
    assert not undescribed, f"{name} advertises result fields with no description: {undescribed}"


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_every_tool_describes_itself(name):
    tool = TOOLS[name]
    assert (tool.description or "").strip(), f"{name} has no description"
    assert (tool.title or "").strip(), f"{name} has no title"

    assert tool.description is not None
    leaked = [term for term in INTERNAL_IDENTIFIERS if term in tool.description]
    assert not leaked, f"{name} leaks storage vocabulary into its description: {leaked}"


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_every_tool_declares_its_side_effects(name):
    annotations = TOOLS[name].annotations
    assert annotations is not None, f"{name} declares no annotations"
    missing = [hint for hint in REQUIRED_ANNOTATIONS if getattr(annotations, hint) is None]
    assert not missing, f"{name} leaves behaviour hints unset: {missing}"


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_nanosecond_arguments_advertise_their_unit(name):
    """The unit is unguessable and a seconds-valued range returns an empty result, not an error."""
    schema = TOOLS[name].input_schema
    defs = schema.get("$defs", {})
    silent = [
        arg
        for arg, prop in schema.get("properties", {}).items()
        if arg.endswith("_ns") and "nanosecond" not in _description(prop, defs).lower()
    ]
    assert not silent, f"{name} advertises time arguments without their unit: {silent}"


def test_server_advertises_instructions():
    async def instructions():
        async with Client(search_server.mcp) as client:
            return client.instructions

    assert (asyncio.run(instructions()) or "").strip(), "server advertises no instructions"


# Wordings that state the exclusion outright. The description of the text a query is matched against
# has to do more than omit speech: a caller reading it needs to learn that visual text is all it is.
SPEECH_EXCLUDED_WORDINGS = (
    "speech is not part of it",
    "carries no speech",
    "visual description only",
)

# The claim that speech is folded into one text with the visual description. This is false
# anywhere it appears, because it steers a caller away from the transcript_segment moments that hold
# what was said and toward reporting the words as absent from the asset.
SPEECH_FUSED_INTO_VISUAL_TEXT_CLAIMS = (
    "and any transcript overlapping",
    "and any overlapping speech",
    "plus any transcript overlapping",
    "fused caption and transcript text",
    "caption/detection/transcript text",
)


def _matched_on_text_descriptions() -> dict[str, str]:
    """The advertised description of the one text field a query is matched against, per tool."""
    fields = {"search": "chunks.fused_caption", "retrieve_evidence": "result.fused_text"}
    found = {}
    for tool_name, field in fields.items():
        tool = TOOLS[tool_name]
        assert tool.output_schema is not None
        payload = _unwrap_output(tool.output_schema)
        payload.setdefault("$defs", tool.output_schema.get("$defs", {}))
        properties = _described_properties(payload)
        leaf = field.rsplit(".", 1)[-1]
        path = next(p for p in properties if p.rsplit(".", 1)[-1] == leaf)
        found[tool_name] = _description(properties[path], payload["$defs"])
    return found


@pytest.mark.parametrize("tool_name", ("search", "retrieve_evidence"))
def test_the_matched_on_text_is_not_advertised_as_containing_speech(tool_name):
    description = _matched_on_text_descriptions()[tool_name].lower()
    claimed = [phrase for phrase in SPEECH_FUSED_INTO_VISUAL_TEXT_CLAIMS if phrase in description]
    assert not claimed, (
        f"{tool_name} advertises speech as part of a moment's fused text, which fusion does not produce: {claimed}"
    )
    stated = [wording for wording in SPEECH_EXCLUDED_WORDINGS if wording in description]
    assert stated, (
        f"{tool_name} never states that a moment's fused text excludes speech, leaving a caller to "
        f"infer it from an enumeration: {description!r}"
    )


@pytest.mark.parametrize("tool_name", ("search", "retrieve_evidence"))
def test_the_matched_on_text_says_where_speech_lives_instead(tool_name):
    """Stating the absence is not enough: a caller that cannot find spoken words needs to be told the
    transcript_segment moments exist, or it reports the content as missing from the asset."""
    description = _matched_on_text_descriptions()[tool_name]
    assert "transcript_segment" in description, (
        f"{tool_name} excludes speech from its fused text without naming where speech is indexed"
    )


def test_tool_descriptions_do_not_advertise_speech_as_part_of_a_visual_moments_text():
    offenders = {}
    for name, tool in TOOLS.items():
        text = (tool.description or "").lower()
        claimed = [phrase for phrase in SPEECH_FUSED_INTO_VISUAL_TEXT_CLAIMS if phrase in text]
        if claimed:
            offenders[name] = claimed
    assert not offenders, f"tool descriptions claim speech is fused into visual text: {offenders}"


def test_instructions_route_a_question_about_speech_to_transcript_segment_moments():
    """The empty-result guidance tells a caller to report content as not found. Without the
    transcript_segment route stated alongside it, a question about what was said takes that path and
    is answered "not in the video" while the words sit in the index."""

    async def instructions():
        async with Client(search_server.mcp) as client:
            return client.instructions

    text = asyncio.run(instructions()) or ""
    claimed = [phrase for phrase in SPEECH_FUSED_INTO_VISUAL_TEXT_CLAIMS if phrase in text.lower()]
    assert not claimed, f"instructions claim speech is fused into visual text: {claimed}"
    assert "transcript_segment" in text, "instructions never name where speech is indexed"


def test_the_evidence_window_advertises_its_own_page_bounds():
    """The ceiling is enforced by the advertised schema, not by the handler, so a caller that asks for
    ten thousand moments is refused at the boundary rather than served a response nobody can read.
    Without a declared maximum the argument would only document a default it can be talked out of."""
    limit = TOOLS["retrieve_evidence"].input_schema["properties"]["limit"]
    bounds = {key: value for key, value in limit.items() if key in ("minimum", "maximum")}
    if not bounds:
        (branch,) = [b for b in limit.get("anyOf", []) if b.get("type") == "integer"]
        bounds = {key: value for key, value in branch.items() if key in ("minimum", "maximum")}

    assert bounds == {"minimum": 1, "maximum": 200}


def _instructions() -> str:
    async def instructions():
        async with Client(search_server.mcp) as client:
            return client.instructions

    return " ".join((asyncio.run(instructions()) or "").split())


def _flat(text: str | None) -> str:
    return " ".join((text or "").split())


# A content_id is upstream's source_id for the media. A caller holding media that is not indexed yet
# has it from probe_video, so any text that sends it to search for one leaves it no way in.
CONTENT_ID_ORIGIN = "source.source_id"
CONTENT_ID_FROM_SEARCH_ONLY_CLAIMS = (
    "take it from a hit",
    "can only come from a previous tool result",
    "which is also how you discover a content_id",
)


def _content_id_argument_descriptions() -> dict[str, str]:
    found = {}
    for name, tool in TOOLS.items():
        schema = tool.input_schema
        prop = schema.get("properties", {}).get("content_id")
        if prop is not None:
            found[name] = _flat(_description(prop, schema.get("$defs", {})))
    return found


def test_the_content_id_arguments_are_the_tools_that_address_one_asset():
    assert sorted(_content_id_argument_descriptions()) == [
        "delete_content",
        "get_index_state",
        "retrieve_evidence",
        "search",
    ]


@pytest.mark.parametrize("name", sorted(_content_id_argument_descriptions()))
def test_every_content_id_argument_names_the_upstream_field_it_is_copied_from(name):
    description = _content_id_argument_descriptions()[name]
    assert CONTENT_ID_ORIGIN in description and "probe_video" in description, (
        f"{name} describes content_id without naming media-processing's {CONTENT_ID_ORIGIN}: {description!r}"
    )


def test_the_instructions_name_the_upstream_field_a_content_id_is_copied_from():
    text = _instructions()
    assert CONTENT_ID_ORIGIN in text and "probe_video" in text


def test_no_advertised_text_makes_search_the_only_source_of_a_content_id():
    texts = {"instructions": _instructions()}
    texts.update({f"{name} description": _flat(tool.description) for name, tool in TOOLS.items()})
    texts.update({f"{name} content_id": text for name, text in _content_id_argument_descriptions().items()})
    offenders = {
        where: [claim for claim in CONTENT_ID_FROM_SEARCH_ONLY_CLAIMS if claim in text] for where, text in texts.items()
    }
    offenders = {where: claims for where, claims in offenders.items() if claims}
    assert not offenders, f"advertised text sends a caller to search for a content_id: {offenders}"


def _top_n_pool_bounds() -> tuple[int, int, int]:
    """The largest top_n that still gets the floor pool, the floor and the cap, read from the
    arithmetic search runs rather than restated."""
    sizes = {top_n: search_module._rerank_pool_size(top_n) for top_n in range(1, 101)}
    floor = sizes[1]
    unchanged_up_to = max(top_n for top_n, size in sizes.items() if size == floor)
    return unchanged_up_to, floor, sizes[100]


def test_the_rerank_pool_grows_with_top_n_past_its_floor():
    unchanged_up_to, floor, cap = _top_n_pool_bounds()
    assert search_module._rerank_pool_size(unchanged_up_to + 1) > floor
    assert cap > floor


@pytest.mark.parametrize("where", ("top_n argument", "search description"))
def test_top_n_is_advertised_as_widening_the_reranked_pool_past_its_floor(where):
    schema = TOOLS["search"].input_schema
    text = {
        "top_n argument": _flat(_description(schema["properties"]["top_n"], schema.get("$defs", {}))),
        "search description": _flat(TOOLS["search"].description),
    }[where]
    unchanged_up_to, floor, cap = _top_n_pool_bounds()

    assert "does not widen" not in text and "rather than improving the top" not in text
    stated = {int(number) for number in re.findall(r"\b\d+\b", text)}
    missing = {unchanged_up_to, floor, cap} - stated
    assert not missing, f"the {where} omits the pool arithmetic {sorted(missing)}: {text!r}"


def test_reindex_is_not_advertised_for_an_embedding_dimension_change():
    """The vector column has one fixed dimension and /health stays unhealthy on a mismatch, so a
    dimension change is a database recreation; re-embedding cannot reach it."""
    description = _flat(TOOLS["reindex"].description)
    assert "or its dimension changes" not in description
    assert "dimension" in description and "recreat" in description
