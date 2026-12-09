# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
"""`list_workspace_inputs` through the client: its schema, its envelope, and its failure path.

The ordering, bound, exclusions, and digests are unit claims and live in
`tests/unit/test_workspace_listing.py`. What only the client can show is here: that the tool takes no
arguments, that its reply carries the envelope every other tool's does, that what it returns is
directly usable as another tool's `source`, and that an unreadable file becomes a typed result rather
than an exception on the transport.
"""

from hashlib import sha256
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from mcp import Client

from media_mcp.contracts.probe import ProbeVideoResult
from media_mcp.contracts.workspace import ListWorkspaceInputsResult
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.mcp.server import PROTOCOL_VERSION, create_server, instructions_for
from media_mcp.pipelines.discover import DiscoveredMedia, DiscoveredVideoStream
from media_mcp.sources.listing import WorkspaceSourceLister
from media_mcp.sources.workspace import WorkspaceSourceResolver

SOURCE_BYTES = b"controlled media"


class FakeVideoDiscoverer:
    """Enough of a discoverer for the probe call that consumes this tool's own reply."""

    async def discover(self, source_path: Path, timeout_seconds: float) -> DiscoveredMedia:
        return DiscoveredMedia(
            container="video/quicktime, variant=iso",
            duration_ns=2_000_000_000,
            seekable=True,
            video_streams=(
                DiscoveredVideoStream(
                    index=0,
                    codec="video/x-h264",
                    width=640,
                    height=360,
                    frame_rate_numerator=30,
                    frame_rate_denominator=1,
                    pixel_aspect_ratio_numerator=1,
                    pixel_aspect_ratio_denominator=1,
                ),
            ),
            audio_streams=(),
        )


def _provision(tmp_path: Path):
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    (input_root / "clip.mp4").write_bytes(SOURCE_BYTES)
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    return context, input_root


def _server(context):
    return create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=FakeVideoDiscoverer(),
    )


@pytest.mark.anyio
async def test_the_listing_takes_no_arguments_and_is_annotated_read_only(tmp_path) -> None:
    context, _ = _provision(tmp_path)

    async with Client(_server(context), mode=PROTOCOL_VERSION) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    tool = tools["list_workspace_inputs"]
    # No arguments at all: the workspace and the identity are the server's, and an argument that could
    # name another directory would be an unauthenticated entry point into the filesystem.
    assert not tool.input_schema.get("properties")
    assert not tool.input_schema.get("required")
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.idempotent_hint is True
    assert tool.annotations.open_world_hint is False
    # The description is the whole cue an agent gets, so it has to say what to do with the reply.
    assert "expected_sha256" in (tool.description or "")
    schema = tool.output_schema
    assert schema is not None
    Draft202012Validator.check_schema(schema)


@pytest.mark.anyio
async def test_a_listed_source_is_accepted_verbatim_by_a_media_tool(tmp_path) -> None:
    """The one property that matters: copy the two fields through and the next call works.

    This is what the tool exists for. A caller cannot compute `expected_sha256` for bytes it does not
    hold, and an invented one is refused by the source policy, so if the listing's own fields were not
    directly usable there would be no path to a first successful call at all.
    """
    context, _ = _provision(tmp_path)

    async with Client(_server(context), mode=PROTOCOL_VERSION) as client:
        listed = await client.call_tool("list_workspace_inputs", {})
        listing = ListWorkspaceInputsResult.model_validate(listed.structured_content)
        assert listing.data is not None
        source = listing.data.sources[0]
        probed = await client.call_tool(
            "probe_video",
            {"source": {"uri": source.uri, "expected_sha256": source.expected_sha256}},
        )

    assert listed.is_error is False
    assert listing.status == "ok"
    assert listing.error is None
    assert listing.operation_id
    assert listing.metrics.elapsed_ns >= 0
    assert listing.data.workspace_id == context.workspace_handle.workspace_id
    assert source.expected_sha256 == sha256(SOURCE_BYTES).hexdigest()

    result = ProbeVideoResult.model_validate(probed.structured_content)
    assert result.status == "ok"
    assert result.source is not None
    assert result.source.source_id == f"sha256:{source.expected_sha256}"


@pytest.mark.anyio
async def test_the_listing_answers_what_the_instructions_alone_used_to(tmp_path) -> None:
    # The instructions and this tool now say the same things about the same workspace, and a client
    # reaches only one of them: several never surface instructions to a model. If the two disagree, an
    # agent's calls fail as SOURCE_UNAVAILABLE with nothing to point at.
    #
    # The text is read from the factory rather than from `client.instructions`, because the in-process
    # modern client carries none — instructions travel on the handshake path, which is itself half the
    # reason this tool exists.
    context, _ = _provision(tmp_path)
    instructions = instructions_for(context)

    async with Client(_server(context), mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("list_workspace_inputs", {})

    listing = ListWorkspaceInputsResult.model_validate(response.structured_content)
    assert listing.data is not None
    assert listing.data.workspace_id in instructions
    assert "list_workspace_inputs" in instructions
    assert listing.data.sources[0].uri.startswith("workspace://inputs/")
    assert "workspace://inputs/" in instructions


@pytest.mark.anyio
async def test_service_and_mcp_results_agree(tmp_path) -> None:
    context, _ = _provision(tmp_path)
    direct = await WorkspaceSourceLister(execution_context=context).list_sources()

    async with Client(_server(context), mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("list_workspace_inputs", {})

    through_mcp = ListWorkspaceInputsResult.model_validate(response.structured_content)
    # Everything but the per-call identifier and timing, which are expected to differ.
    assert through_mcp.status == direct.status
    assert through_mcp.data == direct.data
    assert through_mcp.warnings == direct.warnings
    assert through_mcp.error == direct.error
    assert through_mcp.operation_id != direct.operation_id


@pytest.mark.security
@pytest.mark.anyio
async def test_an_unreadable_source_is_a_typed_result_and_names_no_path(tmp_path) -> None:
    # A stable failure before any media work stays a typed tool result; an exception reaching the
    # transport would be reported as a protocol error instead of a source one. The path is withheld
    # because the registry keeps this code uninformative on purpose.
    context, input_root = _provision(tmp_path)
    (input_root / "clip.mp4").chmod(0o000)
    try:
        async with Client(_server(context), mode=PROTOCOL_VERSION) as client:
            response = await client.call_tool("list_workspace_inputs", {})
    finally:
        (input_root / "clip.mp4").chmod(0o600)

    result = ListWorkspaceInputsResult.model_validate(response.structured_content)
    assert response.is_error is True
    assert result.status == "error"
    assert result.data is None
    assert result.error is not None
    assert result.error.code == "SOURCE_UNAVAILABLE"
    assert result.error.category == "source"
    assert result.error.retryable is False
    assert str(tmp_path) not in result.error.message
