# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Call one media tool from a process of its own and print its structured result as JSON.

usage: python fresh_process_tool.py WORKSPACE_ROOT TOOL ARGUMENTS_JSON

`test_artifact_determinism.py` runs this once per process it compares. WORKSPACE_ROOT may already hold
what an earlier process published. That is the point: it is the restarted server, or the second
replica, that met the first one's artifacts. `workspace_id` is filled in from WORKSPACE_ROOT.
"""

import json
import sys
from pathlib import Path

import anyio
from mcp import Client

from media_mcp.artifacts.workspace import WorkspaceArtifactStore
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.mcp.server import PROTOCOL_VERSION, MediaAdapters, create_server
from media_mcp.pipelines.gst_audio import GstAudioExtractor
from media_mcp.pipelines.gst_chunk import GstVideoChunker
from media_mcp.pipelines.gst_clip import GstVideoClipper
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.pipelines.gst_frames import GstFrameSampler
from media_mcp.sources.workspace import WorkspaceSourceResolver


async def _call(workspace_root: Path, tool: str, arguments: dict) -> dict:
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"), workspace_root
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=16 * 1024 * 1024),
        media_discoverer=GstPbutilsMediaDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(
            audio_extractor=GstAudioExtractor(),
            frame_sampler=GstFrameSampler(),
            video_clipper=GstVideoClipper(),
            video_chunker=GstVideoChunker(),
        ),
    )
    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(tool, {**arguments, "workspace_id": context.workspace_handle.workspace_id})
    assert response.structured_content is not None, response.content
    return response.structured_content


if __name__ == "__main__":
    root, tool, arguments = Path(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3])
    print(json.dumps(anyio.run(_call, root, tool, arguments)))
