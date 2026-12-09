# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

from hashlib import sha256
from itertools import product
from pathlib import Path

import anyio
import pytest
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError
from mcp import Client

from media_mcp.contracts.probe import (
    ProbeAudioRequest,
    ProbeAudioResult,
    ProbeVideoResult,
)
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.mcp.server import PROTOCOL_VERSION, create_server
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.discover import (
    DiscoveredAudioStream,
    DiscoveredMedia,
    DiscoveredVideoStream,
)
from media_mcp.pipelines.probe import ProbeAudioService
from media_mcp.sources.workspace import WorkspaceSourceResolver

SOURCE_BYTES = b"controlled audio"
SOURCE_NAME = "track.m4a"


class FakeAudioOnlyDiscoverer:
    """One standalone audio file, as the real discoverer reports one."""

    def __init__(self, *, audio: bool = True, video: bool = False) -> None:
        self.calls: list[tuple[Path, float, bytes]] = []
        self._audio = audio
        self._video = video

    async def discover(self, source_path: Path, timeout_seconds: float) -> DiscoveredMedia:
        self.calls.append((source_path, timeout_seconds, source_path.read_bytes()))
        return DiscoveredMedia(
            container="video/quicktime, variant=iso",
            duration_ns=2_021_111_111,
            seekable=True,
            video_streams=(
                (
                    DiscoveredVideoStream(
                        index=0,
                        codec="video/x-h264",
                        width=320,
                        height=240,
                        frame_rate_numerator=30,
                        frame_rate_denominator=1,
                        pixel_aspect_ratio_numerator=1,
                        pixel_aspect_ratio_denominator=1,
                    ),
                )
                if self._video
                else ()
            ),
            audio_streams=(
                (
                    DiscoveredAudioStream(
                        index=0,
                        codec="audio/mpeg, mpegversion=4",
                        channels=2,
                        sample_rate_hz=48_000,
                        bitrate_bps=127_872,
                    ),
                )
                if self._audio
                else ()
            ),
        )


def _provision(tmp_path):
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    (input_root / SOURCE_NAME).write_bytes(SOURCE_BYTES)
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    return context, sha256(SOURCE_BYTES).hexdigest()


def _resolver() -> WorkspaceSourceResolver:
    return WorkspaceSourceResolver(max_source_bytes=1024)


def _request_payload(context, digest: str, **overrides) -> dict[str, object]:
    payload: dict[str, object] = {
        "workspace_id": context.workspace_handle.workspace_id,
        "source": {
            "uri": f"workspace://inputs/{SOURCE_NAME}",
            "expected_sha256": digest,
        },
    }
    return payload | overrides


@pytest.mark.anyio
async def test_probe_audio_contract_with_fake_discoverer(tmp_path) -> None:
    context, digest = _provision(tmp_path)
    discoverer = FakeAudioOnlyDiscoverer()
    server = create_server(
        execution_context=context,
        source_resolver=_resolver(),
        media_discoverer=discoverer,
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "probe_audio",
            _request_payload(context, digest, execution={"timeout_seconds": 7}),
        )

    result = ProbeAudioResult.model_validate(response.structured_content)
    assert response.result_type == "complete"
    assert response.is_error is False
    assert result.status == "ok"
    assert result.source is not None
    assert result.source.source_id == f"sha256:{digest}"
    assert result.data is not None
    assert result.data.container == "video/quicktime, variant=iso"
    assert result.data.duration_ns == 2_021_111_111
    assert result.data.seekable is True
    assert result.data.has_video is False
    assert len(result.data.audio_streams) == 1
    audio = result.data.audio_streams[0]
    assert audio.index == 0
    assert audio.codec == "audio/mpeg, mpegversion=4"
    assert audio.channels == 2
    assert audio.sample_rate_hz == 48_000
    assert audio.bitrate_bps == 127_872
    assert result.execution.tool_contract == "probe_audio@0.1.0"
    assert result.execution.pipeline == "media-discoverer"
    assert result.execution.reproducibility == "deterministic"
    # The service reads the verified snapshot rather than the caller's own path, and the
    # snapshot is gone once the lease closes.
    assert len(discoverer.calls) == 1
    snapshot_path, timeout_seconds, snapshot_bytes = discoverer.calls[0]
    assert snapshot_path != tmp_path / "workspace" / "inputs" / SOURCE_NAME
    assert 0 < timeout_seconds < 7
    assert snapshot_bytes == SOURCE_BYTES
    assert not snapshot_path.exists()


@pytest.mark.anyio
async def test_probe_audio_listing_is_deterministic_and_read_only(tmp_path) -> None:
    context, _ = _provision(tmp_path)
    server = create_server(
        execution_context=context,
        source_resolver=_resolver(),
        media_discoverer=FakeAudioOnlyDiscoverer(),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        first = await client.list_tools()
        second = await client.list_tools()

    assert [tool.name for tool in first.tools] == [tool.name for tool in second.tools]
    tools = {tool.name: tool for tool in first.tools}
    assert list(tools) == ["list_workspace_inputs", "probe_video", "probe_audio"]
    tool = tools["probe_audio"]
    # The source is required and the workspace is not: a server serves exactly one workspace, and an
    # agent that can only read the tool list has no way to discover its identifier.
    assert {"source"} <= set(tool.input_schema["required"])
    assert "workspace_id" not in tool.input_schema["required"]
    assert "workspace_id" in tool.input_schema["properties"]
    assert tool.annotations is not None
    # An immediate read of container metadata: nothing is written, so an interactive client has
    # nothing to prompt about.
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.idempotent_hint is True
    assert tool.annotations.open_world_hint is False


@pytest.mark.anyio
async def test_probe_audio_advertised_output_schema_enforces_result_truth_table(
    tmp_path,
) -> None:
    context, _ = _provision(tmp_path)
    server = create_server(
        execution_context=context,
        source_resolver=_resolver(),
        media_discoverer=FakeAudioOnlyDiscoverer(),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    schema = tools["probe_audio"].output_schema
    assert schema is not None
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    data = {
        "container": "video/quicktime, variant=(string)iso",
        "duration_ns": 2_021_111_111,
        "seekable": True,
        "has_video": False,
        "audio_streams": [
            {
                "index": 0,
                "codec": "audio/mpeg, mpegversion=(int)4",
                "channels": 2,
                "sample_rate_hz": 48_000,
                "bitrate_bps": 127_872,
            }
        ],
    }
    error = {
        "code": "NO_AUDIO_STREAM",
        "category": "media",
        "message": "The media source does not contain an audio stream.",
        "retryable": False,
    }
    payload = {
        "status": "ok",
        "operation_id": "operation-1",
        "source": None,
        "data": data,
        "warnings": [],
        "execution": {
            "tool_contract": "probe_audio@0.1.0",
            "pipeline": "media-discoverer",
            "configuration": "finite-video-poc-v1",
            "reproducibility": "deterministic",
        },
        "metrics": {"elapsed_ns": 123_456},
        "error": None,
    }
    valid_states = {
        ("ok", True, False),
        ("partial", True, True),
        ("cancelled", False, True),
        ("error", False, True),
    }

    for status, has_data, has_error in product(("ok", "partial", "cancelled", "error"), (False, True), (False, True)):
        example = payload | {
            "status": status,
            "data": data if has_data else None,
            "error": error if has_error else None,
        }
        if (status, has_data, has_error) in valid_states:
            validator.validate(example)
        else:
            with pytest.raises(JsonSchemaValidationError):
                validator.validate(example)

    # The advertised schema also carries the audio shape itself, so a video result cannot pass
    # for an audio one.
    with pytest.raises(JsonSchemaValidationError):
        validator.validate(payload | {"data": data | {"has_audio": True}})


@pytest.mark.anyio
async def test_probe_audio_refuses_a_source_with_no_audio_stream(tmp_path) -> None:
    context, digest = _provision(tmp_path)
    discoverer = FakeAudioOnlyDiscoverer(audio=False, video=True)
    server = create_server(
        execution_context=context,
        source_resolver=_resolver(),
        media_discoverer=discoverer,
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("probe_audio", _request_payload(context, digest))

    result = ProbeAudioResult.model_validate(response.structured_content)
    assert response.result_type == "complete"
    assert response.is_error is True
    assert result.status == "error"
    # The source was authorized and verified, so its identity is still reported; only the
    # metadata is missing.
    assert result.source is not None
    assert result.source.sha256 == digest
    assert result.data is None
    assert result.error is not None
    assert result.error.code == "NO_AUDIO_STREAM"
    assert result.error.category == "media"
    assert result.error.retryable is False


@pytest.mark.security
@pytest.mark.anyio
async def test_probe_audio_checks_authorization_before_opening_source(tmp_path) -> None:
    context, digest = _provision(tmp_path)
    discoverer = FakeAudioOnlyDiscoverer()
    server = create_server(
        execution_context=context,
        source_resolver=_resolver(),
        media_discoverer=discoverer,
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "probe_audio",
            _request_payload(context, digest) | {"workspace_id": "unauthorized-workspace"},
        )

    result = ProbeAudioResult.model_validate(response.structured_content)
    assert response.is_error is True
    assert result.status == "error"
    assert result.source is None
    assert result.data is None
    assert result.error is not None
    assert result.error.code == "SOURCE_UNAVAILABLE"
    # The discoverer never ran, which is what proves authorization preceded the resolver.
    assert discoverer.calls == []


@pytest.mark.anyio
async def test_direct_probe_audio_service_and_mcp_results_are_equivalent(tmp_path) -> None:
    """The handler translates and nothing else, so both routes must agree field for field."""

    context, digest = _provision(tmp_path)
    payload = _request_payload(context, digest)
    service = ProbeAudioService(
        execution_context=context,
        source_resolver=_resolver(),
        discoverer=FakeAudioOnlyDiscoverer(),
    )
    direct = await service.probe(ProbeAudioRequest.model_validate(payload))
    server = create_server(
        execution_context=context,
        source_resolver=_resolver(),
        media_discoverer=FakeAudioOnlyDiscoverer(),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("probe_audio", payload)

    through_mcp = ProbeAudioResult.model_validate(response.structured_content)
    ignored = {"operation_id", "metrics"}
    assert direct.model_dump(exclude=ignored) == through_mcp.model_dump(exclude=ignored)
    assert direct.status == "ok"
    assert direct.operation_id != through_mcp.operation_id


@pytest.mark.security
@pytest.mark.anyio
async def test_probe_audio_shares_one_capacity_slot_with_probe_video(tmp_path) -> None:
    """One active pipeline is a server invariant, not a per-tool one.

    `probe_audio` opens a discovery pipeline of its own, so it admits through the same gate the
    other tools do: while it holds the single slot, a `probe_video` call is refused with the
    registered code rather than queued.
    """

    context, digest = _provision(tmp_path)

    class BlockingDiscoverer(FakeAudioOnlyDiscoverer):
        def __init__(self) -> None:
            super().__init__()
            self.started = anyio.Event()
            self.release = anyio.Event()

        async def discover(self, source_path: Path, timeout_seconds: float):
            self.started.set()
            await self.release.wait()
            return await super().discover(source_path, timeout_seconds)

    discoverer = BlockingDiscoverer()
    server = create_server(
        execution_context=context,
        source_resolver=_resolver(),
        media_discoverer=discoverer,
        media_capacity=MediaOperationCapacity(1),
    )
    payload = _request_payload(context, digest)
    admitted: list[ProbeAudioResult] = []

    excess = None
    async with Client(server, mode=PROTOCOL_VERSION) as client:
        async with anyio.create_task_group() as task_group:

            async def call_probe_audio() -> None:
                response = await client.call_tool("probe_audio", payload)
                admitted.append(ProbeAudioResult.model_validate(response.structured_content))

            task_group.start_soon(call_probe_audio)
            await discoverer.started.wait()
            excess = await client.call_tool("probe_video", payload)
            discoverer.release.set()
        follow_up = await client.call_tool("probe_audio", payload)

    assert excess is not None
    excess_result = ProbeVideoResult.model_validate(excess.structured_content)
    assert excess_result.status == "error"
    assert excess_result.data is None
    assert excess_result.error is not None
    assert excess_result.error.code == "CAPACITY_EXCEEDED"
    assert excess_result.error.category == "execution"
    assert excess_result.error.retryable is True
    assert admitted[0].status == "ok"
    # Two calls were admitted and reached the discoverer; the refused one never did, and the
    # follow-up succeeding is what proves the slot came back.
    follow_up_result = ProbeAudioResult.model_validate(follow_up.structured_content)
    assert follow_up_result.status == "ok"
    assert len(discoverer.calls) == 2
