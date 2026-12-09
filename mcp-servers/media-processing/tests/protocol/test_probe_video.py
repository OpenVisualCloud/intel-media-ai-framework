# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

import logging
from hashlib import sha256
from itertools import product
from pathlib import Path
from shutil import rmtree

import anyio
import pytest
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError
from mcp import Client

import media_mcp.sources.workspace as workspace_module
from media_mcp.contracts.probe import ProbeVideoResult
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.mcp.server import PROTOCOL_VERSION, create_server
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.discover import (
    DiscoveredAudioStream,
    DiscoveredMedia,
    DiscoveredVideoStream,
    MediaDiscoveryError,
)
from media_mcp.sources.workspace import WorkspaceSourceResolver


class FakeVideoDiscoverer:
    def __init__(self) -> None:
        self.calls: list[tuple[Path, float, bytes]] = []

    async def discover(self, source_path: Path, timeout_seconds: float) -> DiscoveredMedia:
        self.calls.append((source_path, timeout_seconds, source_path.read_bytes()))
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
            audio_streams=(
                DiscoveredAudioStream(
                    index=0,
                    codec="audio/mpeg, mpegversion=4",
                    channels=2,
                    sample_rate_hz=48_000,
                ),
            ),
        )


@pytest.mark.anyio
async def test_probe_advertised_output_schema_enforces_result_truth_table(
    tmp_path,
) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=FakeVideoDiscoverer(),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    # Two facts a reader of this result would otherwise get wrong, so they are advertised rather
    # than left to a per-kind stream index that looks like a duplicate and a null that looks like
    # a zero. The generated block in docs/using/tool-api.md is this same string.
    description = tools["probe_video"].description or ""
    assert "zero per kind" in description
    assert "never zero and never guessed" in description

    schema = tools["probe_video"].output_schema
    assert schema is not None
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    data = {
        "container": "video/quicktime",
        "duration_ns": 2_000_000_000,
        "seekable": True,
        "has_audio": False,
        "video_streams": [],
        "audio_streams": [],
    }
    error = {
        "code": "MEDIA_CORRUPT",
        "category": "media",
        "message": "The media source is corrupt.",
        "retryable": False,
    }
    payload = {
        "status": "ok",
        "operation_id": "operation-1",
        "source": None,
        "data": data,
        "warnings": [],
        "execution": {
            "tool_contract": "probe_video@0.1.0",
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

    ok_without_error = payload.copy()
    del ok_without_error["error"]
    validator.validate(ok_without_error)
    for status, state_data in (
        ("partial", data),
        ("cancelled", None),
        ("error", None),
    ):
        without_required_error = payload | {"status": status, "data": state_data}
        del without_required_error["error"]
        with pytest.raises(JsonSchemaValidationError):
            validator.validate(without_required_error)


@pytest.mark.anyio
async def test_probe_contract_with_fake_discoverer(tmp_path) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / "clip.mp4"
    source_path.write_bytes(b"controlled media")
    digest = sha256(b"controlled media").hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    discoverer = FakeVideoDiscoverer()
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=discoverer,
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "probe_video",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "source": {
                    "uri": "workspace://inputs/clip.mp4",
                    "expected_sha256": digest,
                },
                "execution": {"timeout_seconds": 7},
            },
        )

    result = ProbeVideoResult.model_validate(response.structured_content)
    assert response.result_type == "complete"
    assert response.is_error is False
    assert result.status == "ok"
    assert result.data is not None
    assert result.source is not None
    assert result.source.source_id == f"sha256:{digest}"
    assert result.data.duration_ns == 2_000_000_000
    assert result.data.has_audio is True
    assert result.data.video_streams[0].width == 640
    assert result.data.video_streams[0].index == 0
    assert result.data.audio_streams[0].sample_rate_hz == 48_000
    assert result.data.audio_streams[0].index == 0
    assert result.execution.tool_contract == "probe_video@0.1.0"
    assert len(discoverer.calls) == 1
    snapshot_path, timeout_seconds, snapshot_bytes = discoverer.calls[0]
    assert snapshot_path != source_path
    assert 0 < timeout_seconds < 7
    assert snapshot_bytes == b"controlled media"
    assert not snapshot_path.exists()
    assert not snapshot_path.parent.exists()


@pytest.mark.anyio
async def test_probe_video_addresses_the_served_workspace_when_none_is_supplied(
    tmp_path,
) -> None:
    """A caller that never learned the identifier can still call the tool.

    The identifier is minted per process, so an agent that reads only the tool list has no way to
    produce it. Omitting it addresses the one workspace this server serves, and the call must be
    indistinguishable from one that spelled the identifier out — the node below proves the supplied
    form is still checked.
    """
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    (input_root / "clip.mp4").write_bytes(b"controlled media")
    digest = sha256(b"controlled media").hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=FakeVideoDiscoverer(),
    )
    source = {"uri": "workspace://inputs/clip.mp4", "expected_sha256": digest}

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        omitted = await client.call_tool("probe_video", {"source": source})
        supplied = await client.call_tool(
            "probe_video",
            {"workspace_id": context.workspace_handle.workspace_id, "source": source},
        )

    without = ProbeVideoResult.model_validate(omitted.structured_content)
    with_identifier = ProbeVideoResult.model_validate(supplied.structured_content)
    assert without.status == "ok"
    assert without.error is None
    assert without.source is not None
    assert without.source.source_id == f"sha256:{digest}"
    # Same source identity, same payload: only the per-call operation identifier and the timings
    # differ, so the two spellings reach the services as the same request.
    assert without.source == with_identifier.source
    assert without.data == with_identifier.data
    assert without.execution == with_identifier.execution


@pytest.mark.security
@pytest.mark.anyio
async def test_probe_video_checks_authorization_before_opening_source(tmp_path) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / "clip.mp4"
    source_path.write_bytes(b"controlled media")
    digest = sha256(b"controlled media").hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    discoverer = FakeVideoDiscoverer()
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=discoverer,
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "probe_video",
            {
                "workspace_id": "unauthorized-workspace",
                "source": {
                    "uri": "workspace://inputs/clip.mp4",
                    "expected_sha256": digest,
                },
            },
        )

    result = ProbeVideoResult.model_validate(response.structured_content)
    assert response.result_type == "complete"
    assert response.is_error is True
    assert result.status == "error"
    assert result.source is None
    assert result.data is None
    assert result.error is not None
    assert result.error.code == "SOURCE_UNAVAILABLE"
    assert discoverer.calls == []


@pytest.mark.anyio
async def test_probe_discovery_failure_category_names_the_stage_that_failed(
    tmp_path,
) -> None:
    class FailingVideoDiscoverer:
        def __init__(self, code: str, retryable: bool) -> None:
            self._error = MediaDiscoveryError(code, "The media source failed discovery.", retryable=retryable)

        async def discover(self, source_path: Path, timeout_seconds: float):
            raise self._error

    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / "clip.mp4"
    source_path.write_bytes(b"controlled media")
    digest = sha256(b"controlled media").hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )

    # `docs/using/error-codes.md` records the category as the failing *stage*, not a
    # property of the code: a discovery pipeline that ran out of time is an execution failure
    # even though the stage that reported it is the media one.
    for code, retryable, category in (
        ("DEADLINE_EXCEEDED", True, "execution"),
        ("MEDIA_CORRUPT", False, "media"),
    ):
        server = create_server(
            execution_context=context,
            source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
            media_discoverer=FailingVideoDiscoverer(code, retryable),
        )

        async with Client(server, mode=PROTOCOL_VERSION) as client:
            response = await client.call_tool(
                "probe_video",
                {
                    "workspace_id": context.workspace_handle.workspace_id,
                    "source": {
                        "uri": "workspace://inputs/clip.mp4",
                        "expected_sha256": digest,
                    },
                },
            )

        result = ProbeVideoResult.model_validate(response.structured_content)
        assert response.is_error is True
        assert result.status == "error"
        assert result.data is None
        assert result.error is not None
        assert result.error.code == code
        assert result.error.category == category
        assert result.error.retryable is retryable


@pytest.mark.security
@pytest.mark.anyio
async def test_probe_video_rejects_excess_capacity_and_releases_slot(tmp_path) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / "clip.mp4"
    source_path.write_bytes(b"controlled media")
    digest = sha256(b"controlled media").hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )

    class BlockingVideoDiscoverer(FakeVideoDiscoverer):
        def __init__(self) -> None:
            super().__init__()
            self.started = anyio.Event()
            self.release = anyio.Event()

        async def discover(self, source_path: Path, timeout_seconds: float):
            self.started.set()
            await self.release.wait()
            return await super().discover(source_path, timeout_seconds)

    discoverer = BlockingVideoDiscoverer()
    # One active pipeline is the profile invariant, and it is shared by every tool on the
    # server: probing opens a discovery pipeline, so it is admitted through the same gate as
    # the artifact-producing tools rather than around it.
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=discoverer,
        media_capacity=MediaOperationCapacity(1),
    )
    payload = {
        "workspace_id": context.workspace_handle.workspace_id,
        "source": {
            "uri": "workspace://inputs/clip.mp4",
            "expected_sha256": digest,
        },
    }
    active: list[ProbeVideoResult] = []

    excess = None
    async with Client(server, mode=PROTOCOL_VERSION) as client:
        async with anyio.create_task_group() as task_group:

            async def call_active() -> None:
                response = await client.call_tool("probe_video", payload)
                active.append(ProbeVideoResult.model_validate(response.structured_content))

            task_group.start_soon(call_active)
            await discoverer.started.wait()
            excess = await client.call_tool("probe_video", payload)
            discoverer.release.set()
        follow_up = await client.call_tool("probe_video", payload)

    assert excess is not None
    excess_result = ProbeVideoResult.model_validate(excess.structured_content)
    assert excess.result_type == "complete"
    assert excess.is_error is True
    assert excess_result.status == "error"
    assert excess_result.data is None
    assert excess_result.error is not None
    assert excess_result.error.code == "CAPACITY_EXCEEDED"
    assert excess_result.error.category == "execution"
    assert excess_result.error.retryable is True
    assert active[0].status == "ok"

    follow_up_result = ProbeVideoResult.model_validate(follow_up.structured_content)
    assert follow_up_result.status == "ok"
    # Three calls were made; only the two admitted ones opened a source snapshot and reached
    # the discoverer, and the follow-up succeeding is what proves the slot came back.
    assert len(discoverer.calls) == 2


@pytest.mark.anyio
async def test_probe_success_survives_snapshot_cleanup_failure(tmp_path, monkeypatch, caplog) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / "clip.mp4"
    source_path.write_bytes(b"controlled media")
    digest = sha256(b"controlled media").hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    staging_root = tmp_path / "source-staging"
    staging_root.mkdir(mode=0o700)
    discoverer = FakeVideoDiscoverer()
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(
            max_source_bytes=1024,
            staging_root=staging_root,
        ),
        media_discoverer=discoverer,
    )
    caplog.set_level(logging.WARNING, logger=workspace_module.__name__)
    monkeypatch.setattr(
        workspace_module,
        "rmtree",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("injected private cleanup failure")),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "probe_video",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "source": {
                    "uri": "workspace://inputs/clip.mp4",
                    "expected_sha256": digest,
                },
            },
        )

    result = ProbeVideoResult.model_validate(response.structured_content)
    assert response.is_error is False
    assert result.status == "ok"
    assert caplog.messages == ["Source snapshot cleanup failed."]
    assert str(tmp_path) not in caplog.text
    monkeypatch.undo()
    rmtree(staging_root)
