# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from typing import NoReturn

import pytest
from mcp import Client
from mcp.types import TextContent

from media_mcp.artifacts.workspace import WorkspaceArtifactStore
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.mcp.server import (
    PROTOCOL_VERSION,
    DetectionDependencies,
    InferenceDependencies,
    MediaAdapters,
    create_server,
)
from media_mcp.pipelines.models import ModelProfileResolver
from media_mcp.sources.workspace import WorkspaceSourceResolver


@pytest.mark.anyio
async def test_discover_advertises_2026_07_28() -> None:
    async with Client(create_server()) as client:
        discovery = client.session.discover_result

        assert discovery is not None
        assert client.protocol_version == PROTOCOL_VERSION == "2026-07-28"
        assert discovery.supported_versions == [PROTOCOL_VERSION]
        assert client.server_info is not None
        assert client.server_info.name == "media-processing-mcp-server"
        assert client.server_info.version == "0.1.0"
        assert discovery.result_type == "complete"
        assert discovery.ttl_ms >= 0
        assert discovery.cache_scope in {"private", "public"}
        # Logging is deprecated for this revision and must not be advertised. Roots and sampling are
        # *client* capabilities, so a server payload has nowhere to carry them and asserting their
        # absence here would be a gate that cannot fail — `ServerCapabilities` is the authority on
        # which of the three this can actually get wrong.
        advertised = discovery.capabilities.model_dump(exclude_none=True)
        assert "logging" not in advertised, advertised
        assert not advertised.get("experimental"), advertised


# Registration only constructs each service, so these stubs are never invoked. They fail loudly
# rather than returning a value, which is what proves listing tools touches no media or model.
class StubVideoDiscoverer:
    async def discover(self, *args, **kwargs) -> NoReturn:
        raise AssertionError("advertising tools must never discover media")


class StubAudioExtractor:
    async def extract(self, *args, **kwargs) -> NoReturn:
        raise AssertionError("advertising tools must never extract audio")


class StubFrameSampler:
    async def sample(self, *args, **kwargs) -> NoReturn:
        raise AssertionError("advertising tools must never sample frames")


class StubVideoClipper:
    async def clip(self, *args, **kwargs) -> NoReturn:
        raise AssertionError("advertising tools must never clip video")


class StubImageDetector:
    async def detect(self, *args, **kwargs) -> NoReturn:
        raise AssertionError("advertising tools must never reach the detector")

    async def crop(self, *args, **kwargs) -> NoReturn:
        raise AssertionError("advertising tools must never crop an image")


class StubModelProfileResolver(ModelProfileResolver):
    """A subclass because the server takes the concrete resolver; the paths are never opened."""

    def __init__(self) -> None:
        super().__init__(manifest_path=Path("unused-manifest.json"), cache_root=Path("unused-cache"))

    async def resolve(self, profile_id: str, *, profile_version: int | None = None) -> NoReturn:
        raise AssertionError("advertising tools must never reach the resolver")


@pytest.mark.anyio
async def test_server_with_no_dependencies_advertises_no_tools() -> None:
    async with Client(create_server(), mode=PROTOCOL_VERSION) as client:
        listing = await client.list_tools()

    assert [tool.name for tool in listing.tools] == []


@pytest.mark.anyio
async def test_fully_configured_server_advertises_every_tool_in_registration_order(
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
        media_discoverer=StubVideoDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(
            audio_extractor=StubAudioExtractor(),
            frame_sampler=StubFrameSampler(),
            video_clipper=StubVideoClipper(),
        ),
        inference=InferenceDependencies(
            detection=DetectionDependencies(
                profiles={("visual-entities-poc-v1", 1): StubModelProfileResolver()},
                detector=StubImageDetector(),
            )
        ),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        listing = await client.list_tools()

    assert [tool.name for tool in listing.tools] == [
        # First, because it is what makes every tool after it callable: it carries the digest a
        # source argument requires and that a caller has no other way to obtain.
        "list_workspace_inputs",
        "probe_video",
        "probe_audio",
        "extract_audio",
        "sample_frames",
        "clip_video",
        "detect_objects",
    ]


@pytest.mark.anyio
async def test_two_installed_detection_profiles_advertise_detect_objects_exactly_once(
    tmp_path,
) -> None:
    """Profiles are a tool's *argument*, not a tool each.

    One model cache can hold several committed profiles, and a caller selects one by identity and
    version inside the request. Registering per profile would advertise a variable tool set, break the
    deterministic listing above, and give a calling model several names for one capability.
    """
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        inference=InferenceDependencies(
            detection=DetectionDependencies(
                profiles={
                    ("visual-entities-poc-v1", 1): StubModelProfileResolver(),
                    ("coco-detection-v1", 1): StubModelProfileResolver(),
                },
                detector=StubImageDetector(),
            )
        ),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        listing = await client.list_tools()

    advertised = [tool.name for tool in listing.tools]
    assert advertised.count("detect_objects") == 1
    assert advertised == ["list_workspace_inputs", "detect_objects"]


@pytest.mark.anyio
async def test_the_tool_listing_is_byte_for_byte_repeatable(tmp_path) -> None:
    """A cached list is only safe to cache if repeating it returns the same thing.

    The listing advertises `ttlMs` and `cacheScope`, which invite a client to reuse a previous answer.
    That makes repeatability part of the contract rather than an implementation detail: schemas,
    annotations, order, and the cache metadata all have to be identical across two calls on an
    unchanged registry.
    """
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=StubVideoDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(audio_extractor=StubAudioExtractor()),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        first = await client.list_tools()
        second = await client.list_tools()

    assert first.model_dump_json() == second.model_dump_json()
    assert first.ttl_ms is not None
    assert first.cache_scope in {"private", "public"}


# The fields every request shares, by their path in an advertised input schema. An agent choosing
# arguments reads these descriptions and nothing else: a bare name and type cannot say where a value
# comes from, that a filesystem path is refused, or what reusing a key does. Only the shared shapes are
# covered, because only they are described today; the per-tool option fields are a known gap.
SHARED_REQUEST_FIELDS = ("workspace_id", "source.uri", "source.expected_sha256")
# The tools that take no arguments at all, and so share none of those fields.
ARGUMENT_FREE_TOOLS = frozenset({"list_workspace_inputs"})
RANGE_FIELDS = ("start_ns", "end_ns", "time_domain", "discontinuity")


def _described_paths(schema: dict, node: dict, path: str, found: dict[str, str]) -> None:
    reference = node.get("$ref")
    if isinstance(reference, str):
        node = schema.get("$defs", {}).get(reference.rsplit("/", 1)[-1], {})
    properties = node.get("properties")
    if not properties:
        found[path] = node.get("description") or ""
        return
    for name, child in properties.items():
        _described_paths(schema, child, f"{path}.{name}" if path else name, found)


@pytest.mark.anyio
async def test_every_advertised_tool_describes_the_request_fields_they_all_share(
    tmp_path,
) -> None:
    """A field an agent must fill in and cannot infer needs prose in the schema, not just a type."""
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=StubVideoDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(
            audio_extractor=StubAudioExtractor(),
            frame_sampler=StubFrameSampler(),
            video_clipper=StubVideoClipper(),
        ),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        listing = await client.list_tools()

    bare: list[str] = []
    for tool in listing.tools:
        assert tool.description, f"{tool.name} advertises no description"
        described: dict[str, str] = {}
        _described_paths(tool.input_schema, tool.input_schema, "", described)
        expected = [field for field in SHARED_REQUEST_FIELDS if field in described]
        if tool.name in ARGUMENT_FREE_TOOLS:
            # A tool that takes no arguments has no request field to describe, so its whole surface is
            # its description — already asserted above. Naming it here rather than skipping any tool
            # with an empty schema keeps a tool that lost its arguments by accident a failure.
            advertised = tool.input_schema.get("properties")
            assert not advertised, f"{tool.name} is listed as argument-free but advertises {advertised}"
            continue
        assert expected, f"{tool.name} advertises none of the shared request fields"
        if "idempotency_key" in described:
            expected.append("idempotency_key")
        expected += [path for path in described if path.rsplit(".", 1)[-1] in RANGE_FIELDS]
        bare += [f"{tool.name}:{path}" for path in expected if not described[path]]

    assert not bare, "these advertised request fields carry no description: " + ", ".join(bare)


@pytest.mark.security
@pytest.mark.anyio
async def test_every_idempotency_key_is_advertised_with_the_bound_the_request_enforces(
    tmp_path,
) -> None:
    """A schema that says `string` for a key the request model bounds to 1..256 is a promise it breaks.

    The model is the enforcer, but it runs after the SDK has accepted the arguments, so a key it
    refuses used to escape the handler as a bare `Error executing tool`. Advertising the bound makes
    the SDK refuse it with the field named, like every other argument, and tells the caller up front.
    """
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=StubVideoDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(
            audio_extractor=StubAudioExtractor(),
            frame_sampler=StubFrameSampler(),
            video_clipper=StubVideoClipper(),
        ),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        listing = await client.list_tools()
        keyed = [t for t in listing.tools if "idempotency_key" in t.input_schema["properties"]]
        assert {t.name for t in keyed} == {"extract_audio", "sample_frames", "clip_video"}
        for tool in keyed:
            advertised = tool.input_schema["properties"]["idempotency_key"]
            assert (advertised["minLength"], advertised["maxLength"]) == (1, 256), tool.name
            for key in ("", "k" * 257):
                reply = await client.call_tool(
                    tool.name,
                    {
                        "idempotency_key": key,
                        "source": {"uri": "workspace://inputs/a.mp4", "expected_sha256": "0" * 64},
                    },
                )
                # The stubs raise if reached, so a refusal here is also proof nothing ran.
                assert reply.is_error
                first = reply.content[0]
                assert isinstance(first, TextContent)
                assert "idempotency_key" in first.text, (tool.name, reply.content)
