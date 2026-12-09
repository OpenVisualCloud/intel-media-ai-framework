# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from wave import open as open_wave

import pytest
from mcp import Client

from media_mcp.artifacts.workspace import ArtifactStoreError, WorkspaceArtifactStore
from media_mcp.contracts.audio import ExtractAudioResult
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.mcp.server import PROTOCOL_VERSION, MediaAdapters, create_server
from media_mcp.pipelines.gst_audio import GstAudioExtractor
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.sources.workspace import WorkspaceSourceResolver

FIXTURE = Path(__file__).parents[1] / "media" / "h264-aac-2s.mp4"
VIDEO_ONLY_FIXTURE = Path(__file__).parents[1] / "media" / "h264-video-only-2s.mp4"


@pytest.mark.integration
@pytest.mark.anyio
async def test_extract_audio_produces_aligned_artifact(tmp_path) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / FIXTURE.name
    copyfile(FIXTURE, source_path)
    digest = sha256(source_path.read_bytes()).hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        media_discoverer=GstPbutilsMediaDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(audio_extractor=GstAudioExtractor()),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "extract_audio",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "extract-audio-full-track",
                "source": {
                    "uri": f"workspace://inputs/{FIXTURE.name}",
                    "expected_sha256": digest,
                },
                "options": {},
                "execution": {"timeout_seconds": 10},
            },
        )

    result = ExtractAudioResult.model_validate(response.structured_content)
    assert response.result_type == "complete"
    assert result.status == "ok"
    assert result.data is not None
    assert result.source is not None
    assert result.source.sha256 == digest
    assert result.data.sample_rate_hz == 16_000
    assert result.data.channels == 1
    assert result.data.sample_format == "S16LE"
    assert result.data.requested_source_range is None
    assert result.data.actual_source_range.start_ns == 0
    assert 1_950_000_000 <= result.data.actual_source_range.end_ns <= 2_050_000_000
    assert len(result.artifacts) == 1

    artifact = result.artifacts[0]
    assert artifact.uri.startswith("workspace://artifacts/")
    assert artifact.media_type == "audio/wav"
    assert artifact.sha256.startswith("sha256:")
    artifact_path = workspace_root / "artifacts" / artifact.uri.removeprefix("workspace://artifacts/")
    artifact_bytes = artifact_path.read_bytes()
    assert artifact.size_bytes == len(artifact_bytes)
    assert artifact.sha256 == f"sha256:{sha256(artifact_bytes).hexdigest()}"

    with open_wave(str(artifact_path), "rb") as wave_file:
        assert wave_file.getnchannels() == 1
        assert wave_file.getframerate() == 16_000
        assert wave_file.getsampwidth() == 2
        assert wave_file.getnframes() * 1_000_000_000 // 16_000 == (
            result.data.actual_source_range.end_ns - result.data.actual_source_range.start_ns
        )

    assert result.metrics.bus_outcome == "eos"
    assert result.metrics.pipeline_final_state == "NULL"


@pytest.mark.integration
@pytest.mark.anyio
async def test_extract_audio_maps_requested_source_range(tmp_path) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / FIXTURE.name
    copyfile(FIXTURE, source_path)
    digest = sha256(source_path.read_bytes()).hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        media_discoverer=GstPbutilsMediaDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(audio_extractor=GstAudioExtractor()),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "extract_audio",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "extract-audio-range",
                "source": {
                    "uri": f"workspace://inputs/{FIXTURE.name}",
                    "expected_sha256": digest,
                },
                "options": {
                    "source_range": {
                        "start_ns": 500_000_000,
                        "end_ns": 1_500_000_000,
                    }
                },
                "execution": {"timeout_seconds": 10},
            },
        )

    result = ExtractAudioResult.model_validate(response.structured_content)
    assert result.status == "ok"
    assert result.data is not None
    assert result.data.requested_source_range is not None
    assert result.data.requested_source_range.start_ns == 500_000_000
    assert result.data.requested_source_range.end_ns == 1_500_000_000
    actual = result.data.actual_source_range
    assert 500_000_000 <= actual.start_ns < 550_000_000
    # Exact: the sample whose own timestamp sits *on* the requested end is not admitted, because a
    # half-open range excludes its end. Both boundaries of this request are whole numbers of samples
    # at 16 kHz, so there is no trailing part-sample to admit either.
    assert actual.end_ns == 1_500_000_000

    artifact = result.artifacts[0]
    artifact_path = workspace_root / "artifacts" / artifact.uri.removeprefix("workspace://artifacts/")
    with open_wave(str(artifact_path), "rb") as wave_file:
        emitted_duration_ns = wave_file.getnframes() * 1_000_000_000 // wave_file.getframerate()
    assert emitted_duration_ns == actual.end_ns - actual.start_ns
    assert artifact.source_range == actual


@pytest.mark.integration
@pytest.mark.anyio
async def test_extract_audio_publishes_a_real_piece_set(tmp_path) -> None:
    """A split over real media, at the only multi-piece geometry the committed fixtures admit.

    One second pieces repeating half a second over the two second fixture: `MIN_PIECE_DURATION_NS` is
    one second, so nothing shorter is a legal request, and the half-second stride is what makes a set
    rather than a pair. This is the case no fake can prove, because the boundaries are measured from
    the samples each seek actually landed on: the service publishes what the run reported, and the
    result's own geometry validator refuses the reply if any measured span disagrees with the two
    numbers the data block states.

    The count is asserted as a floor rather than a figure. The fixture's audio track runs for about two
    seconds and where it ends decides whether a fourth piece extends the chain or repeats its
    predecessor and is dropped, so pinning the count here would pin a property of the fixture's tail
    rather than of this tool.
    """
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / FIXTURE.name
    copyfile(FIXTURE, source_path)
    digest = sha256(source_path.read_bytes()).hexdigest()
    lifecycle: list[str] = []
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        media_discoverer=GstPbutilsMediaDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(audio_extractor=GstAudioExtractor(lifecycle.append)),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "extract_audio",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "extract-audio-piece-set",
                "source": {
                    "uri": f"workspace://inputs/{FIXTURE.name}",
                    "expected_sha256": digest,
                },
                "options": {
                    "piece_duration_ns": 1_000_000_000,
                    "overlap_ns": 500_000_000,
                },
                "execution": {"timeout_seconds": 30},
            },
        )

    result = ExtractAudioResult.model_validate(response.structured_content)
    assert result.status == "ok", result.error
    assert result.data is not None
    assert result.data.requested_piece_duration_ns == 1_000_000_000
    assert result.data.piece_duration_ns == 1_000_000_000
    assert result.data.overlap_ns == 500_000_000
    assert result.data.requested_source_range is None
    assert result.data.piece_count == len(result.artifacts) >= 3
    # Every piece is its own file, its own id, and its own placement.
    assert len({artifact.artifact_id for artifact in result.artifacts}) == (result.data.piece_count)
    assert len({artifact.uri for artifact in result.artifacts}) == result.data.piece_count
    # Exact, not windowed. This fixture's audio starts at zero and no range was requested, so every
    # piece boundary is decided arithmetic: piece i starts one 500 ms stride after piece i-1. A
    # tolerance here would absorb exactly the seek drift the adapter refuses a piece for.
    assert result.data.actual_source_range.start_ns == 0
    assert [artifact.source_range.start_ns for artifact in result.artifacts] == [
        index * 500_000_000 for index in range(result.data.piece_count)
    ]
    assert result.artifacts[-1].source_range.end_ns == (result.data.actual_source_range.end_ns)
    # Redundant with the result's own geometry validator, which has already refused the reply above if
    # any of it were false. It is here so a real drift names the pair it happened between.
    for earlier, later in zip(result.artifacts, result.artifacts[1:]):
        assert earlier.source_range.end_ns - later.source_range.start_ns == 500_000_000
        assert earlier.source_range.end_ns - earlier.source_range.start_ns == (1_000_000_000)

    for artifact in result.artifacts:
        artifact_path = workspace_root / "artifacts" / artifact.uri.removeprefix("workspace://artifacts/")
        artifact_bytes = artifact_path.read_bytes()
        assert artifact.size_bytes == len(artifact_bytes)
        assert artifact.sha256 == f"sha256:{sha256(artifact_bytes).hexdigest()}"
        with open_wave(str(artifact_path), "rb") as wave_file:
            assert wave_file.getnchannels() == 1
            assert wave_file.getframerate() == 16_000
            assert wave_file.getsampwidth() == 2
            # The samples a piece holds and the span it claims are one fact, per piece.
            assert wave_file.getnframes() * 1_000_000_000 // 16_000 == (
                artifact.source_range.end_ns - artifact.source_range.start_ns
            )

    assert result.metrics.bus_outcome == "eos"
    assert result.metrics.pipeline_final_state == "NULL"
    # One pipeline per piece, each reaching its terminal state before the next was built.
    assert lifecycle == ["PLAYING", "NULL"] * result.data.piece_count
    artifact_root = workspace_root / "artifacts"
    assert list(artifact_root.rglob("*.partial")) == []
    assert len(list(artifact_root.rglob("*.wav"))) == result.data.piece_count


@pytest.mark.integration
@pytest.mark.anyio
async def test_extract_audio_fails_cleanly_without_audio(tmp_path) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / VIDEO_ONLY_FIXTURE.name
    copyfile(VIDEO_ONLY_FIXTURE, source_path)
    digest = sha256(source_path.read_bytes()).hexdigest()
    lifecycle: list[str] = []
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        media_discoverer=GstPbutilsMediaDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(audio_extractor=GstAudioExtractor(lifecycle.append)),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "extract_audio",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "extract-audio-no-stream",
                "source": {
                    "uri": f"workspace://inputs/{VIDEO_ONLY_FIXTURE.name}",
                    "expected_sha256": digest,
                },
                "execution": {"timeout_seconds": 10},
            },
        )

    result = ExtractAudioResult.model_validate(response.structured_content)
    assert response.result_type == "complete"
    assert result.status == "error"
    assert result.data is None
    assert result.artifacts == []
    assert result.source is not None
    assert result.source.sha256 == digest
    assert result.error is not None
    assert result.error.code == "NO_AUDIO_STREAM"
    assert result.error.category == "media"
    assert result.metrics.bus_outcome is None
    assert result.metrics.pipeline_final_state is None
    assert lifecycle == []
    artifact_root = workspace_root / "artifacts"
    assert not artifact_root.exists() or not any(artifact_root.rglob("*.*"))


@pytest.mark.integration
@pytest.mark.anyio
async def test_extract_audio_never_completes_partial_file(tmp_path) -> None:
    class FailingFinalizeStore(WorkspaceArtifactStore):
        # `finalize_many` is the transaction a set is published through, and a one-piece set goes
        # through it too. Overriding the single-artifact `finalize` would intercept nothing.
        async def finalize_many(self, context, artifacts):
            raise ArtifactStoreError("injected finalization failure")

    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / FIXTURE.name
    copyfile(FIXTURE, source_path)
    digest = sha256(source_path.read_bytes()).hexdigest()
    lifecycle: list[str] = []
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        media_discoverer=GstPbutilsMediaDiscoverer(),
        artifact_store=FailingFinalizeStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(audio_extractor=GstAudioExtractor(lifecycle.append)),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "extract_audio",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "extract-audio-write-failure",
                "source": {
                    "uri": f"workspace://inputs/{FIXTURE.name}",
                    "expected_sha256": digest,
                },
                "execution": {"timeout_seconds": 10},
            },
        )

    result = ExtractAudioResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.data is None
    assert result.artifacts == []
    assert result.error is not None
    assert result.error.code == "ARTIFACT_WRITE_FAILED"
    assert result.metrics.bus_outcome == "eos"
    assert result.metrics.pipeline_final_state == "NULL"
    assert result.pipeline is not None
    assert result.pipeline.gstreamer == "1.28.2"
    assert lifecycle == ["PLAYING", "NULL"]
    artifact_root = workspace_root / "artifacts"
    assert list(artifact_root.rglob("*.wav")) == []
    assert list(artifact_root.rglob("*.partial")) == []


@pytest.mark.security
@pytest.mark.integration
@pytest.mark.anyio
async def test_extract_audio_returns_stable_corrupt_media_error(tmp_path) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / "truncated.mp4"
    source_path.write_bytes(FIXTURE.read_bytes()[:256])
    digest = sha256(source_path.read_bytes()).hexdigest()
    lifecycle: list[str] = []
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        media_discoverer=GstPbutilsMediaDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(audio_extractor=GstAudioExtractor(lifecycle.append)),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "extract_audio",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "extract-audio-corrupt",
                "source": {
                    "uri": "workspace://inputs/truncated.mp4",
                    "expected_sha256": digest,
                },
                "execution": {"timeout_seconds": 10},
            },
        )

    result = ExtractAudioResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.data is None
    assert result.artifacts == []
    assert result.error is not None
    assert result.error.code == "MEDIA_CORRUPT"
    assert result.metrics.bus_outcome is None
    assert result.metrics.pipeline_final_state is None
    assert lifecycle == []
    artifact_root = workspace_root / "artifacts"
    assert not artifact_root.exists()
