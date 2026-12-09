# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
# One module for the tool's whole protocol layer; splitting it by concern is a separate change.
# pylint: disable=too-many-lines
# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

import json
from collections.abc import Callable
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import anyio
import pytest
from mcp import Client

from media_mcp.artifacts.workspace import WorkspaceArtifactStore
from media_mcp.contracts.audio import (
    MAX_AUDIO_PIECES_PER_RESULT,
    NS_PER_AUDIO_SAMPLE,
    ExtractAudioRequest,
    ExtractAudioResult,
)
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.mcp.server import PROTOCOL_VERSION, MediaAdapters, create_server
from media_mcp.pipelines.audio import (
    AudioExtraction,
    AudioExtractionCancelled,
    AudioExtractionError,
    AudioPieceOutput,
    AudioPiecePlan,
    audio_piece_spans,
)
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.discover import (
    DiscoveredAudioStream,
    DiscoveredMedia,
    DiscoveredVideoStream,
)
from media_mcp.pipelines.extract_audio import ExtractAudioService
from media_mcp.pipelines.gst_audio import AudioTimestampTracker
from media_mcp.sources.workspace import WorkspaceSourceResolver


class FakeVideoDiscoverer:
    def __init__(
        self,
        *,
        video_streams: tuple[DiscoveredVideoStream, ...] | None = None,
        duration_ns: int = 2_000_000_000,
    ) -> None:
        self.calls = 0
        # Parameterised so one test can present a source long enough for the piece ceiling to bite.
        # Every other test wants the two-second fixture the media directory actually holds.
        self.duration_ns = duration_ns
        self.video_streams = video_streams or (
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

    async def discover(self, source_path: Path, timeout_seconds: float) -> DiscoveredMedia:
        self.calls += 1
        return DiscoveredMedia(
            container="video/quicktime, variant=iso",
            duration_ns=self.duration_ns,
            seekable=True,
            video_streams=self.video_streams,
            audio_streams=(
                DiscoveredAudioStream(
                    index=0,
                    codec="audio/mpeg, mpegversion=4",
                    channels=2,
                    sample_rate_hz=48_000,
                ),
            ),
        )


def _planned_spans(plan: AudioPiecePlan) -> tuple[tuple[int, int], ...]:
    """The spans a run that landed exactly where it was asked to would measure.

    Derived with the same shared function the adapter uses, from the range the plan says to tile, so
    these tests exercise the service against the geometry the port promises rather than against a
    second copy of the arithmetic.
    """
    start_ns, end_ns = plan.requested_range or (0, plan.source_duration_ns)
    return audio_piece_spans(
        start_ns=start_ns,
        end_ns=end_ns,
        piece_duration_ns=plan.piece_duration_ns,
        overlap_ns=plan.overlap_ns,
    )


def _emit_piece(plan: AudioPiecePlan, index: int, span: tuple[int, int]) -> AudioPieceOutput:
    start_ns, end_ns = span
    plan.output_paths[index].write_bytes(b"RIFF" + b"controlled-wave-bytes")
    return AudioPieceOutput(
        output_index=index,
        sample_count=(end_ns - start_ns) * 16_000 // 1_000_000_000,
        actual_start_ns=start_ns,
        actual_end_ns=end_ns,
    )


class FakeAudioExtractor:
    """One measured piece per staged slot, at the placement the plan asked for.

    A real run measures each boundary and may fill fewer slots than it was given; this fills them
    all, which is the case the geometry validator must admit.
    """

    def __init__(self) -> None:
        self.calls = 0
        self.plans: list[AudioPiecePlan] = []

    async def extract(self, plan: AudioPiecePlan) -> AudioExtraction:
        self.calls += 1
        self.plans.append(plan)
        return AudioExtraction(
            pieces=tuple(_emit_piece(plan, index, span) for index, span in enumerate(_planned_spans(plan))),
            bus_outcome="eos",
            pipeline_final_state="NULL",
            gstreamer_version="1.28.2",
        )


class DriftingAudioExtractor(FakeAudioExtractor):
    """An adapter whose measured set disagrees with the geometry its plan asked for.

    Real drift comes from a seek landing a sample early or a stream ending short of its own duration.
    Injecting it is the only way a host test reaches the case, because a fake that measures exactly what
    it planned can never produce a set the result contract refuses.
    """

    def __init__(
        self,
        drift: Callable[[tuple[AudioPieceOutput, ...]], tuple[AudioPieceOutput, ...]],
    ) -> None:
        super().__init__()
        self._drift = drift

    async def extract(self, plan: AudioPiecePlan) -> AudioExtraction:
        extraction = await super().extract(plan)
        return replace(extraction, pieces=self._drift(extraction.pieces))


class CountingArtifactStore(WorkspaceArtifactStore):
    """The real store, counting the publication transactions it was asked to run.

    A set is published in one transaction, so the count is how a test tells "nothing was published"
    apart from "each piece was published on its own".
    """

    def __init__(self) -> None:
        super().__init__()
        self.finalize_many_calls = 0

    async def finalize_many(self, context, artifacts):
        self.finalize_many_calls += 1
        return await super().finalize_many(context, artifacts)


def _provision(tmp_path):
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / "clip.mp4"
    source_path.write_bytes(b"controlled media")
    digest = sha256(source_path.read_bytes()).hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    return workspace_root, context, digest


@pytest.mark.anyio
async def test_extract_audio_service_and_mcp_results_match(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    source_resolver = WorkspaceSourceResolver(max_source_bytes=1024)
    discoverer = FakeVideoDiscoverer()
    extractor = FakeAudioExtractor()
    artifact_store = WorkspaceArtifactStore()
    direct_service = ExtractAudioService(
        execution_context=context,
        source_resolver=source_resolver,
        discoverer=discoverer,
        artifact_store=artifact_store,
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )
    request_payload = {
        "workspace_id": context.workspace_handle.workspace_id,
        "idempotency_key": "direct-call",
        "source": {
            "uri": "workspace://inputs/clip.mp4",
            "expected_sha256": digest,
        },
        "options": {},
        "execution": {"timeout_seconds": 10},
    }
    direct = await direct_service.extract(ExtractAudioRequest.model_validate(request_payload))
    server = create_server(
        execution_context=context,
        source_resolver=source_resolver,
        media_discoverer=discoverer,
        artifact_store=artifact_store,
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(audio_extractor=extractor),
    )
    request_payload["idempotency_key"] = "mcp-call"

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool("extract_audio", request_payload)

    through_mcp = ExtractAudioResult.model_validate(response.structured_content)
    direct_payload = direct.model_dump(exclude={"operation_id", "metrics"})
    mcp_payload = through_mcp.model_dump(exclude={"operation_id", "metrics"})
    assert response.result_type == "complete"
    assert response.is_error is False
    assert mcp_payload == direct_payload
    # This call named no span, so both the set and its single record report null rather than
    # repeating the measured range under a requested name — a consumer that read the record would
    # otherwise compute zero drift against a boundary the caller never gave.
    assert through_mcp.data is not None
    assert through_mcp.data.requested_source_range is None
    # `artifacts` is the piece list, so a whole-source call is one piece covering the measured range.
    # That range is the record publication wrote beside the bytes, which is the one `transcribe_audio`
    # offsets every segment by.
    assert through_mcp.data.piece_count == len(through_mcp.artifacts) == 1
    assert through_mcp.data.actual_source_range == through_mcp.artifacts[0].source_range
    assert through_mcp.metrics.bus_outcome == direct.metrics.bus_outcome == "eos"
    assert through_mcp.metrics.pipeline_final_state == (direct.metrics.pipeline_final_state) == "NULL"


@pytest.mark.anyio
async def test_published_artifact_id_hashes_the_configuration_the_result_reports(
    tmp_path,
) -> None:
    """The reported configuration and the one hashed into artifact identity are one fact.

    `docs/using/contract-semantics.md#identifiers-and-idempotency` makes the effective
    configuration part of every artifact id, and `execution.configuration` is where a caller reads
    what that configuration was. Nothing else in the suite ties the two together: they were spelled
    as two literals in this module, so editing one and not the other decoupled published identity
    from reported configuration with every test still green.

    This rebuilds the identity from what the *result* says — its source id, tool contract,
    configuration, and actual source range — and requires the digest to match the published id. It
    fails if either spelling drifts, whichever one it is.
    """
    _, context, digest = _provision(tmp_path)
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=FakeAudioExtractor(),
        capacity=MediaOperationCapacity(1),
    )

    result = await service.extract(
        ExtractAudioRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "identity-call",
                "source": {
                    "uri": "workspace://inputs/clip.mp4",
                    "expected_sha256": digest,
                },
                "options": {"stream_index": 0},
            }
        )
    )

    assert result.status == "ok"
    assert result.data is not None
    assert result.source is not None
    identity = {
        "source_id": result.source.source_id,
        "tool_contract": result.execution.tool_contract,
        "configuration": result.execution.configuration,
        "role": "analysis-ready-audio",
        "stream_index": 0,
        # The piece's own index within the set, under the name the identity really hashes. Hard-coding
        # it here is what makes a rename or a dropped key fail rather than silently republish every
        # audio artifact under a new id.
        "piece_index": 0,
        # This call named no range, so the requested boundaries are null rather than the measured
        # ones. Asserting them as null is what stops the identity quietly falling back to the actual
        # range, which would make a whole-source extraction and a range request that happened to
        # land on the same samples collide under one id.
        "requested_start_ns": None,
        "requested_end_ns": None,
        "actual_start_ns": result.data.actual_source_range.start_ns,
        "actual_end_ns": result.data.actual_source_range.end_ns,
    }
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))

    assert result.artifacts[0].artifact_id == sha256(canonical.encode("utf-8")).hexdigest()
    # There is no second identifier to keep in step: the artifact id is the piece's id.


@pytest.mark.anyio
async def test_extract_audio_replays_and_rejects_conflicting_request(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    discoverer = FakeVideoDiscoverer()
    extractor = FakeAudioExtractor()
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=discoverer,
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(audio_extractor=extractor),
    )
    request = {
        "workspace_id": context.workspace_handle.workspace_id,
        "idempotency_key": "stable-key",
        "source": {
            "uri": "workspace://inputs/clip.mp4",
            "expected_sha256": digest,
        },
    }

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        first_response = await client.call_tool("extract_audio", request)
        replay_response = await client.call_tool("extract_audio", request)
        conflict_response = await client.call_tool(
            "extract_audio",
            request
            | {
                "options": {
                    "source_range": {
                        "start_ns": 500_000_000,
                        "end_ns": 1_500_000_000,
                    }
                }
            },
        )

    first = ExtractAudioResult.model_validate(first_response.structured_content)
    replay = ExtractAudioResult.model_validate(replay_response.structured_content)
    conflict = ExtractAudioResult.model_validate(conflict_response.structured_content)
    assert replay == first
    assert discoverer.calls == 1
    assert extractor.calls == 1
    assert conflict.status == "error"
    assert conflict.operation_id == first.operation_id
    assert conflict.error is not None
    assert conflict.error.code == "IDEMPOTENCY_CONFLICT"
    assert conflict.source is None


@pytest.mark.anyio
async def test_extract_audio_replays_across_both_spellings_of_the_workspace(tmp_path) -> None:
    """Omitting `workspace_id` and supplying the right one are the same request, not two.

    This is the property that makes the argument optional safe rather than merely convenient. The
    idempotency hash covers the request with the key excluded, so if an absent identifier reached a
    service as `None` instead of being filled in, a retry that changed spelling would be refused with
    `IDEMPOTENCY_CONFLICT` — the caller would be told its own retry disagreed with itself.
    """
    _, context, digest = _provision(tmp_path)
    discoverer = FakeVideoDiscoverer()
    extractor = FakeAudioExtractor()
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=discoverer,
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(audio_extractor=extractor),
    )
    without_workspace = {
        "idempotency_key": "either-spelling",
        "source": {"uri": "workspace://inputs/clip.mp4", "expected_sha256": digest},
    }
    with_workspace = without_workspace | {"workspace_id": context.workspace_handle.workspace_id}

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        first_response = await client.call_tool("extract_audio", without_workspace)
        replay_response = await client.call_tool("extract_audio", with_workspace)

    first = ExtractAudioResult.model_validate(first_response.structured_content)
    replay = ExtractAudioResult.model_validate(replay_response.structured_content)
    assert first.status == "ok"
    assert replay == first
    # The work ran once. A conflict or a second execution would both show up here.
    assert discoverer.calls == 1
    assert extractor.calls == 1


@pytest.mark.security
@pytest.mark.anyio
async def test_extract_audio_checks_authorization_before_backend(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    discoverer = FakeVideoDiscoverer()
    extractor = FakeAudioExtractor()
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=discoverer,
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(audio_extractor=extractor),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "extract_audio",
            {
                "workspace_id": "unauthorized-workspace",
                "idempotency_key": "denied",
                "source": {
                    "uri": "workspace://inputs/clip.mp4",
                    "expected_sha256": digest,
                },
            },
        )

    result = ExtractAudioResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "SOURCE_UNAVAILABLE"
    assert discoverer.calls == 0
    assert extractor.calls == 0


@pytest.mark.security
@pytest.mark.anyio
async def test_extract_audio_checks_checksum_before_backend(tmp_path) -> None:
    _, context, _ = _provision(tmp_path)
    discoverer = FakeVideoDiscoverer()
    extractor = FakeAudioExtractor()
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=discoverer,
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(audio_extractor=extractor),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "extract_audio",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "checksum-mismatch",
                "source": {
                    "uri": "workspace://inputs/clip.mp4",
                    "expected_sha256": "0" * 64,
                },
            },
        )

    result = ExtractAudioResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "SOURCE_CHECKSUM_MISMATCH"
    assert result.source is None
    assert discoverer.calls == 0
    assert extractor.calls == 0


@pytest.mark.anyio
async def test_extract_audio_rejects_non_seekable_media_before_extraction(
    tmp_path,
) -> None:
    class NonSeekableDiscoverer(FakeVideoDiscoverer):
        async def discover(self, source_path: Path, timeout_seconds: float) -> DiscoveredMedia:
            discovered = await super().discover(source_path, timeout_seconds)
            return DiscoveredMedia(
                container=discovered.container,
                duration_ns=discovered.duration_ns,
                seekable=False,
                video_streams=discovered.video_streams,
                audio_streams=discovered.audio_streams,
            )

    _, context, digest = _provision(tmp_path)
    discoverer = NonSeekableDiscoverer()
    extractor = FakeAudioExtractor()
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=discoverer,
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(audio_extractor=extractor),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "extract_audio",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "non-seekable",
                "source": {
                    "uri": "workspace://inputs/clip.mp4",
                    "expected_sha256": digest,
                },
            },
        )

    result = ExtractAudioResult.model_validate(response.structured_content)
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "UNSUPPORTED_MEDIA"
    assert extractor.calls == 0


def _video_stream(**overrides) -> DiscoveredVideoStream:
    fields: dict[str, object] = {
        "index": 0,
        "codec": "video/x-h264",
        "width": 320,
        "height": 240,
        "frame_rate_numerator": 30,
        "frame_rate_denominator": 1,
        "pixel_aspect_ratio_numerator": 1,
        "pixel_aspect_ratio_denominator": 1,
    }
    fields.update(overrides)
    return DiscoveredVideoStream(**fields)  # type: ignore[arg-type]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "stream",
    [
        pytest.param(_video_stream(width=3840, height=2160), id="oversized-resolution"),
        pytest.param(_video_stream(width=1920, height=1200), id="oversized-height"),
        pytest.param(
            _video_stream(frame_rate_numerator=120, frame_rate_denominator=1),
            id="excess-frame-rate",
        ),
    ],
)
async def test_extract_audio_rejects_video_outside_operating_envelope(tmp_path, stream) -> None:
    """The 1920x1080/60 fps envelope admits the same sources for audio as for frames.

    `docs/using/contract-semantics.md` freezes one envelope for the whole profile, so a source
    `sample_frames` refuses must not be accepted here just because this tool only wants the
    audio track — the admission answer is a property of the source, not of the output.
    """

    _, context, digest = _provision(tmp_path)
    discoverer = FakeVideoDiscoverer(video_streams=(stream,))
    extractor = FakeAudioExtractor()
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=discoverer,
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )

    result = await service.extract(
        ExtractAudioRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "outside-envelope",
                "source": {
                    "uri": "workspace://inputs/clip.mp4",
                    "expected_sha256": digest,
                },
            }
        )
    )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "UNSUPPORTED_MEDIA"
    assert result.error.category == "media"
    assert discoverer.calls == 1
    assert extractor.calls == 0


@pytest.mark.anyio
@pytest.mark.parametrize("duration_seconds", [2, 120, 121, 300, 900])
async def test_a_bare_request_serves_every_admissible_source_length(tmp_path, duration_seconds) -> None:
    """No options at all has to work on any source the envelope admits, at every length.

    This is the guard on the tool's primary use case. A default piece length would turn a bare request
    into a split request on every source longer than that length: one file became many, every artifact
    id changed, and a caller who named nothing got a geometry it never asked for. Every committed
    fixture is two seconds, so nothing else in the suite would notice: 121 s upward is the whole gap.
    """

    _, context, digest = _provision(tmp_path)
    extractor = FakeAudioExtractor()
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(duration_ns=duration_seconds * 1_000_000_000),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )

    result = await service.extract(
        ExtractAudioRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": f"bare-{duration_seconds}",
                "source": {"uri": "workspace://inputs/clip.mp4", "expected_sha256": digest},
            }
        )
    )

    assert result.status == "ok"
    assert result.data is not None
    assert result.data.piece_count == len(result.artifacts) == 1
    assert result.data.requested_piece_duration_ns is None
    assert result.data.overlap_ns == 0


@pytest.mark.anyio
async def test_a_split_request_publishes_the_whole_piece_set_in_source_order(
    tmp_path,
) -> None:
    """The behavior this version adds: a named piece length publishes a set, not a refusal.

    Six second pieces repeating three over a 29 second source, which is the recommended geometry on a
    span that does not divide by the stride. The expected spans are written out rather than recomputed,
    so this test disagrees with the planner if the planner is wrong. Two properties of the tail are
    visible in them: the last piece is short because it stops at the end of the range, and the tenth
    start the stride would allow is *not* published, because a piece from 27 s would end at 29 s like
    its predecessor and so cover nothing new.
    """

    expected_spans = (
        (0, 6),
        (3, 9),
        (6, 12),
        (9, 15),
        (12, 18),
        (15, 21),
        (18, 24),
        (21, 27),
        (24, 29),
    )
    _, context, digest = _provision(tmp_path)
    extractor = FakeAudioExtractor()
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(duration_ns=29_000_000_000),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )

    result = await service.extract(
        ExtractAudioRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "split-set",
                "source": {"uri": "workspace://inputs/clip.mp4", "expected_sha256": digest},
                "options": {
                    "piece_duration_ns": 6_000_000_000,
                    "overlap_ns": 3_000_000_000,
                },
            }
        )
    )

    assert result.status == "ok"
    assert result.data is not None
    assert result.data.piece_count == len(result.artifacts) == len(expected_spans)
    assert [
        (
            artifact.source_range.start_ns // 1_000_000_000,
            artifact.source_range.end_ns // 1_000_000_000,
        )
        for artifact in result.artifacts
    ] == list(expected_spans)
    assert result.data.requested_piece_duration_ns == 6_000_000_000
    assert result.data.piece_duration_ns == 6_000_000_000
    assert result.data.overlap_ns == 3_000_000_000
    assert result.data.requested_source_range is None
    assert result.data.actual_source_range.start_ns == 0
    assert result.data.actual_source_range.end_ns == 29_000_000_000
    # Every piece is its own artifact. Two pieces of one source that hashed the same identity would
    # collide into one published file, and the count above would still pass.
    assert len({artifact.artifact_id for artifact in result.artifacts}) == len(expected_spans)
    assert len({artifact.uri for artifact in result.artifacts}) == len(expected_spans)
    # One run staged one slot per piece, and the whole set came from a single admission.
    assert extractor.calls == 1
    assert len(extractor.plans[0].output_paths) == len(expected_spans)
    assert extractor.plans[0].piece_duration_ns == 6_000_000_000
    assert extractor.plans[0].overlap_ns == 3_000_000_000
    assert extractor.plans[0].source_duration_ns == 29_000_000_000
    assert extractor.plans[0].requested_range is None


@pytest.mark.anyio
async def test_silence_the_run_filled_into_a_gap_is_published_and_reported(tmp_path) -> None:
    """A piece holding silence for a gap in the source's timestamps still succeeds, and says so.

    The piece covers its span because the timeline is what a transcript is placed on, but the
    silence is not audio the source had, so the result names the piece and how much of it there is.
    A set with none says nothing, which every other test here already holds.
    """
    _, context, digest = _provision(tmp_path)
    extractor = DriftingAudioExtractor(
        lambda pieces: tuple(
            replace(piece, silence_ns=50_000_000 if piece.output_index == 1 else 0) for piece in pieces
        )
    )
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(duration_ns=29_000_000_000),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )

    result = await service.extract(
        ExtractAudioRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "silence",
                "source": {"uri": "workspace://inputs/clip.mp4", "expected_sha256": digest},
                "options": {"piece_duration_ns": 6_000_000_000, "overlap_ns": 3_000_000_000},
            }
        )
    )

    assert result.status == "ok"
    assert len(result.artifacts) == 9
    assert len(result.warnings) == 1
    assert "piece 1" in result.warnings[0]
    assert "50000000 ns of silence" in result.warnings[0]


@pytest.mark.anyio
async def test_audio_the_run_dropped_from_an_overlap_is_reported_per_piece(tmp_path) -> None:
    """A piece missing audio its timestamps overlap still succeeds, and says what it left out.

    Dropping the overlap is what keeps the rest of the piece on the timeline, but the samples were
    the source's, so the result names the piece and how much. Two overlapping pieces that share one
    gap each speak of their own piece, so the notes do not read as two gaps.
    """
    _, context, digest = _provision(tmp_path)
    extractor = DriftingAudioExtractor(
        lambda pieces: tuple(
            replace(piece, silence_ns=50_000_000, dropped_ns=5_000_000) if piece.output_index in (1, 2) else piece
            for piece in pieces
        )
    )
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(duration_ns=29_000_000_000),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )

    result = await service.extract(
        ExtractAudioRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "dropped",
                "source": {"uri": "workspace://inputs/clip.mp4", "expected_sha256": digest},
                "options": {"piece_duration_ns": 6_000_000_000, "overlap_ns": 3_000_000_000},
            }
        )
    )

    assert result.status == "ok"
    assert len(result.artifacts) == 9
    assert len(result.warnings) == 4
    assert [warning.split(" ")[2] for warning in result.warnings] == ["1", "1", "2", "2"]
    assert all("contains 50000000 ns of silence" in warning for warning in result.warnings[0::2])
    assert all("leaves out 5000000 ns of the source's audio" in warning for warning in result.warnings[1::2])


@pytest.mark.anyio
async def test_an_off_grid_piece_length_is_served_at_the_length_it_publishes(
    tmp_path,
) -> None:
    """The length the adapter plans by is the quantized one, which is the one the result reports.

    A requested length is rounded down to a whole sample, and the adapter refuses any piece whose
    measured span is not exactly the span it planned. So handing the plan the *raw* request would put
    every planned boundary between two samples and a legal split request would come back refused for a
    drift it never had. One nanosecond past six seconds is the smallest request that tells the two
    figures apart, and every published boundary still has to land on the 16 kHz grid.
    """

    _, context, digest = _provision(tmp_path)
    extractor = FakeAudioExtractor()
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(duration_ns=29_000_000_000),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )

    result = await service.extract(
        ExtractAudioRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "off-grid-length",
                "source": {"uri": "workspace://inputs/clip.mp4", "expected_sha256": digest},
                "options": {
                    "piece_duration_ns": 6_000_000_001,
                    "overlap_ns": 3_000_000_000,
                },
            }
        )
    )

    assert result.status == "ok", result.error
    assert result.data is not None
    assert result.data.requested_piece_duration_ns == 6_000_000_001
    assert result.data.piece_duration_ns == 6_000_000_000
    # The figures the adapter plans by are the published ones, not the requested one.
    assert extractor.plans[0].piece_duration_ns == 6_000_000_000
    assert extractor.plans[0].overlap_ns == 3_000_000_000
    assert result.data.piece_count == len(result.artifacts) == 9
    for artifact in result.artifacts:
        assert artifact.source_range.start_ns % NS_PER_AUDIO_SAMPLE == 0
        assert artifact.source_range.end_ns % NS_PER_AUDIO_SAMPLE == 0


@pytest.mark.anyio
async def test_a_sub_sample_overlap_publishes_the_butt_joined_set_it_amounts_to(
    tmp_path,
) -> None:
    """An overlap smaller than one sample is served as the zero it quantizes to, and reported as zero.

    There is no `requested_overlap_ns` field to show the difference — one number describes the whole
    set — so the field description carries the rounding rule instead, and this pins the behavior that
    description promises. 62499 ns is one nanosecond under a single 16 kHz sample: nothing can be
    repeated, so the pieces butt-join and `overlap_ns` says so.
    """

    _, context, digest = _provision(tmp_path)
    extractor = FakeAudioExtractor()
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(duration_ns=29_000_000_000),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )

    result = await service.extract(
        ExtractAudioRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "sub-sample-overlap",
                "source": {"uri": "workspace://inputs/clip.mp4", "expected_sha256": digest},
                "options": {
                    "piece_duration_ns": 6_000_000_000,
                    "overlap_ns": NS_PER_AUDIO_SAMPLE - 1,
                },
            }
        )
    )

    assert result.status == "ok", result.error
    assert result.data is not None
    assert result.data.overlap_ns == 0
    assert extractor.plans[0].overlap_ns == 0
    # A six second stride rather than a nearly-six-second one: five pieces, and they touch exactly.
    assert result.data.piece_count == len(result.artifacts) == 5
    for earlier, later in zip(result.artifacts, result.artifacts[1:]):
        assert earlier.source_range.end_ns == later.source_range.start_ns


@pytest.mark.anyio
async def test_a_set_is_published_only_as_a_whole(tmp_path) -> None:
    """Nothing of a set reaches the workspace when its publication fails.

    `ExtractAudioResult.artifacts` promises exactly this: publication is atomic, so a failure leaves no
    half-written file behind. With N pieces staged, the failure mode this guards is a set where the
    first pieces were published and the rest were not — a caller holding artifact URIs that no result
    ever mentioned. The real store runs here, and the run fails it the way a set can genuinely fail it:
    one piece the pipeline reported and wrote no bytes for. Publishing the eight good pieces of nine
    would satisfy every other assertion in this file.
    """

    class OneEmptyPieceExtractor(FakeAudioExtractor):
        async def extract(self, plan: AudioPiecePlan) -> AudioExtraction:
            extraction = await super().extract(plan)
            plan.output_paths[len(extraction.pieces) - 1].write_bytes(b"")
            return extraction

    workspace_root, context, digest = _provision(tmp_path)
    artifact_store = CountingArtifactStore()
    extractor = OneEmptyPieceExtractor()
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(duration_ns=29_000_000_000),
        artifact_store=artifact_store,
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )

    result = await service.extract(
        ExtractAudioRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "failed-publication",
                "source": {"uri": "workspace://inputs/clip.mp4", "expected_sha256": digest},
                "options": {
                    "piece_duration_ns": 6_000_000_000,
                    "overlap_ns": 3_000_000_000,
                },
            }
        )
    )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "ARTIFACT_WRITE_FAILED"
    assert result.data is None
    assert result.artifacts == []
    # The whole set went through one transaction, and neither the published tree nor the staging
    # area holds anything afterwards.
    assert artifact_store.finalize_many_calls == 1
    assert extractor.calls == 1
    artifact_root = workspace_root / "artifacts"
    assert list(artifact_root.rglob("*.partial")) == []
    assert list(artifact_root.rglob("*.wav")) == []


@pytest.mark.anyio
async def test_the_set_holds_only_the_pieces_the_run_filled(tmp_path) -> None:
    """A staged slot is a slot the run may use, not a file it must write.

    An audio stream that starts later than the instant asked for shifts the whole tiling later and can
    cost the set its tail, so the adapter may hand back fewer pieces than were staged. The published
    set is then what came back — keyed by each piece's own `output_index`, the way keyframe-mode frame
    sampling publishes what the encode actually held — and `actual_source_range` ends where the last
    piece really ended rather than where the plan hoped it would.
    """

    class ShortSetExtractor(FakeAudioExtractor):
        async def extract(self, plan: AudioPiecePlan) -> AudioExtraction:
            self.calls += 1
            self.plans.append(plan)
            spans = _planned_spans(plan)[:-1]
            return AudioExtraction(
                pieces=tuple(_emit_piece(plan, index, span) for index, span in enumerate(spans)),
                bus_outcome="eos",
                pipeline_final_state="NULL",
                gstreamer_version="1.28.2",
            )

    _, context, digest = _provision(tmp_path)
    extractor = ShortSetExtractor()
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(duration_ns=29_000_000_000),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )

    result = await service.extract(
        ExtractAudioRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "short-set",
                "source": {"uri": "workspace://inputs/clip.mp4", "expected_sha256": digest},
                "options": {
                    "piece_duration_ns": 6_000_000_000,
                    "overlap_ns": 3_000_000_000,
                },
            }
        )
    )

    assert result.status == "ok"
    assert result.data is not None
    # Nine slots were staged and eight were filled, so eight pieces are published.
    assert len(extractor.plans[0].output_paths) == 9
    assert result.data.piece_count == len(result.artifacts) == 8
    assert result.data.actual_source_range.end_ns == 27_000_000_000
    assert result.artifacts[-1].source_range.end_ns == 27_000_000_000


#: The recommended geometry over the 29 second source, which is nine pieces with a short tail.
_SPLIT_OPTIONS = {"piece_duration_ns": 6_000_000_000, "overlap_ns": 3_000_000_000}


def _interior_piece_short_by_one_sample(
    pieces: tuple[AudioPieceOutput, ...],
) -> tuple[AudioPieceOutput, ...]:
    return (
        pieces[0],
        replace(pieces[1], actual_end_ns=pieces[1].actual_end_ns - NS_PER_AUDIO_SAMPLE),
        *pieces[2:],
    )


def _the_only_piece_ends_one_nanosecond_late(
    pieces: tuple[AudioPieceOutput, ...],
) -> tuple[AudioPieceOutput, ...]:
    return (replace(pieces[0], actual_end_ns=pieces[0].actual_end_ns + 1),)


def _no_pieces_at_all(
    pieces: tuple[AudioPieceOutput, ...],
) -> tuple[AudioPieceOutput, ...]:
    return ()


def _one_staged_output_claimed_twice(
    pieces: tuple[AudioPieceOutput, ...],
) -> tuple[AudioPieceOutput, ...]:
    return (pieces[0], replace(pieces[1], output_index=0), *pieces[2:])


def _a_piece_missing_from_the_middle(
    pieces: tuple[AudioPieceOutput, ...],
) -> tuple[AudioPieceOutput, ...]:
    return (pieces[0], *pieces[2:])


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("options", "drift", "expected_fragment"),
    [
        pytest.param(
            _SPLIT_OPTIONS,
            _interior_piece_short_by_one_sample,
            "does not tile the range",
            id="an interior piece one sample short is not the length the block states",
        ),
        pytest.param(
            {},
            _the_only_piece_ends_one_nanosecond_late,
            "whole number of samples",
            id="a single piece off the sample grid is a length no sample count can hold",
        ),
        pytest.param(
            _SPLIT_OPTIONS,
            _no_pieces_at_all,
            "produced no audio",
            id="a run that filled no slot at all is a media answer, not a write failure",
        ),
        pytest.param(
            _SPLIT_OPTIONS,
            _one_staged_output_claimed_twice,
            "do not each name one",
            id="two pieces claiming one staged file would publish its bytes under two spans",
        ),
        pytest.param(
            _SPLIT_OPTIONS,
            _a_piece_missing_from_the_middle,
            "does not tile the range",
            id="a hole in the middle of the set leaves a gap the geometry forbids",
        ),
    ],
)
async def test_a_measured_set_that_is_not_its_own_geometry_is_refused_before_publication(
    tmp_path, options, drift, expected_fragment
) -> None:
    """A set the result contract would reject is refused with nothing written, not after publication.

    The result's validators are exact arithmetic over the adapter's own measurements, so a seek that
    landed a sample early can make a perfectly ordinary run unserializable. Checking that *after*
    `finalize_many` would be too late twice over: the `ValidationError` leaves `extract` untyped, and
    the workspace keeps a published set that no result references and no caller can discover.

    So each of these is a typed `UNSUPPORTED_MEDIA` result carrying the run's own diagnostics, and the
    store is asserted never to have been asked to publish anything.
    """

    workspace_root, context, digest = _provision(tmp_path)
    artifact_store = CountingArtifactStore()
    extractor = DriftingAudioExtractor(drift)
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(duration_ns=29_000_000_000),
        artifact_store=artifact_store,
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )

    result = await service.extract(
        ExtractAudioRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "drifted-set",
                "source": {"uri": "workspace://inputs/clip.mp4", "expected_sha256": digest},
                "options": options,
            }
        )
    )

    assert result.status == "error"
    assert result.data is None
    assert result.artifacts == []
    assert result.error is not None
    assert result.error.code == "UNSUPPORTED_MEDIA"
    assert result.error.category == "media"
    # Not retryable: the same source and the same request measure the same thing again.
    assert result.error.retryable is False
    assert expected_fragment in result.error.message
    # The run happened, so its diagnostics are on the failure rather than dropped for it.
    assert result.metrics.bus_outcome == "eos"
    assert result.metrics.pipeline_final_state == "NULL"
    assert result.pipeline is not None
    # Nothing was ever offered to the store, so nothing can have been half-published.
    assert artifact_store.finalize_many_calls == 0
    artifact_root = workspace_root / "artifacts"
    assert list(artifact_root.rglob("*.wav")) == []
    assert list(artifact_root.rglob("*.partial")) == []


@pytest.mark.anyio
async def test_a_multi_piece_run_cancelled_mid_set_publishes_nothing(tmp_path) -> None:
    """Cancelling a split run has to clean up every staged slot, not the one a single piece used.

    Nine staged files are open across an `AsyncExitStack` here, and the pieces already written are real
    bytes on disk. Every one of them has to be gone, and the recorded cancellation has to replay as
    `cancelled` with the run's own terminal state.
    """

    class MidSetCancellationExtractor:
        def __init__(self) -> None:
            self.calls = 0
            self.started = anyio.Event()
            self.staged_count = 0

        async def extract(self, plan: AudioPiecePlan) -> AudioExtraction:
            self.calls += 1
            if self.calls != 1:
                raise AssertionError("terminal cancellation was not replayed")
            self.staged_count = len(plan.output_paths)
            for path in plan.output_paths[:3]:
                path.write_bytes(b"RIFF" + b"partial-piece-bytes")
            self.started.set()
            try:
                await anyio.sleep_forever()
            except anyio.get_cancelled_exc_class() as cancelled:
                raise AudioExtractionCancelled(
                    cancelled,
                    bus_outcome=None,
                    pipeline_final_state="NULL",
                    gstreamer_version="1.28.2",
                ) from cancelled
            raise AssertionError("unreachable")

    workspace_root, context, digest = _provision(tmp_path)
    extractor = MidSetCancellationExtractor()
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(duration_ns=29_000_000_000),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )
    request = ExtractAudioRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": "cancelled-mid-set",
            "source": {"uri": "workspace://inputs/clip.mp4", "expected_sha256": digest},
            "options": _SPLIT_OPTIONS,
        }
    )
    scope_ready = anyio.Event()
    finished = anyio.Event()
    cancel_scope: anyio.CancelScope | None = None

    async def run_extraction() -> None:
        nonlocal cancel_scope
        with anyio.CancelScope() as scope:
            cancel_scope = scope
            scope_ready.set()
            await service.extract(request)
        finished.set()

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run_extraction)
        await scope_ready.wait()
        await extractor.started.wait()
        assert cancel_scope is not None
        cancel_scope.cancel()
        await finished.wait()

    replay = await service.extract(request)
    assert extractor.staged_count == 9
    assert replay.status == "cancelled"
    assert replay.data is None
    assert replay.artifacts == []
    assert replay.error is not None
    assert replay.error.code is None
    assert replay.metrics.pipeline_final_state == "NULL"
    assert extractor.calls == 1
    artifact_root = workspace_root / "artifacts"
    assert list(artifact_root.rglob("*.partial")) == []
    assert list(artifact_root.rglob("*.wav")) == []


@pytest.mark.anyio
async def test_a_split_request_replays_the_whole_set_and_refuses_a_changed_geometry(
    tmp_path,
) -> None:
    """A retry of a split request replays the set it published, and a changed geometry is a conflict.

    The idempotency hash covers the options, so this is where a set is interesting: the reply carries N
    artifact references, and a replay that re-ran the extraction would publish new ids under the same
    key. The conflict case is the other half — the same key with a different piece length is a
    different request, not a retry of this one.
    """

    _, context, digest = _provision(tmp_path)
    discoverer = FakeVideoDiscoverer(duration_ns=29_000_000_000)
    extractor = FakeAudioExtractor()
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=discoverer,
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(audio_extractor=extractor),
    )
    request = {
        "workspace_id": context.workspace_handle.workspace_id,
        "idempotency_key": "split-replay",
        "source": {"uri": "workspace://inputs/clip.mp4", "expected_sha256": digest},
        "options": _SPLIT_OPTIONS,
    }

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        first_response = await client.call_tool("extract_audio", request)
        replay_response = await client.call_tool("extract_audio", request)
        conflict_response = await client.call_tool(
            "extract_audio",
            request | {"options": {"piece_duration_ns": 8_000_000_000, "overlap_ns": 3_000_000_000}},
        )

    first = ExtractAudioResult.model_validate(first_response.structured_content)
    replay = ExtractAudioResult.model_validate(replay_response.structured_content)
    conflict = ExtractAudioResult.model_validate(conflict_response.structured_content)
    assert first.status == "ok"
    assert first.data is not None
    assert first.data.piece_count == len(first.artifacts) == 9
    assert replay == first
    # One execution, so the replayed set is the published set rather than a second one beside it.
    assert discoverer.calls == 1
    assert extractor.calls == 1
    assert conflict.status == "error"
    assert conflict.error is not None
    assert conflict.error.code == "IDEMPOTENCY_CONFLICT"
    assert conflict.artifacts == []


@pytest.mark.anyio
async def test_the_piece_ceiling_names_a_length_that_is_accepted_on_retry(tmp_path) -> None:
    """A refusal that names a remedy has to name one the tool will not round back under.

    A requested length is quantized down to a whole sample, so a remedy computed as an exact division
    can be rounded straight back below the stride the ceiling needs, and the same request is refused
    again with the same figure. The span here is one nanosecond per piece past the ceiling's own
    division, which is exactly the case a round 900-second span hides: 900e9 divided by any power of two
    is already a whole number of samples, so the rounding this guards would never be reached.

    The retry is then *served*, which is the strongest form of "accepted on retry" available: the
    remedy is not merely a different refusal.
    """

    span_ns = MAX_AUDIO_PIECES_PER_RESULT * 1_000_000_001
    _, context, digest = _provision(tmp_path)
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(duration_ns=span_ns),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=FakeAudioExtractor(),
        capacity=MediaOperationCapacity(1),
    )

    def request(piece_duration_ns: int, key: str) -> ExtractAudioRequest:
        return ExtractAudioRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": key,
                "source": {"uri": "workspace://inputs/clip.mp4", "expected_sha256": digest},
                "options": {
                    "source_range": {"start_ns": 0, "end_ns": span_ns},
                    "piece_duration_ns": piece_duration_ns,
                    "overlap_ns": 0,
                },
            }
        )

    refused = await service.extract(request(1_000_000_000, "over-ceiling"))

    assert refused.status == "error"
    assert refused.error is not None
    remedy = int(refused.error.message.split("piece_duration_ns of at least ")[1].split(" ns")[0])
    # Quantizing the remedy down is what the service does to any requested length, and the figure has
    # to survive it: 1000000001 ns per piece is what the exact division gives, and it rounds back to
    # 1000000000, which needs 257 pieces again.
    assert remedy % NS_PER_AUDIO_SAMPLE == 0
    assert remedy > span_ns // MAX_AUDIO_PIECES_PER_RESULT

    served = await service.extract(request(remedy, "remedy"))

    assert served.status == "ok", served.error
    assert served.data is not None
    assert served.data.piece_count == len(served.artifacts) == MAX_AUDIO_PIECES_PER_RESULT
    assert served.data.piece_duration_ns == remedy


@pytest.mark.anyio
async def test_extract_audio_refuses_a_geometry_it_cannot_publish(tmp_path) -> None:
    """A set larger than one response can carry is refused, and the message names the way out.

    This is the one geometry refusal left: it is permanently impossible rather than merely unbuilt, so
    the message names the smallest piece length that would fit, the way `chunk_video` refuses one. It
    is decided from the request and the discovered span before a pipeline is opened, which is why the
    extractor is asserted never to have been called. 900 one-second pieces over a 900 second range is
    the worst case the envelope admits, and it needs at least 3.515625 seconds a piece.
    """

    options = {
        "source_range": {"start_ns": 0, "end_ns": 900_000_000_000},
        "piece_duration_ns": 1_000_000_000,
        "overlap_ns": 0,
    }
    expected_fragment = "at least 3515625000 ns"
    _, context, digest = _provision(tmp_path)
    extractor = FakeAudioExtractor()
    requested = options["source_range"]["end_ns"]
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(duration_ns=requested),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )

    result = await service.extract(
        ExtractAudioRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "unservable-geometry",
                "source": {"uri": "workspace://inputs/clip.mp4", "expected_sha256": digest},
                "options": options,
            }
        )
    )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "UNSUPPORTED_MEDIA"
    assert expected_fragment in result.error.message
    assert result.artifacts == []
    assert extractor.calls == 0


@pytest.mark.anyio
async def test_extract_audio_admits_variable_frame_rate_video(tmp_path) -> None:
    """An absent frame rate means variable, so the envelope check must not read it as a number."""

    _, context, digest = _provision(tmp_path)
    extractor = FakeAudioExtractor()
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(
            video_streams=(
                _video_stream(
                    frame_rate_numerator=None,
                    frame_rate_denominator=None,
                    variable_frame_rate=True,
                ),
            )
        ),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )

    result = await service.extract(
        ExtractAudioRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "variable-frame-rate",
                "source": {
                    "uri": "workspace://inputs/clip.mp4",
                    "expected_sha256": digest,
                },
            }
        )
    )

    assert result.status == "ok"
    assert result.error is None
    assert extractor.calls == 1


@pytest.mark.anyio
async def test_extract_audio_schema_requires_idempotency_and_marks_artifact_write(
    tmp_path,
) -> None:
    _, context, _ = _provision(tmp_path)
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=FakeVideoDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(audio_extractor=FakeAudioExtractor()),
    )

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    tool = tools["extract_audio"]
    assert "idempotency_key" in tool.input_schema["required"]
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is False
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.idempotent_hint is True
    assert tool.annotations.open_world_hint is False
    # The surprise this tool is chosen despite: it extracts audio and still refuses an audio-only
    # source. A caller who learns that from a failure has already wasted the call, and the
    # description is the only channel reaching a model selecting between tools.
    assert tool.description is not None
    assert "audio-only source is refused" in tool.description
    assert "probe_audio" in tool.description


@pytest.mark.anyio
async def test_extract_audio_reports_monotonic_request_progress(tmp_path) -> None:
    _, context, digest = _provision(tmp_path)
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        media_discoverer=FakeVideoDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(audio_extractor=FakeAudioExtractor()),
    )
    updates: list[tuple[float, float | None, str | None]] = []

    async def record_progress(progress: float, total: float | None, message: str | None) -> None:
        updates.append((progress, total, message))

    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "extract_audio",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "progress-operation",
                "source": {
                    "uri": "workspace://inputs/clip.mp4",
                    "expected_sha256": digest,
                },
            },
            progress_callback=record_progress,
        )

    result = ExtractAudioResult.model_validate(response.structured_content)
    assert result.status == "ok"
    assert [progress for progress, _, _ in updates] == [0, 25, 40, 90, 100]
    assert all(total == 100 for _, total, _ in updates)


@pytest.mark.anyio
async def test_extract_audio_pre_pipeline_cancellation_replays_null_diagnostics(
    tmp_path,
) -> None:
    class BlockingDiscoverer(FakeVideoDiscoverer):
        def __init__(self) -> None:
            super().__init__()
            self.started = anyio.Event()
            self.release = anyio.Event()

        async def discover(self, source_path: Path, timeout_seconds: float) -> DiscoveredMedia:
            self.calls += 1
            self.started.set()
            await self.release.wait()
            raise AssertionError("cancelled discovery resumed")

    workspace_root, context, digest = _provision(tmp_path)
    discoverer = BlockingDiscoverer()
    extractor = FakeAudioExtractor()
    repository = InMemoryIdempotencyRepository()
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=discoverer,
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=repository,
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )
    request = ExtractAudioRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": "cancelled-operation",
            "source": {
                "uri": "workspace://inputs/clip.mp4",
                "expected_sha256": digest,
            },
        }
    )
    scope_ready = anyio.Event()
    finished = anyio.Event()
    cancel_scope: anyio.CancelScope | None = None

    async def run_extraction() -> None:
        nonlocal cancel_scope
        with anyio.CancelScope() as scope:
            cancel_scope = scope
            scope_ready.set()
            await service.extract(request)
        finished.set()

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run_extraction)
        await scope_ready.wait()
        await discoverer.started.wait()
        assert cancel_scope is not None
        cancel_scope.cancel()
        await finished.wait()

    replay = await service.extract(request)
    assert replay.status == "cancelled"
    assert replay.data is None
    assert replay.artifacts == []
    assert replay.error is not None
    assert replay.error.code is None
    assert replay.metrics.bus_outcome is None
    assert replay.metrics.pipeline_final_state is None
    assert replay.pipeline is None
    assert discoverer.calls == 1
    assert extractor.calls == 0
    artifact_root = workspace_root / "artifacts"
    assert list(artifact_root.rglob("*.partial")) == []
    assert list(artifact_root.rglob("*.wav")) == []


@pytest.mark.anyio
async def test_extract_audio_pipeline_cancellation_replays_native_diagnostics(
    tmp_path,
) -> None:
    class PipelineCancellationExtractor:
        def __init__(self) -> None:
            self.calls = 0
            self.started = anyio.Event()

        async def extract(self, plan: AudioPiecePlan) -> AudioExtraction:
            self.calls += 1
            if self.calls != 1:
                raise AssertionError("terminal cancellation was not replayed")
            plan.output_paths[0].write_bytes(b"incomplete-wave")
            self.started.set()
            try:
                await anyio.sleep_forever()
            except anyio.get_cancelled_exc_class() as cancelled:
                raise AudioExtractionCancelled(
                    cancelled,
                    bus_outcome=None,
                    pipeline_final_state="NULL",
                    gstreamer_version="1.28.2",
                ) from cancelled
            raise AssertionError("unreachable")

    workspace_root, context, digest = _provision(tmp_path)
    extractor = PipelineCancellationExtractor()
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )
    request = ExtractAudioRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": "pipeline-cancelled-operation",
            "source": {
                "uri": "workspace://inputs/clip.mp4",
                "expected_sha256": digest,
            },
        }
    )
    scope_ready = anyio.Event()
    finished = anyio.Event()
    cancel_scope: anyio.CancelScope | None = None

    async def run_extraction() -> None:
        nonlocal cancel_scope
        with anyio.CancelScope() as scope:
            cancel_scope = scope
            scope_ready.set()
            await service.extract(request)
        finished.set()

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run_extraction)
        await scope_ready.wait()
        await extractor.started.wait()
        assert cancel_scope is not None
        cancel_scope.cancel()
        await finished.wait()

    replay = await service.extract(request)
    assert replay.status == "cancelled"
    assert replay.error is not None
    assert replay.error.code is None
    assert replay.metrics.bus_outcome is None
    assert replay.metrics.pipeline_final_state == "NULL"
    assert replay.pipeline is not None
    assert replay.pipeline.gstreamer == "1.28.2"
    assert extractor.calls == 1
    artifact_root = workspace_root / "artifacts"
    assert list(artifact_root.rglob("*.partial")) == []
    assert list(artifact_root.rglob("*.wav")) == []


@pytest.mark.anyio
async def test_extract_audio_concurrent_same_key_shares_one_execution(tmp_path) -> None:
    class CoordinatedRepository(InMemoryIdempotencyRepository):
        def __init__(self) -> None:
            super().__init__()
            self.waiter_reserved = anyio.Event()

        async def reserve(self, scope, request_hash, operation_id):
            reservation = await super().reserve(scope, request_hash, operation_id)
            if not reservation.owner:
                self.waiter_reserved.set()
            return reservation

    class CoordinatedAudioExtractor(FakeAudioExtractor):
        def __init__(self) -> None:
            super().__init__()
            self.started = anyio.Event()
            self.release = anyio.Event()

        async def extract(self, plan: AudioPiecePlan) -> AudioExtraction:
            self.started.set()
            await self.release.wait()
            return await super().extract(plan)

    _, context, digest = _provision(tmp_path)
    extractor = CoordinatedAudioExtractor()
    repository = CoordinatedRepository()
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=repository,
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )
    request = ExtractAudioRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": "concurrent-operation",
            "source": {
                "uri": "workspace://inputs/clip.mp4",
                "expected_sha256": digest,
            },
        }
    )
    results: list[ExtractAudioResult] = []

    async def run_extraction() -> None:
        results.append(await service.extract(request))

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run_extraction)
        await extractor.started.wait()
        task_group.start_soon(run_extraction)
        await repository.waiter_reserved.wait()
        extractor.release.set()

    assert extractor.calls == 1
    assert len(results) == 2
    assert results[0] == results[1]
    assert results[0].status == "ok"


@pytest.mark.security
@pytest.mark.anyio
async def test_extract_audio_rejects_excess_capacity_and_releases_slot(tmp_path) -> None:
    class BlockingAudioExtractor(FakeAudioExtractor):
        def __init__(self) -> None:
            super().__init__()
            self.started = anyio.Event()
            self.release = anyio.Event()

        async def extract(self, *args, **kwargs):
            self.started.set()
            await self.release.wait()
            return await super().extract(*args, **kwargs)

    _, context, digest = _provision(tmp_path)
    extractor = BlockingAudioExtractor()
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )

    def request(key: str) -> ExtractAudioRequest:
        return ExtractAudioRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": key,
                "source": {
                    "uri": "workspace://inputs/clip.mp4",
                    "expected_sha256": digest,
                },
            }
        )

    async def run_active() -> None:
        await service.extract(request("active"))

    excess: ExtractAudioResult | None = None
    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run_active)
        await extractor.started.wait()
        excess = await service.extract(request("excess"))
        extractor.release.set()

    assert excess is not None
    assert excess.status == "error"
    assert excess.error is not None
    assert excess.error.code == "CAPACITY_EXCEEDED"
    assert excess.error.retryable is True
    assert extractor.calls == 1

    healthy = await service.extract(request("follow-up"))
    assert healthy.status == "ok"
    assert extractor.calls == 2


@pytest.mark.anyio
async def test_extract_audio_unexpected_owner_failure_retries_waiter_and_replays(
    tmp_path,
) -> None:
    class CoordinatedRepository(InMemoryIdempotencyRepository):
        def __init__(self) -> None:
            super().__init__()
            self.waiter_reserved = anyio.Event()

        async def reserve(self, scope, request_hash, operation_id):
            reservation = await super().reserve(scope, request_hash, operation_id)
            if not reservation.owner:
                self.waiter_reserved.set()
            return reservation

    class FailOnceAudioExtractor(FakeAudioExtractor):
        def __init__(self) -> None:
            super().__init__()
            self.started = anyio.Event()
            self.release = anyio.Event()

        async def extract(self, plan: AudioPiecePlan) -> AudioExtraction:
            if not self.calls:
                self.calls += 1
                self.started.set()
                await self.release.wait()
                raise RuntimeError("injected unexpected extractor failure")
            return await super().extract(plan)

    _, context, digest = _provision(tmp_path)
    extractor = FailOnceAudioExtractor()
    repository = CoordinatedRepository()
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=repository,
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )
    request = ExtractAudioRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": "unexpected-owner-failure",
            "source": {
                "uri": "workspace://inputs/clip.mp4",
                "expected_sha256": digest,
            },
        }
    )
    owner_errors: list[RuntimeError] = []
    waiter_results: list[ExtractAudioResult] = []

    async def run_owner() -> None:
        try:
            await service.extract(request)
        except RuntimeError as error:
            owner_errors.append(error)

    async def run_waiter() -> None:
        waiter_results.append(await service.extract(request))

    # A deadlock breaker, not a timing assertion, as in the sibling services' versions of this test. It
    # bounds two whole calls, each leasing and hashing its source in a worker thread, so a tight bound
    # can fail on a loaded host while the handover itself is correct.
    with anyio.fail_after(30):
        async with anyio.create_task_group() as task_group:
            task_group.start_soon(run_owner)
            await extractor.started.wait()
            task_group.start_soon(run_waiter)
            await repository.waiter_reserved.wait()
            extractor.release.set()

    replay = await service.extract(request)
    assert [str(error) for error in owner_errors] == ["injected unexpected extractor failure"]
    assert len(waiter_results) == 1
    assert waiter_results[0].status == "ok"
    assert replay == waiter_results[0]
    assert extractor.calls == 2


@pytest.mark.anyio
async def test_extract_audio_discontinuity_never_finalizes_artifact(tmp_path) -> None:
    class DiscontinuousAudioExtractor:
        async def extract(self, plan: AudioPiecePlan) -> AudioExtraction:
            plan.output_paths[0].write_bytes(b"incomplete-wave")
            tracker = AudioTimestampTracker()
            assert tracker.observe(0, 1_024) is True
            assert tracker.observe(65_000_000, 1_024) is False
            raise AudioExtractionError(
                "UNSUPPORTED_MEDIA",
                "The audio stream contains a timestamp discontinuity.",
                bus_outcome="eos",
                pipeline_final_state="NULL",
                gstreamer_version="1.28.2",
            )

    workspace_root, context, digest = _provision(tmp_path)
    artifact_store = CountingArtifactStore()
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(),
        artifact_store=artifact_store,
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=DiscontinuousAudioExtractor(),
        capacity=MediaOperationCapacity(1),
    )
    request = ExtractAudioRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": "discontinuous-audio",
            "source": {
                "uri": "workspace://inputs/clip.mp4",
                "expected_sha256": digest,
            },
        }
    )

    result = await service.extract(request)

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "UNSUPPORTED_MEDIA"
    assert result.artifacts == []
    assert result.metrics.bus_outcome == "eos"
    assert result.metrics.pipeline_final_state == "NULL"
    assert artifact_store.finalize_many_calls == 0
    artifact_root = workspace_root / "artifacts"
    assert list(artifact_root.rglob("*.partial")) == []
    assert list(artifact_root.rglob("*.wav")) == []


@pytest.mark.anyio
async def test_extract_audio_pre_pipeline_timeout_replays_null_diagnostics(
    tmp_path,
) -> None:
    class BlockingDiscoverer(FakeVideoDiscoverer):
        async def discover(self, source_path: Path, timeout_seconds: float) -> DiscoveredMedia:
            self.calls += 1
            await anyio.sleep_forever()
            raise AssertionError("unreachable")

    _, context, digest = _provision(tmp_path)
    discoverer = BlockingDiscoverer()
    extractor = FakeAudioExtractor()
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=discoverer,
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )
    request = ExtractAudioRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": "pre-pipeline-timeout",
            "source": {
                "uri": "workspace://inputs/clip.mp4",
                "expected_sha256": digest,
            },
            "execution": {"timeout_seconds": 1},
        }
    )

    result = await service.extract(request)
    replay = await service.extract(request)

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "DEADLINE_EXCEEDED"
    assert result.metrics.bus_outcome is None
    assert result.metrics.pipeline_final_state is None
    assert result.pipeline is None
    assert replay == result
    assert discoverer.calls == 1
    assert extractor.calls == 0


@pytest.mark.anyio
async def test_extract_audio_pipeline_outer_timeout_replays_native_diagnostics(
    tmp_path,
) -> None:
    class OuterDeadlineExtractor:
        def __init__(self) -> None:
            self.calls = 0

        async def extract(self, plan: AudioPiecePlan) -> AudioExtraction:
            self.calls += 1
            if self.calls != 1:
                raise AssertionError("terminal timeout was not replayed")
            plan.output_paths[0].write_bytes(b"incomplete-wave")
            try:
                await anyio.sleep_forever()
            except anyio.get_cancelled_exc_class() as cancelled:
                raise AudioExtractionCancelled(
                    cancelled,
                    bus_outcome=None,
                    pipeline_final_state="NULL",
                    gstreamer_version="1.28.2",
                ) from cancelled
            raise AssertionError("unreachable")

    workspace_root, context, digest = _provision(tmp_path)
    extractor = OuterDeadlineExtractor()
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )
    request = ExtractAudioRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": "pipeline-outer-timeout",
            "source": {
                "uri": "workspace://inputs/clip.mp4",
                "expected_sha256": digest,
            },
            "execution": {"timeout_seconds": 1},
        }
    )

    result = await service.extract(request)
    replay = await service.extract(request)

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "DEADLINE_EXCEEDED"
    assert result.metrics.bus_outcome is None
    assert result.metrics.pipeline_final_state == "NULL"
    assert result.pipeline is not None
    assert replay == result
    assert extractor.calls == 1
    artifact_root = workspace_root / "artifacts"
    assert list(artifact_root.rglob("*.partial")) == []
    assert list(artifact_root.rglob("*.wav")) == []


@pytest.mark.security
@pytest.mark.anyio
async def test_extract_audio_timeout_cleans_partial_and_replays_error(tmp_path) -> None:
    class DeadlineAudioExtractor:
        def __init__(self) -> None:
            self.calls = 0

        async def extract(self, plan: AudioPiecePlan) -> AudioExtraction:
            self.calls += 1
            plan.output_paths[0].write_bytes(b"incomplete-wave")
            raise AudioExtractionError(
                "DEADLINE_EXCEEDED",
                "Audio extraction exceeded its deadline.",
                retryable=True,
                pipeline_final_state="NULL",
                gstreamer_version="1.28.2",
            )

    workspace_root, context, digest = _provision(tmp_path)
    extractor = DeadlineAudioExtractor()
    service = ExtractAudioService(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=1024),
        discoverer=FakeVideoDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        audio_extractor=extractor,
        capacity=MediaOperationCapacity(1),
    )
    request = ExtractAudioRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            "idempotency_key": "timed-out-operation",
            "source": {
                "uri": "workspace://inputs/clip.mp4",
                "expected_sha256": digest,
            },
        }
    )

    result = await service.extract(request)
    replay = await service.extract(request)

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "DEADLINE_EXCEEDED"
    assert result.error.retryable is True
    assert result.metrics.bus_outcome is None
    assert result.metrics.pipeline_final_state == "NULL"
    assert result.pipeline is not None
    assert replay == result
    assert extractor.calls == 1
    artifact_root = workspace_root / "artifacts"
    assert list(artifact_root.rglob("*.partial")) == []
    assert list(artifact_root.rglob("*.wav")) == []
