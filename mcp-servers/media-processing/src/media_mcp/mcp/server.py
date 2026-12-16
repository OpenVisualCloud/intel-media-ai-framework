# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=too-many-lines  # every tool's registration, in one factory
import json
from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TypeVar, cast

from anyio import create_task_group
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.types import CallToolResult, TextContent, ToolAnnotations

from media_mcp.artifacts.read import WorkspaceArtifactReader
from media_mcp.artifacts.workspace import ArtifactStore
from media_mcp.contracts.audio import (
    ExtractAudioExecution,
    ExtractAudioOptions,
    ExtractAudioRequest,
    ExtractAudioResult,
)
from media_mcp.contracts.caption import (
    CaptionImageExecution,
    CaptionImageOptions,
    CaptionImageRequest,
    CaptionImageResult,
    CaptionImagesArgument,
)
from media_mcp.contracts.chunk import (
    ChunkVideoExecution,
    ChunkVideoOptions,
    ChunkVideoRequest,
    ChunkVideoResult,
)
from media_mcp.contracts.clip import (
    ClipVideoExecution,
    ClipVideoOptions,
    ClipVideoRequest,
    ClipVideoResult,
)
from media_mcp.contracts.common import (
    ContractModel,
    IdempotencyKeyArgument,
    WorkspaceIdArgument,
)
from media_mcp.contracts.detections import (
    DetectionImagesArgument,
    DetectObjectsExecution,
    DetectObjectsOptions,
    DetectObjectsRequest,
    DetectObjectsResult,
)
from media_mcp.contracts.events import (
    DetectVideoEventsExecution,
    DetectVideoEventsOptions,
    DetectVideoEventsRequest,
    DetectVideoEventsResult,
)
from media_mcp.contracts.frames import (
    SampleFramesExecution,
    SampleFramesOptions,
    SampleFramesRequest,
    SampleFramesResult,
)
from media_mcp.contracts.ocr import (
    RunFrameOcrExecution,
    RunFrameOcrOptions,
    RunFrameOcrRequest,
    RunFrameOcrResult,
)
from media_mcp.contracts.probe import (
    ProbeAudioRequest,
    ProbeAudioResult,
    ProbeExecution,
    ProbeVideoRequest,
    ProbeVideoResult,
)
from media_mcp.contracts.source import SourceRef
from media_mcp.contracts.tracks import (
    TrackObjectsExecution,
    TrackObjectsOptions,
    TrackObjectsRequest,
    TrackObjectsResult,
)
from media_mcp.contracts.transcript import (
    TranscribeAudioExecution,
    TranscribeAudioOptions,
    TranscribeAudioRequest,
    TranscriptAudioRef,
    TranscriptResult,
)
from media_mcp.contracts.workspace import ListWorkspaceInputsResult
from media_mcp.execution import LocalExecutionContext
from media_mcp.idempotency.memory import IdempotencyRepository
from media_mcp.inference.endpoint import HostedModel
from media_mcp.inference.speed import SpeedBook, speed_key
from media_mcp.inference.warmup import warm_up_speech, warm_up_vision
from media_mcp.pipelines.audio import AudioExtractor
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.caption_image import CaptionDependencies, CaptionImageService
from media_mcp.pipelines.chunk import VideoChunker
from media_mcp.pipelines.chunk_video import ChunkVideoService
from media_mcp.pipelines.clip import VideoClipper
from media_mcp.pipelines.clip_video import ClipVideoService
from media_mcp.pipelines.detect_objects import DetectObjectsService
from media_mcp.pipelines.detect_video_events import DetectVideoEventsService
from media_mcp.pipelines.detections import ImageDetector
from media_mcp.pipelines.discover import MediaDiscoverer
from media_mcp.pipelines.events import AnalysisProfile, VideoEventAnalyzer
from media_mcp.pipelines.extract_audio import ExtractAudioService
from media_mcp.pipelines.frames import FrameSampler
from media_mcp.pipelines.models import ModelProfileResolver
from media_mcp.pipelines.probe import ProbeAudioService, ProbeVideoService
from media_mcp.pipelines.run_frame_ocr import (
    FrameOcrDependencies,
    RunFrameOcrService,
    SourceAccess,
)
from media_mcp.pipelines.sample_frames import SampleFramesService
from media_mcp.pipelines.track_objects import TrackingModels, TrackObjectsService
from media_mcp.pipelines.transcribe_audio import (
    TranscribeAudioService,
    TranscriptionDependencies,
)
from media_mcp.sources.listing import WorkspaceSourceLister
from media_mcp.sources.workspace import WorkspaceSourceResolver

PROTOCOL_VERSION = "2026-07-28"
SERVER_NAME = "media-processing-mcp-server"
SERVER_VERSION = "0.1.0"
DEFAULT_INSTRUCTIONS = "Deterministic media inspection and extraction capabilities."


@dataclass(frozen=True)
class MediaAdapters:
    """The native adapters, one per artifact-producing media tool, in one value.

    Each is independent and optional, and supplying one is what registers its tool — the same rule
    every other collaborator here follows. They are bundled because this factory's parameter list is
    a lint ratchet pinned at its current width: the adapter set is the axis that grows with the tool
    catalogue, so growing it must not widen the signature. Adding a media tool adds a field here.
    """

    audio_extractor: AudioExtractor | None = None
    frame_sampler: FrameSampler | None = None
    video_clipper: VideoClipper | None = None
    video_chunker: VideoChunker | None = None


@dataclass(frozen=True)
class EventAnalysisDependencies:
    """`detect_video_events`' collaborators: the installed profiles and the analyzer that runs one."""

    profiles: Mapping[tuple[str, int], AnalysisProfile]
    analyzer: VideoEventAnalyzer


@dataclass(frozen=True)
class DetectionDependencies:
    """`detect_objects`' collaborators: the installed detection profiles and the detector.

    The artifact reader is defaulted rather than required because it has nothing to configure beyond
    the ceilings it already carries; a test that wants a narrower one still injects it.
    """

    profiles: Mapping[tuple[str, int], ModelProfileResolver]
    detector: ImageDetector
    artifact_reader: WorkspaceArtifactReader = field(default_factory=WorkspaceArtifactReader)


@dataclass(frozen=True)
class InferenceDependencies:
    """Every model-backed tool's collaborators, in one value.

    Bundled for the reason `MediaAdapters` is, and it is the same ratchet: this factory's parameter
    list is pinned at its current width, and the set of model-backed tools is an axis that grows.
    Adding one adds a field here rather than a parameter there.

    `transcription` and `caption` are the entries here whose model runs somewhere else, which is why
    each value is defined beside its service rather than above: the service consumes it whole.
    """

    event_analysis: EventAnalysisDependencies | None = None
    detection: DetectionDependencies | None = None
    transcription: TranscriptionDependencies | None = None
    caption: CaptionDependencies | None = None
    frame_ocr: FrameOcrDependencies | None = None
    tracking: TrackingModels | None = None
    #: Measure each hosted model once at startup, in the background (`MEDIA_MCP_INFERENCE_WARMUP`).
    warm_up: bool = False


def instructions_for(context: LocalExecutionContext | None) -> str:
    """Describe the workspace this server serves, for a client that can read instructions.

    **Nothing here is the only channel for anything any more, and that is the point.** These
    instructions used to carry the workspace identifier as the sole way to obtain it, which left every
    client that does not surface instructions to its model unable to make a single call.
    `list_workspace_inputs` now answers the same questions as a tool, so this is a convenience for a
    human reading a client's connection panel rather than a load-bearing channel. A server built with
    no execution context advertises no tools, so it has nothing to say here.
    """
    if context is None:
        return DEFAULT_INSTRUCTIONS
    # Each fact sits alone on its line, and the identifier has its own line, so neither a model nor
    # a script has to guess where the value stops.
    return (
        "Deterministic media inspection and extraction over an authorized workspace.\n"
        "Call list_workspace_inputs first: it returns every source you may address, each with the "
        "exact uri and expected_sha256 to copy into another tool's source argument.\n"
        "This server serves exactly one workspace and addresses it without being told, so a call "
        "may omit workspace_id entirely. Its value is:\n"
        f"{context.workspace_handle.workspace_id}\n"
        "A source is addressed as workspace://inputs/<file-name>, naming a file already present "
        f"under {context.workspace_root / 'inputs'}; no tool accepts a path outside it.\n"
        "Every request also requires the source's expected_sha256, which is verified before any "
        "media is read. Copy it from the listing rather than computing one.\n"
        "A workspace_id that disagrees with the one above is reported as SOURCE_UNAVAILABLE, the "
        "same code as a source that cannot be read, so check the identifier before hunting for the "
        "file.\n"
        "Produced artifacts are returned as workspace:// references and are written under "
        f"{context.workspace_root}, where they can be opened directly.\n"
        "Artifacts are outputs only: a workspace://artifacts/... reference is never accepted as a "
        "tool's source, and submitting one is also reported as SOURCE_UNAVAILABLE. To operate on a "
        "range again, call the tool on the original workspace://inputs/... source with that range."
    )


def _addressed_workspace(workspace_id: str | None, context: LocalExecutionContext) -> str:
    """The workspace a request addresses: the one supplied, or the one this server serves.

    A server serves exactly one workspace, so an absent argument is unambiguous rather than a value
    to guess. Supplying it stays meaningful: the service compares it and refuses a mismatch, which is
    how a client that outlived a restart onto a different workspace finds out instead of quietly
    operating on the new one.

    Filling it in here rather than in each service keeps the request the services see unchanged, so
    the idempotency hash of a call does not depend on whether the caller spelled the identifier out.
    """
    return workspace_id or context.workspace_handle.workspace_id


ResultModel = TypeVar("ResultModel", bound=ContractModel)


def _as_mcp_tool_result(result: ResultModel) -> ResultModel:
    payload = result.model_dump(mode="json", by_alias=True)
    mcp_result = CallToolResult(
        content=[TextContent(type="text", text=result.model_dump_json(by_alias=True))],
        structured_content=payload,
        is_error=getattr(result, "status", None) in {"error", "cancelled"},
        result_type="complete",
    )
    return cast(ResultModel, mcp_result)


#: The only cue an agent gets for the listing, because the tool takes no arguments and several clients
#: never show a model the `initialize` instructions. It therefore has to say what to call first and what
#: to do with the reply, not merely what the tool is.
LISTING_DESCRIPTION = (
    "List the media sources available in this workspace. Call this first: each entry carries the exact "
    "uri and expected_sha256 to pass as another tool's source argument. Copy those two values through "
    "unchanged — never invent or recompute a checksum. It lists regular files directly in the input "
    "folder, in name order; dotfiles, sub-folders and symbolic links are left out, and no filesystem "
    "path appears in the reply."
)


def _register_list_workspace_inputs(
    server: MCPServer,
    *,
    execution_context: LocalExecutionContext | None,
) -> None:
    """Register the source inventory, which every workspace-serving deployment advertises.

    Unlike every other tool here, this one is gated on nothing beyond the workspace itself: it needs no
    adapter, no model, and no endpoint, so a deployment that serves a workspace can always answer what
    is in it. A caller that cannot obtain a source's digest cannot call any other tool, which is why
    this is not optional in the way an adapter is.
    """
    if execution_context is None:
        return
    lister = WorkspaceSourceLister(execution_context=execution_context)

    async def list_workspace_inputs() -> ListWorkspaceInputsResult:
        return _as_mcp_tool_result(await lister.list_sources())

    server.add_tool(
        list_workspace_inputs,
        name="list_workspace_inputs",
        description=LISTING_DESCRIPTION,
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        structured_output=True,
    )


def _register_probe_video(
    server: MCPServer,
    *,
    execution_context: LocalExecutionContext | None,
    source_resolver: WorkspaceSourceResolver | None,
    media_discoverer: MediaDiscoverer | None,
    capacity: MediaOperationCapacity,
) -> None:
    if media_discoverer is None:
        return
    if execution_context is None or source_resolver is None:
        raise ValueError("probe_video dependencies must be configured together")
    probe_service = ProbeVideoService(
        execution_context=execution_context,
        source_resolver=source_resolver,
        discoverer=media_discoverer,
        capacity=capacity,
    )

    async def probe_video(
        source: SourceRef,
        workspace_id: WorkspaceIdArgument = None,
        execution: ProbeExecution = ProbeExecution(),
    ) -> ProbeVideoResult:
        result = await probe_service.probe(
            ProbeVideoRequest(
                workspace_id=_addressed_workspace(workspace_id, execution_context),
                source=source,
                execution=execution,
            )
        )
        return _as_mcp_tool_result(result)

    server.add_tool(
        probe_video,
        name="probe_video",
        description=(
            "Inspect an authorized finite video source: container, duration, seekability, and "
            "per-stream codec, size, frame rate and pixel aspect ratio. Stream numbers start at "
            "zero per kind, so one video track plus one audio track means two streams both "
            "numbered 0. Anything the source does not report comes back null, never zero and never "
            "guessed. It accepts longer sources than the tools that write output do, so it is the "
            "cheap way to check a duration first."
        ),
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        structured_output=True,
    )


def _register_probe_audio(
    server: MCPServer,
    *,
    execution_context: LocalExecutionContext | None,
    source_resolver: WorkspaceSourceResolver | None,
    media_discoverer: MediaDiscoverer | None,
    capacity: MediaOperationCapacity,
) -> None:
    if media_discoverer is None:
        return
    if execution_context is None or source_resolver is None:
        raise ValueError("probe_audio dependencies must be configured together")
    probe_service = ProbeAudioService(
        execution_context=execution_context,
        source_resolver=source_resolver,
        discoverer=media_discoverer,
        capacity=capacity,
    )

    async def probe_audio(
        source: SourceRef,
        workspace_id: WorkspaceIdArgument = None,
        execution: ProbeExecution = ProbeExecution(),
    ) -> ProbeAudioResult:
        result = await probe_service.probe(
            ProbeAudioRequest(
                workspace_id=_addressed_workspace(workspace_id, execution_context),
                source=source,
                execution=execution,
            )
        )
        return _as_mcp_tool_result(result)

    server.add_tool(
        probe_audio,
        name="probe_audio",
        description=(
            "Inspect an authorized standalone audio source: container, duration, seekability, "
            "and per-stream codec, channels, sample rate, and bitrate. Metadata only — no other "
            "tool here accepts a standalone audio source, and extract_audio needs an MP4 that "
            "also carries H.264 video."
        ),
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        structured_output=True,
    )


def _register_extract_audio(  # pylint: disable=too-many-arguments  # keyword-only collaborators, one per dependency
    server: MCPServer,
    *,
    execution_context: LocalExecutionContext | None,
    source_resolver: WorkspaceSourceResolver | None,
    media_discoverer: MediaDiscoverer | None,
    artifact_store: ArtifactStore | None,
    idempotency_repository: IdempotencyRepository | None,
    audio_extractor: AudioExtractor | None,
    capacity: MediaOperationCapacity,
) -> None:
    if audio_extractor is None:
        return
    if artifact_store is None or idempotency_repository is None:
        raise ValueError("extract_audio dependencies must be configured together")
    if execution_context is None or source_resolver is None or media_discoverer is None:
        raise ValueError("extract_audio requires execution context, source resolver, and discoverer")
    audio_service = ExtractAudioService(
        execution_context=execution_context,
        source_resolver=source_resolver,
        discoverer=media_discoverer,
        artifact_store=artifact_store,
        idempotency_repository=idempotency_repository,
        audio_extractor=audio_extractor,
        capacity=capacity,
    )

    async def extract_audio(  # pylint: disable=too-many-arguments,too-many-positional-arguments  # the tool's advertised arguments
        idempotency_key: IdempotencyKeyArgument,
        source: SourceRef,
        context: Context,
        workspace_id: WorkspaceIdArgument = None,
        options: ExtractAudioOptions = ExtractAudioOptions(),
        execution: ExtractAudioExecution = ExtractAudioExecution(),
    ) -> ExtractAudioResult:
        await context.report_progress(0, 100, "Starting audio extraction.")
        result = await audio_service.extract(
            ExtractAudioRequest(
                workspace_id=_addressed_workspace(workspace_id, execution_context),
                idempotency_key=idempotency_key,
                source=source,
                options=options,
                execution=execution,
            ),
            progress=context.report_progress,
        )
        await context.report_progress(100, 100, "Audio extraction complete.")
        return _as_mcp_tool_result(result)

    server.add_tool(
        extract_audio,
        name="extract_audio",
        description=(
            "Produce aligned mono 16 kHz 16-bit PCM audio from finite video. Omit "
            "options.piece_duration_ns and you get the whole extracted range as one WAV; name a "
            "length, with an overlap, to split it into uniform pieces, each short enough for one "
            "transcription call and each placed on the original video's timeline. At most 256 pieces "
            "fit in one reply, and a length needing more is refused with the smallest one that fits. "
            "The artifacts list is the pieces in source order, so three numbers "
            "describe the whole set and no per-piece record is published. The source must be an MP4 "
            "whose video is H.264 and whose chosen audio track is AAC at 8 to 48 kHz. An audio-only "
            "source is refused: this tool needs a video track present even though it ignores it, so "
            "call probe_audio for a standalone audio file."
        ),
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        structured_output=True,
    )


def _register_sample_frames(  # pylint: disable=too-many-arguments  # keyword-only collaborators, one per dependency
    server: MCPServer,
    *,
    execution_context: LocalExecutionContext | None,
    source_resolver: WorkspaceSourceResolver | None,
    media_discoverer: MediaDiscoverer | None,
    artifact_store: ArtifactStore | None,
    idempotency_repository: IdempotencyRepository | None,
    frame_sampler: FrameSampler | None,
    capacity: MediaOperationCapacity,
) -> None:
    if frame_sampler is None:
        return
    if artifact_store is None or idempotency_repository is None:
        raise ValueError("sample_frames dependencies must be configured together")
    if execution_context is None or source_resolver is None or media_discoverer is None:
        raise ValueError("sample_frames requires execution context, source resolver, and discoverer")
    frame_service = SampleFramesService(
        execution_context=execution_context,
        source_resolver=source_resolver,
        discoverer=media_discoverer,
        artifact_store=artifact_store,
        idempotency_repository=idempotency_repository,
        frame_sampler=frame_sampler,
        capacity=capacity,
    )

    async def sample_frames(  # pylint: disable=too-many-arguments,too-many-positional-arguments  # the tool's advertised arguments
        idempotency_key: IdempotencyKeyArgument,
        source: SourceRef,
        options: SampleFramesOptions,
        context: Context,
        workspace_id: WorkspaceIdArgument = None,
        execution: SampleFramesExecution = SampleFramesExecution(),
    ) -> SampleFramesResult:
        await context.report_progress(0, 100, "Starting frame sampling.")
        result = await frame_service.sample(
            SampleFramesRequest(
                workspace_id=_addressed_workspace(workspace_id, execution_context),
                idempotency_key=idempotency_key,
                source=source,
                options=options,
                execution=execution,
            ),
            progress=context.report_progress,
        )
        await context.report_progress(100, 100, "Frame sampling complete.")
        return _as_mcp_tool_result(result)

    server.add_tool(
        sample_frames,
        name="sample_frames",
        description=(
            "Produce bounded timestamped JPEG samples from finite video, each carrying the time "
            "asked for beside the time actually reached. Cost follows the source range rather than "
            "the number of images, so one sample taken from a five-minute range still decodes five "
            "minutes — keep the range tight. Two selection modes: interval places targets across "
            "the range, and keyframe returns one image per codec access point instead, naming no "
            "instants and reporting whether the frame ceiling cut the list short. An interval_ns "
            "shorter than the gap between real frames lands several requests on the same frame and "
            "returns one artifact each with identical bytes. Images are at most 1280x720, never "
            "stretched and never enlarged, and only stream 0 is supported."
        ),
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        structured_output=True,
    )


def _register_clip_video(  # pylint: disable=too-many-arguments  # keyword-only collaborators, one per dependency
    server: MCPServer,
    *,
    execution_context: LocalExecutionContext | None,
    source_resolver: WorkspaceSourceResolver | None,
    media_discoverer: MediaDiscoverer | None,
    artifact_store: ArtifactStore | None,
    idempotency_repository: IdempotencyRepository | None,
    video_clipper: VideoClipper | None,
    capacity: MediaOperationCapacity,
) -> None:
    if video_clipper is None:
        return
    if artifact_store is None or idempotency_repository is None:
        raise ValueError("clip_video dependencies must be configured together")
    if execution_context is None or source_resolver is None or media_discoverer is None:
        raise ValueError("clip_video requires execution context, source resolver, and discoverer")
    clip_service = ClipVideoService(
        execution_context=execution_context,
        source_resolver=source_resolver,
        discoverer=media_discoverer,
        artifact_store=artifact_store,
        idempotency_repository=idempotency_repository,
        video_clipper=video_clipper,
        capacity=capacity,
    )

    async def clip_video(  # pylint: disable=too-many-arguments,too-many-positional-arguments  # the tool's advertised arguments
        idempotency_key: IdempotencyKeyArgument,
        source: SourceRef,
        options: ClipVideoOptions,
        context: Context,
        workspace_id: WorkspaceIdArgument = None,
        execution: ClipVideoExecution = ClipVideoExecution(),
    ) -> ClipVideoResult:
        await context.report_progress(0, 100, "Starting video clipping.")
        result = await clip_service.clip(
            ClipVideoRequest(
                workspace_id=_addressed_workspace(workspace_id, execution_context),
                idempotency_key=idempotency_key,
                source=source,
                options=options,
                execution=execution,
            ),
            progress=context.report_progress,
        )
        await context.report_progress(100, 100, "Video clipping complete.")
        return _as_mcp_tool_result(result)

    server.add_tool(
        clip_video,
        name="clip_video",
        description=(
            "Cut one source range of finite video into an independently playable "
            "video-only MP4. There is no audio track: call extract_audio with the same "
            "source range for that. Keyframe-aligned by default, which moves the start "
            "earlier and returns more footage than asked for; frame-exact on request, "
            "which re-encodes. The end can run past the range you asked for too, so never "
            "assume the clip sits inside it — compare the returned range with yours, and "
            "read start_drift_ns for how far the start moved."
        ),
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        structured_output=True,
    )


def _register_chunk_video(  # pylint: disable=too-many-arguments  # keyword-only collaborators, one per dependency
    server: MCPServer,
    *,
    execution_context: LocalExecutionContext | None,
    source_resolver: WorkspaceSourceResolver | None,
    media_discoverer: MediaDiscoverer | None,
    artifact_store: ArtifactStore | None,
    idempotency_repository: IdempotencyRepository | None,
    video_chunker: VideoChunker | None,
    capacity: MediaOperationCapacity,
) -> None:
    if video_chunker is None:
        return
    if artifact_store is None or idempotency_repository is None:
        raise ValueError("chunk_video dependencies must be configured together")
    if execution_context is None or source_resolver is None or media_discoverer is None:
        raise ValueError("chunk_video requires execution context, source resolver, and discoverer")
    chunk_service = ChunkVideoService(
        execution_context=execution_context,
        source_resolver=source_resolver,
        discoverer=media_discoverer,
        artifact_store=artifact_store,
        idempotency_repository=idempotency_repository,
        video_chunker=video_chunker,
        capacity=capacity,
    )

    async def chunk_video(  # pylint: disable=too-many-arguments,too-many-positional-arguments  # the tool's advertised arguments
        idempotency_key: IdempotencyKeyArgument,
        source: SourceRef,
        context: Context,
        workspace_id: WorkspaceIdArgument = None,
        options: ChunkVideoOptions = ChunkVideoOptions(),
        execution: ChunkVideoExecution = ChunkVideoExecution(),
    ) -> ChunkVideoResult:
        await context.report_progress(0, 100, "Starting video chunking.")
        result = await chunk_service.chunk(
            ChunkVideoRequest(
                workspace_id=_addressed_workspace(workspace_id, execution_context),
                idempotency_key=idempotency_key,
                source=source,
                options=options,
                execution=execution,
            ),
            progress=context.report_progress,
        )
        await context.report_progress(100, 100, "Video chunking complete.")
        return _as_mcp_tool_result(result)

    server.add_tool(
        chunk_video,
        name="chunk_video",
        description=(
            "Split a whole finite video into bounded, independently playable "
            "video-only MP4 chunks. There is no audio track: call extract_audio with a "
            "chunk's reported source range for that. Cuts land on the source's own "
            "keyframes, so the requested duration is a maximum and each chunk reports "
            "the boundary it achieved, usually shorter than requested. Up to 128 chunks come "
            "back in order, checked to tile the whole source with no gap and no overlap, and "
            "publication is all or nothing: a failure leaves no chunks and a retry redoes the "
            "whole video. There is no way to chunk only part of a source — that is clip_video."
        ),
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        structured_output=True,
    )


def _register_detect_video_events(  # pylint: disable=too-many-arguments  # keyword-only collaborators, one per dependency
    server: MCPServer,
    *,
    execution_context: LocalExecutionContext | None,
    source_resolver: WorkspaceSourceResolver | None,
    artifact_store: ArtifactStore | None,
    idempotency_repository: IdempotencyRepository | None,
    event_analysis: EventAnalysisDependencies | None,
    capacity: MediaOperationCapacity,
) -> None:
    if event_analysis is None:
        return
    if execution_context is None or source_resolver is None:
        raise ValueError("detect_video_events requires execution context and source resolver")
    if artifact_store is None or idempotency_repository is None:
        raise ValueError("detect_video_events requires artifact store and idempotency repository")
    event_service = DetectVideoEventsService(
        execution_context=execution_context,
        source_resolver=source_resolver,
        analysis_profiles=event_analysis.profiles,
        analyzer=event_analysis.analyzer,
        artifact_store=artifact_store,
        idempotency_repository=idempotency_repository,
        capacity=capacity,
    )

    async def detect_video_events(
        idempotency_key: IdempotencyKeyArgument,
        source: SourceRef,
        options: DetectVideoEventsOptions,
        workspace_id: WorkspaceIdArgument = None,
        execution: DetectVideoEventsExecution = DetectVideoEventsExecution(),
    ) -> DetectVideoEventsResult:
        result = await event_service.detect(
            DetectVideoEventsRequest(
                workspace_id=_addressed_workspace(workspace_id, execution_context),
                idempotency_key=idempotency_key,
                source=source,
                options=options,
                execution=execution,
            )
        )
        return _as_mcp_tool_result(result)

    server.add_tool(
        detect_video_events,
        name="detect_video_events",
        description="Detect events defined by an installed analysis profile in an authorized video.",
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        structured_output=True,
    )


def _register_detect_objects(  # pylint: disable=too-many-arguments  # keyword-only collaborators, one per dependency
    server: MCPServer,
    *,
    execution_context: LocalExecutionContext | None,
    artifact_store: ArtifactStore | None,
    idempotency_repository: IdempotencyRepository | None,
    detection: DetectionDependencies | None,
    capacity: MediaOperationCapacity,
) -> None:
    if detection is None:
        return
    if execution_context is None:
        raise ValueError("detect_objects requires an execution context")
    if artifact_store is None or idempotency_repository is None:
        raise ValueError("detect_objects requires artifact store and idempotency repository")
    detect_service = DetectObjectsService(
        execution_context=execution_context,
        artifact_reader=detection.artifact_reader,
        detection_profiles=detection.profiles,
        detector=detection.detector,
        artifact_store=artifact_store,
        idempotency_repository=idempotency_repository,
        capacity=capacity,
    )

    async def detect_objects(
        idempotency_key: IdempotencyKeyArgument,
        images: DetectionImagesArgument,
        options: DetectObjectsOptions,
        workspace_id: WorkspaceIdArgument = None,
        execution: DetectObjectsExecution = DetectObjectsExecution(),
    ) -> DetectObjectsResult:
        result = await detect_service.detect(
            DetectObjectsRequest(
                workspace_id=_addressed_workspace(workspace_id, execution_context),
                idempotency_key=idempotency_key,
                images=images,
                options=options,
                execution=execution,
            )
        )
        return _as_mcp_tool_result(result)

    server.add_tool(
        detect_objects,
        name="detect_objects",
        description=("Detect objects in frame artifacts this server published, using an installed detection profile."),
        annotations=ToolAnnotations(
            # Publishes crop artifacts when asked, so it is not read-only.
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        structured_output=True,
    )


def _register_run_frame_ocr(  # pylint: disable=too-many-arguments  # keyword-only collaborators, one per dependency
    server: MCPServer,
    *,
    execution_context: LocalExecutionContext | None,
    source_resolver: WorkspaceSourceResolver | None,
    media_discoverer: MediaDiscoverer | None,
    idempotency_repository: IdempotencyRepository | None,
    frame_ocr: FrameOcrDependencies | None,
    capacity: MediaOperationCapacity,
) -> None:
    if frame_ocr is None:
        return
    if execution_context is None or source_resolver is None or media_discoverer is None:
        raise ValueError("run_frame_ocr requires execution context, source resolver and media discoverer")
    if idempotency_repository is None:
        raise ValueError("run_frame_ocr requires an idempotency repository")
    ocr_service = RunFrameOcrService(
        execution_context=execution_context,
        source=SourceAccess(resolver=source_resolver, discoverer=media_discoverer),
        frame_ocr=frame_ocr,
        idempotency_repository=idempotency_repository,
        capacity=capacity,
    )

    async def run_frame_ocr(
        idempotency_key: IdempotencyKeyArgument,
        source: SourceRef,
        options: RunFrameOcrOptions,
        workspace_id: WorkspaceIdArgument = None,
        execution: RunFrameOcrExecution = RunFrameOcrExecution(),
    ) -> RunFrameOcrResult:
        result = await ocr_service.read(
            RunFrameOcrRequest(
                workspace_id=_addressed_workspace(workspace_id, execution_context),
                idempotency_key=idempotency_key,
                source=source,
                options=options,
                execution=execution,
            )
        )
        return _as_mcp_tool_result(result)

    server.add_tool(
        run_frame_ocr,
        name="run_frame_ocr",
        description=(
            "Read the text in regions you name, at instants you name, of an authorized video, "
            "using an installed text recognition profile. Each instant is read from the first "
            "frame at or after it, and both timestamps come back. digits mode reports a region "
            "holding anything but digits as not_digits; text mode returns the text exactly as "
            "decoded. It never searches for text and never interprets it."
        ),
        annotations=ToolAnnotations(
            # It publishes no artifact and changes nothing: a replay record is not a side effect.
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        structured_output=True,
    )


def _register_track_objects(  # pylint: disable=too-many-arguments  # keyword-only collaborators, one per dependency
    server: MCPServer,
    *,
    execution_context: LocalExecutionContext | None,
    source_resolver: WorkspaceSourceResolver | None,
    idempotency_repository: IdempotencyRepository | None,
    tracking: TrackingModels | None,
    capacity: MediaOperationCapacity,
) -> None:
    if tracking is None:
        return
    if execution_context is None or source_resolver is None:
        raise ValueError("track_objects requires execution context and source resolver")
    if idempotency_repository is None:
        raise ValueError("track_objects requires an idempotency repository")
    track_service = TrackObjectsService(
        execution_context=execution_context,
        source_resolver=source_resolver,
        idempotency_repository=idempotency_repository,
        models=tracking,
        capacity=capacity,
    )

    async def track_objects(
        idempotency_key: IdempotencyKeyArgument,
        source: SourceRef,
        options: TrackObjectsOptions,
        workspace_id: WorkspaceIdArgument = None,
        execution: TrackObjectsExecution = TrackObjectsExecution(),
    ) -> TrackObjectsResult:
        result = await track_service.track(
            TrackObjectsRequest(
                workspace_id=_addressed_workspace(workspace_id, execution_context),
                idempotency_key=idempotency_key,
                source=source,
                options=options,
                execution=execution,
            )
        )
        return _as_mcp_tool_result(result)

    server.add_tool(
        track_objects,
        name="track_objects",
        description=(
            "Follow people through one bounded range of an authorized video, using an installed "
            "pose profile and re-identification profile. Returns each tracklet's boxes at source "
            "timestamps, its torso colour, and optionally int8 appearance vectors and body "
            "keypoints, plus the camera motion between frames. Tracklet ids are per call: linking "
            "them across calls, and naming anyone, is yours."
        ),
        annotations=ToolAnnotations(
            # It publishes no artifact and changes nothing: a replay record is not a side effect.
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        structured_output=True,
    )


def _register_transcribe_audio(
    server: MCPServer,
    *,
    execution_context: LocalExecutionContext | None,
    artifact_store: ArtifactStore | None,
    idempotency_repository: IdempotencyRepository | None,
    transcription: TranscriptionDependencies | None,
) -> None:
    """Register `transcribe_audio`, but only where a speech model is actually configured.

    Two gates rather than one. No endpoint at all means no `transcription` value, and an endpoint whose
    gateway serves vision but not speech means no `transcribe_model` — both are valid deployments with
    fewer tools, and advertising the tool in either case would promise a capability whose first call
    could only fail.

    It takes no capacity argument: no native pipeline is built here, so the shared media gate is not
    this operation's to hold and the service bounds concurrent hosted calls itself.
    """
    if transcription is None or transcription.endpoint.transcribe_model is None:
        return
    if execution_context is None:
        raise ValueError("transcribe_audio requires an execution context")
    if artifact_store is None or idempotency_repository is None:
        raise ValueError("transcribe_audio requires artifact store and idempotency repository")
    transcribe_service = TranscribeAudioService(
        execution_context=execution_context,
        transcription=transcription,
        artifact_store=artifact_store,
        idempotency_repository=idempotency_repository,
    )

    async def transcribe_audio(
        idempotency_key: IdempotencyKeyArgument,
        audio: TranscriptAudioRef,
        workspace_id: WorkspaceIdArgument = None,
        options: TranscribeAudioOptions = TranscribeAudioOptions(),
        execution: TranscribeAudioExecution = TranscribeAudioExecution(),
    ) -> TranscriptResult:
        result = await transcribe_service.transcribe(
            TranscribeAudioRequest(
                workspace_id=_addressed_workspace(workspace_id, execution_context),
                idempotency_key=idempotency_key,
                audio=audio,
                options=options,
                execution=execution,
            )
        )
        return _as_mcp_tool_result(result)

    server.add_tool(
        transcribe_audio,
        name="transcribe_audio",
        description=(
            "Turn speech in a WAV artifact this server published into timestamped text, already "
            "mapped onto the original video's timeline — you never add an offset. It takes the "
            "artifact extract_audio returned, not a source, and it needs no range because the "
            "artifact is the range: to transcribe part of a video, extract that part first. Segments "
            "come back ordered and non-overlapping in source nanoseconds, each citing the audio "
            "artifact, and audio with no speech is a successful empty transcript rather than a "
            "failure. The operator decides which models are offered; there is no prompt and no "
            "speaker labels. A transcript too large for one response is refused rather than "
            "shortened. Optionally publishes a WebVTT sidecar; the inline segments stay authoritative. "
            + _offered_models(transcription.endpoint.transcribe_choices)
        ),
        annotations=ToolAnnotations(
            # Publishes a subtitle artifact when asked, so it is not read-only.
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            # The only tool here that reaches a service outside this process, and the answer depends
            # on a model another team operates rather than on this workspace alone.
            open_world_hint=True,
        ),
        structured_output=True,
    )


def _register_caption_image(
    server: MCPServer,
    *,
    execution_context: LocalExecutionContext | None,
    idempotency_repository: IdempotencyRepository | None,
    caption: CaptionDependencies | None,
) -> None:
    """Register `caption_image`, and **one gate is the whole gate here**.

    Unlike `transcribe_audio`, there is no second capability to check: `InferenceEndpoint.vision_model`
    is a required field, and the configuration boundary refuses a base URL without one, so "an endpoint
    is configured" and "a vision model is configured" are the same fact. A second `is None` check on the
    model would be a branch no deployment can take.

    It takes no artifact store, because this tool publishes nothing, and no capacity argument, because
    no native pipeline is built here — the service bounds concurrent batches itself.
    """
    if caption is None:
        return
    if execution_context is None:
        raise ValueError("caption_image requires an execution context")
    if idempotency_repository is None:
        raise ValueError("caption_image requires an idempotency repository")
    caption_service = CaptionImageService(
        execution_context=execution_context,
        caption=caption,
        idempotency_repository=idempotency_repository,
    )

    async def caption_image(
        idempotency_key: IdempotencyKeyArgument,
        images: CaptionImagesArgument,
        workspace_id: WorkspaceIdArgument = None,
        options: CaptionImageOptions = CaptionImageOptions(),
        execution: CaptionImageExecution = CaptionImageExecution(),
    ) -> CaptionImageResult:
        result = await caption_service.caption(
            CaptionImageRequest(
                workspace_id=_addressed_workspace(workspace_id, execution_context),
                idempotency_key=idempotency_key,
                images=images,
                options=options,
                execution=execution,
            )
        )
        return _as_mcp_tool_result(result)

    server.add_tool(
        caption_image,
        name="caption_image",
        description=(
            "Describe frame or crop artifacts this server published, 1 to 64 per call, and get one "
            "description per image in the order you submitted them. It takes artifacts rather than a "
            "source: pass frames from sample_frames, crops from detect_objects, or a frame plus a "
            "detection's box as that image's region to describe one object without publishing a crop. "
            "Every image must come from one video. **This is the one tool here that can return "
            "partial**: when some images are described and some fail, the result carries both the "
            "descriptions and an error, and each entry says which of the two it is — a failed entry "
            "stays in place so your indexes still line up. A deadline keeps what was described: each "
            "image not reached in time carries a retryable DEADLINE_EXCEEDED, so send only those again. "
            "A cancellation loses the whole batch. The prompt is chosen from an approved profile by alias "
            "and no raw prompt text is accepted. It publishes nothing. "
            + _offered_models(caption.endpoint.vision_choices)
        ),
        annotations=ToolAnnotations(
            # It publishes nothing and changes nothing in the workspace: it reads artifacts and
            # returns prose, so an interactive client has no reason to prompt.
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            # It reaches a model another team operates, so the answer depends on more than this
            # workspace — and the same call can answer differently.
            open_world_hint=True,
        ),
        structured_output=True,
    )


def _offered_models(choices: tuple[HostedModel, ...]) -> str:
    """The sentence naming the models a hosted-model tool offers, built from configuration at startup.

    In the tool description because that is the one text every client shows a calling model: a client
    may drop a schema's `enum` (Langflow does), but it keeps descriptions. Names only, never the model
    identifiers, which the `media://inference/profiles` resource lists for a UI.
    """
    names = [f"{choice.name} (default)" if index == 0 else choice.name for index, choice in enumerate(choices)]
    return f"Models offered as options.model_profile: {', '.join(names)}."


#: The resource a UI reads to offer a model choice. Static, read-only, and served on the MCP endpoint,
#: so it is behind the same host and origin checks as the tools rather than on a route of its own.
MODEL_PROFILES_URI = "media://inference/profiles"


def _register_model_profiles(
    server: MCPServer,
    *,
    caption: CaptionDependencies | None,
    transcription: TranscriptionDependencies | None,
) -> None:
    """Publish which models each hosted-model tool offers, where at least one such tool is registered.

    Each entry gives the name a caller passes as `options.model_profile`, the model identifier the gateway
    serves under it (already reported in every result's lineage), which one is the default, and how fast it
    has been on this machine: `null` until it has answered once. A UI can size a batch from that speed
    instead of guessing. Nothing else: no gateway address, no key, nothing a caller could use beyond choosing
    a name and sizing its work. Read when asked, so the speed is the latest measured.
    """
    if caption is None and (transcription is None or not transcription.endpoint.transcribe_choices):
        return

    def entries(tool: str, choices: tuple[HostedModel, ...], book: SpeedBook, concurrency, unit: str) -> dict:
        profiles = []
        for index, choice in enumerate(choices):
            known = book.estimate(speed_key(tool, choice.model, concurrency=concurrency(choice.name)))
            profiles.append(
                {
                    "name": choice.name,
                    "model": choice.model,
                    "default": index == 0,
                    "concurrency": concurrency(choice.name),
                    "speed": None
                    if known is None
                    else {
                        "unit": unit,
                        "overhead_seconds": round(known.overhead_seconds, 3),
                        "seconds_per_unit": round(known.seconds_per_unit, 3),
                        "observations": known.observations,
                    },
                }
            )
        return {"default": choices[0].name, "profiles": profiles}

    @server.resource(
        MODEL_PROFILES_URI,
        name="model-profiles",
        title="Models each tool offers",
        description=(
            "The models caption_image and transcribe_audio offer, by the name a caller passes as "
            "options.model_profile, each with the model identifier it resolves to, which is the default, and "
            "its measured speed on this machine; and the rule that turns that speed into a deadline."
        ),
        mime_type="application/json",
    )
    def model_profiles() -> str:
        document: dict[str, object] = {}
        policy = None
        if caption is not None:
            document["caption_image"] = entries(
                "caption_image", caption.endpoint.vision_choices, caption.speed, caption.concurrency_for, "image"
            )
            policy = caption.deadlines
        if transcription is not None and transcription.endpoint.transcribe_choices:
            document["transcribe_audio"] = entries(
                "transcribe_audio",
                transcription.endpoint.transcribe_choices,
                transcription.speed,
                lambda _name: 1,
                "second of audio",
            )
            policy = policy or transcription.deadlines
        if policy is not None:
            document["deadline"] = {
                "factor": policy.factor,
                "slack_seconds": policy.slack_seconds,
                "floor_seconds": policy.floor_seconds,
                "ceiling_seconds": policy.ceiling_seconds,
            }
        return json.dumps(document, sort_keys=True)


def _warm_up_lifespan(inference: InferenceDependencies):
    """Measure each hosted model once in the background while the server serves, and stop with it.

    Entered once per process: by the streamable-HTTP manager at startup, or by stdio's single connection.
    """

    async def warm_up_vision_models(caption: CaptionDependencies) -> None:
        await warm_up_vision(
            caption.endpoint,
            caption.speed,
            caption.concurrency_for,
            caption.open_client,
            timeout_seconds=caption.deadlines.ceiling_seconds,
        )

    async def warm_up_speech_models(transcription: TranscriptionDependencies) -> None:
        await warm_up_speech(
            transcription.endpoint,
            transcription.speed,
            transcription.open_client,
            timeout_seconds=transcription.deadlines.ceiling_seconds,
        )

    @asynccontextmanager
    async def lifespan(_server: MCPServer):
        # Side by side: the speech and vision models are separate servers, and one still downloading, or slow
        # to answer cold, must not hold back the other's measurement.
        async with create_task_group() as group:
            if inference.caption is not None:
                group.start_soon(warm_up_vision_models, inference.caption)
            if inference.transcription is not None and inference.transcription.endpoint.transcribe_choices:
                group.start_soon(warm_up_speech_models, inference.transcription)
            yield {}
            group.cancel_scope.cancel()

    return lifespan


def create_server(  # pylint: disable=too-many-arguments  # keyword-only collaborators, one per dependency
    *,
    execution_context: LocalExecutionContext | None = None,
    source_resolver: WorkspaceSourceResolver | None = None,
    media_discoverer: MediaDiscoverer | None = None,
    artifact_store: ArtifactStore | None = None,
    idempotency_repository: IdempotencyRepository | None = None,
    media_adapters: MediaAdapters | None = None,
    media_capacity: MediaOperationCapacity | None = None,
    inference: InferenceDependencies | None = None,
) -> MCPServer:
    inference_dependencies = inference or InferenceDependencies()
    server = MCPServer(
        SERVER_NAME,
        version=SERVER_VERSION,
        instructions=instructions_for(execution_context),
        lifespan=_warm_up_lifespan(inference_dependencies) if inference_dependencies.warm_up else None,
    )
    if (execution_context is None) != (source_resolver is None):
        raise ValueError("execution context and source resolver must be configured together")
    operation_capacity = media_capacity or MediaOperationCapacity(1)
    adapters = media_adapters or MediaAdapters()

    # First, because the instructions and its own description both tell a caller to start here: a
    # client that reads the list top down meets the tool that makes the rest callable.
    _register_list_workspace_inputs(server, execution_context=execution_context)
    _register_probe_video(
        server,
        execution_context=execution_context,
        source_resolver=source_resolver,
        media_discoverer=media_discoverer,
        capacity=operation_capacity,
    )
    _register_probe_audio(
        server,
        execution_context=execution_context,
        source_resolver=source_resolver,
        media_discoverer=media_discoverer,
        capacity=operation_capacity,
    )
    _register_extract_audio(
        server,
        execution_context=execution_context,
        source_resolver=source_resolver,
        media_discoverer=media_discoverer,
        artifact_store=artifact_store,
        idempotency_repository=idempotency_repository,
        audio_extractor=adapters.audio_extractor,
        capacity=operation_capacity,
    )
    _register_sample_frames(
        server,
        execution_context=execution_context,
        source_resolver=source_resolver,
        media_discoverer=media_discoverer,
        artifact_store=artifact_store,
        idempotency_repository=idempotency_repository,
        frame_sampler=adapters.frame_sampler,
        capacity=operation_capacity,
    )
    _register_clip_video(
        server,
        execution_context=execution_context,
        source_resolver=source_resolver,
        media_discoverer=media_discoverer,
        artifact_store=artifact_store,
        idempotency_repository=idempotency_repository,
        video_clipper=adapters.video_clipper,
        capacity=operation_capacity,
    )
    _register_chunk_video(
        server,
        execution_context=execution_context,
        source_resolver=source_resolver,
        media_discoverer=media_discoverer,
        artifact_store=artifact_store,
        idempotency_repository=idempotency_repository,
        video_chunker=adapters.video_chunker,
        capacity=operation_capacity,
    )
    _register_detect_video_events(
        server,
        execution_context=execution_context,
        source_resolver=source_resolver,
        artifact_store=artifact_store,
        idempotency_repository=idempotency_repository,
        event_analysis=inference_dependencies.event_analysis,
        capacity=operation_capacity,
    )
    _register_detect_objects(
        server,
        execution_context=execution_context,
        artifact_store=artifact_store,
        idempotency_repository=idempotency_repository,
        detection=inference_dependencies.detection,
        capacity=operation_capacity,
    )
    _register_run_frame_ocr(
        server,
        execution_context=execution_context,
        source_resolver=source_resolver,
        media_discoverer=media_discoverer,
        idempotency_repository=idempotency_repository,
        frame_ocr=inference_dependencies.frame_ocr,
        capacity=operation_capacity,
    )
    _register_track_objects(
        server,
        execution_context=execution_context,
        source_resolver=source_resolver,
        idempotency_repository=idempotency_repository,
        tracking=inference_dependencies.tracking,
        capacity=operation_capacity,
    )
    _register_transcribe_audio(
        server,
        execution_context=execution_context,
        artifact_store=artifact_store,
        idempotency_repository=idempotency_repository,
        transcription=inference_dependencies.transcription,
    )
    _register_caption_image(
        server,
        execution_context=execution_context,
        idempotency_repository=idempotency_repository,
        caption=inference_dependencies.caption,
    )
    if execution_context is not None:
        _register_model_profiles(
            server,
            caption=inference_dependencies.caption,
            transcription=inference_dependencies.transcription,
        )
    return server
