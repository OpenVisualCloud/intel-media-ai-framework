# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from media_mcp.pipelines.operation import MediaOperationCancelled, MediaOperationError


class VideoChunkingCancelled(MediaOperationCancelled):
    message = "Video chunking was cancelled."


class VideoChunkingError(MediaOperationError):
    """Video chunking's own coded failure, so the service can name exactly this operation."""


@dataclass(frozen=True)
class ChunkPlan:
    """One chunking request as the adapter needs it.

    `output_paths` is where the fragments may be written, one per fragment the arithmetic admits,
    and the adapter hands them to the muxer in order. They are supplied rather than derived because
    the service owns staging: nothing the muxer writes may sit anywhere but a private staging file
    until the whole set is published in one transaction.

    `requested_chunk_duration_ns` is the caller's request and never a boundary. The muxer closes a
    fragment at the first codec access point at or after that much has accumulated, so each achieved
    boundary is an observation the adapter reports back.
    """

    source_path: Path
    output_paths: tuple[Path, ...]
    requested_chunk_duration_ns: int
    timeout_seconds: float


@dataclass(frozen=True)
class ObservedChunk:
    """One fragment as the pipeline actually produced it.

    `output_index` says which of the plan's staged paths holds it, so the service never has to guess
    which file a boundary describes. `start_ns` is the presentation timestamp of the access unit the
    muxer opened the fragment with, and `end_ns` the presentation extent of the last access unit in
    it — both measured, so `end_ns` may fall after a nominal boundary by the final frame's duration.
    """

    output_index: int
    start_ns: int
    end_ns: int
    frame_count: int
    discontinuous: bool


@dataclass(frozen=True)
class VideoChunking:
    """What one chunking run observed, with its pipeline diagnostics."""

    chunks: tuple[ObservedChunk, ...]
    bus_outcome: str
    pipeline_final_state: str
    gstreamer_version: str


class VideoChunker(Protocol):
    async def chunk(self, plan: ChunkPlan) -> VideoChunking: ...
