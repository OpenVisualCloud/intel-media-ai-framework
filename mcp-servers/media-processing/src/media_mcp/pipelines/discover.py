# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class DiscoveredVideoStream:
    index: int
    codec: str
    width: int | None
    height: int | None
    frame_rate_numerator: int | None
    frame_rate_denominator: int | None
    pixel_aspect_ratio_numerator: int | None
    pixel_aspect_ratio_denominator: int | None
    variable_frame_rate: bool = False
    #: The container's stored video bitrate, or None where it reports none. Internal to this
    #: repository: `clip_video` re-encodes at the source's own bitrate rather than at a figure it
    #: invented, and no probe result publishes this field — `probe_video@0.1.0` is sealed without
    #: it, so adding it here changes no public contract.
    bitrate_bps: int | None = None


@dataclass(frozen=True)
class DiscoveredAudioStream:
    index: int
    codec: str
    channels: int | None
    sample_rate_hz: int | None
    bitrate_bps: int | None = None


@dataclass(frozen=True)
class DiscoveredMedia:
    container: str | None
    duration_ns: int | None
    seekable: bool
    video_streams: tuple[DiscoveredVideoStream, ...]
    audio_streams: tuple[DiscoveredAudioStream, ...]


class MediaDiscoveryError(Exception):
    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable


class MediaDiscoverer(Protocol):
    async def discover(self, source_path: Path, timeout_seconds: float) -> DiscoveredMedia: ...
