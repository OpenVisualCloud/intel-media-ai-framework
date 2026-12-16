# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from media_mcp.pipelines.operation import MediaOperationCancelled, MediaOperationError


class VideoClipCancelled(MediaOperationCancelled):
    message = "Video clipping was cancelled."


class VideoClipError(MediaOperationError):
    """Video clipping's own coded failure, so the service can name exactly this operation."""


@dataclass(frozen=True)
class ClipWindow:
    """The half-open source range to cut, and whether its start may move to an access point.

    `align_start_to_access_point` is the caller's `start_alignment` reduced to the one mechanical
    question the pipeline answers: may the clip begin at a codec access point at or before the
    requested start — copying compressed data with no encoder — or must it begin at the first frame
    at or after it, which requires decoding and re-encoding from there.

    The end is half-open, and frame-exact wherever the stream permits it. A source whose buffers
    arrive in decode order rather than presentation order — any B-frame encode — cannot end
    mid-group without dropping a reference the frames after it need, so the copy closes on the next
    access point at or after the requested end and the actual range reports the longer extent. A
    re-encode gates decoded frames, which arrive in presentation order, so it stays frame-exact.
    """

    start_ns: int
    stop_ns: int
    align_start_to_access_point: bool


@dataclass(frozen=True)
class ClipEncoder:
    """The encoder a re-encoding clip runs, and the one setting chosen per source.

    Present only for a frame-exact start. The bitrate is the source's own reported bitrate rather
    than a fixed figure, because picking a number would be a quality decision made on every
    caller's behalf. Both values travel in the result's lineage and are hashed into artifact
    identity, so a caller can always tell re-encoded bytes from copied ones.
    """

    element: str
    bitrate_bps: int


@dataclass(frozen=True)
class ClipPlan:
    """One clip request as the adapter needs it: what to read, what to write, and how to cut.

    A single value rather than five parameters, so the adapter's worker boundary keeps its own
    argument count small and the mode, the window, and the encoder cannot drift apart.
    """

    source_path: Path
    output_path: Path
    window: ClipWindow
    encoder: ClipEncoder | None
    timeout_seconds: float


@dataclass(frozen=True)
class VideoClip:
    """What the pipeline observed, with the actual range measured rather than echoed.

    `actual_end_ns` is the presentation extent of the copied access units and may fall after the
    requested end; `discontinuity` is detected from the buffer flag and from decode timestamps that
    do not advance, never assumed.
    """

    frame_count: int
    actual_start_ns: int
    actual_end_ns: int
    discontinuous: bool
    bus_outcome: str
    pipeline_final_state: str
    gstreamer_version: str


class VideoClipper(Protocol):
    async def clip(self, plan: ClipPlan) -> VideoClip: ...
