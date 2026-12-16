# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The frozen media operating envelope, checked in one place for every operation.

`docs/using/contract-semantics.md#media-operating-envelope` freezes these bounds, and they are a
property of the **source** rather than of what a tool produces: extracting only an audio track does
not exempt a 4K file, and neither does copying compressed video without decoding it. So every media
service must give the same admission answer for the same source, which is why the bounds live here
instead of once per service. Each operation still raises its own coded failure — the code and the
message are identical, and the error *type* is what lets a service name exactly its own operation.

This check runs in the service, before any pipeline exists, so a refused request has no bus outcome
and no terminal state to report.
"""

from media_mcp.pipelines.discover import DiscoveredVideoStream
from media_mcp.pipelines.operation import MediaOperationError

MAX_SOURCE_DURATION_NS = 15 * 60 * 1_000_000_000
MAX_VIDEO_WIDTH = 1920
MAX_VIDEO_HEIGHT = 1080
MAX_VIDEO_FRAME_RATE = 60
UNSUPPORTED_VIDEO_MESSAGE = "The selected video stream is not supported."


def validate_video_envelope(stream: DiscoveredVideoStream, error_type: type[MediaOperationError]) -> tuple[int, int]:
    """Refuse a video stream outside the frozen dimension and frame-rate bounds.

    An absent frame rate means variable rather than a usable number, so the rate bound applies only
    where the container reported one — refusing on an unknown rate would reject every
    variable-rate source, and treating it as a number would invent one.

    Returns the admitted pixel dimensions, so a caller that needs them — frame sampling derives its
    output geometry from them — carries the fact that they are present rather than asserting it a
    second time.
    """

    if (
        stream.width is None
        or stream.height is None
        or stream.width > MAX_VIDEO_WIDTH
        or stream.height > MAX_VIDEO_HEIGHT
    ):
        raise error_type("UNSUPPORTED_MEDIA", UNSUPPORTED_VIDEO_MESSAGE)
    if (
        stream.frame_rate_numerator is not None
        and stream.frame_rate_denominator is not None
        and stream.frame_rate_denominator != 0
        and stream.frame_rate_numerator / stream.frame_rate_denominator > MAX_VIDEO_FRAME_RATE
    ):
        raise error_type("UNSUPPORTED_MEDIA", UNSUPPORTED_VIDEO_MESSAGE)
    return stream.width, stream.height
