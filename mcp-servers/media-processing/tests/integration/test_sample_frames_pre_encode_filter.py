# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Both selection modes drop unneeded frames before conversion and encoding; what they keep must not change.

The filter on `scale`'s sink pad exists for speed only: at 1 fps from a 24 fps source interval mode skips
23 frames of 24, and keyframe mode skips every frame that is not an access point. So the claim proven
here is equality: the same targets, the same source timestamps, the same JPEG bytes and the same
decoded-frame count as the graph that converted and encoded every frame. Each case runs the real
GStreamer graph twice, once with the filter and once with it admitting every frame.
"""

from hashlib import sha256
from pathlib import Path

import pytest

from media_mcp.pipelines import gst_frames
from media_mcp.pipelines.frames import frame_selection
from media_mcp.pipelines.gst_frames import GstFrameSampler

MEDIA_ROOT = Path(__file__).parents[1] / "media"
NS = 1_000_000_000


async def _sample(tmp_path: Path, source: Path, start_ns: int, end_ns: int, interval_ns: int | None, name: str):
    selection = frame_selection(
        mode="interval" if interval_ns else "keyframe",
        start_ns=start_ns,
        end_ns=end_ns,
        interval_ns=interval_ns,
        max_frames=128,
    )
    out = tmp_path / name
    out.mkdir()
    paths = tuple(out / f"{index:04d}.jpg" for index in range(selection.output_count))
    result = await GstFrameSampler().sample(source, paths, selection, 0, 320, 240, 60)
    frames = [
        (frame.target_pts_ns, frame.source_pts_ns, sha256(path.read_bytes()).hexdigest())
        for frame, path in zip(result.frames, paths)
    ]
    return frames, result.decoded_frame_count


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("fixture", "start_ns", "end_ns", "interval_ns"),
    [
        # From the first frame: pre-roll satisfies the first target before the seek's flush, so the
        # filter must restart and pass the frame decoded again after it.
        ("h264-aac-2s.mp4", 0, 2 * NS, NS // 4),
        # A key-unit seek into the middle of a B-frame source, so the lead and the gate run too.
        ("h264-bframes-4s.mp4", NS + NS // 3, 4 * NS, NS // 2),
        # Variable frame rate: a target may fall between frames.
        ("h264-vfr-2s.mp4", NS // 10, 2 * NS, NS // 3),
        # Keyframe mode, from the start and from inside a B-frame source: only access points are kept.
        ("h264-aac-2s.mp4", 0, 2 * NS, None),
        ("h264-bframes-4s.mp4", NS + NS // 3, 4 * NS, None),
    ],
)
async def test_the_pre_encode_filter_keeps_exactly_what_encoding_every_frame_kept(
    tmp_path, monkeypatch, fixture, start_ns, end_ns, interval_ns
) -> None:
    source = MEDIA_ROOT / fixture
    filtered = await _sample(tmp_path, source, start_ns, end_ns, interval_ns, "filtered")
    for capture in (gst_frames._IntervalFrameCapture, gst_frames._KeyframeFrameCapture):
        monkeypatch.setattr(capture, "_could_keep", lambda _self, _pts_ns: True)
    unfiltered = await _sample(tmp_path, source, start_ns, end_ns, interval_ns, "unfiltered")

    assert filtered[0], "the case must keep at least one frame to prove anything"
    assert filtered == unfiltered
