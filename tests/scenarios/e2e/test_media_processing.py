# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stage a video, find it in the workspace listing, and probe it against its manifest."""

from __future__ import annotations

import pytest

from maif_tests.expect import ok
from maif_tests.wait import retry_capacity

VIDEO = "h264-aac-2s.mp4"


@pytest.mark.smoke
def test_stage_list_and_probe(workspace, mcp, media, cleanup) -> None:
    fixture = media(VIDEO)
    manifest = fixture.manifest
    staged = workspace.stage(fixture, cleanup)

    source = {"uri": staged.uri, "expected_sha256": staged.sha256}
    probed = ok(retry_capacity(lambda: mcp.processing.call("probe_video", {"source": source})))
    data = probed["data"]
    assert data["duration_ns"] == pytest.approx(manifest["duration_ns"], rel=0.05)

    video = data["video_streams"][0]
    assert (video["width"], video["height"]) == (manifest["video"]["width"], manifest["video"]["height"])
    num, den = (int(x) for x in manifest["video"]["frame_rate"].split("/"))
    assert (video["frame_rate_numerator"], video["frame_rate_denominator"]) == (num, den)

    audio = data["audio_streams"][0]
    assert audio["channels"] == manifest["audio"]["channels"]
    assert audio["sample_rate_hz"] == manifest["audio"]["sample_rate_hz"]
