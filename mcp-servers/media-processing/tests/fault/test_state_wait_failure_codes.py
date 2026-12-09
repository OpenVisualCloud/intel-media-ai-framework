# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Which failure the shared state wait reports when a pipeline never reaches its target.

`gst_support.wait_for_state` is the one place that decides this for every demuxing adapter,
and the decision is easy to get wrong in either direction. GStreamer aborts the state change
*because* an element posted an error, so a wait that reported the failed state change on
sight would call every error route corrupt and never reach the discrimination; a wait that
took the linker's `linked` flag as evidence instead would call a truncated file a missing
stream, because corrupt media exposes no pad either. Both routes therefore need a node, and
they belong here rather than in the media integration layer because every one of them is the
abnormal path of an operation that owns a pipeline.

**The wait is shared; what a damaged source produces is the graph's.** `sample_frames` runs a
different graph per selection mode, and a source that posts an error under one stalls under the
other, so the truncation node below runs under both and names the code each is expected to report.
Neither is the shared wait misbehaving, and pinning both is what stops a later graph change from
moving either silently.

Each node pairs its abnormal operation with a healthy one in the same process, which is what
proves the failure released the runtime it was using. Release itself is asserted through the
lifecycle controller's report — the terminal state on the failure and the observer sequence,
whose shape also says how far the operation got: a lone `NULL` means a pipeline that was
built but never started, which is exactly where a startup failure belongs. The budgets are
generous enough not to time a machine, and bounded so that a wait which failed to read the
bus at all would report `DEADLINE_EXCEEDED` here instead of hanging.
"""

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

from pathlib import Path

import pytest

from media_mcp.pipelines.audio import AudioExtractionError, AudioPiecePlan
from media_mcp.pipelines.frames import FrameSamplingError, frame_selection
from media_mcp.pipelines.gst_audio import GstAudioExtractor
from media_mcp.pipelines.gst_frames import GstFrameSampler

MEDIA_ROOT = Path(__file__).parents[1] / "media"
VIDEO_FIXTURE = MEDIA_ROOT / "h264-black-1f.mp4"
AUDIO_FIXTURE = MEDIA_ROOT / "h264-aac-2s.mp4"
#: From the fixture's sibling manifest. The adapter is called directly here, so the duration the
#: service would have discovered is supplied by hand.
AUDIO_FIXTURE_DURATION_NS = 2_021_333_333
TIMEOUT_SECONDS = 5

# The fixture is written with `faststart`, so its metadata precedes its payload: cutting it
# at 1400 bytes leaves a readable header whose media data is gone, while cutting it at 256
# leaves the header itself unreadable. The two truncations fail on opposite sides of the
# missing-stream discrimination — one exposes a linked pad and one exposes no pad at all — and
# neither is a missing stream. Which failure each *is* depends on the graph, and the node below
# names it per selection mode.
HEADER_ONLY_BYTES = 1400
NOTHING_READABLE_BYTES = 256


SELECTION = frame_selection(
    mode="interval",
    start_ns=0,
    end_ns=1_000_000_000,
    interval_ns=1_000_000_000,
    max_frames=1,
)
# The wait is shared, but the graph it waits on is not: `keyframe` mode pins a parser and a
# capsfilter ahead of the decoder, and which failure a damaged source produces is a property of the
# graph. So every truncation below runs under both, with the code each is expected to report.
SELECTION_BY_MODE = {
    "interval": SELECTION,
    "keyframe": frame_selection(
        mode="keyframe",
        start_ns=0,
        end_ns=1_000_000_000,
        interval_ns=None,
        max_frames=1,
    ),
}


def _one_piece(
    output: Path, *, requested_range: tuple[int, int] | None = None, stream_index: int = 0
) -> AudioPiecePlan:
    """The plan for a single piece, which is what a request naming no piece length asks for."""
    return AudioPiecePlan(
        source_path=AUDIO_FIXTURE,
        output_paths=(output,),
        requested_range=requested_range,
        source_duration_ns=AUDIO_FIXTURE_DURATION_NS,
        piece_duration_ns=None,
        overlap_ns=0,
        stream_index=stream_index,
        timeout_seconds=TIMEOUT_SECONDS,
    )


async def _sample(
    sampler: GstFrameSampler,
    source: Path,
    output: Path,
    stream_index: int,
    selection=SELECTION,
):
    return await sampler.sample(
        source,
        (output,),
        selection,
        stream_index,
        320,
        240,
        TIMEOUT_SECONDS,
    )


async def _assert_healthy_sample(tmp_path, name: str, mode: str = "interval") -> None:
    lifecycle: list[str] = []
    healthy = await _sample(
        GstFrameSampler(lifecycle.append),
        VIDEO_FIXTURE,
        tmp_path / name,
        0,
        SELECTION_BY_MODE[mode],
    )
    assert len(healthy.frames) == 1
    assert healthy.bus_outcome == "eos"
    assert healthy.pipeline_final_state == "NULL"
    assert lifecycle == ["PLAYING", "NULL"]


@pytest.mark.integration
@pytest.mark.anyio
async def test_state_wait_reports_the_missing_requested_video_stream(tmp_path) -> None:
    """The fixture holds one video stream, so stream 1 is absent rather than corrupt."""

    lifecycle: list[str] = []
    with pytest.raises(FrameSamplingError) as absent_stream:
        await _sample(
            GstFrameSampler(lifecycle.append),
            VIDEO_FIXTURE,
            tmp_path / "absent-video-stream.jpg",
            1,
        )

    assert absent_stream.value.code == "NO_VIDEO_STREAM"
    assert absent_stream.value.retryable is False
    assert absent_stream.value.bus_outcome is None
    assert absent_stream.value.pipeline_final_state == "NULL"
    assert lifecycle == ["NULL"]
    assert list(tmp_path.glob("*.jpg")) == []

    await _assert_healthy_sample(tmp_path, "after-absent-video-stream.jpg")


@pytest.mark.integration
@pytest.mark.anyio
async def test_state_wait_reports_the_missing_requested_audio_stream(tmp_path) -> None:
    """The same wait reports the audio operation's own registered code, not a shared one."""

    lifecycle: list[str] = []
    output_path = tmp_path / "absent-audio-stream.wav"
    with pytest.raises(AudioExtractionError) as absent_stream:
        await GstAudioExtractor(lifecycle.append).extract(
            _one_piece(output_path, requested_range=(0, 1_000_000_000), stream_index=1)
        )

    assert absent_stream.value.code == "NO_AUDIO_STREAM"
    assert absent_stream.value.retryable is False
    assert absent_stream.value.bus_outcome is None
    assert absent_stream.value.pipeline_final_state == "NULL"
    assert lifecycle == ["NULL"]

    healthy_lifecycle: list[str] = []
    healthy = await GstAudioExtractor(healthy_lifecycle.append).extract(
        _one_piece(tmp_path / "after-absent-audio-stream.wav")
    )
    assert len(healthy.pieces) == 1
    assert healthy.pieces[0].sample_count > 0
    assert healthy.bus_outcome == "eos"
    assert healthy.pipeline_final_state == "NULL"
    assert healthy_lifecycle == ["PLAYING", "NULL"]


@pytest.mark.security
@pytest.mark.integration
@pytest.mark.anyio
@pytest.mark.parametrize(
    ("mode", "kept_bytes", "expected_code", "expected_retryable"),
    [
        pytest.param("interval", HEADER_ONLY_BYTES, "MEDIA_CORRUPT", False, id="interval-header-only"),
        pytest.param("interval", NOTHING_READABLE_BYTES, "MEDIA_CORRUPT", False, id="interval-nothing-readable"),
        # **A recorded decision, not a discovered equivalence.** With the parser and its capsfilter
        # in front of the decoder, a source whose header survives and whose media data is gone stops
        # posting an error and simply stalls: nothing reaches the parser, so nothing negotiates, so
        # `decodebin3` never pre-rolls and the bounded wait expires. A stall with no progress
        # evidence is exactly the case the media-pipeline rule says a retryable deadline is the
        # honest answer to, and this is measured to be unreachable through the tool — the discovery
        # gate refuses every truncation, and an mdat mutation that passes it finishes in under a
        # second. Interval mode is the one a caller reaches, and it is pinned above at the stable
        # code. Pinned here so a later graph change cannot move it silently.
        pytest.param("keyframe", HEADER_ONLY_BYTES, "DEADLINE_EXCEEDED", True, id="keyframe-header-only"),
        pytest.param("keyframe", NOTHING_READABLE_BYTES, "MEDIA_CORRUPT", False, id="keyframe-nothing-readable"),
    ],
)
async def test_state_wait_reports_damaged_media_before_the_running_state(
    tmp_path, mode, kept_bytes, expected_code, expected_retryable
) -> None:
    """What a damaged source reports before the running state, per graph.

    The requested stream is stream 0 and the source holds one, so nothing here is absent: reporting
    `NO_VIDEO_STREAM` would mean the wait mistook an unexposed pad for an absent stream. A
    `MEDIA_CORRUPT` case reporting `DEADLINE_EXCEEDED` instead would mean the wait never read the
    bus at all, which is why both codes are named per case rather than accepted interchangeably.
    """

    corrupt_path = tmp_path / f"corrupt-{mode}-{kept_bytes}.mp4"
    corrupt_path.write_bytes(VIDEO_FIXTURE.read_bytes()[:kept_bytes])
    lifecycle: list[str] = []
    with pytest.raises(FrameSamplingError) as damaged_media:
        await _sample(
            GstFrameSampler(lifecycle.append),
            corrupt_path,
            tmp_path / f"corrupt-{mode}-{kept_bytes}.jpg",
            0,
            SELECTION_BY_MODE[mode],
        )

    assert damaged_media.value.code == expected_code
    assert damaged_media.value.retryable is expected_retryable
    assert damaged_media.value.bus_outcome is None
    assert damaged_media.value.pipeline_final_state == "NULL"
    assert lifecycle == ["NULL"]
    assert list(tmp_path.glob("*.jpg")) == []

    await _assert_healthy_sample(tmp_path, f"after-corrupt-{mode}-{kept_bytes}.jpg", mode)
