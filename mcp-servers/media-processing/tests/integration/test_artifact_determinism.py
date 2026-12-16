# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A tool that declares `reproducibility="deterministic"` must publish the same bytes from any process.

Artifact identifiers are derived from the request, and the store refuses different bytes under an
existing identifier. So for these tools, determinism is what makes a repeated request work at all.
Found on 406x720 portrait clips: a second media-curation ingest, or the first one after a restart,
failed with `sample_frames: ARTIFACT_WRITE_FAILED`, and none of that window's frames were indexed.
`jpegenc` encodes whole 8x8 blocks, so at a width that is not a multiple of 16 it also encodes bytes
past the right edge of the picture. Nothing initialises those bytes, and they change from process to
process.

**Making it deterministic.** Leftover memory differs between runs only by chance, so "sample twice and
compare" passes or fails at random. Here each run gets its leftover memory chosen for it instead.
glibc fills every allocation with a set byte (`MALLOC_PERTURB_`). The mmap threshold is raised so
frame-sized buffers come from the heap as well, not from fresh zeroed pages. Two processes with
different bytes then differ exactly where output depends on uninitialised memory, and two processes
with the same bytes agree. Measured in the pinned image on 2026-12-14: at widths 406, 408, 854 and
a 405 downscale, sampled frames differed between the two fill bytes every time; at 320 and 416 they
were identical.

**The wall clock is varied too.** MP4 headers carry creation times to the second, and the store
names artifacts by request, not content, so a muxer stamping the time breaks a repeat just as leftover
memory does. `clip_video` was found doing that and normalises its headers. The second process is
always started in a later second than the first one finished in, so a tool that stamps the time
cannot pass by luck.

**What each case runs.** The case asks for the same artifacts twice, in two processes with different
fill bytes, against one workspace, which is what a restart is. So a failure shows the user's symptom
first: the second call is refused because the bytes differ. The cases cover every
artifact-publishing tool that makes this promise, and for frames, the decode and scale paths at
widths that are and are not block-aligned. The aligned widths are controls: if those fail, the
harness is broken, not the tool.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from hashlib import sha256
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

MEDIA_ROOT = Path(__file__).parents[1] / "media"
HELPER = Path(__file__).with_name("fresh_process_tool.py")
SECOND = 1_000_000_000
#: Two fill bytes that are neither zero nor each other's complement (glibc fills with the complement).
FILL_BYTES = ("17", "170")
#: Above every frame and audio buffer here, below glibc's ceiling for the tunable.
HEAP_EVERYTHING = "glibc.malloc.mmap_threshold=33554432"


def _h264_clip(path: Path, width: int, height: int) -> Path:
    """Six frames of a test pattern at `width`x`height`, encoded the way the committed fixtures are."""
    launcher = shutil.which("gst-launch-1.0")
    assert launcher is not None, "the pinned image provides gst-launch-1.0"
    graph = (
        f"videotestsrc num-buffers=6 pattern=smpte ! video/x-raw,width={width},height={height},framerate=6/1 "
        f"! videoconvert ! video/x-raw,format=I420 ! openh264enc ! h264parse ! mp4mux ! filesink location={path}"
    )
    completed = subprocess.run(
        [launcher, "-q", *graph.split()], capture_output=True, text=True, timeout=60, check=False
    )
    assert completed.returncode == 0 and path.stat().st_size > 0, completed.stderr[-2000:]
    return path


def _call(workspace_root: Path, fill_byte: str, tool: str, arguments: dict) -> dict:
    environment = {**os.environ, "MALLOC_PERTURB_": fill_byte, "GLIBC_TUNABLES": HEAP_EVERYTHING}
    completed = subprocess.run(
        [sys.executable, str(HELPER), str(workspace_root), tool, json.dumps(arguments)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    return json.loads(completed.stdout.splitlines()[-1])


def _wait_for_the_next_wall_clock_second() -> None:
    time.sleep(1 - time.time() % 1 + 0.01)


def _artifacts(result: dict) -> list[tuple[str, str]]:
    return [(artifact["artifact_id"], artifact["sha256"]) for artifact in result["artifacts"]]


def _frames(width: int, height: int):
    def build(inputs: Path) -> tuple[str, dict]:
        clip = _h264_clip(inputs / f"pattern-{width}x{height}.mp4", width, height)
        return clip.name, {
            "source_range": {"start_ns": 0, "end_ns": SECOND},
            "interval_ns": SECOND // 6,
            "max_frames": 6,
        }

    return build


def _committed(fixture: str, options: dict):
    def build(inputs: Path) -> tuple[str, dict]:
        (inputs / fixture).write_bytes((MEDIA_ROOT / fixture).read_bytes())
        return fixture, options

    return build


CASES = [
    # The decoder's own buffers reach the encoder at native size, with whatever its stride padding holds.
    pytest.param("sample_frames", _frames(406, 96), id="frames-406-native"),
    pytest.param("sample_frames", _frames(854, 96), id="frames-854-native"),
    # Even and a multiple of 8, still not of 16: 4:2:0 chroma blocks overrun here too.
    pytest.param("sample_frames", _frames(408, 96), id="frames-408-native"),
    # Bounded to 720 lines, 608x1080 becomes 405x720, and the scaler writes a buffer of its own. (A
    # 720x1280 portrait, which bounds to the same, is refused by the 1080-line source envelope.)
    pytest.param("sample_frames", _frames(608, 1080), id="frames-405-downscaled"),
    pytest.param("sample_frames", _frames(320, 96), id="frames-320-control"),
    pytest.param("sample_frames", _frames(416, 96), id="frames-416-control"),
    pytest.param(
        "extract_audio",
        _committed("h264-aac-2s.mp4", {"piece_duration_ns": SECOND, "overlap_ns": SECOND // 2}),
        id="audio-pieces",
    ),
    pytest.param(
        "clip_video",
        _committed("h264-aac-2s.mp4", {"source_range": {"start_ns": 0, "end_ns": SECOND}}),
        id="clip",
    ),
    pytest.param(
        "chunk_video",
        _committed("h264-aac-2s.mp4", {"target_chunk_duration_ns": SECOND}),
        id="chunks",
    ),
]


def test_the_fill_bytes_reach_the_memory_an_encoder_reads(tmp_path) -> None:
    """The positive control: without it, the cases above could pass because nothing varies at all.

    `jpegenc` reads past the right edge of a 406-wide picture into bytes nothing initialises. So two
    processes with different fill bytes must encode different JPEGs. If a GStreamer, glibc or allocator
    change stops that, this fails, and the passing cases above stop meaning anything until the harness
    is fixed.
    """
    clip = _h264_clip(tmp_path / "pattern-406x96.mp4", 406, 96)
    launcher = shutil.which("gst-launch-1.0")
    assert launcher is not None, "the pinned image provides gst-launch-1.0"
    encoded = []
    for fill_byte in FILL_BYTES:
        out = tmp_path / f"jpegenc-{fill_byte}.jpg"
        graph = f"filesrc location={clip} ! qtdemux ! h264parse ! avdec_h264 ! jpegenc ! multifilesink location={out}"
        environment = {**os.environ, "MALLOC_PERTURB_": fill_byte, "GLIBC_TUNABLES": HEAP_EVERYTHING}
        completed = subprocess.run(
            [launcher, "-q", *graph.split()], env=environment, capture_output=True, text=True, timeout=60, check=False
        )
        assert completed.returncode == 0, completed.stderr[-2000:]
        encoded.append(out.read_bytes())

    assert encoded[0] != encoded[1], "the fill bytes no longer reach the encoder; this test proves nothing"


@pytest.mark.parametrize(("tool", "build"), CASES)
def test_a_deterministic_tool_answers_a_repeated_request_from_another_process(tmp_path, tool, build) -> None:
    workspace_root = tmp_path / "workspace"
    inputs = workspace_root / "inputs"
    inputs.mkdir(parents=True)
    name, options = build(inputs)
    request = {
        "source": {
            "uri": f"workspace://inputs/{name}",
            "expected_sha256": sha256((inputs / name).read_bytes()).hexdigest(),
        },
        "options": options,
        "execution": {"timeout_seconds": 60},
    }

    first = _call(workspace_root, FILL_BYTES[0], tool, {**request, "idempotency_key": "first-process"})
    assert first["status"] == "ok", first.get("error")
    _wait_for_the_next_wall_clock_second()
    second = _call(workspace_root, FILL_BYTES[1], tool, {**request, "idempotency_key": "second-process"})

    assert second["status"] == "ok", (
        f"the same request from a second process was refused: {second.get('error')}. "
        "For a deterministic tool this means it published different bytes than the first process did."
    )
    assert _artifacts(second) == _artifacts(first)
