# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generate `h264-drawn-digits-2f.mp4`: two frames of drawn digits and words, for `run_frame_ocr`.

Run inside the pinned DL Streamer image, which carries OpenCV and the GStreamer encoder; the manifest
beside the clip records the image, the command, and where each drawn item sits:

    docker run --rm --network none -v "$PWD/tests/media:/out" --entrypoint python3 \\
      intel/dlstreamer@sha256:2380ef0ae8564e63e07bb8764d198bddee0f872ac675f52f158989a1087b34cb \\
      /out/generate_drawn_digits.py /out/h264-drawn-digits-2f.mp4

Frame 0, at 0 ms, holds the digits 0 to 9 in ten cells along the top, "27", and "HOME"; frame 1, at
500 ms, holds the same cells reversed, "72", and "AWAY", so a request between the two frames shows
which frame answered it. Black OpenCV Hershey glyphs on white: synthetic, with no third-party content.
"""

import sys

import cv2
import gi
import numpy as np

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

WIDTH, HEIGHT = 640, 360
CELL_WIDTH, CELL_TOP, CELL_BOTTOM = 64, 40, 120
PAIR_BOX = (40, 200, 200, 280)
WORD_BOX = (300, 200, 600, 280)


def _draw(image: np.ndarray, text: str, box: tuple[int, int, int, int]) -> None:
    left, top, right, bottom = box
    (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 4)
    origin = (left + (right - left - width) // 2, top + (bottom - top + height) // 2)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 4, cv2.LINE_AA)


def frame(digits: str, pair: str, word: str) -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8)
    for cell, digit in enumerate(digits):
        _draw(image, digit, (cell * CELL_WIDTH, CELL_TOP, (cell + 1) * CELL_WIDTH, CELL_BOTTOM))
    _draw(image, pair, PAIR_BOX)
    _draw(image, word, WORD_BOX)
    return image


def main(output: str) -> None:
    Gst.init(None)
    pipeline = Gst.parse_launch(
        f"appsrc name=src format=time caps=video/x-raw,format=BGR,width={WIDTH},height={HEIGHT},framerate=2/1 "
        "! videoconvert ! video/x-raw,format=I420 ! openh264enc ! h264parse ! mp4mux faststart=true "
        f"! filesink location={output}"
    )
    source = pipeline.get_by_name("src")
    pipeline.set_state(Gst.State.PLAYING)
    for index, content in enumerate((frame("0123456789", "27", "HOME"), frame("9876543210", "72", "AWAY"))):
        buffer = Gst.Buffer.new_wrapped(content.tobytes())
        buffer.pts = index * Gst.SECOND // 2
        buffer.duration = Gst.SECOND // 2
        source.emit("push-buffer", buffer)
    source.emit("end-of-stream")
    message = pipeline.get_bus().timed_pop_filtered(30 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
    pipeline.set_state(Gst.State.NULL)
    if message is None or message.type != Gst.MessageType.EOS:
        raise SystemExit("the encode did not reach end of stream")


if __name__ == "__main__":
    main(sys.argv[1])
