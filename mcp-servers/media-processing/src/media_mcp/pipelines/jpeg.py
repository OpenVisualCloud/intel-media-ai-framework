# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The server's one JPEG encoder, so every JPEG it publishes is a function of its pixels alone.

**Not `jpegenc`.** That element hands libjpeg the frame's own rows (`raw_data_in`), and libjpeg codes
whole blocks: 8 px wide, 16 px for 4:2:0 chroma. At any width that is not a multiple of 16, the last
block of each row therefore takes in bytes past the right edge of the picture, which nothing
initialises. Measured in the pinned image on 2026-12-14: with glibc filling fresh memory with two
different bytes, frames at 406, 408, 854 and 405 px came out different for every one of the six input
formats `jpegenc` accepts. `sample_frames` names its frames from the request, so the second request
for them was refused with `ARTIFACT_WRITE_FAILED`. libjpeg's scanline path, which OpenCV uses, pads a
partial block by repeating the last column, and gave identical bytes at every width.

OpenCV is imported at module level, so import this module only where a JPEG is produced: media-curation
imports `caption_image` for its limits in an environment without OpenCV.
"""

import cv2
import numpy as np

#: The quality of a sampled frame, and of any image standing in for one.
FRAME_JPEG_QUALITY = 85


def encode_jpeg(pixels: np.ndarray, quality: int = FRAME_JPEG_QUALITY) -> bytes:
    """`pixels`, a height x width x 3 BGR array, as a baseline JPEG at `quality`."""
    encoded, data = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not encoded:
        raise ValueError("OpenCV could not encode the image as a JPEG.")
    return data.tobytes()
