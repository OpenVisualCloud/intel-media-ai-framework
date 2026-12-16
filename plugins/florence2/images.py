# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The image a chat request carries: a base64 `data:` URL only, size-capped before it is decoded.

Standard library only, so it is tested without the server's dependencies. The server never fetches a URL:
fetching one would let any caller make it reach internal addresses (server-side request forgery).
"""

from __future__ import annotations

import base64
import binascii
import os


class ImageRejected(ValueError):
    """The request's image is not acceptable; the message says why and is safe to return to the caller."""


def _positive_int(name: str, default: int) -> int:
    value = int(os.environ.get(name, str(default)))
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return value


# Decoded bytes of one image; a sampled video frame is far smaller.
MAX_IMAGE_BYTES = _positive_int("MAX_IMAGE_BYTES", 20 * 1024 * 1024)
# Pixels of one decoded image (width x height), checked before it is decoded in full: a small compressed file
# can expand to gigabytes of RGB (decompression bomb). 8K x 8K by default.
MAX_IMAGE_PIXELS = _positive_int("MAX_IMAGE_PIXELS", 8192 * 8192)


def decode_data_url(url: object, max_bytes: int = MAX_IMAGE_BYTES) -> bytes:
    """The bytes of a ``data:image/...;base64,`` URL; ImageRejected for anything else or anything too large."""
    if not isinstance(url, str) or not url[:5].lower() == "data:":
        raise ImageRejected("image_url must be a base64 data: URL; this server does not fetch remote URLs")
    header, sep, payload = url[5:].partition(",")
    params = header.lower().split(";")
    if not sep or not params[0].startswith("image/") or "base64" not in params[1:]:
        raise ImageRejected("image_url must be a data:image/<type>;base64,<data> URL")
    # Base64 has 4 characters per 3 bytes: refuse an oversized payload before decoding any of it.
    if len(payload) > 4 * ((max_bytes + 2) // 3):
        raise ImageRejected(f"image is larger than {max_bytes} bytes")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageRejected("image_url data is not valid base64") from exc
    if not raw:
        raise ImageRejected("image_url data is empty")
    if len(raw) > max_bytes:
        raise ImageRejected(f"image is larger than {max_bytes} bytes")
    return raw


def check_pixels(size: tuple[int, int], max_pixels: int = MAX_IMAGE_PIXELS) -> None:
    """ImageRejected when an image of ``size`` (width, height) has more than ``max_pixels`` pixels."""
    width, height = size
    if width * height > max_pixels:
        raise ImageRejected(f"image is {width}x{height}; at most {max_pixels} pixels are accepted")
